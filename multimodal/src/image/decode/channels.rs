// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Decode to what `PIL.Image.open` holds after it loads a file, for a host
//! that hands the pixels to a worker: the first step of an engine's image
//! loader, before the loader converts to RGB, composites alpha or applies the
//! EXIF orientation. See [`decode_channels`] for the rule of each Pillow mode.

use super::native::{gray_ramp, refuse_interlace_text};
use super::transparency::{
    gif_transparent_index, png_last_read, png_palette_alpha, png_without_trns,
};
use super::{
    DEFAULT_DECODE_BUDGET, DecodeLimits, ExifOptions, GifImage, dimensions, exif, format,
    ico_entry, invalid, jpeg_pixels, oriented_dimensions, refuse_pnm_forms, refuse_tiff_forms,
    webp, within_budget,
};
use crate::{MmError, Result};
use image::metadata::Orientation;
use image::{ColorType, DynamicImage, ImageDecoder, ImageError, ImageFormat, ImageReader};
use std::borrow::Cow;
use std::io::Cursor;
use std::num::NonZeroU32;

/// The channels of a [`DecodedImage`]. Each sample is one byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PixelFormat {
    /// Gray.
    L8,
    /// Gray, then straight alpha.
    La8,
    /// Red, green, blue.
    Rgb8,
    /// Red, green, blue, then straight alpha.
    Rgba8,
}

impl PixelFormat {
    /// Bytes per pixel: 1, 2, 3 or 4.
    pub const fn channels(self) -> usize {
        match self {
            Self::L8 => 1,
            Self::La8 => 2,
            Self::Rgb8 => 3,
            Self::Rgba8 => 4,
        }
    }

    fn of_channels(channels: u8) -> Result<Self> {
        Ok(match channels {
            1 => Self::L8,
            2 => Self::La8,
            3 => Self::Rgb8,
            4 => Self::Rgba8,
            other => {
                return Err(MmError::unsupported(format!(
                    "image decode: {other} channels"
                )));
            }
        })
    }
}

/// The container of a [`DecodedImage`], which the first bytes of the input
/// name. The variants have the names of `image::ImageFormat`. They are the
/// formats that the `decode_rgb` functions decode, and Pillow opens each.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SourceFormat {
    Jpeg,
    Png,
    WebP,
    Gif,
    Bmp,
    Tiff,
    Ico,
    Pnm,
}

impl SourceFormat {
    fn of(format: ImageFormat) -> Result<Self> {
        Ok(match format {
            ImageFormat::Jpeg => Self::Jpeg,
            ImageFormat::Png => Self::Png,
            ImageFormat::WebP => Self::WebP,
            ImageFormat::Gif => Self::Gif,
            ImageFormat::Bmp => Self::Bmp,
            ImageFormat::Tiff => Self::Tiff,
            ImageFormat::Ico => Self::Ico,
            ImageFormat::Pnm => Self::Pnm,
            // Pillow does not open Radiance HDR, OpenEXR or farbfeld. The
            // image crate's DDS decoder gives other pixels than Pillow's.
            // Pillow opens a QOI, which the `decode_rgb` functions do not
            // decode.
            other => {
                return Err(MmError::unsupported(format!(
                    "{other:?} images are not decoded"
                )));
            }
        })
    }
}

/// What [`decode_channels`] accepts. `DecodeOptions::default()` caps the
/// returned buffer at 128 MiB, the decode at 512 MiB of pixel memory and a
/// JPEG at 500 scans, and sets no cap on the width, the height or the pixel
/// count.
///
/// A file over a cap is `LimitExceeded`. The size and byte caps are checked
/// from the header, before any pixel is decoded, and the scan limit while
/// libjpeg-turbo reads the scans.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct DecodeOptions {
    /// Caps on the returned image.
    pub limits: DecodeLimits,
    /// The most bytes of the returned buffer: `height * width * channels`.
    /// `None` is unbounded.
    pub max_output_bytes: Option<u64>,
    /// The most bytes of pixel memory that the decode may hold at one time.
    /// `None` is unbounded. What counts depends on the decoder:
    ///
    /// - PNG, BMP, TIFF, ICO and PNM: the budget of `image::ImageReader`
    ///   (`Limits::max_alloc`): the image in the sample depth of the file,
    ///   so two bytes per sample for 16-bit samples, and what the PNG reader
    ///   holds for one row and for the chunks before the pixels. 16-bit
    ///   samples narrow into the returned buffer, which is a copy and counts
    ///   beside that image. So does a buffer with more channels than the
    ///   decoder gives: a PNG of gray and alpha at 16 bits, and a PNG whose
    ///   `tRNS` key follows the pixel data.
    /// - A palette PNG: the rows of palette indices as the file packs them,
    ///   and the returned buffer.
    /// - WebP: the returned buffer, or three RGBA canvases for an animation.
    /// - JPEG: the buffer libjpeg-turbo decodes into, which is the returned
    ///   buffer. A CMYK or YCCK file decodes into four bytes per pixel, and
    ///   the returned buffer is a copy that counts beside them. The memory
    ///   that libjpeg-turbo allocates for itself is not counted.
    /// - GIF: the returned buffer, or an RGBA canvas (four bytes per pixel)
    ///   for a gray frame, which narrows in place. The index buffer of the
    ///   frame is not counted.
    ///
    /// A quarter turn makes a copy, so an image that turns by 90 or 270
    /// degrees (by [`exif`](Self::exif), or a TIFF by its own tag) counts
    /// the returned buffer twice.
    ///
    /// Every count is known from the header, and the check comes before any
    /// pixel is decoded. Encoded bytes are not pixel memory: an ICO decodes
    /// from a copy of the entry that Pillow opens, which is as large as that
    /// entry and is not counted.
    pub decode_budget: Option<u64>,
    /// The most scans of a JPEG. A progressive JPEG can hold a few bytes per
    /// scan, and each scan costs a pass over the whole image, so a small file
    /// with many scans keeps a decoder busy for a long time. `None` is
    /// unbounded, as in the `decode_rgb` functions.
    pub jpeg_scan_limit: Option<NonZeroU32>,
    /// Turn the image by its EXIF orientation, read as these options say.
    /// `None`, the default, keeps the stored orientation, as `Image.open`
    /// does for every format but TIFF. The caps of `limits` apply to the
    /// turned image.
    pub exif: Option<ExifOptions>,
}

impl DecodeOptions {
    /// The default of [`max_output_bytes`](Self::max_output_bytes): 128 MiB.
    pub const DEFAULT_MAX_OUTPUT_BYTES: u64 = 128 * 1024 * 1024;
    /// The default of [`decode_budget`](Self::decode_budget): 512 MiB, the
    /// budget of the `decode_rgb` functions for PNG, BMP and WebP.
    pub const DEFAULT_DECODE_BUDGET: u64 = DEFAULT_DECODE_BUDGET;
    /// The default of [`jpeg_scan_limit`](Self::jpeg_scan_limit): 500, the
    /// limit that libjpeg-turbo's `TJFLAG_LIMITSCANS` sets.
    pub const DEFAULT_JPEG_SCAN_LIMIT: NonZeroU32 = NonZeroU32::new(500).unwrap();
}

impl Default for DecodeOptions {
    fn default() -> Self {
        Self {
            limits: DecodeLimits::default(),
            max_output_bytes: Some(Self::DEFAULT_MAX_OUTPUT_BYTES),
            decode_budget: Some(Self::DEFAULT_DECODE_BUDGET),
            jpeg_scan_limit: Some(Self::DEFAULT_JPEG_SCAN_LIMIT),
            exif: None,
        }
    }
}

/// An image as Pillow's `Image.open` loads it, in one of four pixel formats.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct DecodedImage {
    /// `height * width * pixel_format.channels()` bytes: rows from the top,
    /// pixels from the left, the channels of a pixel together (HWC).
    pub pixels: Vec<u8>,
    /// The height and the width of `pixels`: of the turned image when
    /// [`DecodeOptions::exif`] is set, and for a TIFF.
    pub height: usize,
    pub width: usize,
    pub pixel_format: PixelFormat,
    pub source_format: SourceFormat,
}

/// Decode encoded image bytes to what Pillow's `Image.open` holds after it
/// loads them (`im` below), with no alpha compositing, and with no EXIF
/// transpose unless [`DecodeOptions::exif`] asks for one. The formats are
/// those of [`decode_rgb`](super::decode_rgb): JPEG, PNG, WebP, GIF, BMP,
/// TIFF, ICO and PNM. Another format is `Unsupported`. A TIFF is turned by
/// its Orientation tag with or without `exif`, because Pillow's TIFF reader
/// turns it as it loads it.
///
/// This is the first step of an engine's image loader (vLLM 0.35.0,
/// `ImageMediaIO.load_bytes` in `vllm/multimodal/media/image.py`:
/// `Image.open`, then `load`), so a worker that gets these pixels applies
/// the rest of its loader to them: the conversion to RGB, the paste of alpha
/// on a background color.
///
/// The pixel format follows the mode of `im`. A mode that is one of the four
/// formats gives its own bytes, and another mode a named Pillow conversion:
///
/// | mode of `im` | `pixel_format` | `pixels` |
/// | --- | --- | --- |
/// | `L`, `LA`, `RGB`, `RGBA` | `L8`, `La8`, `Rgb8`, `Rgba8` | `im.tobytes()` |
/// | `P` | `Rgb8` | `im.convert("RGB").tobytes()` |
/// | `1`, `I;16`, `I` | `L8` | `im.convert("L").tobytes()`: 0 or 255 for `1`, and 16-bit gray clips at 255 |
/// | `CMYK` | `Rgb8` | `im.convert("RGB").tobytes()` |
/// | `L`, `1` or `I;16` with a `transparency` entry | `La8` | `im.convert("LA").tobytes()` |
/// | `RGB` or `P` with a `transparency` entry | `Rgba8` | `im.convert("RGBA").tobytes()` |
///
/// A `transparency` entry of `im.info` is the key of a PNG `tRNS` chunk or
/// the transparent index of a GIF. The four formats have no place for it but
/// the alpha channel, so it becomes alpha as Pillow's conversion makes it: 0
/// where the 8-bit pixel equals the low byte of each key sample, else 255;
/// for a palette, the alpha of each entry. A loader that converts to RGB
/// (`im.convert("RGB")`), or that pastes on a background color as vLLM's
/// `convert_image_mode` does, gets from these pixels what it gets from the
/// file. The mode, and whether alpha was a key, are not carried.
///
/// Pillow also decides the mode that a file opens in:
///
/// | source | mode of `im` |
/// | --- | --- |
/// | JPEG | `L` for a grayscale file, `CMYK` for CMYK and YCCK, else `RGB` |
/// | PNG | gray: `1` at 1 bit, `I;16` at 16 bits, else `L`. Gray with alpha: `LA`, and `RGBA` at 16 bits. A palette: `P`. Else `RGB` or `RGBA`; a 16-bit sample keeps its high byte |
/// | GIF | the first frame on the canvas of `decode_rgb`: `L` when its color table is the gray ramp, else `P`. A frame whose own table is the ramp, in a file with a global table of colors, is `P` with the colors of the global table: Pillow reports mode `L` for it and holds that palette image |
/// | WebP | `RGBA` when libwebp reports alpha, else `RGB`; the first frame of an animation |
/// | BMP | `RGBA` with an alpha mask; `1` or `L` when the palette is black and white or the gray ramp, else `P`; else `RGB`. A 4-bit file with the gray ramp is `Unsupported`: Pillow opens it in mode `L` and then fails to load it, or misreads it |
///
/// A PNG `tRNS` chunk counts wherever it is in the file, before or after the
/// pixel data, and the last one wins, as in Pillow. In an animated PNG,
/// Pillow reads the chunks up to the second frame, and a chunk after the
/// frames does not count. A palette PNG decodes to its rows of palette
/// indices (the png crate), and each index goes through a table of 256
/// entries: the colors of `PLTE`, black past its end, and the alpha of the
/// last `tRNS` chunk, with full alpha for the entries that the chunk does
/// not name. A file with such a chunk is `Rgba8`, also when the chunk is
/// empty. A chunk that names an entry past 256 is `InvalidInput`: Pillow
/// fails to load such a file. JPEG, WebP and GIF use the decoders of
/// `decode_rgb` (libjpeg-turbo, libwebp, the gif crate), and the pixels of
/// the other PNG files and of BMP come from `image::ImageReader::decode`.
///
/// Two PNG forms that Pillow reads otherwise than the file says:
///
/// - Palette alpha of the bytes `FF* 00 FF* 0A` gives what Pillow reads
///   there: one transparent entry, and the last entry opaque, where the file
///   says alpha 10.
/// - A text chunk named `interlace` before the pixel data is `Unsupported`.
///   Pillow takes the text for its switch for interlaced rows, and then
///   gives the rows in another order or fails. This function gives neither
///   those rows nor the rows of the file.
///
/// `tests/fixtures/mm_parity/decode_channels.json` holds Pillow's output for
/// a file of each form, and names the forms where this function gives
/// something else.
///
/// A TIFF, an ICO and a PNM are admitted as the `decode_rgb` functions admit
/// them. An ICO gives the entry that Pillow opens: the largest, then the
/// one of the lowest color depth. A PNG entry decodes by the PNG rules
/// above, but for two things that Pillow's ICO reader does not keep: its
/// `tRNS` chunks, so a key or palette alpha gives no alpha channel, and
/// its EXIF chunk, which is not read. A 32-bit bitmap entry has alpha in
/// its pixels and in its 1-bit mask. Pillow takes the pixels when the
/// directory entry says 32 bits, and the mask otherwise, and so does this
/// function. The TIFF and PNM forms that those functions refuse are
/// `Unsupported` here too: a TIFF with premultiplied alpha, a reversed fill
/// order, planar layout, JPEG compression, CMYK or 16-bit `WhiteIsZero`, a
/// PAM, and a PNM whose maxval is not 255. The pixels come from
/// `image::ImageReader::decode`, in the channel count of its decoder. The
/// 16-bit samples of a TIFF narrow as those of a PNG do: gray clips at 255
/// (Pillow's modes `I;16` and `I`), and the other samples keep the high
/// byte. Float samples are `Unsupported`.
///
/// A file over a cap of `options` is `LimitExceeded`. A pixel buffer that
/// the host cannot allocate gives the error that the `decode_rgb` functions
/// give for the same format: `LimitExceeded` for a JPEG and `Internal` for a
/// WebP. The crate allocates those two buffers itself. The buffers that the
/// `image`, `png` and `gif` crates allocate for PNG, BMP and GIF abort the
/// process when the host is out of memory.
pub fn decode_channels(data: &[u8], options: &DecodeOptions) -> Result<DecodedImage> {
    let source_format = SourceFormat::of(format(data)?)?;
    // An ICO decodes as the entry that Pillow opens: a PNG, or an ICO that
    // holds that entry alone.
    let mut entry = ico_entry(data)?;
    if let Cow::Owned(icon) = &mut entry {
        ico_alpha_as_pillow(icon);
    }
    let data = &*entry;
    let format = format(data)?;
    match format {
        ImageFormat::Tiff => refuse_tiff_forms(data)?,
        ImageFormat::Pnm => refuse_pnm_forms(data)?,
        _ => {}
    }
    // Pillow takes a PNG text chunk named `interlace` for its switch for
    // interlaced rows.
    if format == ImageFormat::Png {
        refuse_interlace_text(data)?;
    }
    // Pillow's ICO reader keeps no `transparency` entry of a PNG.
    let opaque = match format {
        ImageFormat::Png if source_format == SourceFormat::Ico => png_without_trns(data),
        _ => None,
    };
    let data = opaque.as_deref().unwrap_or(data);
    let budget = options.decode_budget;
    let Probe {
        height: stored_height,
        width: stored_width,
        pixel_format,
        held,
    } = probe(data, format, budget)?;
    let orientation = match &options.exif {
        // Pillow keeps no EXIF of an icon, also when its entry is a PNG.
        _ if source_format == SourceFormat::Ico => Orientation::NoTransforms,
        Some(options) => exif::complete(exif::read(data, format, options)?, options)?,
        // Pillow's TIFF reader turns the image as it loads it.
        None if format == ImageFormat::Tiff => exif::tiff_orientation(data),
        None => Orientation::NoTransforms,
    };
    let (height, width) = oriented_dimensions(stored_height, stored_width, orientation);
    options.limits.check(height, width)?;
    let area = (height as u64).saturating_mul(width as u64);
    let bytes = area.saturating_mul(pixel_format.channels() as u64);
    if let Some(limit) = options.max_output_bytes
        && bytes > limit
    {
        return Err(MmError::limit_exceeded(format!(
            "image {width}x{height} decodes to {bytes} bytes, over the output limit of {limit}"
        )));
    }
    // The pixels that the decode copies: what `probe` found, and the image
    // crate turns an image by a quarter into a new buffer.
    let quarter_turn = oriented_dimensions(1, 2, orientation) == (2, 1);
    let turned = if quarter_turn {
        bytes.saturating_mul(2)
    } else {
        0
    };
    within_budget("image", held.max(turned), budget)?;
    let pixels = match format {
        ImageFormat::Jpeg => jpeg_pixels(data, true, budget, options.jpeg_scan_limit)?,
        ImageFormat::Gif => {
            let (gif, _) = pillow_gif(data)?;
            let gray = matches!(pixel_format, PixelFormat::L8 | PixelFormat::La8);
            // A gray frame decodes to an RGBA canvas, which narrows below.
            let canvas = if gray { area.saturating_mul(4) } else { bytes };
            within_budget("gif", canvas, budget)?;
            match pixel_format {
                PixelFormat::Rgb8 => gif.decode_rgb()?,
                PixelFormat::Rgba8 => gif.decode_rgba()?,
                // On the gray ramp, the red of an entry is its index.
                PixelFormat::L8 => keep_channels(gif.decode_rgba()?, 4, &[0]),
                PixelFormat::La8 => keep_channels(gif.decode_rgba()?, 4, &[0, 3]),
            }
        }
        ImageFormat::WebP => {
            webp::decode_within(data, stored_height, stored_width, true, budget)?.into_bytes()
        }
        ImageFormat::Png if data[25] == 3 => palette_png_pixels(data, pixel_format, budget)?,
        format => {
            let image = image_reader(data, format, budget)
                .decode()
                .map_err(image_error("image decode failed"))?;
            let (pixels, decoded) = match format {
                ImageFormat::Png => (png_pixels(image, data, pixel_format)?, pixel_format),
                _ => narrow(image)?,
            };
            match (decoded, pixel_format) {
                // A BMP palette of grays: its red is the gray.
                (PixelFormat::Rgb8, PixelFormat::L8) => keep_channels(pixels, 3, &[0]),
                _ if decoded == pixel_format => pixels,
                _ => {
                    return Err(MmError::internal(
                        "image decode: the header and the pixels disagree on the channels",
                    ));
                }
            }
        }
    };
    let pixels = transpose(
        pixels,
        stored_height,
        stored_width,
        pixel_format,
        orientation,
    )?;
    Ok(DecodedImage {
        pixels,
        height,
        width,
        pixel_format,
        source_format,
    })
}

/// `pixels` of the stored size, turned by `orientation`.
fn transpose(
    pixels: Vec<u8>,
    height: usize,
    width: usize,
    pixel_format: PixelFormat,
    orientation: Orientation,
) -> Result<Vec<u8>> {
    let disagree = || MmError::internal("image decode: the pixels disagree with the image size");
    if pixels.len() != height * width * pixel_format.channels() {
        return Err(disagree());
    }
    if orientation == Orientation::NoTransforms {
        return Ok(pixels);
    }
    let (width, height) = (width as u32, height as u32);
    let image = match pixel_format {
        PixelFormat::L8 => image::GrayImage::from_raw(width, height, pixels).map(Into::into),
        PixelFormat::La8 => image::GrayAlphaImage::from_raw(width, height, pixels).map(Into::into),
        PixelFormat::Rgb8 => image::RgbImage::from_raw(width, height, pixels).map(Into::into),
        PixelFormat::Rgba8 => image::RgbaImage::from_raw(width, height, pixels).map(Into::into),
    };
    let mut image: DynamicImage = image.ok_or_else(disagree)?;
    image.apply_orientation(orientation);
    Ok(image.into_bytes())
}

/// `pixels` of `stored` channels with the channels `kept` alone, narrowed in
/// place: no second buffer.
fn keep_channels(mut pixels: Vec<u8>, stored: usize, kept: &[usize]) -> Vec<u8> {
    let count = pixels.len() / stored;
    for pixel in 0..count {
        for (at, channel) in kept.iter().enumerate() {
            pixels[pixel * kept.len() + at] = pixels[pixel * stored + channel];
        }
    }
    pixels.truncate(count * kept.len());
    pixels.shrink_to_fit();
    pixels
}

/// Leaves one source of alpha in the 32-bit bitmap of a one-entry icon
/// (what `ico_entry` builds). Such a bitmap has alpha in its pixels and in
/// the 1-bit mask after them. Pillow takes the pixels when the directory
/// entry says 32 bits per pixel, and the mask otherwise (`IcoFile.frame` of
/// Pillow 12.3). The image crate applies both, so this clears the one that
/// Pillow does not read: the mask, or the alpha of the pixels.
fn ico_alpha_as_pillow(icon: &mut [u8]) -> Option<()> {
    // The bitmap header starts at byte 22: 32 bits per pixel, not compressed.
    if icon.get(36..42)? != [32, 0, 0, 0, 0, 0] {
        return None;
    }
    let field = |at: usize| Some(u32::from_le_bytes(*icon.get(at..)?.first_chunk()?) as usize);
    // The height of the bitmap counts the rows of the mask too.
    let (header, width, height) = (field(22)?, field(26)?, field(30)? / 2);
    let pixels = 22usize.checked_add(header)?;
    let mask = pixels.checked_add(width.checked_mul(height)?.checked_mul(4)?)?;
    // Bytes 12 and 13 are the bits per pixel of the directory entry.
    if icon[12..14] == [32, 0] {
        icon.get_mut(mask..)?.fill(0);
    } else {
        let pixels = icon.get_mut(pixels..mask)?.chunks_exact_mut(4);
        pixels.for_each(|pixel| pixel[3] = u8::MAX);
    }
    Some(())
}

/// The image crate's reader of `data` with `budget` as its allocation limit
/// and no limit on the size, which the caller checks.
fn image_reader(
    data: &[u8],
    format: ImageFormat,
    budget: Option<u64>,
) -> ImageReader<Cursor<&[u8]>> {
    let mut limits = image::Limits::no_limits();
    limits.max_alloc = budget;
    let mut reader = ImageReader::with_format(Cursor::new(data), format);
    reader.limits(limits);
    reader
}

/// What the header says of an image, before any pixel is decoded.
struct Probe {
    height: usize,
    width: usize,
    pixel_format: PixelFormat,
    /// The bytes of pixel memory that the decode holds at one time where it
    /// copies the pixels into the returned buffer, and 0 where it does not
    /// or where the decoder checks the budget itself.
    held: u64,
}

fn probe(data: &[u8], format: ImageFormat, budget: Option<u64>) -> Result<Probe> {
    let (height, width, pixel_format, held) = match format {
        ImageFormat::Jpeg => {
            let header = turbojpeg::read_header(data).map_err(invalid("jpeg probe failed"))?;
            let pixel_format = match header.colorspace {
                turbojpeg::Colorspace::Gray => PixelFormat::L8,
                _ => PixelFormat::Rgb8,
            };
            (header.height, header.width, pixel_format, 0)
        }
        ImageFormat::Gif => {
            let (gif, pixel_format) = pillow_gif(data)?;
            let (height, width) = gif.dimensions();
            (height, width, pixel_format, 0)
        }
        ImageFormat::WebP => {
            let (height, width) = dimensions(data)?;
            let pixel_format = match webp::has_alpha(data)? {
                true => PixelFormat::Rgba8,
                false => PixelFormat::Rgb8,
            };
            (height, width, pixel_format, 0)
        }
        format => {
            let decoder = image_reader(data, format, budget)
                .into_decoder()
                .map_err(image_error("image probe failed"))?;
            let (width, height) = decoder.dimensions();
            let (height, width) = (height as usize, width as usize);
            let color = decoder.color_type();
            let pixel_format = match format {
                ImageFormat::Png => png_format(data, color)?,
                // Pillow opens a 4-bit file with the gray ramp in mode `L`,
                // and reads it with a decoder that takes a byte per pixel.
                ImageFormat::Bmp if bmp_gray_palette(data) == Some(4) => {
                    return Err(MmError::unsupported(
                        "bmp: a 4-bit file with a gray-ramp palette is not mirrored",
                    ));
                }
                ImageFormat::Bmp if bmp_gray_palette(data).is_some() => PixelFormat::L8,
                _ => PixelFormat::of_channels(color.channel_count())?,
            };
            let returned = (height as u64 * width as u64) * pixel_format.channels() as u64;
            let held = match format {
                // The rows of palette indices, as the file packs them.
                ImageFormat::Png if data[25] == 3 => {
                    let row = (width as u64 * u64::from(data[24])).div_ceil(8);
                    (height as u64 * row).saturating_add(returned)
                }
                // 16-bit samples narrow into the returned buffer, and a
                // buffer of more channels than the decoder gives is a copy
                // too: both are held beside the decoded image.
                _ if color.bytes_per_pixel() > color.channel_count()
                    || pixel_format.channels() > usize::from(color.channel_count()) =>
                {
                    decoder.total_bytes().saturating_add(returned)
                }
                _ => 0,
            };
            (height, width, pixel_format, held)
        }
    };
    Ok(Probe {
        height,
        width,
        pixel_format,
        held,
    })
}

/// The first frame of a GIF and its pixel format: Pillow's mode `L` or `P`,
/// with alpha when Pillow reads a transparent index.
fn pillow_gif(data: &[u8]) -> Result<(GifImage<'_>, PixelFormat)> {
    let mut gif = GifImage::new(data)?;
    // Pillow keeps the index of an earlier Graphic Control Extension when a
    // later one before the image sets none.
    gif.frame.transparent = gif_transparent_index(data);
    // Pillow drops a color table that is the gray ramp, and the frame's own
    // table decides when it has one. But a frame whose own table is the ramp
    // is gray only in a file with no global table of colors: with one,
    // Pillow reports mode `L` and paints the frame with the global table as
    // it loads the pixels, so every loader gets those colors.
    let global_colors = (gif.decoder.global_palette()).is_some_and(|table| !gray_ramp(table));
    let gray = match gif.frame.palette.as_deref() {
        Some(local) if gray_ramp(local) => {
            gif.global_table = global_colors;
            !global_colors
        }
        Some(_) => false,
        None => !global_colors,
    };
    let pixel_format = match (gray, gif.frame.transparent.is_some()) {
        (true, false) => PixelFormat::L8,
        (true, true) => PixelFormat::La8,
        (false, false) => PixelFormat::Rgb8,
        (false, true) => PixelFormat::Rgba8,
    };
    Ok((gif, pixel_format))
}

/// The pixel format of a PNG by Pillow's mode table, from its color type
/// (byte 25) and its bit depth (byte 24). The image crate's decoder read the
/// header, so both bytes are there. A `tRNS` chunk gives gray, RGB and a
/// palette an alpha channel.
fn png_format(data: &[u8], decoded: ColorType) -> Result<PixelFormat> {
    let key = || png_last_read(data, b"tRNS").is_some();
    Ok(match (data[25], data[24]) {
        (0, _) if key() => PixelFormat::La8,
        (0, _) => PixelFormat::L8,
        (2, _) if key() => PixelFormat::Rgba8,
        (2, _) => PixelFormat::Rgb8,
        // Pillow has no 16-bit gray and alpha mode, and opens it as RGBA.
        (4, 16) | (6, _) => PixelFormat::Rgba8,
        (4, _) => PixelFormat::La8,
        (3, _) if png_palette_alpha(data)?.is_some() => PixelFormat::Rgba8,
        (3, _) => PixelFormat::Rgb8,
        // A color type that the image crate knows and this table does not.
        _ => PixelFormat::of_channels(decoded.channel_count())?,
    })
}

/// The pixels of a palette PNG as Pillow's `convert` gives them, `Rgba8` or
/// `Rgb8`. The png crate gives the rows of palette indices as the file packs
/// them, and each index goes through a table of 256 entries: the colors of
/// `PLTE`, black past its end, and the alpha of [`png_palette_alpha`].
fn palette_png_pixels(
    data: &[u8],
    pixel_format: PixelFormat,
    budget: Option<u64>,
) -> Result<Vec<u8>> {
    let failed = |error: png::DecodingError| match error {
        png::DecodingError::LimitsExceeded => MmError::LimitExceeded {
            message: "image decode failed".into(),
            source: Some(Box::new(error)),
        },
        error => MmError::invalid_input_with_source("image decode failed", error),
    };
    let bytes = budget.map_or(usize::MAX, |budget| {
        usize::try_from(budget).unwrap_or(usize::MAX)
    });
    let limits = png::Limits { bytes };
    let mut decoder = png::Decoder::new_with_limits(Cursor::new(data), limits);
    decoder.set_ignore_text_chunk(true);
    decoder.set_ignore_iccp_chunk(true);
    decoder.set_transformations(png::Transformations::IDENTITY);
    let mut reader = decoder.read_info().map_err(failed)?;
    let size = reader
        .output_buffer_size()
        .ok_or_else(|| MmError::limit_exceeded("png: the rows are over the address space"))?;
    let mut rows = vec![0; size];
    let frame = reader.next_frame(&mut rows).map_err(failed)?;
    let info = reader.info();
    let mut table = [[0, 0, 0, u8::MAX]; 256];
    let palette = info.palette.as_deref().unwrap_or_default();
    for (entry, color) in table.iter_mut().zip(palette.chunks_exact(3)) {
        entry[..3].copy_from_slice(color);
    }
    if let Some(alpha) = png_palette_alpha(data)? {
        for (entry, alpha) in table.iter_mut().zip(alpha) {
            entry[3] = alpha;
        }
    }
    let (width, depth) = (frame.width as usize, info.bit_depth as usize);
    let channels = pixel_format.channels();
    let mut pixels = Vec::with_capacity(frame.height as usize * width * channels);
    for row in rows.chunks_exact(frame.line_size.max(1)) {
        for x in 0..width {
            // An index is `depth` bits, from the high bits of a byte on.
            let shift = 8 - depth - x * depth % 8;
            let index = (row[x * depth / 8] >> shift) & (u8::MAX >> (8 - depth));
            pixels.extend_from_slice(&table[usize::from(index)][..channels]);
        }
    }
    Ok(pixels)
}

/// The pixels of a PNG that the image crate decoded to `image`, in the
/// `pixel_format` of [`png_format`]: narrowed to 8 bits as Pillow's modes
/// narrow them, and with the alpha of Pillow's `convert` where the file has
/// a `tRNS` key. Not for a palette.
fn png_pixels(image: DynamicImage, data: &[u8], pixel_format: PixelFormat) -> Result<Vec<u8>> {
    let (color_type, depth) = (data[25], data[24]);
    let stored = usize::from(image.color().channel_count());
    let colors = stored - usize::from(image.color().has_alpha());
    // Mode `I;16` (16-bit gray) clips at 255. The other 16-bit color types
    // open in 8-bit modes, which keep the high byte.
    let narrowed: Option<Vec<u8>> = image.as_flat_samples_u16().map(|wide| {
        let samples = wide.samples.iter();
        match color_type {
            0 => samples.map(|&sample| sample.min(255) as u8).collect(),
            _ => samples.map(|&sample| (sample >> 8) as u8).collect(),
        }
    });
    let mut pixels = match narrowed {
        Some(pixels) => {
            drop(image);
            pixels
        }
        None => image.into_bytes(),
    };
    // Pillow keeps the key samples in `info` as 16-bit numbers, and its
    // `convert` compares the low byte of each with the 8-bit pixel. For mode
    // `1` it keeps 255 for any key but 0. The image crate matches whole
    // samples, so its alpha is not used.
    let key = match color_type {
        0 | 2 => png_last_read(data, b"tRNS"),
        _ => None,
    };
    let mut low = [0; 3];
    if let Some(key) = key {
        for (at, low) in low[..colors].iter_mut().enumerate() {
            let sample = key.get(2 * at..2 * at + 2).ok_or_else(|| {
                MmError::invalid_input("png: tRNS chunk shorter than its samples")
            })?;
            *low = match depth {
                1 if sample != [0, 0] => u8::MAX,
                _ => sample[1],
            };
        }
    }
    let alpha = |pixel: &[u8]| match pixel[..colors] == low[..colors] {
        true => 0,
        false => u8::MAX,
    };
    let returned = pixel_format.channels();
    match (key, stored, returned) {
        // The key is the alpha channel that the image crate made.
        (Some(_), ..) if stored == colors + 1 && stored == returned => {
            for pixel in pixels.chunks_exact_mut(stored) {
                pixel[colors] = alpha(pixel);
            }
            Ok(pixels)
        }
        (None, ..) if stored == returned => Ok(pixels),
        // A key after the pixel data, which the png crate did not read.
        (Some(_), ..) if stored == colors && returned == colors + 1 => {
            let mut keyed = Vec::with_capacity(pixels.len() / stored * returned);
            for pixel in pixels.chunks_exact(stored) {
                keyed.extend_from_slice(pixel);
                keyed.push(alpha(pixel));
            }
            Ok(keyed)
        }
        // Gray and alpha at 16 bits, which Pillow opens as RGBA.
        (None, 2, 4) => {
            let rgba = |pixel: &[u8]| [pixel[0], pixel[0], pixel[0], pixel[1]];
            Ok(pixels.chunks_exact(2).flat_map(rgba).collect())
        }
        _ => Err(MmError::internal(
            "image decode: the header and the pixels disagree on the channels",
        )),
    }
}

/// Pillow's test of a BMP palette (`BmpImagePlugin`): every entry is the
/// gray of its index, or the two entries are black and white. Pillow opens
/// such a file in mode `L` or `1`, with no palette. `Some` for a palette
/// that passes: the bits per pixel for the gray ramp, and 1 for black and
/// white, which Pillow reads one bit per pixel.
fn bmp_gray_palette(data: &[u8]) -> Option<u16> {
    let le16 = |at: usize| Some(u16::from_le_bytes(*data.get(at..)?.first_chunk()?));
    let le32 = |at: usize| Some(u32::from_le_bytes(*data.get(at..)?.first_chunk()?));
    // The 12-byte core header has 3-byte entries and no color count.
    let header = le32(14)?;
    let (bits, colors, entry) = match header {
        12 => (le16(24)?, None, 3),
        _ => (le16(28)?, le32(46), 4),
    };
    if !(1..=8).contains(&bits) {
        return None;
    }
    let colors = colors.filter(|&colors| colors != 0).unwrap_or(1 << bits) as usize;
    let table = 14 + header as usize;
    let gray = colors <= 256
        && (0..colors).all(|index| {
            let gray = match colors {
                2 => [0, u8::MAX][index],
                _ => index as u8,
            };
            data.get(table + index * entry..table + index * entry + 3) == Some(&[gray; 3])
        });
    gray.then_some(if colors == 2 { 1 } else { bits })
}

/// 8-bit samples in the channels of `image`, which the image crate decoded
/// from a format other than PNG. 16-bit gray clips at 255, as Pillow's modes
/// `I;16` and `I` convert to `L`; every other 16-bit sample keeps its high
/// byte, as Pillow's 16-bit raw modes read it. Float samples are refused.
fn narrow(image: DynamicImage) -> Result<(Vec<u8>, PixelFormat)> {
    let clip = |sample: &u16| (*sample).min(255) as u8;
    let high = |sample: &u16| (*sample >> 8) as u8;
    Ok(match image {
        DynamicImage::ImageLuma16(wide) => (wide.iter().map(clip).collect(), PixelFormat::L8),
        DynamicImage::ImageLumaA16(wide) => (wide.iter().map(high).collect(), PixelFormat::La8),
        DynamicImage::ImageRgb16(wide) => (wide.iter().map(high).collect(), PixelFormat::Rgb8),
        DynamicImage::ImageRgba16(wide) => (wide.iter().map(high).collect(), PixelFormat::Rgba8),
        DynamicImage::ImageLuma8(image) => (image.into_raw(), PixelFormat::L8),
        DynamicImage::ImageLumaA8(image) => (image.into_raw(), PixelFormat::La8),
        DynamicImage::ImageRgb8(image) => (image.into_raw(), PixelFormat::Rgb8),
        DynamicImage::ImageRgba8(image) => (image.into_raw(), PixelFormat::Rgba8),
        // Float samples, for which no rule of Pillow is mirrored.
        image => {
            return Err(MmError::unsupported(format!(
                "image decode: {:?} samples",
                image.color()
            )));
        }
    })
}

/// `LimitExceeded` for a limit of the image crate, `Unsupported` for a form
/// that it does not decode, else `InvalidInput`.
fn image_error(context: &'static str) -> impl Fn(ImageError) -> MmError {
    move |error| {
        let message = context.to_owned();
        let limit = matches!(error, ImageError::Limits(_));
        let unsupported = matches!(error, ImageError::Unsupported(_));
        let source = Some(Box::new(error) as Box<dyn std::error::Error + Send + Sync>);
        if limit {
            MmError::LimitExceeded { message, source }
        } else if unsupported {
            MmError::Unsupported { message, source }
        } else {
            MmError::InvalidInput { message, source }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{ExifSources, decode_rgb};
    use super::*;
    use std::path::{Path, PathBuf};

    fn decode(data: &[u8]) -> Result<DecodedImage> {
        decode_channels(data, &DecodeOptions::default())
    }

    /// The shared parity corpus: one file per format, mode and transparency form.
    fn corpus() -> Vec<(String, Vec<u8>)> {
        let images = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mm_parity/images");
        let mut paths: Vec<PathBuf> = std::fs::read_dir(images)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect();
        paths.sort();
        let name = |path: &PathBuf| path.file_name().unwrap().to_str().unwrap().to_owned();
        paths
            .iter()
            .map(|path| (name(path), std::fs::read(path).unwrap()))
            .collect()
    }

    fn corpus_image(name: &str) -> Vec<u8> {
        let images = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mm_parity/images");
        std::fs::read(images.join(name)).unwrap()
    }

    /// A file of `mm_parity/decode_channels/`, which `decode_channels.py` builds.
    fn form(name: &str) -> Vec<u8> {
        let files =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mm_parity/decode_channels");
        std::fs::read(files.join(name)).unwrap()
    }

    /// Pillow's `convert("RGB")` of these channels: gray three times, no alpha.
    fn rgb(image: &DecodedImage) -> Vec<u8> {
        let pixels = image.pixels.chunks_exact(image.pixel_format.channels());
        match image.pixel_format {
            PixelFormat::L8 | PixelFormat::La8 => pixels.flat_map(|p| [p[0]; 3]).collect(),
            PixelFormat::Rgb8 | PixelFormat::Rgba8 => {
                pixels.flat_map(|p| &p[..3]).copied().collect()
            }
        }
    }

    fn options(max_output_bytes: Option<u64>, decode_budget: Option<u64>) -> DecodeOptions {
        DecodeOptions {
            max_output_bytes,
            decode_budget,
            ..DecodeOptions::default()
        }
    }

    /// The corpus files of the five formats that no decode entry point reads:
    /// two broken files and a palette image of 546 MB.
    const REFUSED: [&str; 3] = [
        "corrupt.png",
        "huge_palette_14000x13000.png",
        "truncated_96x80.png",
    ];

    /// The corpus file that `decode_rgb` decodes and `decode_channels`
    /// refuses. Pillow reads its rows in another order than the file holds
    /// them, and `decode_rgb` gives the rows of the file.
    const INTERLACE_TEXT: &str = "interlace_text_1x32.png";

    /// The corpus file whose colors are not those of `decode_rgb`. Pillow
    /// paints its frame with the global color table, and `decode_rgb` with
    /// the frame's own table, the gray ramp.
    const LOCAL_RAMP: &str = "local_ramp_table_40x30.gif";

    /// The color samples are those of `decode_rgb`, which the decode table
    /// compares with Pillow, on every corpus file that names its format.
    #[test]
    fn the_color_samples_are_those_of_decode_rgb() {
        let (mut compared, mut refused) = (0, Vec::new());
        for (name, data) in corpus() {
            if image::guess_format(&data).is_err() {
                continue;
            }
            let expected = decode_rgb(&data, &DecodeLimits::default()).ok();
            let actual = decode(&data).ok();
            if name == INTERLACE_TEXT {
                assert!(expected.is_some() && actual.is_none(), "{name}");
                continue;
            }
            assert_eq!(actual.is_some(), expected.is_some(), "{name}");
            let (Some(actual), Some((pixels, height, width))) = (actual, expected) else {
                refused.push(name);
                continue;
            };
            assert_eq!((actual.height, actual.width), (height, width), "{name}");
            if name == LOCAL_RAMP {
                assert!(rgb(&actual) != pixels, "{name}");
                continue;
            }
            assert!(
                rgb(&actual) == pixels,
                "{name}: other colors than decode_rgb"
            );
            compared += 1;
        }
        // Every corpus file but `garbage.bin`, the refused three,
        // the file with the `interlace` text chunk and the GIF that Pillow
        // paints with its global color table.
        assert_eq!(compared, 76);
        assert_eq!(refused, REFUSED);
    }

    /// The channel rule of each source form, on the corpus file that has it.
    #[test]
    fn channels_follow_the_source() {
        use PixelFormat::{L8, La8, Rgb8, Rgba8};
        use SourceFormat::{Bmp, Gif, Jpeg, Png, WebP};
        for (name, source_format, pixel_format, size) in [
            ("gray_90x70.jpg", Jpeg, L8, (70, 90)),
            ("rgb_333x251.jpg", Jpeg, Rgb8, (251, 333)),
            ("progressive_200x150.jpg", Jpeg, Rgb8, (150, 200)),
            ("cmyk_80x64.jpg", Jpeg, Rgb8, (64, 80)),
            ("gray_64x64.png", Png, L8, (64, 64)),
            ("gray4_64x48.png", Png, L8, (48, 64)),
            ("bilevel_64x48.png", Png, L8, (48, 64)),
            ("gray16_40x30.png", Png, L8, (30, 40)),
            ("gray_trns_64x48.png", Png, La8, (48, 64)),
            ("gray4_trns_64x48.png", Png, La8, (48, 64)),
            ("bilevel_trns_64x48.png", Png, La8, (48, 64)),
            ("gray16_trns_40x30.png", Png, La8, (30, 40)),
            ("la_40x30.png", Png, La8, (30, 40)),
            // Pillow has no 16-bit gray and alpha mode.
            ("la16_40x30.png", Png, Rgba8, (30, 40)),
            ("rgb_3x5.png", Png, Rgb8, (5, 3)),
            ("rgb48_40x30.png", Png, Rgb8, (30, 40)),
            ("palette_64x48.png", Png, Rgb8, (48, 64)),
            ("rgb_trns_64x48.png", Png, Rgba8, (48, 64)),
            ("rgb48_trns_40x30.png", Png, Rgba8, (30, 40)),
            ("palette_transparency_70x50.png", Png, Rgba8, (50, 70)),
            ("rgba_80x60.png", Png, Rgba8, (60, 80)),
            ("rgba64_40x30.png", Png, Rgba8, (30, 40)),
            ("rgb_50x40.bmp", Bmp, Rgb8, (40, 50)),
            ("palette_64x48.bmp", Bmp, Rgb8, (48, 64)),
            ("two_color_8bit_40x30.bmp", Bmp, L8, (30, 40)),
            ("rgbx_56x40.bmp", Bmp, Rgb8, (40, 56)),
            ("rgba_bitfields_56x56.bmp", Bmp, Rgba8, (56, 56)),
            ("animated_48x40.gif", Gif, Rgb8, (40, 48)),
            // Pillow reports mode `L` and holds a palette image.
            ("local_ramp_table_40x30.gif", Gif, Rgb8, (30, 40)),
            ("transparent_56x56.gif", Gif, Rgba8, (56, 56)),
            ("lossy_90x70.webp", WebP, Rgb8, (70, 90)),
            ("lossy_alpha_60x40.webp", WebP, Rgba8, (40, 60)),
            ("lossless_alpha_60x40.webp", WebP, Rgba8, (40, 60)),
            ("animated_48x40.webp", WebP, Rgb8, (40, 48)),
            ("animated_alpha_blend_48x40.webp", WebP, Rgba8, (40, 48)),
        ] {
            let image = decode(&corpus_image(name)).unwrap();
            assert_eq!(
                (image.source_format, image.pixel_format),
                (source_format, pixel_format),
                "{name}"
            );
            assert_eq!((image.height, image.width), size, "{name}");
            assert_eq!(
                image.pixels.len(),
                size.0 * size.1 * pixel_format.channels(),
                "{name}"
            );
        }
    }

    /// One byte per pixel, and the gray that libjpeg-turbo repeats for RGB.
    #[test]
    fn grayscale_jpeg_keeps_one_channel() {
        let jpeg = corpus_image("gray_90x70.jpg");
        let image = decode(&jpeg).unwrap();
        assert_eq!(image.pixel_format, PixelFormat::L8);
        assert_eq!(image.pixels.len(), 70 * 90);
        let (rgb, _, _) = decode_rgb(&jpeg, &DecodeLimits::default()).unwrap();
        assert!(
            rgb.chunks_exact(3)
                .map(|pixel| pixel[0])
                .eq(image.pixels.iter().copied())
        );
    }

    /// The canvas and the fill of `decode_rgb`'s GIF rule. A transparent
    /// index makes the frame RGBA, and without one it is RGB.
    #[test]
    fn gif_has_alpha_only_with_a_transparent_index() {
        // A 4x4 frame at (2, 2) of an 8x8 screen; index 2 is transparent.
        let gif =
            include_bytes!("../../../tests/fixtures/decode/pillow_transparent_offset_8x8.gif");
        let image = decode(gif).unwrap();
        assert_eq!(
            (image.height, image.width, image.pixel_format),
            (8, 8, PixelFormat::Rgba8)
        );
        let pixel = |x: usize, y: usize| &image.pixels[(y * 8 + x) * 4..][..4];
        // Outside the frame: the color of the transparent index, alpha 0.
        assert_eq!(pixel(0, 0), [40, 60, 240, 0]);
        assert_eq!(pixel(2, 2), [200, 100, 50, 255]);
        assert_eq!(pixel(4, 2), [40, 60, 240, 0]);
        assert_eq!(pixel(5, 5), [180, 90, 20, 255]);

        // No transparent index: RGB, and the fill is index 0.
        let gif = include_bytes!("../../../tests/fixtures/decode/pillow_offset_8x8.gif");
        let image = decode(gif).unwrap();
        assert_eq!(image.pixel_format, PixelFormat::Rgb8);
        assert_eq!(&image.pixels[..3], [200, 100, 50]);
        let (rgb, _, _) = decode_rgb(gif, &DecodeLimits::default()).unwrap();
        assert_eq!(image.pixels, rgb);

        // The frame extends past a 1x1 screen: the canvas grows to hold it.
        let gif = include_bytes!("../../../tests/fixtures/decode/pillow_expanded_6x6.gif");
        let image = decode(gif).unwrap();
        assert_eq!((image.height, image.width), (6, 6));
    }

    /// Pillow reports a frame whose own color table is the gray ramp as mode
    /// `L`, and paints it with a global table of colors as it loads the
    /// pixels. The expected bytes are those of Pillow 12.3.0, as its loaders
    /// get them: `Image.open(f).convert("RGB").tobytes()`, and with a
    /// transparent index
    /// `ImageOps.exif_transpose(Image.open(f)).convert("RGBA").tobytes()`.
    #[test]
    fn a_gif_frame_with_a_gray_ramp_table_takes_the_global_colors() {
        // The first four palette indices are 9, 6, 28 and 32.
        let image = decode(&corpus_image(LOCAL_RAMP)).unwrap();
        assert_eq!(
            (image.pixel_format, image.height, image.width),
            (PixelFormat::Rgb8, 30, 40)
        );
        assert_eq!(
            image.pixels[..12],
            [10, 9, 30, 25, 6, 7, 45, 4, 39, 53, 15, 42]
        );
        let turned = decode_channels(
            &corpus_image(LOCAL_RAMP),
            &with_exif(ExifSources::Pillow, true),
        );
        assert_eq!(turned.unwrap(), image);
        // Index 8, the first pixel, is transparent.
        let image = decode(&form("local_ramp_transparent_12x8.gif")).unwrap();
        assert_eq!(image.pixel_format, PixelFormat::Rgba8);
        assert_eq!(
            image.pixels[..16],
            [
                26, 20, 123, 0, 36, 17, 59, 255, 63, 3, 235, 255, 108, 17, 128, 255
            ]
        );
        // The same frame in a file with no global table is gray: the
        // indices 8, 24, 56 and 88.
        let image = decode(&form("local_ramp_no_global_12x8.gif")).unwrap();
        assert_eq!(image.pixel_format, PixelFormat::L8);
        assert_eq!(image.pixels[..4], [8, 24, 56, 88]);
    }

    /// A gray frame costs an RGBA canvas, which the budget counts.
    #[test]
    fn a_gray_gif_counts_its_rgba_canvas() {
        let gif = form("gray_ramp_12x8.gif");
        let image = decode_channels(&gif, &options(Some(8 * 12), Some(8 * 12 * 4))).unwrap();
        assert_eq!(image.pixel_format, PixelFormat::L8);
        assert!(matches!(
            decode_channels(&gif, &options(None, Some(8 * 12 * 4 - 1))),
            Err(MmError::LimitExceeded { .. })
        ));
    }

    /// Pillow's test of a BMP palette: black and white, or the gray ramp.
    #[test]
    fn a_bmp_palette_of_grays_is_found_from_the_header() {
        for (name, gray) in [
            ("two_color_8bit_40x30.bmp", true),
            ("palette_64x48.bmp", false),
            ("rle8_gap_40x30.bmp", false),
            ("rgb_50x40.bmp", false),
            ("bmp16_555_50x40.bmp", false),
        ] {
            let found = bmp_gray_palette(&corpus_image(name)).is_some();
            assert_eq!(found, gray, "{name}");
        }
        assert_eq!(bmp_gray_palette(b"BM"), None);
    }

    /// Pillow 12.3.0 opens a 4-bit BMP whose palette is the gray ramp in
    /// mode `L`, with a decoder that takes a byte per pixel. Its `load()`
    /// raises "codec configuration error" for gray_palette4_12x8.bmp. For
    /// gray_palette4_3x2.bmp, whose rows are long enough for that decoder,
    /// it gives a byte of two pixels as one.
    #[test]
    fn a_4_bit_bmp_with_the_gray_ramp_is_refused() {
        for name in ["gray_palette4_12x8.bmp", "gray_palette4_3x2.bmp"] {
            assert_eq!(bmp_gray_palette(&form(name)), Some(4), "{name}");
            assert!(
                matches!(
                    decode(&form(name)),
                    Err(MmError::Unsupported { message, .. })
                        if message == "bmp: a 4-bit file with a gray-ramp palette is not mirrored"
                ),
                "{name}"
            );
        }
        // The gray ramp at 8 bits, black and white at 1 bit, and colors at
        // 4 bits decode as before.
        for (name, gray, pixel_format) in [
            ("gray_palette_12x8.bmp", Some(8), PixelFormat::L8),
            ("black_white_1bit_12x8.bmp", Some(1), PixelFormat::L8),
            ("palette4_12x8.bmp", None, PixelFormat::Rgb8),
        ] {
            assert_eq!(bmp_gray_palette(&form(name)), gray, "{name}");
            let image = decode(&form(name)).unwrap();
            assert_eq!(image.pixel_format, pixel_format, "{name}");
        }
    }

    /// A key sample is 16 bits in the file, and Pillow compares its low byte
    /// with the 8-bit pixel: here the key is 300, whose low byte is 44.
    #[test]
    fn a_png_key_matches_by_its_low_byte() {
        let mut png = Vec::new();
        let mut encoder = png::Encoder::new(&mut png, 3, 1);
        encoder.set_color(png::ColorType::Grayscale);
        encoder.set_depth(png::BitDepth::Sixteen);
        encoder.set_trns(vec![1, 44]);
        let mut writer = encoder.write_header().unwrap();
        // The samples 44, 300 and 255.
        writer.write_image_data(&[0, 44, 1, 44, 0, 255]).unwrap();
        writer.finish().unwrap();
        let image = decode(&png).unwrap();
        assert_eq!(image.pixel_format, PixelFormat::La8);
        // Pillow 12.3.0: `Image.open(f).convert("LA").tobytes()`.
        assert_eq!(image.pixels, [44, 0, 255, 255, 255, 255]);
        // A key with no second byte is a broken chunk.
        let at = png.windows(4).position(|tag| tag == b"tRNS").unwrap();
        let mut short = png[..at - 4].to_vec();
        short.extend(1u32.to_be_bytes());
        short.extend(b"tRNS\x01");
        short.extend(png[at + 6..].iter());
        assert!(decode(&short).is_err());
    }

    /// Pillow keeps the last `tRNS` chunk of a palette PNG, before or after
    /// the pixel data. The expected bytes are those of Pillow 12.3.0:
    /// `Image.open(f).convert("RGBA").tobytes()`.
    #[test]
    fn the_last_palette_trns_chunk_counts_wherever_it_is() {
        // The alpha table 255, 0, 90 after IDAT. The first six pixels have
        // the palette indices 3, 2, 2, 3, 2 and 0.
        let after = decode(&form("palette_trns_after_idat_12x8.png")).unwrap();
        assert_eq!(
            (after.pixel_format, after.height, after.width),
            (PixelFormat::Rgba8, 8, 12)
        );
        assert_eq!(
            after.pixels[..24],
            [
                255, 1, 43, 255, 190, 9, 34, 90, 190, 9, 34, 90, 255, 1, 43, 255, 190, 9, 34, 90,
                19, 14, 18, 255
            ]
        );
        // The same table as the last of two chunks: one before IDAT and one
        // after, and two before.
        for name in [
            "palette_trns_before_and_after_idat_12x8.png",
            "palette_trns_twice_before_idat_12x8.png",
        ] {
            assert_eq!(decode(&form(name)).unwrap(), after, "{name}");
        }
        // An empty chunk after a table: every entry is opaque, and the image
        // keeps the alpha channel of Pillow's `transparency` entry.
        let opaque = decode(&form("palette_trns_then_empty_after_idat_12x8.png")).unwrap();
        assert_eq!(opaque.pixel_format, PixelFormat::Rgba8);
        let pairs = opaque
            .pixels
            .chunks_exact(4)
            .zip(after.pixels.chunks_exact(4));
        assert!(
            pairs
                .clone()
                .all(|(opaque, after)| opaque[..3] == after[..3])
        );
        assert!(pairs.clone().all(|(opaque, _)| opaque[3] == 255));
        assert!(pairs.clone().any(|(_, after)| after[3] != 255));
        // Five alpha values for a palette of four entries: Pillow uses them.
        // The fourth, 7, is the alpha of palette index 3.
        let long = decode(&form("palette_trns_long_after_idat_12x8.png")).unwrap();
        assert_eq!(
            long.pixels[..24],
            [
                255, 1, 43, 7, 190, 9, 34, 90, 190, 9, 34, 90, 255, 1, 43, 7, 190, 9, 34, 90, 19,
                14, 18, 255
            ]
        );
    }

    /// The forms of a palette that the png crate reads otherwise than
    /// Pillow, or not at all. The table holds Pillow's pixels for each file.
    #[test]
    fn a_palette_goes_through_pillows_table_of_256_entries() {
        // An empty `tRNS` chunk: alpha, and every entry opaque.
        let empty = decode(&form("palette_trns_empty_12x8.png")).unwrap();
        assert_eq!(empty.pixel_format, PixelFormat::Rgba8);
        assert!(empty.pixels.chunks_exact(4).all(|pixel| pixel[3] == 255));
        // The chunk before `PLTE`, and with more entries than the palette.
        for name in [
            "palette_trns_before_plte_12x8.png",
            "palette_trns_long_12x8.png",
        ] {
            let image = decode(&form(name)).unwrap();
            assert_eq!(image.pixel_format, PixelFormat::Rgba8, "{name}");
            assert!(image.pixels.chunks_exact(4).any(|pixel| pixel[3] != 255));
        }
        // A palette of three entries under 2-bit indices: index 3 is black.
        let short = decode(&form("palette_short_12x8.png")).unwrap();
        assert_eq!(short.pixel_format, PixelFormat::Rgb8);
        assert!(short.pixels.chunks_exact(3).any(|pixel| pixel == [0; 3]));
        // An entry past 256, which Pillow fails to load.
        assert!(matches!(
            decode(&form("palette_trns_257_12x8.png")),
            Err(MmError::InvalidInput { message, .. }) if message.contains("past 256")
        ));
    }

    /// Pillow's ICO reader keeps no `transparency` entry of a PNG, and
    /// reads the alpha of a 32-bit bitmap from one place. The table holds
    /// Pillow's pixels for each file.
    #[test]
    fn an_icon_has_the_alpha_that_pillows_ico_reader_keeps() {
        for (name, pixel_format) in [
            ("png_entry_palette_trns_12x8.ico", PixelFormat::Rgb8),
            ("png_entry_rgb_key_12x8.ico", PixelFormat::Rgb8),
            ("png_entry_gray_key_12x8.ico", PixelFormat::L8),
        ] {
            let image = decode(&form(name)).unwrap();
            assert_eq!(image.pixel_format, pixel_format, "{name}");
        }
        // Both bitmaps hold the alpha values 0, 60, 100, 127, 128, 200, 254
        // and 255 in their pixels, and a mask that clears alpha up to 127.
        let alpha = |name: &str| -> Vec<u8> {
            let image = decode(&form(name)).unwrap();
            assert_eq!(image.pixel_format, PixelFormat::Rgba8, "{name}");
            image.pixels.chunks_exact(4).map(|p| p[3]).take(8).collect()
        };
        // The directory says 32 bits: the alpha of the pixels.
        assert_eq!(
            alpha("bmp32_entry_mask_16x16.ico"),
            [0, 60, 100, 127, 128, 200, 254, 255]
        );
        // It says 24 bits: the mask.
        assert_eq!(
            alpha("bmp32_entry_mask_24_bits_16x16.ico"),
            [0, 0, 0, 0, 255, 255, 255, 255]
        );
    }

    /// Pillow reads palette alpha `FF* 00 FF* 0A` as one transparent entry,
    /// so the last entry, whose alpha byte is 10, is opaque. The expected
    /// bytes are those of Pillow 12.3.0:
    /// `Image.open(f).convert("RGBA").tobytes()`.
    #[test]
    fn palette_alpha_that_ends_in_a_newline_byte_is_one_transparent_entry() {
        // The first eight pixels have the palette indices 3, 2, 2, 3, 2, 0,
        // 3 and 1.
        const COLORS: [[u8; 3]; 8] = [
            [255, 1, 43],
            [190, 9, 34],
            [190, 9, 34],
            [255, 1, 43],
            [190, 9, 34],
            [19, 14, 18],
            [255, 1, 43],
            [105, 15, 15],
        ];
        let alpha = |name: &str| -> Vec<u8> {
            let image = decode(&form(name)).unwrap();
            assert_eq!(image.pixel_format, PixelFormat::Rgba8, "{name}");
            let pixels = image.pixels.chunks_exact(4).take(8);
            for (pixel, color) in pixels.clone().zip(COLORS) {
                assert_eq!(pixel[..3], color, "{name}");
            }
            pixels.map(|pixel| pixel[3]).collect()
        };
        // The bytes 00 0A: entry 0 is transparent and entry 1 is opaque.
        assert_eq!(
            alpha("palette_trns_zero_newline_12x8.png"),
            [255, 255, 255, 255, 255, 0, 255, 255]
        );
        // The bytes FF 00 FF 0A after IDAT: entry 1 is transparent and entry
        // 3 is opaque.
        assert_eq!(
            alpha("palette_trns_newline_after_idat_12x8.png"),
            [255, 255, 255, 255, 255, 255, 255, 0]
        );
        // The bytes 00 0A 0A are not that form: each entry has its alpha.
        assert_eq!(
            alpha("palette_trns_two_newlines_12x8.png"),
            [255, 10, 10, 255, 10, 0, 255, 10]
        );
    }

    /// Pillow takes a text chunk named `interlace` for its switch for
    /// interlaced rows. Pillow 12.3.0 fails to load interlace_text_12x8.png
    /// ("unrecognized data stream contents"), and gives the rows of
    /// interlace_text_1x32.png in Adam7 order.
    #[test]
    fn a_png_text_chunk_named_interlace_before_the_pixel_data_is_refused() {
        let files = [
            form("interlace_text_12x8.png"),
            // An empty text, which Pillow reads as no switch.
            form("interlace_text_empty_12x8.png"),
            corpus_image(INTERLACE_TEXT),
        ];
        for data in files {
            for options in [
                DecodeOptions::default(),
                with_exif(ExifSources::Pillow, true),
            ] {
                assert!(matches!(
                    decode_channels(&data, &options),
                    Err(MmError::Unsupported { message, .. })
                        if message == "png: a text chunk named interlace is not mirrored"
                ));
            }
        }
        // After the pixel data the chunk decides nothing: the image decodes
        // to the pixels of the same image with interlaced rows.
        let after = decode(&form("interlace_text_after_idat_12x8.png")).unwrap();
        assert_eq!(after, decode(&form("interlaced_rgb_12x8.png")).unwrap());
    }

    #[test]
    fn limits_are_checked_before_the_pixel_decode() {
        let jpeg = include_bytes!("../../../tests/fixtures/decode/pillow_noise_13x9.jpg");
        let options = |limits: DecodeLimits| DecodeOptions {
            limits,
            ..DecodeOptions::default()
        };
        let exact = DecodeLimits {
            max_width: Some(13),
            max_height: Some(9),
            max_pixels: Some(9 * 13),
        };
        assert!(decode_channels(jpeg, &options(exact)).is_ok());
        // The file cut after its scan header: a size, and no pixels to decode.
        let sos = jpeg.windows(2).position(|m| m == [0xff, 0xda]).unwrap();
        let scan_header = usize::from(u16::from_be_bytes([jpeg[sos + 2], jpeg[sos + 3]]));
        let header = &jpeg[..sos + 2 + scan_header];
        assert!(matches!(
            decode_channels(header, &options(exact)),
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
            for data in [jpeg.as_slice(), header] {
                assert!(matches!(
                    decode_channels(data, &options(limits)),
                    Err(MmError::LimitExceeded { .. })
                ));
            }
        }
    }

    #[test]
    fn the_defaults_are_128_mib_of_output_and_the_image_crates_budget() {
        let options = DecodeOptions::default();
        assert_eq!(options.max_output_bytes, Some(128 * 1024 * 1024));
        assert_eq!(options.decode_budget, Some(512 * 1024 * 1024));
        assert_eq!(options.decode_budget, image::Limits::default().max_alloc);
    }

    /// The output cap counts the bytes of the channels that come back.
    #[test]
    fn the_output_cap_counts_the_returned_bytes() {
        for (name, bytes) in [
            ("gray_90x70.jpg", 70 * 90),
            ("rgb_333x251.jpg", 251 * 333 * 3),
            ("cmyk_80x64.jpg", 64 * 80 * 3),
            ("la_40x30.png", 30 * 40 * 2),
            ("gray16_40x30.png", 30 * 40),
            ("rgba_80x60.png", 60 * 80 * 4),
            ("rgb_50x40.bmp", 40 * 50 * 3),
            ("transparent_56x56.gif", 56 * 56 * 4),
            ("lossy_90x70.webp", 70 * 90 * 3),
            ("lossy_alpha_60x40.webp", 40 * 60 * 4),
        ] {
            let data = corpus_image(name);
            let image = decode_channels(&data, &options(Some(bytes), None)).unwrap();
            assert_eq!(image.pixels.len() as u64, bytes, "{name}");
            assert!(
                matches!(
                    decode_channels(&data, &options(Some(bytes - 1), None)),
                    Err(MmError::LimitExceeded { .. })
                ),
                "{name}"
            );
        }
        // From the header: this file has a size and no pixels to decode.
        let jpeg = include_bytes!("../../../tests/fixtures/decode/pillow_noise_13x9.jpg");
        let sos = jpeg.windows(2).position(|m| m == [0xff, 0xda]).unwrap();
        let scan_header = usize::from(u16::from_be_bytes([jpeg[sos + 2], jpeg[sos + 3]]));
        let header = &jpeg[..sos + 2 + scan_header];
        assert!(matches!(
            decode_channels(header, &options(Some(9 * 13 * 3 - 1), None)),
            Err(MmError::LimitExceeded { .. })
        ));
        assert!(matches!(
            decode_channels(header, &options(Some(9 * 13 * 3), None)),
            Err(MmError::InvalidInput { .. })
        ));
    }

    /// The least budget of each decoder, with no cap on the output.
    #[test]
    fn the_budget_counts_the_pixel_memory_of_the_decode() {
        for (name, bytes) in [
            ("rgb_333x251.jpg", 251 * 333 * 3),
            ("gray_90x70.jpg", 70 * 90),
            // Four bytes per pixel, and the copy of three that comes back.
            ("cmyk_80x64.jpg", 64 * 80 * 7),
            ("transparent_56x56.gif", 56 * 56 * 4),
            ("lossy_90x70.webp", 70 * 90 * 3),
            // An animation: three RGBA canvases for an RGB output.
            ("animated_48x40.webp", 40 * 48 * 4 * 3),
            ("rgb_50x40.bmp", 40 * 50 * 3),
            ("rgba_80x60.png", 60 * 80 * 4),
            // 16-bit samples: twice the bytes that come back, and the copy
            // that comes back.
            ("gray16_40x30.png", 30 * 40 * 3),
        ] {
            let data = corpus_image(name);
            assert!(
                decode_channels(&data, &options(None, Some(bytes))).is_ok(),
                "{name}"
            );
            assert!(
                matches!(
                    decode_channels(&data, &options(None, Some(bytes - 1))),
                    Err(MmError::LimitExceeded { .. })
                ),
                "{name}"
            );
        }
        // No budget and no cap: the 546 MB palette image passes both checks,
        // and a size cap still stops it before its pixels.
        let huge = corpus_image("huge_palette_14000x13000.png");
        let unbounded = DecodeOptions {
            limits: DecodeLimits {
                max_pixels: Some(14000 * 13000 - 1),
                ..DecodeLimits::default()
            },
            ..options(None, None)
        };
        assert!(matches!(
            decode_channels(&huge, &unbounded),
            Err(MmError::LimitExceeded { message, .. }) if message.contains("decode limits")
        ));
        assert!(matches!(
            decode(&huge),
            Err(MmError::LimitExceeded { message, .. }) if message.contains("output limit")
        ));
    }

    /// The budget counts the copies that the decode makes of the pixels.
    #[test]
    fn the_budget_counts_the_copies_of_the_decode() {
        let least =
            |data: &[u8], options: &dyn Fn(u64) -> DecodeOptions, bytes: u64, what: &str| {
                assert!(decode_channels(data, &options(bytes)).is_ok(), "{what}");
                assert!(
                    matches!(
                        decode_channels(data, &options(bytes - 1)),
                        Err(MmError::LimitExceeded { .. })
                    ),
                    "{what}"
                );
            };
        let plain = |budget| options(None, Some(budget));
        // A key after the pixel data: RGB decoded, RGBA returned.
        let key = form("rgb_trns_after_idat_12x8.png");
        least(&key, &plain, 8 * 12 * (3 + 4), "key");
        // Gray and alpha at 16 bits: four bytes decoded, RGBA returned.
        let gray_alpha = form("la16_edges_3x1.png");
        least(&gray_alpha, &plain, 3 * (4 + 4), "gray and alpha");
        // A palette of 4-bit indices: six bytes a row, and RGB returned.
        let palette = form("palette4_12x8.png");
        least(&palette, &plain, 8 * 6 + 8 * 12 * 3, "palette");
        // A quarter turn: the returned buffer twice. A half turn is in place.
        let turned = |budget| DecodeOptions {
            exif: Some(ExifOptions::default()),
            ..options(None, Some(budget))
        };
        least(
            &form("exif6_13x9.jpg"),
            &turned,
            2 * 9 * 13 * 3,
            "quarter turn",
        );
        least(&form("exif3_13x9.jpg"), &turned, 9 * 13 * 3, "half turn");
        least(&form("exif6_13x9.jpg"), &plain, 9 * 13 * 3, "no turn");
    }

    fn scan_limit(limit: u32) -> DecodeOptions {
        DecodeOptions {
            jpeg_scan_limit: NonZeroU32::new(limit),
            ..DecodeOptions::default()
        }
    }

    fn is_over_scan_limit(result: Result<DecodedImage>, limit: u32) -> bool {
        let expected = format!("jpeg: more than {limit} scans");
        matches!(result, Err(MmError::LimitExceeded { message, .. }) if message == expected)
    }

    /// A progressive JPEG decodes under a limit of its scan count and not
    /// under one less. `decode_rgb` has no limit.
    #[test]
    fn a_jpeg_decodes_up_to_the_scan_limit() {
        let jpeg = corpus_image("progressive_200x150.jpg");
        let scans = jpeg.windows(2).filter(|m| *m == [0xff, 0xda]).count() as u32;
        assert_eq!(scans, 10);
        let unlimited = decode_channels(&jpeg, &scan_limit(0)).unwrap();
        assert_eq!(
            decode_channels(&jpeg, &scan_limit(scans)).unwrap(),
            unlimited
        );
        assert_eq!(decode(&jpeg).unwrap(), unlimited);
        assert!(is_over_scan_limit(
            decode_channels(&jpeg, &scan_limit(scans - 1)),
            scans - 1
        ));
        assert!(is_over_scan_limit(
            decode_channels(&jpeg, &scan_limit(1)),
            1
        ));
        // A baseline JPEG has one scan.
        let baseline = corpus_image("rgb_333x251.jpg");
        assert!(decode_channels(&baseline, &scan_limit(1)).is_ok());
    }

    /// The default limit is libjpeg-turbo's 500. A file with 510 scans is
    /// over it; without the limit, libjpeg-turbo reads every scan and then
    /// refuses the file for the warnings of the repeated scan.
    #[test]
    fn the_default_scan_limit_is_500() {
        assert_eq!(
            DecodeOptions::default().jpeg_scan_limit,
            NonZeroU32::new(500)
        );
        let jpeg = corpus_image("progressive_200x150.jpg");
        let last_scan = jpeg.windows(2).rposition(|m| m == [0xff, 0xda]).unwrap();
        let (body, end_of_image) = jpeg.split_at(jpeg.len() - 2);
        assert_eq!(end_of_image, [0xff, 0xd9]);
        let mut many = body.to_vec();
        for _ in 0..500 {
            many.extend(&body[last_scan..]);
        }
        many.extend(end_of_image);
        assert!(is_over_scan_limit(decode(&many), 500));
        for options in [scan_limit(510), scan_limit(0)] {
            assert!(matches!(
                decode_channels(&many, &options),
                Err(MmError::InvalidInput { .. })
            ));
        }
        assert!(matches!(
            decode_rgb(&many, &DecodeLimits::default()),
            Err(MmError::InvalidInput { .. })
        ));
    }

    fn with_exif(sources: ExifSources, ignore_unreadable: bool) -> DecodeOptions {
        DecodeOptions {
            exif: Some(ExifOptions {
                sources,
                ignore_unreadable,
            }),
            ..DecodeOptions::default()
        }
    }

    /// A 3x2 image with one red pixel at the top left and orientation 6.
    #[test]
    fn exif_orientation_is_applied_only_when_asked_for() {
        use image::ImageEncoder;
        let mut source = image::RgbImage::new(3, 2);
        source.put_pixel(0, 0, image::Rgb([255, 0, 0]));
        let (mut png, mut webp) = (Vec::new(), Vec::new());
        let mut encoder = image::codecs::png::PngEncoder::new(&mut png);
        encoder.set_exif_metadata(tiff(6)).unwrap();
        encoder
            .write_image(source.as_raw(), 3, 2, image::ExtendedColorType::Rgb8)
            .unwrap();
        let mut encoder = image::codecs::webp::WebPEncoder::new_lossless(&mut webp);
        encoder.set_exif_metadata(tiff(6)).unwrap();
        encoder
            .write_image(source.as_raw(), 3, 2, image::ExtendedColorType::Rgb8)
            .unwrap();
        for data in [png, webp] {
            let stored = decode(&data).unwrap();
            assert_eq!((stored.height, stored.width), (2, 3));
            assert_eq!(stored.pixels[..6], [255, 0, 0, 0, 0, 0]);
            for sources in [ExifSources::Pillow, ExifSources::VllmRs] {
                let turned = decode_channels(&data, &with_exif(sources, true)).unwrap();
                // Upright: 2 wide, 3 high, and the red pixel at the top right.
                assert_eq!((turned.height, turned.width), (3, 2));
                assert_eq!(turned.pixels[..6], [0, 0, 0, 255, 0, 0]);
                assert_eq!(turned.pixel_format, PixelFormat::Rgb8);
            }
        }
        // The 13x9 JPEG fixture with the same tag, against `decode_rgb_exif_transposed`.
        let jpeg = include_bytes!("../../../tests/fixtures/decode/pillow_noise_13x9.jpg");
        let mut tagged = jpeg[..2].to_vec();
        tagged.extend([0xff, 0xe1, 0, 34]);
        tagged.extend(b"Exif\0\0");
        tagged.extend(tiff(6));
        tagged.extend(&jpeg[2..]);
        let (rgb, height, width) =
            super::super::decode_rgb_exif_transposed(&tagged, &DecodeLimits::default()).unwrap();
        assert_eq!((height, width), (13, 9));
        for sources in [ExifSources::Pillow, ExifSources::VllmRs] {
            let turned = decode_channels(&tagged, &with_exif(sources, false)).unwrap();
            assert_eq!((turned.height, turned.width), (13, 9));
            assert_eq!(turned.pixels, rgb);
        }
        assert_eq!(
            decode(&tagged).unwrap().pixels,
            decode(jpeg).unwrap().pixels
        );
    }

    /// A little-endian TIFF block with the orientation tag alone.
    fn tiff(orientation: u8) -> Vec<u8> {
        let mut tiff = b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0".to_vec();
        tiff.extend([orientation, 0, 0, 0, 0, 0, 0, 0]);
        tiff
    }

    /// Orientation 3 turns a 2x1 image by a half turn: its two pixels swap,
    /// in every channel layout.
    #[test]
    fn every_channel_layout_turns() {
        use image::ExtendedColorType::{L8, La8, Rgb8, Rgba8};
        use image::ImageEncoder;
        let cases: [(_, &[u8], &[u8]); 4] = [
            (L8, &[10, 20], &[20, 10]),
            (La8, &[10, 1, 20, 2], &[20, 2, 10, 1]),
            (Rgb8, &[10, 11, 12, 20, 21, 22], &[20, 21, 22, 10, 11, 12]),
            (
                Rgba8,
                &[10, 11, 12, 1, 20, 21, 22, 2],
                &[20, 21, 22, 2, 10, 11, 12, 1],
            ),
        ];
        for (color, stored, turned) in cases {
            let mut png = Vec::new();
            let mut encoder = image::codecs::png::PngEncoder::new(&mut png);
            encoder.set_exif_metadata(tiff(3)).unwrap();
            encoder.write_image(stored, 2, 1, color).unwrap();
            assert_eq!(decode(&png).unwrap().pixels, stored);
            let image = decode_channels(&png, &with_exif(ExifSources::VllmRs, true)).unwrap();
            assert_eq!((image.height, image.width), (1, 2));
            assert_eq!(image.pixels, turned);
            assert_eq!(image.pixel_format.channels(), stored.len() / 2);
        }
    }

    /// The source set decides the turn of the pixels as it decides the size.
    #[test]
    fn the_exif_sources_decide_the_turn() {
        // A legacy text profile: Pillow's source alone.
        let png =
            include_bytes!("../../../tests/fixtures/decode/pillow_raw_exif_tEXt_before_idat.png");
        let stored = decode(png).unwrap();
        assert_eq!((stored.height, stored.width), (4, 6));
        let pillow = decode_channels(png, &with_exif(ExifSources::Pillow, false)).unwrap();
        assert_eq!((pillow.height, pillow.width), (6, 4));
        let (rgb, _, _) =
            super::super::decode_rgb_exif_transposed(png, &DecodeLimits::default()).unwrap();
        assert_eq!(pillow.pixels, rgb);
        let vllm_rs = decode_channels(png, &with_exif(ExifSources::VllmRs, false));
        assert_eq!(vllm_rs.unwrap(), stored);
    }

    /// The caps apply to the turned image, before its pixels are decoded.
    #[test]
    fn limits_apply_to_the_turned_image() {
        use image::ImageEncoder;
        let mut png = Vec::new();
        let mut encoder = image::codecs::png::PngEncoder::new(&mut png);
        encoder.set_exif_metadata(tiff(6)).unwrap();
        encoder
            .write_image(&[0; 72], 6, 4, image::ExtendedColorType::Rgb8)
            .unwrap();
        let options = |max_width, max_height| DecodeOptions {
            limits: DecodeLimits {
                max_width: Some(max_width),
                max_height: Some(max_height),
                max_pixels: None,
            },
            ..with_exif(ExifSources::VllmRs, true)
        };
        // The stored width is six and the turned width is four.
        let image = decode_channels(&png, &options(4, 6)).unwrap();
        assert_eq!((image.height, image.width), (6, 4));
        assert!(matches!(
            decode_channels(&png, &options(6, 4)),
            Err(MmError::LimitExceeded { .. })
        ));
        let idat = png.windows(4).position(|chunk| chunk == b"IDAT").unwrap();
        png[idat + 4] = 0; // Broken compressed pixels; the header still reads.
        assert!(matches!(
            decode_channels(&png, &options(6, 4)),
            Err(MmError::LimitExceeded { .. })
        ));
        assert!(matches!(
            decode_channels(&png, &options(4, 6)),
            Err(MmError::InvalidInput { .. })
        ));
    }

    /// A 2x1 gray TIFF with the pixels 10 and 20 and an Orientation tag.
    fn tiff_gray_2x1(orientation: u32) -> Vec<u8> {
        let mut tiff = b"II*\0\x08\0\0\0\x0a\0".to_vec();
        // Tag, type (3 is SHORT, 4 is LONG) and value: the size, 8 bits, no
        // compression, black is zero, one strip of 2 bytes at offset 134.
        let entries = [
            (256u16, 3u16, 2),
            (257, 3, 1),
            (258, 3, 8),
            (259, 3, 1),
            (262, 3, 1),
            (273, 4, 134),
            (274, 3, orientation),
            (277, 3, 1),
            (278, 3, 1),
            (279, 4, 2),
        ];
        for (tag, kind, value) in entries {
            tiff.extend(tag.to_le_bytes());
            tiff.extend(kind.to_le_bytes());
            tiff.extend(1u32.to_le_bytes());
            tiff.extend(value.to_le_bytes());
        }
        tiff.extend([0, 0, 0, 0, 10, 20]);
        tiff
    }

    /// `image` in `format`, by the image crate's encoder.
    fn encoded(image: DynamicImage, format: ImageFormat) -> Vec<u8> {
        let mut bytes = Cursor::new(Vec::new());
        image.write_to(&mut bytes, format).unwrap();
        bytes.into_inner()
    }

    /// TIFF, ICO and PNM decode, as in the `decode_rgb` functions, and a
    /// form that those refuse is refused here too.
    #[test]
    fn tiff_ico_and_pnm_decode_as_decode_rgb_admits_them() {
        use ImageFormat::{Ico, Pnm, Tiff};
        use PixelFormat::{L8, Rgba8};
        let rgba = image::RgbaImage::from_raw(2, 1, vec![1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let gray_pnm = b"P5\n2 1\n255\n\x0a\xc8".to_vec();
        let cases = [
            (Tiff, SourceFormat::Tiff, tiff_gray_2x1(1), L8, vec![10, 20]),
            (Pnm, SourceFormat::Pnm, gray_pnm, L8, vec![10, 200]),
            (
                Ico,
                SourceFormat::Ico,
                encoded(rgba.clone().into(), Ico),
                Rgba8,
                rgba.to_vec(),
            ),
        ];
        for (format, source_format, data, pixel_format, pixels) in cases {
            assert_eq!(image::guess_format(&data).unwrap(), format);
            let image = decode(&data).unwrap();
            assert_eq!(image.source_format, source_format);
            assert_eq!(image.pixel_format, pixel_format, "{format:?}");
            assert_eq!(image.pixels, pixels, "{format:?}");
        }
        // A PNM whose maxval is not 255, which `decode_rgb` refuses.
        let deep = b"P5\n2 1\n65535\n\x00\xc8\x12\x34";
        assert!(matches!(
            decode_rgb(deep, &DecodeLimits::default()),
            Err(MmError::Unsupported { .. })
        ));
        assert!(matches!(decode(deep), Err(MmError::Unsupported { .. })));
        // Formats that the first bytes name and that are not decoded: AVIF
        // and QOI, which Pillow opens; farbfeld, Radiance HDR and OpenEXR,
        // which Pillow does not open; and DDS.
        let refused: [(&[u8], ImageFormat); 6] = [
            (b"\0\0\0\x20ftypavif\0\0\0\0", ImageFormat::Avif),
            (b"qoif\0\0\0\x01\0\0\0\x01\x03\0", ImageFormat::Qoi),
            (
                b"farbfeld\0\0\0\x01\0\0\0\x01\x12\x34\xab\xcd\x00\xff\x80\x00",
                ImageFormat::Farbfeld,
            ),
            (
                b"#?RADIANCE\n\n-Y 1 +X 1\n\x01\x01\x01\x80",
                ImageFormat::Hdr,
            ),
            (b"\x76\x2f\x31\x01\x02\0\0\0", ImageFormat::OpenExr),
            (b"DDS \x7c\0\0\0", ImageFormat::Dds),
        ];
        for (data, format) in refused {
            assert_eq!(image::guess_format(data).unwrap(), format);
            let expected = format!("{format:?} images are not decoded");
            assert!(matches!(
                decode(data),
                Err(MmError::Unsupported { message, .. }) if message == expected
            ));
        }
    }

    /// The corpus TIFF: the caps hold for a format of the image crate's
    /// decoders too, and its bytes are those of `decode_rgb`.
    #[test]
    fn another_format_obeys_the_caps() {
        let tiff = corpus_image("rgb_32x24.tiff");
        let image = decode(&tiff).unwrap();
        assert_eq!((image.height, image.width), (24, 32));
        assert_eq!(image.source_format, SourceFormat::Tiff);
        assert_eq!(image.pixel_format, PixelFormat::Rgb8);
        let (rgb, _, _) = decode_rgb(&tiff, &DecodeLimits::default()).unwrap();
        assert_eq!(image.pixels, rgb);
        for (max_output_bytes, decode_budget) in [(Some(24 * 32 * 3 - 1), None), (None, Some(100))]
        {
            let options = DecodeOptions {
                max_output_bytes,
                decode_budget,
                ..DecodeOptions::default()
            };
            assert!(matches!(
                decode_channels(&tiff, &options),
                Err(MmError::LimitExceeded { .. })
            ));
        }
    }

    /// Pillow's TIFF reader turns the image by its Orientation tag as it
    /// loads it, so the tag counts with every EXIF option and with none.
    #[test]
    fn a_tiff_turns_by_its_orientation_tag() {
        let turn = |sources| with_exif(sources, false);
        let (half_turn, on_its_side) = (tiff_gray_2x1(3), tiff_gray_2x1(6));
        for options in [
            DecodeOptions::default(),
            turn(ExifSources::Pillow),
            turn(ExifSources::VllmRs),
        ] {
            let image = decode_channels(&half_turn, &options).unwrap();
            assert_eq!((image.height, image.width), (1, 2));
            assert_eq!(image.pixels, [20, 10]);
            let image = decode_channels(&on_its_side, &options).unwrap();
            assert_eq!((image.height, image.width), (2, 1));
            assert_eq!(image.pixels, [10, 20]);
            // The caps apply to the turned image.
            let narrow = DecodeOptions {
                limits: DecodeLimits {
                    max_width: Some(1),
                    ..DecodeLimits::default()
                },
                ..options
            };
            assert!(decode_channels(&on_its_side, &narrow).is_ok());
            assert!(matches!(
                decode_channels(&half_turn, &narrow),
                Err(MmError::LimitExceeded { .. })
            ));
        }
        for sources in [ExifSources::Pillow, ExifSources::VllmRs] {
            let options = turn(sources).exif.unwrap();
            let size = super::super::dimensions_exif_transposed_with(&on_its_side, &options);
            let size = size.unwrap();
            assert_eq!((size.height, size.width), (2, 1));
        }
    }

    #[test]
    fn broken_files_are_refused() {
        for name in ["garbage.bin", "corrupt.png", "truncated_96x80.png"] {
            assert!(
                matches!(
                    decode(&corpus_image(name)),
                    Err(MmError::InvalidInput { .. })
                ),
                "{name}"
            );
        }
    }
}
