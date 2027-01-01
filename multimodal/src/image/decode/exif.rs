// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The EXIF orientation of an image under [`ExifOptions`]: which EXIF data
//! counts, what an unreadable one means, and whether the input cut it off.

use super::transparency::{png_chunks, png_last_read};
use super::{
    format, invalid, jpeg_app1_segments, jpeg_exif_segments, oriented_dimensions, png_exif,
    stored_dimensions,
};
use crate::{MmError, Result};
use image::metadata::Orientation;
use image::{ImageDecoder, ImageFormat, ImageReader};
use std::borrow::Cow;
use std::io::Cursor;

/// The EXIF data that an orientation comes from. Both sets turn a TIFF by
/// its Orientation tag, which Pillow's TIFF reader applies as it loads the
/// file.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ExifSources {
    /// What Pillow's `ImageOps.exif_transpose` reads (`Image.getexif` of
    /// Pillow 12.3):
    ///
    /// - JPEG: the APP1 segments before the scan that start with `Exif\0\0`,
    ///   joined in file order.
    /// - PNG: the last `eXIf` chunk of the file, before or after the pixel
    ///   data. Without one, the legacy `Raw profile type exif` text chunk
    ///   (tEXt or zTXt), before or after the pixel data. In an animated PNG,
    ///   Pillow stops at the second frame, so an `eXIf` chunk or an XMP
    ///   packet after the frames does not count.
    /// - WebP: the first `EXIF` chunk.
    ///
    /// A PNG or WebP block may start with the `Exif\0\0` of a JPEG segment.
    ///
    /// The orientation is the first value of the last Orientation entry of
    /// the first directory, when that value is a whole number from 1 to 8:
    /// an integer of any size, a float, or a rational that equals one. A
    /// value of bytes or text (BYTE, ASCII, UNDEFINED) is no orientation.
    ///
    /// When that EXIF data is missing or empty, or is TIFF data whose first
    /// directory holds no Orientation entry, the orientation is the digit
    /// after the first `tiff:Orientation="` or `tiff:Orientation>` of the
    /// XMP packet:
    ///
    /// - JPEG: the last APP1 segment before the scan that starts with
    ///   `http://ns.adobe.com/xap/1.0/\0`.
    /// - PNG: the last text chunk with the keyword `XML:com.adobe.xmp`
    ///   (iTXt, or tEXt), before or after the pixel data. A compressed one
    ///   (zTXt, or iTXt with its compression flag) is `Unsupported`, with or
    ///   without [`ExifOptions::ignore_unreadable`]: Pillow reads it, and
    ///   this crate does not.
    /// - WebP: the first `XMP ` chunk of a file whose `VP8X` chunk flags XMP.
    ///
    /// EXIF data that holds an Orientation entry decides alone, also when
    /// the entry holds no valid orientation. So does EXIF data that is not
    /// TIFF data, which Pillow fails to read.
    #[default]
    Pillow,
    /// What vllm-rs reads, the Rust frontend that vLLM ships (`vllm-rs`,
    /// `rust/` of vllm-project/vllm). At vLLM 0.35.0 (`4cc0dd4cb95e`) it
    /// loads an image with llm-multimodal 1.16.0 (smg-project/smg
    /// `f23bf087be27`, `crates/multimodal/src/media.rs`), whose
    /// `encoded_image_size` and `decode_frame_bytes` take the orientation
    /// that the decoder of the `image` crate reports
    /// (`ImageDecoder::orientation` of image 0.25.10, with zune-jpeg 0.5.15,
    /// png 0.18.1 and image-webp 0.2.4, the versions of this crate's lock
    /// file too):
    ///
    /// - JPEG: the last APP1 segment before the scan that starts with
    ///   `Exif\0\0` and holds more than the prefix.
    /// - PNG: the `eXIf` chunk before the pixel data. No legacy text profile.
    /// - WebP: the first `EXIF` chunk.
    ///
    /// A PNG or WebP block that starts with `Exif\0\0` gives no orientation.
    /// vllm-rs takes an orientation that its decoder cannot read as none,
    /// which is [`ExifOptions::ignore_unreadable`].
    ///
    /// PNG and TIFF go through the same `image` call here. JPEG and WebP are
    /// read in place, by the rule of zune-jpeg and of image-webp; a test
    /// compares all four with the `image` crate's decoders on the files of
    /// the parity corpus. llm-multimodal itself was not run.
    VllmRs,
}

/// How the EXIF orientation of an image is read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ExifOptions {
    /// The EXIF data that counts.
    pub sources: ExifSources,
    /// EXIF that cannot be read gives no orientation in place of an error: a
    /// PNG chunk that breaks before the pixel data, two legacy PNG profiles,
    /// a legacy profile over 1 MiB, or an EXIF block that the input cuts off.
    /// EXIF that can be read and holds no valid orientation tag gives no
    /// orientation in any case. Both loaders that the source sets mirror
    /// ignore such EXIF: vLLM 0.35.0 suppresses an exception of
    /// `exif_transpose` (`normalize_image` in `vllm/multimodal/image.py`),
    /// and vllm-rs takes an orientation that it cannot read as none.
    pub ignore_unreadable: bool,
}

/// The size of an image after its EXIF orientation, from the header alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct OrientedDimensions {
    pub height: usize,
    pub width: usize,
    /// The input ends inside its EXIF block, so `height` and `width` are the
    /// stored size, and a longer prefix of the same image can give another
    /// one. Today a WebP `EXIF` chunk sets this, and under
    /// [`ExifSources::Pillow`] a WebP `XMP ` chunk that decides the
    /// orientation. A JPEG or a PNG that ends before its pixel data has no
    /// size at all, which is an error.
    pub exif_cut_off: bool,
}

/// [`dimensions_exif_transposed`](super::dimensions_exif_transposed) under
/// `options`. With `ExifOptions::default()` it gives the same size, but for
/// the four places where only this function reads what Pillow reads: a PNG
/// `eXIf` chunk after the pixel data, a JPEG with several EXIF segments
/// whose first holds no data, the Orientation tag of a TIFF, and an
/// orientation in an XMP packet.
///
/// `data` may be a prefix of the image, such as the first bytes of a ranged
/// fetch. When the prefix ends inside the EXIF block, the result has
/// `exif_cut_off` set and holds the stored size, whatever `ignore_unreadable`
/// is, so that the caller can fetch more or settle for the stored size. A
/// prefix that ends before or inside a PNG chunk after the pixel data gives
/// the stored size with no sign. A prefix that ends before the `EXIF` or
/// `XMP ` chunk that a WebP header flags is an error, also with
/// `ignore_unreadable`.
///
/// A WebP `EXIF` chunk is read in place: a chunk that declares 4 GiB costs no
/// allocation.
pub fn dimensions_exif_transposed_with(
    data: &[u8],
    options: &ExifOptions,
) -> Result<OrientedDimensions> {
    let (height, width) = stored_dimensions(data)?;
    let exif = read(data, format(data)?, options)?;
    let (height, width) = oriented_dimensions(height, width, exif.orientation);
    Ok(OrientedDimensions {
        height,
        width,
        exif_cut_off: exif.cut_off,
    })
}

/// The orientation of `data`, and whether `data` ends inside its EXIF block.
#[derive(Clone, Copy)]
pub(super) struct ExifRead {
    pub(super) orientation: Orientation,
    pub(super) cut_off: bool,
}

/// The orientation that `data` of `format` declares under `options`. A
/// cut-off EXIF block is not an error here: the caller decides.
pub(super) fn read(data: &[u8], format: ImageFormat, options: &ExifOptions) -> Result<ExifRead> {
    let pillow = options.sources == ExifSources::Pillow;
    let none = ExifRead {
        orientation: Orientation::NoTransforms,
        cut_off: false,
    };
    let exif: Result<Option<Cow<'_, [u8]>>> = match format {
        ImageFormat::Jpeg => {
            let (segments, complete) = jpeg_exif_segments(data);
            Ok(match (pillow, segments.as_slice()) {
                (true, []) => None,
                (true, [one]) => Some(Cow::Borrowed(*one)),
                // Pillow joins the segments, so the first that holds a TIFF
                // header decides.
                (true, many) => Some(Cow::Owned(many.concat())),
                // zune-jpeg keeps the last segment that is not empty.
                (false, segments) => (segments.iter().rev())
                    .find(|exif| complete && !exif.is_empty())
                    .map(|exif| Cow::Borrowed(*exif)),
            })
        }
        // Pillow reads the chunks after the pixel data too, and the last
        // `eXIf` chunk of the file wins.
        ImageFormat::Png if pillow => match png_last_read(data, b"eXIf") {
            Some(exif) => Ok(Some(Cow::Borrowed(exif))),
            None => png_exif(data).map(|exif| exif.map(Cow::Owned)),
        },
        ImageFormat::Png => image_crate_exif(data, format).map(|exif| exif.map(Cow::Owned)),
        ImageFormat::WebP => match webp_exif(data) {
            WebpChunk::CutOff => {
                return Ok(ExifRead {
                    cut_off: true,
                    ..none
                });
            }
            WebpChunk::Found(exif) => Ok(Some(Cow::Borrowed(exif))),
            WebpChunk::None => Ok(None),
        },
        // The Orientation tag of a TIFF, which Pillow's TIFF reader applies
        // as it loads the file, and the image crate's decoder reports.
        ImageFormat::Tiff => {
            return Ok(ExifRead {
                orientation: tiff_orientation(data),
                ..none
            });
        }
        // GIF and BMP have no EXIF.
        _ => Ok(None),
    };
    let exif = match exif {
        Ok(exif) => exif,
        Err(_) if options.ignore_unreadable => return Ok(none),
        Err(error) => return Err(error),
    };
    // The Pillow set takes a PNG or WebP block with or without the `Exif\0\0`
    // of a JPEG segment. The image crate reads the block as it is stored.
    let prefixed = pillow && format != ImageFormat::Jpeg;
    let tiff = exif.as_deref().map(|exif| {
        let tiff = exif.strip_prefix(b"Exif\0\0").filter(|_| prefixed);
        tiff.unwrap_or(exif)
    });
    let turned = |orientation: Option<Orientation>| ExifRead {
        orientation: orientation.unwrap_or(Orientation::NoTransforms),
        ..none
    };
    // The image crate reads the first Orientation entry, when it holds one
    // SHORT.
    if !pillow {
        return Ok(turned(tiff.and_then(Orientation::from_exif_chunk)));
    }
    // Pillow takes the orientation of an XMP packet when its EXIF data holds
    // no Orientation entry: no data, or data that it loads without one.
    let entry = match tiff {
        Some([]) | None => ExifEntry::Missing,
        Some(tiff) => exif_orientation_entry(tiff),
    };
    match entry {
        ExifEntry::Held(value) => return Ok(turned(value.and_then(Orientation::from_exif))),
        ExifEntry::Unreadable => return Ok(none),
        ExifEntry::Missing => {}
    }
    let packet = match format {
        ImageFormat::Jpeg => (jpeg_app1_segments(data, JPEG_XMP).0.last()).copied(),
        ImageFormat::Png => {
            let text = png_text(data)?;
            // A legacy profile that gave no EXIF data: Pillow fails on it.
            match tiff.is_none() && text.exif_profile {
                true => None,
                false => text.xmp,
            }
        }
        ImageFormat::WebP => match webp_xmp(data) {
            WebpChunk::CutOff => {
                return Ok(ExifRead {
                    cut_off: true,
                    ..none
                });
            }
            WebpChunk::Found(xmp) => Some(xmp),
            WebpChunk::None => None,
        },
        _ => None,
    };
    Ok(turned(
        (packet.and_then(xmp_orientation)).and_then(Orientation::from_exif),
    ))
}

/// The start of the APP1 segment of a JPEG that holds an XMP packet.
const JPEG_XMP: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";

/// What the first directory of EXIF data holds for the Orientation tag, as
/// Pillow reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExifEntry {
    /// Data that Pillow does not load: fewer than 8 bytes, or no TIFF
    /// header. BigTIFF data, which Pillow loads, is this too.
    Unreadable,
    /// No Orientation entry.
    Missing,
    /// An Orientation entry, and its orientation when it holds one.
    Held(Option<u8>),
}

/// The Orientation entry of the first directory of EXIF data, as Pillow's
/// `Exif.load` keeps it (`ImageFileDirectory_v2.load` of Pillow 12.3): an
/// entry of a type that Pillow knows, with a count above zero, whose values
/// are within the data. The last such entry replaces the ones before it. A
/// directory that the data cuts off holds the entries before the cut.
fn exif_orientation_entry(tiff: &[u8]) -> ExifEntry {
    // Pillow takes these four headers, two of which no TIFF writer makes.
    let big_endian = match tiff.get(..4) {
        Some(b"II*\0" | b"II\0*") => false,
        Some(b"MM\0*" | b"MM*\0") => true,
        _ => return ExifEntry::Unreadable,
    };
    let bytes = |at: u64, len: u64| {
        let start = usize::try_from(at).ok()?;
        tiff.get(start..)?.get(..usize::try_from(len).ok()?)
    };
    let u16_at = |at: u64| {
        let bytes = *bytes(at, 2)?.first_chunk()?;
        Some(match big_endian {
            true => u16::from_be_bytes(bytes),
            false => u16::from_le_bytes(bytes),
        })
    };
    let u32_at = |at: u64| {
        let bytes = *bytes(at, 4)?.first_chunk()?;
        Some(match big_endian {
            true => u32::from_be_bytes(bytes),
            false => u32::from_le_bytes(bytes),
        })
    };
    let Some(directory) = u32_at(4).map(u64::from) else {
        return ExifEntry::Unreadable;
    };
    let mut entry = ExifEntry::Missing;
    let Some(entries) = u16_at(directory) else {
        return entry;
    };
    for index in 0..u64::from(entries) {
        let at = directory + 2 + 12 * index;
        let (Some(tag), Some(kind), Some(count), Some(offset)) =
            (u16_at(at), u16_at(at + 2), u32_at(at + 4), u32_at(at + 8))
        else {
            break;
        };
        // The bytes of one value of each type that Pillow loads. It skips
        // an entry of another type.
        let unit = match kind {
            1 | 2 | 6 | 7 => 1,
            3 | 8 => 2,
            4 | 9 | 11 | 13 => 4,
            5 | 10 | 12 | 16 => 8,
            _ => continue,
        };
        let size = u64::from(count) * unit;
        // Up to four bytes of values are in the entry itself. Pillow stops
        // at an entry whose values are outside the data.
        let first = if size > 4 { u64::from(offset) } else { at + 8 };
        let Some(values) = bytes(first, size) else {
            break;
        };
        if tag == 0x0112 && size > 0 {
            // Pillow takes the first value of an entry that holds several.
            let value = &values[..unit as usize];
            entry = ExifEntry::Held(exif_orientation_value(kind, value, big_endian));
        }
    }
    entry
}

/// The orientation that Pillow's `exif_transpose` takes from one `value` of
/// the TIFF type `kind`: a whole number from 1 to 8. Pillow looks the value
/// up among the numbers 2 to 8, and a float or a rational that equals one
/// of them is found too. A BYTE, ASCII or UNDEFINED value is bytes or text
/// to Pillow, which is never found.
fn exif_orientation_value(kind: u16, value: &[u8], big_endian: bool) -> Option<u8> {
    // A field of up to eight bytes as an unsigned and as a signed number.
    let unsigned = |field: &[u8]| {
        let mut bytes = [0; 8];
        bytes[8 - field.len()..].copy_from_slice(field);
        if !big_endian {
            bytes[8 - field.len()..].reverse();
        }
        u64::from_be_bytes(bytes)
    };
    let signed = |field: &[u8]| {
        let unused = 64 - 8 * field.len() as u32;
        ((unsigned(field) << unused) as i64) >> unused
    };
    let ratio = |numerator: i128, denominator: i128| {
        (denominator != 0 && numerator % denominator == 0).then(|| numerator / denominator)
    };
    let float = |number: f64| (number.fract() == 0.0).then_some(number as i128);
    let whole = match kind {
        3 | 4 | 13 | 16 => Some(unsigned(value).into()),
        6 | 8 | 9 => Some(signed(value).into()),
        5 => ratio(unsigned(&value[..4]).into(), unsigned(&value[4..]).into()),
        10 => ratio(signed(&value[..4]).into(), signed(&value[4..]).into()),
        11 => float(f32::from_bits(unsigned(value) as u32).into()),
        12 => float(f64::from_bits(unsigned(value))),
        _ => None,
    };
    whole.and_then(|whole| {
        u8::try_from(whole)
            .ok()
            .filter(|whole| (1..=8).contains(whole))
    })
}

/// The digit that Pillow takes for the orientation from an XMP packet
/// (`Image.getexif` of Pillow 12.3): the one after the first
/// `tiff:Orientation="` or `tiff:Orientation>` that a digit follows.
fn xmp_orientation(packet: &[u8]) -> Option<u8> {
    const NAME: &[u8] = b"tiff:Orientation";
    let mut rest = packet;
    loop {
        let at = rest.windows(NAME.len()).position(|name| name == NAME)?;
        rest = &rest[at + NAME.len()..];
        let value = rest.strip_prefix(b"=\"").or(rest.strip_prefix(b">"));
        if let Some(&digit @ b'0'..=b'9') = value.and_then(<[u8]>::first) {
            return Some(digit - b'0');
        }
    }
}

/// What the text chunks of a PNG hold for Pillow's `getexif`.
struct PngText<'a> {
    /// The XMP packet that Pillow searches for an orientation.
    xmp: Option<&'a [u8]>,
    /// A text chunk holds a legacy `Raw profile type exif`.
    exif_profile: bool,
}

/// The text chunks of a PNG as Pillow 12.3 keeps them in `info`
/// (`PngImagePlugin`), before and after the pixel data. Each chunk with the
/// keyword `XML:com.adobe.xmp` replaces the text of the one before it. The
/// packet is the last such text, or, when that text is empty, the text of
/// the last iTXt chunk. An iTXt chunk whose text is not UTF-8 counts only
/// as the second.
///
/// `Unsupported` when the packet is a compressed text (zTXt, or iTXt with
/// its compression flag), which this crate does not inflate.
fn png_text(data: &[u8]) -> Result<PngText<'_>> {
    const XMP: &[u8] = b"XML:com.adobe.xmp";
    // `None` in a slot is a compressed text.
    let (mut text, mut itxt) = (Some(&[][..]), Some(&[][..]));
    let mut exif_profile = false;
    for chunk in png_chunks(data) {
        if !matches!(chunk.name, b"tEXt" | b"zTXt" | b"iTXt") {
            continue;
        }
        // Pillow reads a chunk with no NUL as all keyword.
        let mut fields = chunk.data.splitn(2, |&byte| byte == 0);
        let (keyword, value) = (fields.next().unwrap_or_default(), fields.next());
        let value = value.unwrap_or_default();
        exif_profile |= keyword == super::PNG_EXIF_KEYWORD.as_bytes();
        if keyword != XMP {
            continue;
        }
        match chunk.name {
            b"tEXt" => text = Some(value),
            // The compression method, then the compressed text.
            b"zTXt" => text = (value.len() <= 1).then_some(&[][..]),
            _ => {
                // The compression flag and method, the language tag, the
                // translated keyword, and the text. Pillow drops a chunk
                // that lacks one, or that has an unknown method.
                let Some(([flag, method], rest)) = value.split_first_chunk() else {
                    continue;
                };
                let mut fields = rest.splitn(3, |&byte| byte == 0);
                let (Some(language), Some(translated), Some(value)) =
                    (fields.next(), fields.next(), fields.next())
                else {
                    continue;
                };
                match (flag, method) {
                    (0, _) => {
                        itxt = Some(value);
                        let utf8 = [language, translated, value];
                        if utf8.iter().all(|field| std::str::from_utf8(field).is_ok()) {
                            text = Some(value);
                        }
                    }
                    (_, 0) => (text, itxt) = (None, None),
                    _ => {}
                }
            }
        }
    }
    let compressed = || MmError::unsupported("png: a compressed XMP text chunk is not read");
    let xmp = match text.ok_or_else(compressed)? {
        [] => itxt.ok_or_else(compressed)?,
        text => text,
    };
    Ok(PngText {
        xmp: (!xmp.is_empty()).then_some(xmp),
        exif_profile,
    })
}

/// `InvalidInput` for an image whose EXIF block ends after the image does,
/// unless `options` ignore unreadable EXIF.
pub(super) fn complete(exif: ExifRead, options: &ExifOptions) -> Result<Orientation> {
    if exif.cut_off && !options.ignore_unreadable {
        return Err(MmError::invalid_input("image ends inside its EXIF data"));
    }
    Ok(exif.orientation)
}

/// The Orientation tag of a TIFF, as the image crate's decoder reports it.
/// A tag that is missing or holds no orientation gives none, as in Pillow;
/// a file whose header does not read fails in the pixel decode.
pub(super) fn tiff_orientation(data: &[u8]) -> Orientation {
    ImageReader::with_format(Cursor::new(data), ImageFormat::Tiff)
        .into_decoder()
        .and_then(|mut decoder| decoder.orientation())
        .unwrap_or(Orientation::NoTransforms)
}

/// The EXIF that the image crate's decoder of `format` reports.
fn image_crate_exif(data: &[u8], format: ImageFormat) -> Result<Option<Vec<u8>>> {
    ImageReader::with_format(Cursor::new(data), format)
        .into_decoder()
        .map_err(invalid("image metadata probe failed"))?
        .exif_metadata()
        .map_err(invalid("image EXIF probe failed"))
}

enum WebpChunk<'a> {
    None,
    Found(&'a [u8]),
    /// `data` ends inside the chunk.
    CutOff,
}

/// The `XMP ` chunk that Pillow gets from libwebp's demuxer
/// (`WebPDemuxGetChunk`): the first one of a file whose first chunk is a
/// `VP8X` chunk that flags XMP, within the RIFF size. Read in place.
fn webp_xmp(data: &[u8]) -> WebpChunk<'_> {
    let bytes = |at: u64, len: u64| {
        let start = usize::try_from(at).ok()?;
        data.get(start..)?.get(..usize::try_from(len).ok()?)
    };
    let le32 = |at: u64| Some(u64::from(u32::from_le_bytes(*bytes(at, 4)?.first_chunk()?)));
    // The first byte of the `VP8X` data holds the flags, and 0x04 is XMP.
    let flagged = bytes(12, 4) == Some(b"VP8X".as_slice())
        && data.get(20).is_some_and(|flags| flags & 4 != 0);
    let Some(end) = le32(4).filter(|_| flagged).map(|size| size + 8) else {
        return WebpChunk::None;
    };
    let mut offset = 12;
    while offset + 8 <= end {
        let Some(size) = le32(offset + 4) else {
            return WebpChunk::None;
        };
        if bytes(offset, 4) == Some(b"XMP ".as_slice()) {
            return match bytes(offset + 8, size) {
                Some(xmp) => WebpChunk::Found(xmp),
                None => WebpChunk::CutOff,
            };
        }
        offset += 8 + size + (size & 1);
    }
    WebpChunk::None
}

/// The `EXIF` chunk that image-webp records, read in place. image-webp
/// allocates the size that the chunk declares, up to 4 GiB, before it reads.
/// The scan is image-webp's: the chunks after `VP8X`, up to the end of that
/// chunk plus the RIFF size minus 12, and the first `EXIF` chunk among them.
/// Adapted from `webp_exif` of ai-dynamo/dynamo 046c4ba8e555
/// (`lib/frontend/preprocessor/src/media/decoders/image.rs`).
fn webp_exif(data: &[u8]) -> WebpChunk<'_> {
    let bytes = |at: u64, len: u64| {
        let start = usize::try_from(at).ok()?;
        let end = usize::try_from(at.checked_add(len)?).ok()?;
        data.get(start..end)
    };
    let le32 = |at: u64| {
        let bytes = bytes(at, 4)?;
        Some(u64::from(u32::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3],
        ])))
    };
    let padded = |size: u64| size + (size & 1);
    if bytes(12, 4) != Some(b"VP8X".as_slice()) {
        return WebpChunk::None;
    }
    let (Some(vp8x_size), Some(riff_size)) = (le32(16), le32(4)) else {
        return WebpChunk::None;
    };
    let mut offset = 20 + padded(vp8x_size);
    let end = offset + riff_size.saturating_sub(12);
    while offset < end {
        let Some(size) = le32(offset + 4) else {
            return WebpChunk::None;
        };
        if bytes(offset, 4) == Some(b"EXIF".as_slice()) {
            return match bytes(offset + 8, size) {
                Some(exif) => WebpChunk::Found(exif),
                None => WebpChunk::CutOff,
            };
        }
        offset += 8 + padded(size);
    }
    WebpChunk::None
}

#[cfg(test)]
mod tests {
    use super::super::tests::{exif, png_with_profile, with_exif};
    use super::super::{PNG_EXIF_TEXT_LIMIT, dimensions, dimensions_exif_transposed};
    use super::*;
    use image::ImageEncoder;
    use std::path::Path;

    const STRICT: ExifOptions = ExifOptions {
        sources: ExifSources::Pillow,
        ignore_unreadable: false,
    };
    const VLLM_RS: ExifOptions = ExifOptions {
        sources: ExifSources::VllmRs,
        ignore_unreadable: false,
    };
    /// What vllm-rs reads, and how it reads it: an error is no orientation.
    const TOLERANT: ExifOptions = ExifOptions {
        sources: ExifSources::VllmRs,
        ignore_unreadable: true,
    };

    /// `(height, width)` under `options`, with no cut-off EXIF block.
    fn size(data: &[u8], options: &ExifOptions) -> (usize, usize) {
        let dimensions = dimensions_exif_transposed_with(data, options).unwrap();
        assert!(!dimensions.exif_cut_off);
        (dimensions.height, dimensions.width)
    }

    /// An `EXIF` chunk of `exif` bytes in a lossless 2x1 WebP.
    fn webp_with_exif(exif: Vec<u8>) -> Vec<u8> {
        let mut webp = Vec::new();
        let mut encoder = image::codecs::webp::WebPEncoder::new_lossless(&mut webp);
        encoder.set_exif_metadata(exif).unwrap();
        encoder
            .write_image(&[0; 6], 2, 1, image::ExtendedColorType::Rgb8)
            .unwrap();
        webp
    }

    /// The JPEG fixture (13 wide, 9 high) with an APP1 segment per payload.
    fn jpeg_with_app1(payloads: &[&[u8]]) -> Vec<u8> {
        let jpeg = include_bytes!("../../../tests/fixtures/decode/pillow_noise_13x9.jpg");
        let mut bytes = jpeg[..2].to_vec();
        for payload in payloads {
            bytes.extend([0xff, 0xe1]);
            bytes.extend(((payload.len() + 2) as u16).to_be_bytes());
            bytes.extend(*payload);
        }
        bytes.extend(&jpeg[2..]);
        bytes
    }

    fn exif_segment(orientation: u16) -> Vec<u8> {
        [b"Exif\0\0".as_slice(), &exif(orientation, false)].concat()
    }

    #[test]
    fn the_default_options_read_what_the_exif_functions_read() {
        assert_eq!(ExifOptions::default(), STRICT);
        let mut files = Vec::new();
        for format in [ImageFormat::Jpeg, ImageFormat::Png, ImageFormat::WebP] {
            for big_endian in [false, true] {
                for tag in 0..=9 {
                    files.push(with_exif(format, exif(tag, big_endian)));
                }
            }
        }
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        for directory in ["mm_parity/images", "decode"] {
            for entry in std::fs::read_dir(fixtures.join(directory)).unwrap() {
                files.push(std::fs::read(entry.unwrap().path()).unwrap());
            }
        }
        let (mut sized, mut rotated) = (0, 0);
        for data in &files {
            let expected = dimensions_exif_transposed(data).ok();
            let actual = dimensions_exif_transposed_with(data, &STRICT).ok();
            assert_eq!(actual.is_some(), expected.is_some());
            let (Some(actual), Some(expected)) = (actual, expected) else {
                continue;
            };
            assert_eq!((actual.height, actual.width), expected);
            assert!(!actual.exif_cut_off);
            sized += 1;
            rotated += usize::from(Some(expected) != dimensions(data).ok());
        }
        // 60 generated files, 79 corpus files and 11 decode fixtures have a
        // size, and EXIF turns 31 of them.
        assert!(sized >= 150 && rotated >= 31, "{sized} {rotated}");
    }

    /// Orientation 6 turns the stored 6x4 (PNG, WebP) or 13x9 (JPEG) on its side.
    #[test]
    fn both_source_sets_read_the_common_exif() {
        for format in [ImageFormat::Jpeg, ImageFormat::Png, ImageFormat::WebP] {
            let stored = dimensions(&with_exif(format, exif(1, false))).unwrap();
            let turned = (stored.1, stored.0);
            for options in [STRICT, VLLM_RS, TOLERANT] {
                for (tag, expected) in [(1, stored), (3, stored), (6, turned), (8, turned)] {
                    for big_endian in [false, true] {
                        let data = with_exif(format, exif(tag, big_endian));
                        assert_eq!(size(&data, &options), expected, "{format:?} {tag}");
                    }
                }
            }
        }
    }

    /// A legacy text profile is Pillow's alone, wherever it is in the file.
    #[test]
    fn a_legacy_png_profile_is_a_pillow_source() {
        let fixtures: [&[u8]; 4] = [
            include_bytes!("../../../tests/fixtures/decode/pillow_raw_exif_tEXt_before_idat.png"),
            include_bytes!("../../../tests/fixtures/decode/pillow_raw_exif_zTXt_before_idat.png"),
            include_bytes!("../../../tests/fixtures/decode/pillow_raw_exif_tEXt_after_idat.png"),
            include_bytes!("../../../tests/fixtures/decode/pillow_raw_exif_zTXt_after_idat.png"),
        ];
        for png in fixtures {
            assert_eq!(dimensions(png).unwrap(), (4, 6));
            assert_eq!(size(png, &STRICT), (6, 4));
            assert_eq!(size(png, &VLLM_RS), (4, 6));
        }
    }

    /// Pillow reads an `eXIf` chunk that follows the pixel data, and the
    /// image crate does not. The function without options does not either.
    #[test]
    fn an_exif_chunk_after_the_pixel_data_is_a_pillow_source() {
        let mut png = Vec::new();
        let mut encoder = png::Encoder::new(&mut png, 6, 4);
        encoder.set_color(png::ColorType::Rgb);
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(&[0; 72]).unwrap();
        writer
            .write_chunk(png::chunk::eXIf, &exif(6, false))
            .unwrap();
        writer.finish().unwrap();
        assert_eq!(size(&png, &STRICT), (6, 4));
        assert_eq!(size(&png, &VLLM_RS), (4, 6));
        assert_eq!(dimensions_exif_transposed(&png).unwrap(), (4, 6));
    }

    /// The image crate hands the chunk to its TIFF reader as it is stored.
    #[test]
    fn a_prefixed_webp_chunk_is_a_pillow_source() {
        let webp = webp_with_exif(exif_segment(6));
        assert_eq!(size(&webp, &STRICT), (2, 1));
        assert_eq!(size(&webp, &VLLM_RS), (1, 2));
        let plain = webp_with_exif(exif(6, false));
        assert_eq!(size(&plain, &VLLM_RS), (2, 1));
    }

    /// Pillow joins the EXIF segments, so the first that holds data decides,
    /// and zune-jpeg keeps the last one that is not empty.
    #[test]
    fn jpeg_segments_joined_for_pillow_and_last_for_vllm_rs() {
        let (stored, turned) = ((9, 13), (13, 9));
        let two = jpeg_with_app1(&[&exif_segment(6), &exif_segment(3)]);
        assert_eq!(size(&two, &STRICT), turned);
        assert_eq!(size(&two, &VLLM_RS), stored);
        let reversed = jpeg_with_app1(&[&exif_segment(3), &exif_segment(6)]);
        assert_eq!(size(&reversed, &STRICT), stored);
        assert_eq!(size(&reversed, &VLLM_RS), turned);
        // An EXIF segment with nothing after its prefix adds nothing to the
        // joined data. The function without options stops at it.
        let empty_first = jpeg_with_app1(&[b"Exif\0\0", &exif_segment(6)]);
        assert_eq!(size(&empty_first, &STRICT), turned);
        assert_eq!(size(&empty_first, &VLLM_RS), turned);
        assert_eq!(dimensions_exif_transposed(&empty_first).unwrap(), stored);
        let empty_last = jpeg_with_app1(&[&exif_segment(6), b"Exif\0\0"]);
        assert_eq!(size(&empty_last, &VLLM_RS), turned);
        // Another APP1 segment (XMP) is not EXIF.
        let xmp = jpeg_with_app1(&[b"http://ns.adobe.com/xap/1.0/\0<x/>", &exif_segment(6)]);
        assert_eq!(size(&xmp, &STRICT), turned);
        assert_eq!(size(&xmp, &VLLM_RS), turned);
    }

    /// An XMP packet with the orientation as an attribute, as
    /// `decode_channels.py` writes it.
    fn xmp(orientation: u8) -> Vec<u8> {
        let packet = format!(
            "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:Description \
             tiff:Orientation=\"{orientation}\"/></x:xmpmeta>"
        );
        packet.into_bytes()
    }

    /// The APP1 segment of a JPEG that holds `packet`.
    fn xmp_segment(packet: &[u8]) -> Vec<u8> {
        [JPEG_XMP, packet].concat()
    }

    /// TIFF data with one entry of two bytes: `tag`, of type `kind`.
    fn tiff_entry(tag: u16, kind: u16, count: u32, value: u16) -> Vec<u8> {
        let mut tiff = b"II*\0\x08\0\0\0\x01\0".to_vec();
        tiff.extend(tag.to_le_bytes());
        tiff.extend(kind.to_le_bytes());
        tiff.extend(count.to_le_bytes());
        tiff.extend(value.to_le_bytes());
        tiff.extend([0; 6]);
        tiff
    }

    /// A 6x4 PNG with the chunks `before` its pixel data and `after` it.
    fn png_with_chunks(before: &[(&[u8; 4], &[u8])], after: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
        let mut png = Vec::new();
        let mut encoder = png::Encoder::new(&mut png, 6, 4);
        encoder.set_color(png::ColorType::Rgb);
        let mut writer = encoder.write_header().unwrap();
        for (name, data) in before {
            writer
                .write_chunk(png::chunk::ChunkType(**name), data)
                .unwrap();
        }
        writer.write_image_data(&[0; 72]).unwrap();
        for (name, data) in after {
            writer
                .write_chunk(png::chunk::ChunkType(**name), data)
                .unwrap();
        }
        writer.finish().unwrap();
        png
    }

    /// The keyword of the XMP text chunk of a PNG, with its separator.
    const XMP_KEYWORD: &[u8] = b"XML:com.adobe.xmp\0";

    /// The data of an iTXt chunk with the XMP keyword: the compression flag
    /// and method, no language tag, no translated keyword, and `text`.
    fn itxt(flag: u8, method: u8, text: &[u8]) -> Vec<u8> {
        [XMP_KEYWORD, [flag, method, 0, 0].as_slice(), text].concat()
    }

    /// A lossless 2x1 WebP in the extended container, with `flags` in its
    /// `VP8X` chunk and the `chunks` after its pixel data.
    fn webp_extended(flags: u8, chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
        let mut still = Vec::new();
        image::codecs::webp::WebPEncoder::new_lossless(&mut still)
            .write_image(&[0; 6], 2, 1, image::ExtendedColorType::Rgb8)
            .unwrap();
        assert_eq!(&still[12..16], b"VP8L");
        let chunk = |name: &[u8; 4], data: &[u8]| {
            let mut chunk = name.to_vec();
            chunk.extend((data.len() as u32).to_le_bytes());
            chunk.extend(data);
            chunk.extend(&[0][..data.len() % 2]);
            chunk
        };
        // The canvas: the width and the height, each less one, in 24 bits.
        let canvas = [flags, 0, 0, 0, 1, 0, 0, 0, 0, 0];
        let mut body = [b"WEBP".as_slice(), &chunk(b"VP8X", &canvas), &still[12..]].concat();
        for (name, data) in chunks {
            body.extend(chunk(name, data));
        }
        [
            b"RIFF".as_slice(),
            &(body.len() as u32).to_le_bytes(),
            &body,
        ]
        .concat()
    }

    /// Pillow 12.3.0 turns the three XMP files of the parity table by their
    /// packet (`ImageOps.exif_transpose(Image.open(f)).size` is 9x13 for the
    /// JPEG and 8x12 for the PNG and the WebP), and vllm-rs reads no XMP.
    #[test]
    fn an_xmp_packet_is_a_pillow_source() {
        let files =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mm_parity/decode_channels");
        for (name, stored) in [
            ("xmp6_13x9.jpg", (9, 13)),
            ("xmp6_12x8.png", (8, 12)),
            ("xmp6_12x8.webp", (8, 12)),
        ] {
            let data = std::fs::read(files.join(name)).unwrap();
            assert_eq!(dimensions(&data).unwrap(), stored, "{name}");
            assert_eq!(size(&data, &STRICT), (stored.1, stored.0), "{name}");
            assert_eq!(size(&data, &VLLM_RS), stored, "{name}");
            assert_eq!(dimensions_exif_transposed(&data).unwrap(), stored, "{name}");
        }
    }

    /// Pillow's pattern is `tiff:Orientation(="|>)([0-9])`, and its first
    /// match counts.
    #[test]
    fn the_xmp_orientation_is_the_digit_of_the_first_match() {
        for (packet, digit) in [
            (xmp(6).as_slice(), Some(6)),
            (b"<tiff:Orientation>8</tiff:Orientation>", Some(8)),
            (b"tiff:Orientation=\"0\"", Some(0)),
            (b"tiff:Orientation=\"16\"", Some(1)),
            // Another quote, a space, and no digit match nothing.
            (b"tiff:Orientation='6'", None),
            (b"tiff:Orientation = \"6\"", None),
            (b"tiff:Orientation=\"\"", None),
            (b"tiff:Orientation>", None),
            (b"exif:Orientation=\"6\"", None),
            (b"tiff:Orientation='6' <tiff:Orientation>8<", Some(8)),
            (b"tiff:Orientation=\"3\" tiff:Orientation=\"6\"", Some(3)),
            (b"", None),
        ] {
            assert_eq!(xmp_orientation(packet), digit);
        }
    }

    /// The entries that Pillow's `Exif.load` keeps: a type that it knows, a
    /// count above zero, and values within the data.
    #[test]
    fn the_orientation_entry_of_exif_data_is_found_as_pillow_keeps_it() {
        use ExifEntry::{Held, Missing, Unreadable};
        for (tiff, entry) in [
            (tiff_entry(0x0112, 3, 1, 6), Held(Some(6))),
            // A LONG, and the first of two SHORT values: the image crate
            // reads neither as an orientation.
            (tiff_entry(0x0112, 4, 1, 6), Held(Some(6))),
            (tiff_entry(0x0112, 3, 2, 6), Held(Some(6))),
            // No orientation: the entry is still there.
            (tiff_entry(0x0112, 3, 1, 9), Held(None)),
            (tiff_entry(0x0112, 3, 1, 0), Held(None)),
            (tiff_entry(0x0112, 1, 1, 6), Held(None)),
            // Another tag, an unknown type, no values, and values at an
            // offset outside the data.
            (tiff_entry(0x0100, 3, 1, 6), Missing),
            (tiff_entry(0x0112, 99, 1, 6), Missing),
            (tiff_entry(0x0112, 3, 0, 6), Missing),
            (tiff_entry(0x0112, 3, 3, 9999), Missing),
            // The data ends inside the entry, and before the directory.
            (tiff_entry(0x0112, 3, 1, 6)[..14].to_vec(), Missing),
            (b"II*\0\xa0\x0f\0\0".to_vec(), Missing),
            // Pillow does not load these: no TIFF header, a short one.
            (b"not TIFF".to_vec(), Unreadable),
            (b"II*\0".to_vec(), Unreadable),
            (b"II+\0\x08\0\0\0\0\0\0\0".to_vec(), Unreadable),
        ] {
            assert_eq!(exif_orientation_entry(&tiff), entry, "{tiff:?}");
        }
        // The header that Pillow takes with its magic bytes swapped.
        let mut swapped = tiff_entry(0x0112, 3, 1, 6);
        swapped[2..4].copy_from_slice(b"\0*");
        assert_eq!(exif_orientation_entry(&swapped), Held(Some(6)));
        // Pillow stops at an entry whose values are outside the data, so it
        // does not see the entry after it.
        let mut two = tiff_entry(0x0100, 3, 3, 9999);
        two[8] = 2;
        two.truncate(22);
        two.extend(&tiff_entry(0x0112, 3, 1, 6)[10..]);
        assert_eq!(exif_orientation_entry(&two), Missing);
        two[14..18].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(exif_orientation_entry(&two), Held(Some(6)));
    }

    /// Little-endian TIFF data with one directory of `entries`: the tag,
    /// the type, the count and the bytes of the values, which follow the
    /// directory when they are more than four.
    fn tiff_directory(entries: &[(u16, u16, u32, &[u8])]) -> Vec<u8> {
        let mut tiff = b"II*\0\x08\0\0\0".to_vec();
        tiff.extend((entries.len() as u16).to_le_bytes());
        let mut values: Vec<u8> = Vec::new();
        let after = 8 + 2 + 12 * entries.len() + 4;
        for (tag, kind, count, value) in entries {
            tiff.extend(tag.to_le_bytes());
            tiff.extend(kind.to_le_bytes());
            tiff.extend(count.to_le_bytes());
            if value.len() > 4 {
                tiff.extend(((after + values.len()) as u32).to_le_bytes());
                values.extend(*value);
            } else {
                tiff.extend(*value);
                tiff.extend(&[0; 4][value.len()..]);
            }
        }
        tiff.extend([0; 4]);
        tiff.extend(values);
        tiff
    }

    /// The value of the Orientation entry by Pillow's rule. Pillow 12.3.0
    /// turns a 13x9 JPEG with each of these entries as stated here.
    #[test]
    fn the_orientation_is_a_whole_number_of_any_number_type() {
        let pair = |a: i32, b: i32| [a.to_le_bytes(), b.to_le_bytes()].concat();
        for (kind, value, orientation) in [
            (3, 6u16.to_le_bytes().to_vec(), Some(6)),
            (4, 6u32.to_le_bytes().to_vec(), Some(6)),
            (6, vec![6], Some(6)),
            (8, 6i16.to_le_bytes().to_vec(), Some(6)),
            (9, 6i32.to_le_bytes().to_vec(), Some(6)),
            (13, 6u32.to_le_bytes().to_vec(), Some(6)),
            (16, 6u64.to_le_bytes().to_vec(), Some(6)),
            // A rational and a float that equal a whole number.
            (5, pair(6, 1), Some(6)),
            (5, pair(12, 2), Some(6)),
            (10, pair(-6, -1), Some(6)),
            (11, 6f32.to_le_bytes().to_vec(), Some(6)),
            (12, 6f64.to_le_bytes().to_vec(), Some(6)),
            // Not whole, no number, or not from 1 to 8.
            (5, pair(13, 2), None),
            (5, pair(6, 0), None),
            (11, 6.5f32.to_le_bytes().to_vec(), None),
            (8, (-6i16).to_le_bytes().to_vec(), None),
            (4, 65542u32.to_le_bytes().to_vec(), None),
            (3, 0u16.to_le_bytes().to_vec(), None),
            (3, 9u16.to_le_bytes().to_vec(), None),
            // Bytes and text.
            (1, vec![6], None),
            (2, b"6".to_vec(), None),
            (7, vec![6], None),
        ] {
            let found = exif_orientation_value(kind, &value, false);
            assert_eq!(found, orientation, "type {kind} {value:?}");
            let mut reversed = value.clone();
            match kind {
                5 | 10 => reversed.chunks_exact_mut(4).for_each(<[u8]>::reverse),
                _ => reversed.reverse(),
            }
            let found = exif_orientation_value(kind, &reversed, true);
            assert_eq!(found, orientation, "type {kind} {value:?}, big-endian");
        }
        // Through the directory: the values of a count above one, inside
        // the entry and after the directory.
        let shorts = |values: &[u16]| -> Vec<u8> {
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect()
        };
        for (count, values) in [(2, shorts(&[6, 3])), (3, shorts(&[6, 3, 8]))] {
            let tiff = tiff_directory(&[(0x0112, 3, count, &values)]);
            assert_eq!(exif_orientation_entry(&tiff), ExifEntry::Held(Some(6)));
        }
        let double = tiff_directory(&[(0x0112, 12, 1, &6f64.to_le_bytes())]);
        assert_eq!(exif_orientation_entry(&double), ExifEntry::Held(Some(6)));
    }

    /// Pillow keeps the last Orientation entry of the directory, and the
    /// image crate reads the first. The JPEG fixture is 13 wide and 9 high.
    /// Pillow 12.3.0 gives each size for a 13x9 JPEG with the same entries.
    #[test]
    fn the_last_orientation_entry_decides_for_pillow() {
        let (stored, turned) = ((9, 13), (13, 9));
        let short = |value: u16| (0x0112, 3, 1, value.to_le_bytes());
        for (first, last, pillow, vllm_rs) in [
            (3, 6, turned, stored),
            (6, 3, stored, turned),
            // The last entry decides also when it is no orientation.
            (6, 9, stored, turned),
            (9, 6, turned, stored),
        ] {
            let (first, last) = (short(first), short(last));
            let tiff = tiff_directory(&[
                (first.0, first.1, first.2, &first.3),
                (last.0, last.1, last.2, &last.3),
            ]);
            let jpeg = jpeg_with_app1(&[&[b"Exif\0\0".as_slice(), &tiff].concat()]);
            assert_eq!(size(&jpeg, &STRICT), pillow, "{tiff:?}");
            assert_eq!(size(&jpeg, &VLLM_RS), vllm_rs, "{tiff:?}");
        }
        // An entry that Pillow skips does not replace the one before it.
        let skipped = tiff_directory(&[
            (0x0112, 3, 1, &6u16.to_le_bytes()),
            (0x0112, 99, 1, &3u16.to_le_bytes()),
            (0x0112, 3, 0, &3u16.to_le_bytes()),
        ]);
        let jpeg = jpeg_with_app1(&[&[b"Exif\0\0".as_slice(), &skipped].concat()]);
        assert_eq!(size(&jpeg, &STRICT), turned);
        // A LONG turns for Pillow, and not for vllm-rs.
        let long = tiff_directory(&[(0x0112, 4, 1, &6u32.to_le_bytes())]);
        let jpeg = jpeg_with_app1(&[&[b"Exif\0\0".as_slice(), &long].concat()]);
        assert_eq!(size(&jpeg, &STRICT), turned);
        assert_eq!(size(&jpeg, &VLLM_RS), stored);
    }

    /// The EXIF data decides whether Pillow looks at the XMP packet. The
    /// JPEG fixture is 13 wide and 9 high, and each packet says 6 or 8, so a
    /// size of 13x9 means that the packet counted. Pillow 12.3.0 gives each
    /// size for a 13x9 JPEG with the same segments.
    #[test]
    fn xmp_counts_when_the_exif_data_holds_no_orientation_entry() {
        let (stored, turned) = ((9, 13), (13, 9));
        let exif_data = |tiff: &[u8]| [b"Exif\0\0".as_slice(), tiff].concat();
        let extension = b"http://ns.adobe.com/xmp/extension/\0".as_slice();
        let six = xmp_segment(&xmp(6));
        for (segments, expected) in [
            (vec![six.clone()], turned),
            (
                vec![xmp_segment(
                    b"<x><tiff:Orientation>6</tiff:Orientation></x>",
                )],
                turned,
            ),
            (vec![xmp_segment(b"<x tiff:Orientation='6'/>")], stored),
            // The last packet counts, also when it holds no orientation.
            (vec![six.clone(), xmp_segment(&xmp(8))], turned),
            (vec![six.clone(), xmp_segment(b"<x/>")], stored),
            // A segment of extended XMP is not the packet.
            (vec![[extension, &xmp(6)].concat()], stored),
            // EXIF data with an Orientation entry decides alone, before or
            // after the packet, also when the entry is no orientation.
            (vec![exif_segment(3), six.clone()], stored),
            (vec![six.clone(), exif_segment(3)], stored),
            (vec![exif_segment(1), six.clone()], stored),
            (vec![exif_segment(9), six.clone()], stored),
            (vec![exif_segment(0), six.clone()], stored),
            (
                vec![
                    exif_data(&tiff_entry(0x0112, 1, 1, 6)),
                    xmp_segment(&xmp(8)),
                ],
                stored,
            ),
            // No entry, an empty segment, and an entry that Pillow skips.
            (
                vec![exif_data(&tiff_entry(0x0100, 3, 1, 13)), six.clone()],
                turned,
            ),
            (vec![exif_data(b""), six.clone()], turned),
            (
                vec![
                    exif_data(&tiff_entry(0x0112, 99, 1, 6)),
                    xmp_segment(&xmp(8)),
                ],
                turned,
            ),
            (
                vec![
                    exif_data(&tiff_entry(0x0112, 3, 0, 6)),
                    xmp_segment(&xmp(8)),
                ],
                turned,
            ),
            (
                vec![
                    exif_data(&tiff_entry(0x0112, 3, 3, 9999)),
                    xmp_segment(&xmp(8)),
                ],
                turned,
            ),
            (
                vec![exif_data(&tiff_entry(0x0112, 3, 1, 3)[..14]), six.clone()],
                turned,
            ),
            // EXIF data that Pillow fails to read: no packet either.
            (vec![exif_data(b"not TIFF data"), six.clone()], stored),
            (vec![exif_data(b"II*\0"), six.clone()], stored),
        ] {
            let segments: Vec<&[u8]> = segments.iter().map(Vec::as_slice).collect();
            let jpeg = jpeg_with_app1(&segments);
            assert_eq!(size(&jpeg, &STRICT), expected, "{segments:?}");
        }
        // vllm-rs reads the EXIF segment alone.
        let jpeg = jpeg_with_app1(&[&six]);
        assert_eq!(size(&jpeg, &VLLM_RS), stored);
        assert_eq!(size(&jpeg, &TOLERANT), stored);
    }

    /// The PNG is 6 wide and 4 high, and a packet says 6 (a quarter turn) or
    /// 3 (a half turn, which keeps the size). Pillow 12.3.0 gives each size
    /// for a PNG with the same chunks, but for the last case, where its
    /// `getexif` raises.
    #[test]
    fn png_xmp_is_the_last_text_chunk_with_its_keyword() {
        let (stored, turned) = ((4, 6), (6, 4));
        let (six, three) = (itxt(0, 0, &xmp(6)), itxt(0, 0, &xmp(3)));
        let text_six = [XMP_KEYWORD, &xmp(6)].concat();
        let not_utf8 = itxt(0, 0, &[b"\xff".as_slice(), &xmp(6)].concat());
        let unknown_method = itxt(1, 1, &xmp(6));
        let no_separators = [XMP_KEYWORD, b"\0\0", &xmp(6)].concat();
        let other_keyword = [b"Description\0\0\0\0\0".as_slice(), &xmp(6)].concat();
        let (orientation, no_entry) = (exif(3, false), tiff_entry(0x0100, 3, 1, 6));
        let hex: String = (exif(6, false).iter())
            .map(|byte| format!("{byte:02x}"))
            .collect();
        let profile = |hex: &str| format!("Raw profile type exif\0\nexif\n0\n{hex}\n").into_bytes();
        let (profile, not_hex) = (profile(&hex), profile("xy"));
        let (six, three, text_six) = (six.as_slice(), three.as_slice(), text_six.as_slice());
        type Chunks<'a> = &'a [(&'a [u8; 4], &'a [u8])];
        let cases: [(Chunks, Chunks, (usize, usize)); 15] = [
            (&[(b"iTXt", six)], &[], turned),
            (&[], &[(b"iTXt", six)], turned),
            // A tEXt chunk, and the last chunk of the two kinds.
            (&[(b"tEXt", text_six)], &[], turned),
            (&[(b"tEXt", text_six), (b"iTXt", three)], &[], stored),
            (&[(b"iTXt", three)], &[(b"tEXt", text_six)], turned),
            // An empty text leaves the packet of the iTXt chunk.
            (&[(b"iTXt", six), (b"tEXt", XMP_KEYWORD)], &[], turned),
            // Text that is not UTF-8 still counts as that packet.
            (&[(b"iTXt", not_utf8.as_slice())], &[], turned),
            // Pillow drops a compressed chunk of an unknown method, and a
            // chunk without its separators. Another keyword is no packet.
            (&[(b"iTXt", unknown_method.as_slice())], &[], stored),
            (&[(b"iTXt", no_separators.as_slice())], &[], stored),
            (&[(b"iTXt", other_keyword.as_slice())], &[], stored),
            // The EXIF data decides when it holds an Orientation entry.
            (
                &[(b"eXIf", orientation.as_slice()), (b"iTXt", six)],
                &[],
                stored,
            ),
            (&[(b"iTXt", six)], &[(b"eXIf", no_entry.as_slice())], turned),
            (&[(b"iTXt", six)], &[(b"eXIf", b"".as_slice())], turned),
            // A legacy profile with an orientation decides too.
            (
                &[(b"tEXt", profile.as_slice()), (b"iTXt", three)],
                &[],
                turned,
            ),
            // A legacy profile whose text is not hexadecimal: Pillow fails
            // to read it, and does not get to the packet.
            (
                &[(b"tEXt", not_hex.as_slice()), (b"iTXt", six)],
                &[],
                stored,
            ),
        ];
        for (at, (before, after, expected)) in cases.into_iter().enumerate() {
            let png = png_with_chunks(before, after);
            assert_eq!(dimensions(&png).unwrap(), stored, "case {at}");
            assert_eq!(size(&png, &STRICT), expected, "case {at}");
            // The image crate reads the `eXIf` chunk before IDAT alone, and
            // a half turn keeps the size.
            assert_eq!(size(&png, &VLLM_RS), stored, "case {at}");
        }
    }

    /// Pillow inflates a compressed XMP text and this crate does not, so the
    /// orientation is unknown: an error, also for a caller that ignores
    /// unreadable EXIF.
    #[test]
    fn a_compressed_png_xmp_packet_is_refused() {
        let tolerant = ExifOptions {
            ignore_unreadable: true,
            ..STRICT
        };
        let compressed = itxt(1, 0, b"\x78\x9c");
        let ztxt = [XMP_KEYWORD, b"\0\x78\x9c"].concat();
        let plain = [XMP_KEYWORD, &xmp(6)].concat();
        let orientation = exif(3, false);
        for chunk in [(b"iTXt", compressed.as_slice()), (b"zTXt", ztxt.as_slice())] {
            let png = png_with_chunks(&[chunk], &[]);
            for options in [STRICT, tolerant] {
                assert!(matches!(
                    dimensions_exif_transposed_with(&png, &options),
                    Err(MmError::Unsupported { message, .. })
                        if message == "png: a compressed XMP text chunk is not read"
                ));
            }
            assert_eq!(size(&png, &VLLM_RS), (4, 6));
            // A later text replaces it, and EXIF data with an Orientation
            // entry needs no packet.
            let replaced = png_with_chunks(&[chunk, (b"tEXt", plain.as_slice())], &[]);
            assert_eq!(size(&replaced, &STRICT), (6, 4));
            let decided = png_with_chunks(&[chunk, (b"eXIf", orientation.as_slice())], &[]);
            assert_eq!(size(&decided, &STRICT), (4, 6));
        }
    }

    /// libwebp's demuxer gives Pillow the first `XMP ` chunk of a file whose
    /// `VP8X` chunk flags XMP. The WebP is 2 wide and 1 high. Pillow 12.3.0
    /// gives each size for a WebP with the same chunks.
    #[test]
    fn webp_xmp_is_the_first_flagged_chunk() {
        let (stored, turned) = ((1, 2), (2, 1));
        let (six, three) = (xmp(6), xmp(3));
        let orientation = exif(3, false);
        for (flags, chunks, expected) in [
            (4, vec![(b"XMP ", six.as_slice())], turned),
            // No flag in `VP8X`: libwebp does not keep the chunk.
            (0, vec![(b"XMP ", six.as_slice())], stored),
            (
                4,
                vec![(b"XMP ", six.as_slice()), (b"XMP ", three.as_slice())],
                turned,
            ),
            (
                4,
                vec![(b"XMP ", three.as_slice()), (b"XMP ", six.as_slice())],
                stored,
            ),
            // The EXIF data decides when it holds an Orientation entry.
            (
                12,
                vec![(b"EXIF", orientation.as_slice()), (b"XMP ", six.as_slice())],
                stored,
            ),
        ] {
            let webp = webp_extended(flags, &chunks);
            assert_eq!(dimensions(&webp).unwrap(), stored);
            assert_eq!(size(&webp, &STRICT), expected, "{flags}");
            assert_eq!(size(&webp, &VLLM_RS), stored, "{flags}");
        }
        let webp = webp_extended(4, &[(b"XMP ", six.as_slice())]);
        let chunk = webp.windows(4).position(|name| name == b"XMP ").unwrap();
        assert!(matches!(webp_xmp(&webp), WebpChunk::Found(found) if found == six));
        // A RIFF size that ends before the chunk.
        let mut past_riff = webp.clone();
        past_riff[4..8].copy_from_slice(&(chunk as u32 - 8).to_le_bytes());
        assert!(matches!(webp_xmp(&past_riff), WebpChunk::None));
        // A prefix that ends inside the packet: the stored size, and the
        // sign that a longer prefix can give another one.
        let cut = &webp[..chunk + 12];
        assert!(matches!(webp_xmp(cut), WebpChunk::CutOff));
        for options in [STRICT, VLLM_RS] {
            let dimensions = dimensions_exif_transposed_with(cut, &options).unwrap();
            assert_eq!(dimensions.exif_cut_off, options == STRICT);
            assert_eq!((dimensions.height, dimensions.width), stored);
        }
        // A file with no `VP8X` chunk has no metadata chunks for libwebp.
        assert!(matches!(webp_xmp(b"RIFF\x04\0\0\0WEBP"), WebpChunk::None));
    }

    /// The scan ends where image-webp's ends, and a chunk past the input is
    /// told from a missing one.
    #[test]
    fn the_webp_scan_reads_where_image_webp_reads() {
        let stored = webp_with_exif(exif(6, false));
        let chunk = stored.windows(4).position(|w| w == b"EXIF").unwrap();
        assert!(matches!(webp_exif(&stored), WebpChunk::Found(found) if found == exif(6, false)));
        // The RIFF size ends the scan just before the EXIF chunk, and VP8X no
        // longer flags EXIF.
        let mut past_riff = stored.clone();
        past_riff[4..8].copy_from_slice(&(chunk as u32 - 18).to_le_bytes());
        past_riff[20] &= !0x08;
        assert!(matches!(webp_exif(&past_riff), WebpChunk::None));
        assert_eq!(size(&past_riff, &VLLM_RS), (1, 2));
        let mut oversized = stored.clone();
        oversized[chunk + 4..chunk + 8].copy_from_slice(&(1u32 << 30).to_le_bytes());
        assert!(matches!(webp_exif(&oversized), WebpChunk::CutOff));
        // A file that ends in the header of the chunk, and one with no chunk.
        assert!(matches!(webp_exif(&stored[..chunk + 6]), WebpChunk::None));
        assert!(matches!(webp_exif(b"RIFF\x04\0\0\0WEBP"), WebpChunk::None));
    }

    /// A router's ranged fetch: a 2x1 WebP whose 40 KiB EXIF block
    /// (orientation 6) a 4 KiB prefix cuts off, and one that declares 4 GiB.
    #[test]
    fn a_cut_off_webp_exif_block_is_reported_with_the_stored_size() {
        let mut block = exif(6, false);
        block.resize(40 * 1024, 0);
        let webp = webp_with_exif(block);
        let cut = &webp[..4 * 1024];
        let chunk = webp.windows(4).position(|w| w == b"EXIF").unwrap();
        let mut huge = webp[..chunk + 8].to_vec();
        huge[chunk + 4..].copy_from_slice(&0xFFFF_FFF0u32.to_le_bytes());
        for options in [STRICT, VLLM_RS, TOLERANT] {
            assert_eq!(size(&webp, &options), (2, 1));
            for prefix in [cut, &huge] {
                let dimensions = dimensions_exif_transposed_with(prefix, &options).unwrap();
                assert!(dimensions.exif_cut_off);
                assert_eq!((dimensions.height, dimensions.width), (1, 2));
            }
        }
        // The function without options cannot tell this from a broken file.
        assert!(dimensions_exif_transposed(cut).is_err());
        // A pixel decode has the whole file: there a cut-off block is unreadable.
        let orientation =
            |options| complete(read(cut, ImageFormat::WebP, options).unwrap(), options);
        assert!(matches!(
            orientation(&STRICT),
            Err(MmError::InvalidInput { .. })
        ));
        assert_eq!(orientation(&TOLERANT).unwrap(), Orientation::NoTransforms);
    }

    /// A WebP whose header flags an `EXIF` or `XMP ` chunk, cut before that
    /// chunk: the image crate gives no size for it, so this is an error and
    /// not the stored size, with every option set.
    #[test]
    fn a_webp_cut_before_its_flagged_chunk_is_an_error() {
        for (flag, name, block) in [(0x08, b"EXIF", exif(6, false)), (0x04, b"XMP ", xmp(6))] {
            let webp = webp_extended(flag, &[(name, &block)]);
            let chunk = webp.windows(4).position(|w| w == name).unwrap();
            assert_eq!(size(&webp, &STRICT), (2, 1));
            for options in [STRICT, VLLM_RS, TOLERANT] {
                assert!(matches!(
                    dimensions_exif_transposed_with(&webp[..chunk], &options),
                    Err(MmError::InvalidInput { .. })
                ));
            }
            // Without the flag, the same prefix has the stored size.
            let mut plain = webp[..chunk].to_vec();
            plain[20] = 0;
            assert_eq!(size(&plain, &STRICT), (1, 2));
        }
    }

    /// A JPEG or a PNG cut before its pixel data has no size: an error, with
    /// or without options, so there is no stored size to report.
    #[test]
    fn a_jpeg_or_png_cut_inside_its_header_is_an_error() {
        let mut segment = exif_segment(6);
        segment.resize(40 * 1024, 0);
        let jpeg = jpeg_with_app1(&[&segment]);
        assert_eq!(size(&jpeg, &STRICT), (13, 9));
        let mut chunk = exif(6, false);
        chunk.resize(40 * 1024, 0);
        let png = with_exif(ImageFormat::Png, chunk);
        assert_eq!(size(&png, &VLLM_RS), (6, 4));
        for data in [jpeg, png] {
            let cut = &data[..4 * 1024];
            assert!(dimensions_exif_transposed(cut).is_err());
            for options in [STRICT, VLLM_RS, TOLERANT] {
                assert!(dimensions_exif_transposed_with(cut, &options).is_err());
            }
        }
    }

    /// What vllm-rs runs (`encoded_image_size` of llm-multimodal 1.16.0):
    /// the orientation that the image crate's decoder of the file reports,
    /// and none when it reports an error. The vllm-rs set gives the same on
    /// every file of the corpus and of the fixtures that the build has an
    /// image crate decoder for.
    #[test]
    fn the_vllm_rs_set_reads_what_the_image_crates_decoders_report() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let (mut jpeg, mut png, mut webp, mut tiff) = (0, 0, 0, 0);
        for directory in ["mm_parity/images", "decode", "mm_parity/decode_channels"] {
            for entry in std::fs::read_dir(fixtures.join(directory)).unwrap() {
                let path = entry.unwrap().path();
                let data = std::fs::read(&path).unwrap();
                let Ok(format) = image::guess_format(&data) else {
                    continue;
                };
                let count = match format {
                    ImageFormat::Jpeg => &mut jpeg,
                    ImageFormat::Png => &mut png,
                    ImageFormat::WebP => &mut webp,
                    ImageFormat::Tiff => &mut tiff,
                    _ => continue,
                };
                let expected = ImageReader::with_format(Cursor::new(&data), format)
                    .into_decoder()
                    .and_then(|mut decoder| decoder.orientation())
                    .unwrap_or(Orientation::NoTransforms);
                let actual = read(&data, format, &TOLERANT).unwrap();
                assert_eq!(actual.orientation, expected, "{}", path.display());
                *count += 1;
            }
        }
        println!("compared: {jpeg} JPEG, {png} PNG, {webp} WebP, {tiff} TIFF");
        // The tests build the image crate with its JPEG decoder (a
        // dev-dependency).
        assert!(jpeg >= 29 && png >= 88 && webp >= 17, "{jpeg} {png} {webp}");
        assert!(tiff >= 14, "{tiff}");
    }

    #[test]
    fn unreadable_exif_is_an_error_or_no_orientation() {
        let hex = exif(6, false)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        let profile = format!("\nexif\n0\n{hex}\n");
        let tolerant = ExifOptions {
            ignore_unreadable: true,
            ..STRICT
        };
        // A plain and a compressed legacy profile in one file.
        let competing = png_with_profile(&profile, false, false, Some(true));
        assert!(matches!(
            dimensions_exif_transposed_with(&competing, &STRICT),
            Err(MmError::Unsupported { .. })
        ));
        assert_eq!(size(&competing, &tolerant), (4, 6));
        // The image crate reads no legacy profile, so it has nothing to refuse.
        assert_eq!(size(&competing, &VLLM_RS), (4, 6));
        let oversized = png_with_profile(&"0".repeat(PNG_EXIF_TEXT_LIMIT + 1), true, false, None);
        assert!(dimensions_exif_transposed_with(&oversized, &STRICT).is_err());
        assert_eq!(size(&oversized, &tolerant), (4, 6));
        // EXIF that reads and has no valid tag was never an error.
        for options in [STRICT, VLLM_RS] {
            for bad in [vec![], b"not TIFF".to_vec()] {
                for format in [ImageFormat::Jpeg, ImageFormat::Png, ImageFormat::WebP] {
                    let data = with_exif(format, bad.clone());
                    assert_eq!(size(&data, &options), dimensions(&data).unwrap());
                }
            }
        }
    }
}
