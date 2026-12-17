// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The EXIF orientation of an image under [`ExifOptions`]: which EXIF data
//! counts, what an unreadable one means, and whether the input cut it off.

use super::transparency::png_last_chunk;
use super::{dimensions, format, invalid, jpeg_exif_segments, oriented_dimensions, png_exif};
use crate::{MmError, Result};
use image::metadata::Orientation;
use image::{ImageDecoder, ImageFormat, ImageReader};
use std::borrow::Cow;
use std::io::Cursor;

/// The EXIF data that an orientation comes from. Neither set reads XMP. Both
/// turn a TIFF by its Orientation tag, which Pillow's TIFF reader applies as
/// it loads the file.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ExifSources {
    /// What Pillow's `ImageOps.exif_transpose` reads (`Image.getexif` of
    /// Pillow 12.3), but for XMP:
    ///
    /// - JPEG: the APP1 segments before the scan that start with `Exif\0\0`,
    ///   joined in file order.
    /// - PNG: the last `eXIf` chunk of the file, before or after the pixel
    ///   data. Without one, the legacy `Raw profile type exif` text chunk
    ///   (tEXt or zTXt), before or after the pixel data.
    /// - WebP: the first `EXIF` chunk.
    ///
    /// A PNG or WebP block may start with the `Exif\0\0` of a JPEG segment.
    /// Pillow also takes `tiff:Orientation` from an XMP packet when the EXIF
    /// data has no orientation; this set does not.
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
    /// which is [`ExifOptions::ignore_unreadable`]. For an ICO file it reads
    /// the `eXIf` chunk of a PNG entry; this set reads none there.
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
    /// one. Today a WebP `EXIF` chunk sets this. A JPEG or a PNG that ends
    /// before its pixel data has no size at all, which is an error.
    pub exif_cut_off: bool,
}

/// [`dimensions_exif_transposed`](super::dimensions_exif_transposed) under
/// `options`. With `ExifOptions::default()` it gives the same size, but for
/// the three places where only this function reads what Pillow reads: a PNG
/// `eXIf` chunk after the pixel data, a JPEG with several EXIF segments
/// whose first holds no data, and the Orientation tag of a TIFF.
///
/// `data` may be a prefix of the image, such as the first bytes of a ranged
/// fetch. When the prefix ends inside the EXIF block, the result has
/// `exif_cut_off` set and holds the stored size, whatever `ignore_unreadable`
/// is, so that the caller can fetch more or settle for the stored size.
///
/// A WebP `EXIF` chunk is read in place: a chunk that declares 4 GiB costs no
/// allocation.
pub fn dimensions_exif_transposed_with(
    data: &[u8],
    options: &ExifOptions,
) -> Result<OrientedDimensions> {
    let (height, width) = dimensions(data)?;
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
        ImageFormat::Png if pillow => match png_last_chunk(data, b"eXIf") {
            Some((exif, _)) => Ok(Some(Cow::Borrowed(exif))),
            None => png_exif(data).map(|exif| exif.map(Cow::Owned)),
        },
        ImageFormat::Png => image_crate_exif(data, format).map(|exif| exif.map(Cow::Owned)),
        ImageFormat::WebP => match webp_exif(data) {
            WebpExif::CutOff => {
                return Ok(ExifRead {
                    cut_off: true,
                    ..none
                });
            }
            WebpExif::Found(exif) => Ok(Some(Cow::Borrowed(exif))),
            WebpExif::None => Ok(None),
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
        Err(_) if options.ignore_unreadable => None,
        Err(error) => return Err(error),
    };
    // The Pillow set takes a PNG or WebP block with or without the `Exif\0\0`
    // of a JPEG segment. The image crate reads the block as it is stored.
    let prefixed = pillow && format != ImageFormat::Jpeg;
    let orientation = exif.as_deref().and_then(|exif| {
        let tiff = exif.strip_prefix(b"Exif\0\0").filter(|_| prefixed);
        Orientation::from_exif_chunk(tiff.unwrap_or(exif))
    });
    Ok(ExifRead {
        orientation: orientation.unwrap_or(Orientation::NoTransforms),
        ..none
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

enum WebpExif<'a> {
    None,
    Found(&'a [u8]),
    /// `data` ends inside the chunk.
    CutOff,
}

/// The `EXIF` chunk that image-webp records, read in place. image-webp
/// allocates the size that the chunk declares, up to 4 GiB, before it reads.
/// The scan is image-webp's: the chunks after `VP8X`, up to the end of that
/// chunk plus the RIFF size minus 12, and the first `EXIF` chunk among them.
/// Adapted from `webp_exif` of ai-dynamo/dynamo 046c4ba8e555
/// (`lib/frontend/preprocessor/src/media/decoders/image.rs`).
fn webp_exif(data: &[u8]) -> WebpExif<'_> {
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
        return WebpExif::None;
    }
    let (Some(vp8x_size), Some(riff_size)) = (le32(16), le32(4)) else {
        return WebpExif::None;
    };
    let mut offset = 20 + padded(vp8x_size);
    let end = offset + riff_size.saturating_sub(12);
    while offset < end {
        let Some(size) = le32(offset + 4) else {
            return WebpExif::None;
        };
        if bytes(offset, 4) == Some(b"EXIF".as_slice()) {
            return match bytes(offset + 8, size) {
                Some(exif) => WebpExif::Found(exif),
                None => WebpExif::CutOff,
            };
        }
        offset += 8 + padded(size);
    }
    WebpExif::None
}

#[cfg(test)]
mod tests {
    use super::super::tests::{exif, png_with_profile, with_exif};
    use super::super::{PNG_EXIF_TEXT_LIMIT, dimensions_exif_transposed};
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

    /// The scan ends where image-webp's ends, and a chunk past the input is
    /// told from a missing one.
    #[test]
    fn the_webp_scan_reads_where_image_webp_reads() {
        let stored = webp_with_exif(exif(6, false));
        let chunk = stored.windows(4).position(|w| w == b"EXIF").unwrap();
        assert!(matches!(webp_exif(&stored), WebpExif::Found(found) if found == exif(6, false)));
        // The RIFF size ends the scan just before the EXIF chunk, and VP8X no
        // longer flags EXIF.
        let mut past_riff = stored.clone();
        past_riff[4..8].copy_from_slice(&(chunk as u32 - 18).to_le_bytes());
        past_riff[20] &= !0x08;
        assert!(matches!(webp_exif(&past_riff), WebpExif::None));
        assert_eq!(size(&past_riff, &VLLM_RS), (1, 2));
        let mut oversized = stored.clone();
        oversized[chunk + 4..chunk + 8].copy_from_slice(&(1u32 << 30).to_le_bytes());
        assert!(matches!(webp_exif(&oversized), WebpExif::CutOff));
        // A file that ends in the header of the chunk, and one with no chunk.
        assert!(matches!(webp_exif(&stored[..chunk + 6]), WebpExif::None));
        assert!(matches!(webp_exif(b"RIFF\x04\0\0\0WEBP"), WebpExif::None));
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
                if !format.reading_enabled() {
                    continue;
                }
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
        // dev-dependency), and with its TIFF decoder under
        // `image-extra-formats`.
        assert!(jpeg >= 29 && png >= 88 && webp >= 17, "{jpeg} {png} {webp}");
        assert_eq!(tiff >= 14, ImageFormat::Tiff.reading_enabled());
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
