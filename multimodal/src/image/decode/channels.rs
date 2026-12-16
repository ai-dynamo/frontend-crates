// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Decode to the channels a file stores, for a host that hands the pixels to
//! a worker and lets the worker convert them: gray, gray and alpha, RGB or RGBA.

use super::{
    DEFAULT_DECODE_BUDGET, DecodeLimits, ExifOptions, GifImage, dimensions, exif, format, invalid,
    jpeg_pixels, oriented_dimensions, webp, within_budget,
};
use crate::{MmError, Result};
use image::metadata::Orientation;
use image::{DynamicImage, ImageDecoder, ImageError, ImageFormat, ImageReader};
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
/// name. The variants have the names of `image::ImageFormat`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SourceFormat {
    Jpeg,
    Png,
    WebP,
    Gif,
    Bmp,
    /// This and the formats below decode only with
    /// [`DecodeOptions::other_formats`].
    Tiff,
    Ico,
    Pnm,
    Qoi,
    Dds,
    Hdr,
    OpenExr,
    Farbfeld,
}

impl SourceFormat {
    /// The format, and whether it is past the five that always decode.
    fn of(format: ImageFormat) -> Result<(Self, bool)> {
        Ok(match format {
            ImageFormat::Jpeg => (Self::Jpeg, false),
            ImageFormat::Png => (Self::Png, false),
            ImageFormat::WebP => (Self::WebP, false),
            ImageFormat::Gif => (Self::Gif, false),
            ImageFormat::Bmp => (Self::Bmp, false),
            ImageFormat::Tiff => (Self::Tiff, true),
            ImageFormat::Ico => (Self::Ico, true),
            ImageFormat::Pnm => (Self::Pnm, true),
            ImageFormat::Qoi => (Self::Qoi, true),
            ImageFormat::Dds => (Self::Dds, true),
            ImageFormat::Hdr => (Self::Hdr, true),
            ImageFormat::OpenExr => (Self::OpenExr, true),
            ImageFormat::Farbfeld => (Self::Farbfeld, true),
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
    /// The most bytes of pixel memory that the decode may allocate. `None` is
    /// unbounded. What counts depends on the decoder:
    ///
    /// - PNG and BMP: the budget of `image::ImageReader` (`Limits::max_alloc`):
    ///   the image in the sample depth of the file, so two bytes per sample
    ///   for a 16-bit PNG, and what the PNG reader holds for one row and for
    ///   the chunks before the pixels.
    /// - WebP: the returned buffer, or three RGBA canvases for an animation.
    /// - JPEG: the buffer libjpeg-turbo decodes into, which is the returned
    ///   buffer, or four bytes per pixel for a CMYK or YCCK file. The memory
    ///   that libjpeg-turbo allocates for itself is not counted.
    /// - GIF: the returned buffer. The index buffer of the frame is not counted.
    pub decode_budget: Option<u64>,
    /// The most scans of a JPEG. A progressive JPEG can hold a few bytes per
    /// scan, and each scan costs a pass over the whole image, so a small file
    /// with many scans keeps a decoder busy for a long time. `None` is
    /// unbounded, as in the `decode_rgb` functions.
    pub jpeg_scan_limit: Option<NonZeroU32>,
    /// Turn the image by its EXIF orientation, read as these options say.
    /// `None`, the default, keeps the stored orientation. With `Some`, the
    /// caps of `limits` apply to the turned image.
    pub exif: Option<ExifOptions>,
    /// Decode the formats past JPEG, PNG, WebP, GIF and BMP that the first
    /// bytes of a file can name: TIFF, ICO, PNM, QOI, DDS, Radiance HDR,
    /// OpenEXR and farbfeld. `false`, the default, refuses them as
    /// `Unsupported`.
    ///
    /// They decode through `image::ImageReader`, so a build decodes only the
    /// formats whose `image` decoder it has: the crate feature
    /// `image-extra-formats` turns all of them on, and without it a format
    /// decodes only when another crate of the build turns its `image` feature
    /// on. A format with no decoder in the build is `Unsupported`.
    pub other_formats: bool,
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
            other_formats: false,
        }
    }
}

/// An image in the channels its file stores.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct DecodedImage {
    /// `height * width * pixel_format.channels()` bytes: rows from the top,
    /// pixels from the left, the channels of a pixel together (HWC).
    pub pixels: Vec<u8>,
    /// The height and the width of `pixels`: of the turned image when
    /// [`DecodeOptions::exif`] is set.
    pub height: usize,
    pub width: usize,
    pub pixel_format: PixelFormat,
    pub source_format: SourceFormat,
}

/// Decode encoded image bytes (JPEG, PNG, WebP, GIF, BMP) to 8-bit samples in
/// the channels the file stores, with no alpha compositing, and with no EXIF
/// transpose unless [`DecodeOptions::exif`] asks for one. `Unsupported` for
/// another format, unless [`DecodeOptions::other_formats`] admits it.
///
/// | source | `pixel_format` |
/// | --- | --- |
/// | JPEG | `L8` for a grayscale file, else `Rgb8`; CMYK and YCCK convert to RGB as in [`decode_rgb`](super::decode_rgb) |
/// | PNG | `L8` for gray, `La8` for gray with alpha or with a `tRNS` key, `Rgb8` for RGB or a palette, `Rgba8` for RGBA, or for RGB or a palette with `tRNS` |
/// | BMP | `Rgb8`, or `Rgba8` with an alpha mask |
/// | GIF | `Rgba8` always: the first frame on the canvas of `decode_rgb`, and alpha 0 where a pixel has the transparent index |
/// | WebP | `Rgba8` when libwebp reports alpha, else `Rgb8`; the first frame of an animation |
///
/// PNG samples of 1, 2 and 4 bits scale to 8 bits. A 16-bit PNG narrows as
/// Pillow's `convert("RGB")` does: gray clips at 255 and the other samples
/// keep the high byte. Its `tRNS` key stays as alpha 0 on the pixels whose
/// 16-bit samples equal the key, and 255 on the others.
///
/// The color samples are those of `decode_rgb`: dropping alpha and repeating
/// gray three times gives its bytes. JPEG, WebP and GIF use the decoders of
/// `decode_rgb`. PNG and BMP pixels come from `image::ImageReader::decode`.
///
/// A format that `other_formats` admits also decodes with
/// `image::ImageReader::decode`, to the channel count of its decoder. Its
/// 16-bit samples narrow as those of a PNG do, also where Pillow would not
/// clip (a 16-bit gray TIFF or PNM clips at 255). Float samples (HDR,
/// OpenEXR) convert as the image crate converts them to 8 bits: clamped to
/// 0..=1, times 255, rounded. No Pillow parity is claimed for these formats.
///
/// A file over a cap of `options` is `LimitExceeded`. `Internal` means that
/// the host could not allocate a buffer that is within the caps: the JPEG or
/// WebP pixel buffer, which the crate allocates itself. The input is not at
/// fault, so a server answers it as its own error. The buffers that the
/// `image`, `png` and `gif` crates allocate for PNG, BMP and GIF abort the
/// process when the host is out of memory.
pub fn decode_channels(data: &[u8], options: &DecodeOptions) -> Result<DecodedImage> {
    let format = format(data)?;
    let (source_format, other) = SourceFormat::of(format)?;
    if other && !options.other_formats {
        return Err(MmError::unsupported(format!(
            "{format:?} images decode only with DecodeOptions::other_formats"
        )));
    }
    let budget = options.decode_budget;
    let (stored_height, stored_width, pixel_format) = probe(data, format, budget)?;
    let orientation = match &options.exif {
        Some(options) => exif::complete(exif::read(data, format, options)?, options)?,
        None => Orientation::NoTransforms,
    };
    let (height, width) = oriented_dimensions(stored_height, stored_width, orientation);
    options.limits.check(height, width)?;
    let bytes = (height as u64)
        .saturating_mul(width as u64)
        .saturating_mul(pixel_format.channels() as u64);
    if let Some(limit) = options.max_output_bytes
        && bytes > limit
    {
        return Err(MmError::limit_exceeded(format!(
            "image {width}x{height} decodes to {bytes} bytes, over the output limit of {limit}"
        )));
    }
    let pixels = match format {
        ImageFormat::Jpeg => jpeg_pixels(data, true, budget, options.jpeg_scan_limit)?,
        ImageFormat::Gif => {
            within_budget("gif", bytes, budget)?;
            GifImage::new(data)?.decode_rgba()?
        }
        ImageFormat::WebP => {
            webp::decode_within(data, stored_height, stored_width, true, budget)?.into_bytes()
        }
        format => {
            let image = image_reader(data, format, budget)
                .decode()
                .map_err(image_error("image decode failed"))?;
            let (pixels, decoded) = narrow(image, png_is_gray(data, format))?;
            if decoded != pixel_format {
                return Err(MmError::internal(
                    "image decode: the header and the pixels disagree on the channels",
                ));
            }
            pixels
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

/// `(height, width, channels)` from the header, before any pixel is decoded.
fn probe(
    data: &[u8],
    format: ImageFormat,
    budget: Option<u64>,
) -> Result<(usize, usize, PixelFormat)> {
    Ok(match format {
        ImageFormat::Jpeg => {
            let header = turbojpeg::read_header(data).map_err(invalid("jpeg probe failed"))?;
            let pixel_format = match header.colorspace {
                turbojpeg::Colorspace::Gray => PixelFormat::L8,
                _ => PixelFormat::Rgb8,
            };
            (header.height, header.width, pixel_format)
        }
        ImageFormat::Gif => {
            let (height, width) = GifImage::new(data)?.dimensions();
            (height, width, PixelFormat::Rgba8)
        }
        ImageFormat::WebP => {
            let (height, width) = dimensions(data)?;
            let pixel_format = match webp::has_alpha(data)? {
                true => PixelFormat::Rgba8,
                false => PixelFormat::Rgb8,
            };
            (height, width, pixel_format)
        }
        format => {
            let decoder = image_reader(data, format, budget)
                .into_decoder()
                .map_err(image_error("image probe failed"))?;
            let (width, height) = decoder.dimensions();
            let pixel_format = PixelFormat::of_channels(decoder.color_type().channel_count())?;
            (height as usize, width as usize, pixel_format)
        }
    })
}

/// A PNG of color type 0. With a `tRNS` key, the image crate decodes it to
/// gray and alpha.
fn png_is_gray(data: &[u8], format: ImageFormat) -> bool {
    format == ImageFormat::Png && data.get(25) == Some(&0)
}

/// 8-bit samples in the channels of `image`. Gray of a 16-bit image clips at
/// 255, and so does the gray of a gray PNG with a `tRNS` key (`png_gray`);
/// every other 16-bit sample keeps its high byte.
fn narrow(image: DynamicImage, png_gray: bool) -> Result<(Vec<u8>, PixelFormat)> {
    let clip = |sample: &u16| (*sample).min(255) as u8;
    let high = |sample: &u16| (*sample >> 8) as u8;
    Ok(match image {
        DynamicImage::ImageLuma16(wide) => (wide.iter().map(clip).collect(), PixelFormat::L8),
        DynamicImage::ImageLumaA16(wide) if png_gray => {
            let pixels = wide.chunks_exact(2);
            let pixels = pixels.flat_map(|pixel| [clip(&pixel[0]), high(&pixel[1])]);
            (pixels.collect(), PixelFormat::La8)
        }
        DynamicImage::ImageLumaA16(wide) => (wide.iter().map(high).collect(), PixelFormat::La8),
        DynamicImage::ImageRgb16(wide) => (wide.iter().map(high).collect(), PixelFormat::Rgb8),
        DynamicImage::ImageRgba16(wide) => (wide.iter().map(high).collect(), PixelFormat::Rgba8),
        image => match PixelFormat::of_channels(image.color().channel_count())? {
            PixelFormat::L8 => (image.into_luma8().into_raw(), PixelFormat::L8),
            PixelFormat::La8 => (image.into_luma_alpha8().into_raw(), PixelFormat::La8),
            PixelFormat::Rgb8 => (image.into_rgb8().into_raw(), PixelFormat::Rgb8),
            PixelFormat::Rgba8 => (image.into_rgba8().into_raw(), PixelFormat::Rgba8),
        },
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

    /// Dynamo's `narrow_sixteen_bit` at ai-dynamo/dynamo 046c4ba8e555
    /// (`lib/frontend/preprocessor/src/media/decoders/image/backends/image_reader.rs`),
    /// with this crate's `PixelFormat` in place of Dynamo's.
    fn narrow_sixteen_bit(image: &DynamicImage, bytes: &[u8]) -> Option<(Vec<u8>, PixelFormat)> {
        const PNG_COLOUR_TYPE_GREYSCALE: u8 = 0;
        const SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";
        let png_colour_type = |bytes: &[u8]| {
            (bytes.starts_with(SIGNATURE) && bytes.get(12..16) == Some(b"IHDR".as_slice()))
                .then(|| bytes.get(25).copied())
                .flatten()
        };
        let clip = |sample: &u16| (*sample).min(255) as u8;
        let high_byte = |sample: &u16| (*sample >> 8) as u8;
        Some(match image {
            DynamicImage::ImageLuma16(wide) => (wide.iter().map(clip).collect(), PixelFormat::L8),
            DynamicImage::ImageLumaA16(wide)
                if png_colour_type(bytes) == Some(PNG_COLOUR_TYPE_GREYSCALE) =>
            {
                let pixels = wide
                    .chunks_exact(2)
                    .flat_map(|pixel| [clip(&pixel[0]), high_byte(&pixel[1])])
                    .collect();
                (pixels, PixelFormat::La8)
            }
            DynamicImage::ImageLumaA16(wide) => {
                (wide.iter().map(high_byte).collect(), PixelFormat::La8)
            }
            DynamicImage::ImageRgb16(wide) => {
                (wide.iter().map(high_byte).collect(), PixelFormat::Rgb8)
            }
            DynamicImage::ImageRgba16(wide) => {
                (wide.iter().map(high_byte).collect(), PixelFormat::Rgba8)
            }
            _ => return None,
        })
    }

    /// Dynamo's `ImageReaderBackend::try_decode` in the same file, restated
    /// call for call with Dynamo's default `max_alloc` of 128 MiB and no size
    /// limit: `ImageReader::decode`, `narrow_sixteen_bit`, the channel count,
    /// then the output check of `DecodedImage::new`.
    fn dynamo_image_reader(data: &[u8], format: ImageFormat) -> Option<(Vec<u8>, PixelFormat)> {
        let mut reader = ImageReader::with_format(Cursor::new(data), format);
        let mut limits = image::Limits::no_limits();
        limits.max_alloc = Some(DYNAMO_MAX_ALLOC);
        reader.limits(limits);
        let image = reader.decode().ok()?;
        let channels = image.color().channel_count();
        let (pixels, pixel_format) = match narrow_sixteen_bit(&image, data) {
            Some(narrowed) => narrowed,
            None => match channels {
                1 => (image.into_luma8().into_raw(), PixelFormat::L8),
                2 => (image.into_luma_alpha8().into_raw(), PixelFormat::La8),
                3 => (image.into_rgb8().into_raw(), PixelFormat::Rgb8),
                4 => (image.into_rgba8().into_raw(), PixelFormat::Rgba8),
                _ => return None,
            },
        };
        (pixels.len() as u64 <= DYNAMO_MAX_ALLOC).then_some((pixels, pixel_format))
    }

    /// `DEFAULT_IMAGE_MAX_ALLOC` of Dynamo's `ImageDecoderLimits`.
    const DYNAMO_MAX_ALLOC: u64 = 128 * 1024 * 1024;

    /// The options that give Dynamo's limits: its `max_alloc` is both the
    /// cap on the output and the budget of the image crate.
    fn dynamo_options() -> DecodeOptions {
        options(Some(DYNAMO_MAX_ALLOC), Some(DYNAMO_MAX_ALLOC))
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

    /// PNG and BMP go through the decoder that Dynamo's frontend uses, so the
    /// bytes and the channels are Dynamo's on every corpus file.
    #[test]
    fn png_and_bmp_are_byte_identical_to_dynamos_image_reader() {
        let (mut compared, mut refused) = (0, Vec::new());
        for (name, data) in corpus() {
            let Ok(format @ (ImageFormat::Png | ImageFormat::Bmp)) = image::guess_format(&data)
            else {
                continue;
            };
            let expected = dynamo_image_reader(&data, format);
            let actual = decode_channels(&data, &dynamo_options()).ok();
            assert_eq!(actual.is_some(), expected.is_some(), "{name}");
            let (Some(actual), Some((pixels, pixel_format))) = (actual, expected) else {
                refused.push(name);
                continue;
            };
            assert_eq!(actual.pixel_format, pixel_format, "{name}");
            assert!(actual.pixels == pixels, "{name}: other bytes than Dynamo");
            compared += 1;
        }
        // 46 PNG and 9 BMP files.
        assert_eq!(compared, 55);
        assert_eq!(refused, REFUSED);
    }

    /// The color samples are those of `decode_rgb`, which the decode table
    /// compares with Pillow, on every corpus file of the five formats.
    #[test]
    fn the_color_samples_are_those_of_decode_rgb() {
        let (mut compared, mut refused) = (0, Vec::new());
        for (name, data) in corpus() {
            let five = image::guess_format(&data).is_ok_and(|format| format != ImageFormat::Tiff);
            if !five {
                continue;
            }
            let expected = decode_rgb(&data, &DecodeLimits::default()).ok();
            let actual = decode(&data).ok();
            assert_eq!(actual.is_some(), expected.is_some(), "{name}");
            let (Some(actual), Some((pixels, height, width))) = (actual, expected) else {
                refused.push(name);
                continue;
            };
            assert_eq!((actual.height, actual.width), (height, width), "{name}");
            assert!(
                rgb(&actual) == pixels,
                "{name}: other colors than decode_rgb"
            );
            compared += 1;
        }
        // Every corpus file but `garbage.bin`, the TIFF and the refused three.
        assert_eq!(compared, 77);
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
            ("la16_40x30.png", Png, La8, (30, 40)),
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
            ("rgbx_56x40.bmp", Bmp, Rgb8, (40, 56)),
            ("rgba_bitfields_56x56.bmp", Bmp, Rgba8, (56, 56)),
            ("animated_48x40.gif", Gif, Rgba8, (40, 48)),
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

    /// The 16-bit PNG files of Dynamo's decoder tests, and the bytes those
    /// tests expect (`test_sixteen_bit_png_matches_pillow_rgb` gives Pillow's
    /// RGB, `test_sixteen_bit_grey_png_keeps_trns_key_as_alpha` the channels).
    #[test]
    fn sixteen_bit_png_narrows_as_dynamo_does() {
        use PixelFormat::{L8, La8, Rgb8, Rgba8};
        // The file, its channels, its bytes, and Pillow's `convert("RGB")`.
        type Case = (&'static [u8], PixelFormat, &'static [u8], &'static [u8]);
        let cases: [Case; 6] = [
            // Samples 0, 255, 256, 30000, 65535.
            (
                include_bytes!("../../../tests/fixtures/decode/dynamo_png16_gray.png"),
                L8,
                &[0, 255, 255, 255, 255],
                &[
                    0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
                ],
            ),
            // Samples 30000, 200, 65535 and a key of 200.
            (
                include_bytes!("../../../tests/fixtures/decode/dynamo_png16_gray_trns.png"),
                La8,
                &[255, 255, 200, 0, 255, 255],
                &[255, 255, 255, 200, 200, 200, 255, 255, 255],
            ),
            // Gray and alpha (30000, 0), (200, 65535), (256, 32768).
            (
                include_bytes!("../../../tests/fixtures/decode/dynamo_png16_gray_alpha.png"),
                La8,
                &[117, 0, 0, 255, 1, 128],
                &[117, 117, 117, 0, 0, 0, 1, 1, 1],
            ),
            // (511, 65280, 255), (60000, 32767, 128).
            (
                include_bytes!("../../../tests/fixtures/decode/dynamo_png16_rgb.png"),
                Rgb8,
                &[1, 255, 0, 234, 127, 0],
                &[1, 255, 0, 234, 127, 0],
            ),
            // The same colors with alpha 32768 and 65535.
            (
                include_bytes!("../../../tests/fixtures/decode/dynamo_png16_rgba.png"),
                Rgba8,
                &[1, 255, 0, 128, 234, 127, 0, 255],
                &[1, 255, 0, 234, 127, 0],
            ),
            // Samples 100, 0 and a key of 0.
            (
                include_bytes!("../../../tests/fixtures/decode/dynamo_png16_gray_trns_key0.png"),
                La8,
                &[100, 255, 0, 0],
                &[100, 100, 100, 0, 0, 0],
            ),
        ];
        for (png, pixel_format, pixels, pillow_rgb) in cases {
            let image = decode(png).unwrap();
            assert_eq!(image.source_format, SourceFormat::Png);
            assert_eq!(image.pixel_format, pixel_format);
            assert_eq!(image.pixels, pixels);
            assert_eq!(rgb(&image), pillow_rgb);
        }
    }

    /// The key is a whole 16-bit sample. Pillow, and so the crate's alpha
    /// compositing decodes, compare its low byte with the 8-bit pixel.
    #[test]
    fn a_sixteen_bit_key_matches_whole_samples() {
        let mut png = Vec::new();
        let mut encoder = png::Encoder::new(&mut png, 2, 1);
        encoder.set_color(png::ColorType::Grayscale);
        encoder.set_depth(png::BitDepth::Sixteen);
        // The key is 300, and its low byte is 44.
        encoder.set_trns(vec![1, 44]);
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(&[0, 44, 1, 44]).unwrap();
        writer.finish().unwrap();
        let image = decode(&png).unwrap();
        assert_eq!(image.pixel_format, PixelFormat::La8);
        assert_eq!(image.pixels, [44, 255, 255, 0]);
        let pillow = super::super::decode_native(&png, &DecodeLimits::default()).unwrap();
        assert_eq!(pillow.pixels, [44, 44, 44, 0, 255, 255, 255, 255]);
    }

    /// Dynamo's JPEG fixture (`pil_parity_17x11.jpg`, baseline 4:2:0) and the
    /// Pillow RGB that its libjpeg-turbo test expects.
    #[test]
    fn baseline_jpeg_gives_the_bytes_dynamos_test_expects() {
        let jpeg = include_bytes!("../../../tests/fixtures/decode/dynamo_pil_parity_17x11.jpg");
        let expected = include_bytes!("../../../tests/fixtures/decode/dynamo_pil_parity_17x11.rgb");
        let image = decode(jpeg).unwrap();
        assert_eq!(
            (image.height, image.width, image.pixel_format),
            (11, 17, PixelFormat::Rgb8)
        );
        assert_eq!(image.source_format, SourceFormat::Jpeg);
        assert_eq!(image.pixels, expected);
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

    /// The canvas, the fill and the transparent index of `decode_rgb`'s GIF
    /// rule, with the alpha that `decode_rgb` drops.
    #[test]
    fn gif_is_rgba_on_the_first_frame_canvas() {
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

        // No transparent index: the fill is index 0, opaque.
        let gif = include_bytes!("../../../tests/fixtures/decode/pillow_offset_8x8.gif");
        let image = decode(gif).unwrap();
        assert_eq!(image.pixel_format, PixelFormat::Rgba8);
        assert_eq!(&image.pixels[..4], [200, 100, 50, 255]);
        assert!(image.pixels.chunks_exact(4).all(|pixel| pixel[3] == 255));

        // The frame extends past a 1x1 screen: the canvas grows to hold it.
        let gif = include_bytes!("../../../tests/fixtures/decode/pillow_expanded_6x6.gif");
        let image = decode(gif).unwrap();
        assert_eq!((image.height, image.width), (6, 6));
    }

    /// GIF and WebP do not go through the decoders of Dynamo's frontend (the
    /// image crate's GIF reader and image-webp). Measured on the corpus and on
    /// the offset GIF fixtures: the files where the bytes or the channels differ.
    #[test]
    fn gif_and_webp_measured_against_dynamos_image_reader() {
        let mut files = corpus();
        for name in [
            "pillow_offset_8x8.gif",
            "pillow_transparent_offset_8x8.gif",
            "pillow_local_offset_8x8.gif",
            "pillow_expanded_6x6.gif",
        ] {
            let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/decode");
            files.push((name.to_owned(), std::fs::read(fixtures.join(name)).unwrap()));
        }
        let (mut compared, mut different) = (0, Vec::new());
        for (name, data) in files {
            let Ok(format @ (ImageFormat::Gif | ImageFormat::WebP)) = image::guess_format(&data)
            else {
                continue;
            };
            let (pixels, pixel_format) = dynamo_image_reader(&data, format).unwrap();
            let actual = decode_channels(&data, &dynamo_options()).unwrap();
            compared += 1;
            if (actual.pixel_format, &actual.pixels) != (pixel_format, &pixels) {
                different.push(name);
            }
        }
        assert_eq!(compared, 18);
        assert_eq!(
            different,
            [
                // Other bytes by at most 1: the first frame of an animation
                // with alpha, and of a lossless one.
                "animated_alpha_blend_48x40.webp",
                "animated_lossless_blend_48x40.webp",
                // Other bytes by at most 7: a VP8 loop-filter level below 0.
                "libvpx_filter_below0_96x80.webp",
                // RGBA here and RGB there: an ALPH chunk that VP8X does not flag.
                "vp8x_unflagged_alpha_60x40.webp",
                // A first frame smaller than the screen: the fill around it.
                "pillow_offset_8x8.gif",
                "pillow_transparent_offset_8x8.gif",
                "pillow_local_offset_8x8.gif",
                // A first frame larger than the screen: 6x6 here, 1x1 there.
                "pillow_expanded_6x6.gif",
            ]
        );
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
    fn the_defaults_are_dynamos_output_cap_and_the_image_crates_budget() {
        let options = DecodeOptions::default();
        assert_eq!(options.max_output_bytes, Some(DYNAMO_MAX_ALLOC));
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
            // Four bytes per pixel, which convert to three.
            ("cmyk_80x64.jpg", 64 * 80 * 4),
            ("transparent_56x56.gif", 56 * 56 * 4),
            ("lossy_90x70.webp", 70 * 90 * 3),
            // An animation: three RGBA canvases for an RGB output.
            ("animated_48x40.webp", 40 * 48 * 4 * 3),
            ("rgb_50x40.bmp", 40 * 50 * 3),
            ("rgba_80x60.png", 60 * 80 * 4),
            // 16-bit samples: twice the bytes that come back.
            ("gray16_40x30.png", 30 * 40 * 2),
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

    /// The case of Dynamo's `test_exif_orientation_is_applied_only_when_enabled`:
    /// a 3x2 image with one red pixel at the top left and orientation 6.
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
            for sources in [ExifSources::Pillow, ExifSources::ImageCrate] {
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
        for sources in [ExifSources::Pillow, ExifSources::ImageCrate] {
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
            let image = decode_channels(&png, &with_exif(ExifSources::ImageCrate, true)).unwrap();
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
        let image_crate = decode_channels(png, &with_exif(ExifSources::ImageCrate, false));
        assert_eq!(image_crate.unwrap(), stored);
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
            ..with_exif(ExifSources::ImageCrate, true)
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

    /// `image` in `format`, when the build has the image crate's encoder.
    fn encoded(image: DynamicImage, format: ImageFormat) -> Option<Vec<u8>> {
        let mut bytes = Cursor::new(Vec::new());
        image.write_to(&mut bytes, format).ok()?;
        Some(bytes.into_inner())
    }

    fn other_formats() -> DecodeOptions {
        DecodeOptions {
            other_formats: true,
            ..dynamo_options()
        }
    }

    /// A format past the five is refused without the option. With it, the
    /// format decodes when the build has its image crate decoder (the
    /// `image-extra-formats` feature), to the bytes of Dynamo's image reader;
    /// without the decoder it is `Unsupported`.
    #[test]
    fn other_formats_decode_with_the_option_and_a_decoder() {
        use ImageFormat::{Farbfeld, Hdr, Ico, Pnm, Qoi, Tiff};
        use PixelFormat::{L8, Rgb8, Rgba8};
        let rgba = image::RgbaImage::from_raw(2, 1, vec![1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let float = vec![0.0, 0.5, 1.0, 2.0, 0.25, 1.0];
        let float = image::Rgb32FImage::from_raw(2, 1, float).unwrap();
        let cases = [
            (
                Tiff,
                SourceFormat::Tiff,
                Some(tiff_gray_2x1(1)),
                L8,
                vec![10, 20],
            ),
            // 16-bit gray clips at 255, as in a PNG.
            (
                Pnm,
                SourceFormat::Pnm,
                Some(b"P5\n2 1\n65535\n\x00\xc8\x12\x34".to_vec()),
                L8,
                vec![200, 255],
            ),
            // Other 16-bit samples keep the high byte.
            (
                Pnm,
                SourceFormat::Pnm,
                Some(b"P6\n1 1\n65535\n\x12\x34\xab\xcd\x00\xff".to_vec()),
                Rgb8,
                vec![0x12, 0xab, 0x00],
            ),
            (
                Farbfeld,
                SourceFormat::Farbfeld,
                Some(b"farbfeld\0\0\0\x01\0\0\0\x01\x12\x34\xab\xcd\x00\xff\x80\x00".to_vec()),
                Rgba8,
                vec![0x12, 0xab, 0x00, 0x80],
            ),
            (
                Qoi,
                SourceFormat::Qoi,
                encoded(rgba.clone().into(), Qoi),
                Rgba8,
                rgba.to_vec(),
            ),
            (
                Ico,
                SourceFormat::Ico,
                encoded(rgba.clone().into(), Ico),
                Rgba8,
                rgba.to_vec(),
            ),
            // Float samples: clamped to 0..=1, times 255, rounded.
            (
                Hdr,
                SourceFormat::Hdr,
                encoded(float.into(), Hdr),
                Rgb8,
                vec![0, 128, 255, 255, 64, 255],
            ),
        ];
        let mut decoded = 0;
        for (format, source_format, data, pixel_format, pixels) in cases {
            let Some(data) = data else {
                assert!(!format.reading_enabled(), "{format:?}");
                continue;
            };
            assert_eq!(image::guess_format(&data).unwrap(), format);
            assert!(matches!(
                decode_channels(&data, &dynamo_options()),
                Err(MmError::Unsupported { message, .. }) if message.contains("other_formats")
            ));
            let image = decode_channels(&data, &other_formats());
            if !format.reading_enabled() {
                assert!(
                    matches!(image, Err(MmError::Unsupported { .. })),
                    "{format:?}"
                );
                continue;
            }
            let image = image.unwrap();
            assert_eq!(image.source_format, source_format);
            assert_eq!(image.pixel_format, pixel_format, "{format:?}");
            assert_eq!(image.pixels, pixels, "{format:?}");
            assert_eq!(
                dynamo_image_reader(&data, format),
                Some((pixels, pixel_format)),
                "{format:?}"
            );
            decoded += 1;
        }
        let built = [Tiff, Pnm, Farbfeld, Qoi, Ico, Hdr].map(|format| format.reading_enabled());
        match built {
            [false, false, false, false, false, false] => assert_eq!(decoded, 0),
            [true, true, true, true, true, true] => assert_eq!(decoded, 7),
            // Another crate of the build turned on a part of the decoders.
            _ => {}
        }
        if cfg!(feature = "image-extra-formats") {
            assert_eq!(decoded, 7);
        }
        // AVIF is a format that the first bytes name and no option admits.
        let avif = b"\0\0\0\x20ftypavif\0\0\0\0";
        assert_eq!(image::guess_format(avif).unwrap(), ImageFormat::Avif);
        assert!(matches!(
            decode_channels(avif, &other_formats()),
            Err(MmError::Unsupported { message, .. }) if message == "Avif images are not decoded"
        ));
    }

    /// The corpus TIFF: the caps hold for another format too, and its bytes
    /// are those of Dynamo's image reader and of `decode_rgb`.
    #[test]
    fn another_format_obeys_the_caps() {
        let tiff = corpus_image("rgb_32x24.tiff");
        if !ImageFormat::Tiff.reading_enabled() {
            assert!(matches!(
                decode_channels(&tiff, &other_formats()),
                Err(MmError::Unsupported { .. })
            ));
            return;
        }
        let image = decode_channels(&tiff, &other_formats()).unwrap();
        assert_eq!((image.height, image.width), (24, 32));
        assert_eq!(image.source_format, SourceFormat::Tiff);
        let reference = dynamo_image_reader(&tiff, ImageFormat::Tiff).unwrap();
        assert_eq!((image.pixels.clone(), image.pixel_format), reference);
        let (rgb, _, _) = decode_rgb(&tiff, &DecodeLimits::default()).unwrap();
        assert_eq!(image.pixels, rgb);
        for (max_output_bytes, decode_budget) in [(Some(24 * 32 * 3 - 1), None), (None, Some(100))]
        {
            let options = DecodeOptions {
                max_output_bytes,
                decode_budget,
                ..other_formats()
            };
            assert!(matches!(
                decode_channels(&tiff, &options),
                Err(MmError::LimitExceeded { .. })
            ));
        }
    }

    /// The Orientation tag of a TIFF turns it under the image crate's sources
    /// and not under Pillow's, which name no source for another format.
    #[test]
    fn a_tiff_turns_by_its_orientation_tag() {
        if !ImageFormat::Tiff.reading_enabled() {
            return;
        }
        let turn = |sources| DecodeOptions {
            other_formats: true,
            ..with_exif(sources, false)
        };
        let half_turn = tiff_gray_2x1(3);
        let image = decode_channels(&half_turn, &turn(ExifSources::ImageCrate)).unwrap();
        assert_eq!((image.height, image.width), (1, 2));
        assert_eq!(image.pixels, [20, 10]);
        let image = decode_channels(&half_turn, &turn(ExifSources::Pillow)).unwrap();
        assert_eq!(image.pixels, [10, 20]);
        let on_its_side = tiff_gray_2x1(6);
        let image = decode_channels(&on_its_side, &turn(ExifSources::ImageCrate)).unwrap();
        assert_eq!((image.height, image.width), (2, 1));
        assert_eq!(image.pixels, [10, 20]);
        let size = |sources| {
            let options = turn(sources).exif.unwrap();
            let size = super::super::dimensions_exif_transposed_with(&on_its_side, &options);
            let size = size.unwrap();
            (size.height, size.width)
        };
        assert_eq!(size(ExifSources::ImageCrate), (2, 1));
        assert_eq!(size(ExifSources::Pillow), (1, 2));
        assert_eq!(
            super::super::dimensions_exif_transposed(&on_its_side).unwrap(),
            (1, 2)
        );
    }

    #[test]
    fn other_formats_and_broken_files_are_refused() {
        let tiff = corpus_image("rgb_32x24.tiff");
        assert!(matches!(decode(&tiff), Err(MmError::Unsupported { .. })));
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
