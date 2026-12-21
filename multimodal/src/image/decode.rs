// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod host;
mod native;
mod smart;
mod tga;
mod transparency;
mod webp;

pub(crate) use native::decode_native;
pub use smart::decode_rgb_smart;
pub use transparency::decode_rgb_on_white;

use crate::{MmError, Result};
use image::metadata::Orientation;
use image::{ImageDecoder, ImageFormat};

/// Header-checked limits enforced before pixel decoding. `None` means unbounded.
#[derive(Clone, Copy, Debug, Default)]
pub struct DecodeLimits {
    pub max_width: Option<usize>,
    pub max_height: Option<usize>,
    pub max_pixels: Option<usize>,
}

impl DecodeLimits {
    fn check(&self, h: usize, w: usize) -> Result<()> {
        let over = |cap: Option<usize>, value: usize| cap.is_some_and(|cap| value > cap);
        if over(self.max_width, w)
            || over(self.max_height, h)
            || over(self.max_pixels, h.saturating_mul(w))
        {
            return Err(MmError::limit_exceeded(format!(
                "image {w}x{h} exceeds decode limits {self:?}"
            )));
        }
        Ok(())
    }
}

/// Decode JPEG, PNG, WebP, GIF, BMP, TIFF, ICO, PNM and TGA to
/// `(HWC u8 RGB, height, width)`. JPEG 2000 and PCX use the serving
/// image's codec tools. Reject images whose dimensions exceed `limits`.
///
/// JPEG goes through libjpeg-turbo, Pillow's own backend, with its default
/// accurate IDCT and fancy upsampling, and WebP through libwebp, Pillow's
/// own decoder. A 16-bit PNG gives the pixels of Pillow's `convert("RGB")`:
/// gray clips at 255 and the other color types keep the high byte. Other
/// samples deeper than 8 bits are refused except for TIFF and the host
/// decoder formats. A TIFF is oriented, as Pillow applies its orientation
/// tag when it loads the pixels.
pub fn decode_rgb(data: &[u8], limits: &DecodeLimits) -> Result<(Vec<u8>, usize, usize)> {
    if matches!(format(data), Ok(ImageFormat::Tiff)) {
        return decode_rgb_exif_transposed(data, limits);
    }
    let (h, w) = stored_dimensions(data)?;
    limits.check(h, w)?;
    let rgb = decode_rgb_pixels(data, h, w)?;
    Ok((rgb, h, w))
}

fn decode_rgb_pixels(data: &[u8], h: usize, w: usize) -> Result<Vec<u8>> {
    if let Some(format) = host::Format::sniff_extra(data) {
        return format.decode_rgb(data, h, w);
    }
    let inner = &*ico_entry(data)?;
    Ok(match format(inner)? {
        ImageFormat::Jpeg => decode_jpeg(data)?,
        ImageFormat::Gif => GifImage::new(data)?.decode_rgb()?,
        ImageFormat::WebP => webp::decode(data, h, w, false)?.into_rgb8().into_raw(),
        fmt => decode_8bit(
            inner,
            image::ImageReader::with_format(std::io::Cursor::new(inner), fmt),
        )?
        .into_rgb8()
        .into_raw(),
    })
}

/// `reader` reads `data`, which a 16-bit PNG reads again for its header.
fn decode_8bit(
    data: &[u8],
    reader: image::ImageReader<std::io::Cursor<&[u8]>>,
) -> Result<image::DynamicImage> {
    use image::ColorType;
    let format = reader.format();
    // `decode` reserves the output buffer against the reader's allocation
    // budget; calling `DynamicImage::from_decoder` directly skips that guard.
    let image = reader.decode().map_err(invalid("image decode failed"))?;
    match image.color() {
        ColorType::L8 | ColorType::La8 | ColorType::Rgb8 | ColorType::Rgba8 => Ok(image),
        ColorType::L16 | ColorType::La16 | ColorType::Rgb16 | ColorType::Rgba16
            if format == Some(ImageFormat::Png) =>
        {
            png16_to_8(data, &image)
        }
        ColorType::L16 if format == Some(ImageFormat::Tiff) => {
            let gray = image.into_luma16();
            let narrowed = image::ImageBuffer::from_fn(gray.width(), gray.height(), |x, y| {
                image::Luma([gray.get_pixel(x, y).0[0].min(255) as u8])
            });
            Ok(image::DynamicImage::ImageLuma8(narrowed))
        }
        // Pillow keeps the high byte of 16-bit TIFF samples; into_rgba8 rounds.
        ColorType::Rgb16 | ColorType::Rgba16 if format == Some(ImageFormat::Tiff) => {
            let rgba = image.into_rgba16();
            let narrowed = image::ImageBuffer::from_fn(rgba.width(), rgba.height(), |x, y| {
                image::Rgba(rgba.get_pixel(x, y).0.map(|v| (v >> 8) as u8))
            });
            Ok(image::DynamicImage::ImageRgba8(narrowed))
        }
        color => Err(MmError::invalid_input(format!(
            "image decode: unsupported color {color:?}"
        ))),
    }
}

/// Pillow opens 16-bit gray as mode `I;16` and the other 16-bit PNG color
/// types as 8-bit RGB or RGBA.
fn png16_to_8(data: &[u8], image: &image::DynamicImage) -> Result<image::DynamicImage> {
    use image::{ColorType, DynamicImage, ImageBuffer};
    let mut decoder = png::Decoder::new(std::io::Cursor::new(data));
    decoder.set_ignore_iccp_chunk(true);
    let reader = decoder.read_info().map_err(invalid("png probe failed"))?;
    let info = reader.info();
    let narrow: fn(u16) -> u8 = match info.color_type {
        png::ColorType::Grayscale => |v| v.min(255) as u8,
        _ => |v| (v >> 8) as u8,
    };
    let samples = image
        .as_flat_samples_u16()
        .map_or(&[][..], |flat| flat.samples);
    let mut pixels: Vec<u8> = samples.iter().map(|&v| narrow(v)).collect();
    // `image` turns tRNS into alpha by the 16-bit sample; Pillow compares the
    // low byte of each tRNS sample with the 8-bit pixel.
    if let Some(trns) = info.trns.as_deref() {
        let colors = info.color_type.samples();
        let key: Vec<u8> = trns.chunks_exact(2).take(colors).map(|s| s[1]).collect();
        for pixel in pixels.chunks_exact_mut(colors + 1) {
            pixel[colors] = if pixel[..colors] == key[..] { 0 } else { 255 };
        }
    }
    let (w, h) = (image.width(), image.height());
    let narrowed = match image.color() {
        ColorType::L16 => ImageBuffer::from_raw(w, h, pixels).map(DynamicImage::ImageLuma8),
        ColorType::La16 => ImageBuffer::from_raw(w, h, pixels).map(DynamicImage::ImageLumaA8),
        ColorType::Rgb16 => ImageBuffer::from_raw(w, h, pixels).map(DynamicImage::ImageRgb8),
        _ => ImageBuffer::from_raw(w, h, pixels).map(DynamicImage::ImageRgba8),
    };
    narrowed.ok_or_else(|| MmError::internal("png: 16-bit samples disagree with the image size"))
}

/// Like [`decode_rgb`], but apply the EXIF orientation used by
/// `PIL.ImageOps.exif_transpose(Image.open(...)).convert("RGB")`.
///
/// Limits apply to transposed dimensions before pixel decoding. Pair with
/// [`dimensions_exif_transposed`] for token accounting. XMP-only orientation
/// is not supported.
pub fn decode_rgb_exif_transposed(
    data: &[u8],
    limits: &DecodeLimits,
) -> Result<(Vec<u8>, usize, usize)> {
    let (h, w) = stored_dimensions(data)?;
    let orientation = exif_orientation(data)?;
    let (out_h, out_w) = oriented_dimensions(h, w, orientation);
    limits.check(out_h, out_w)?;
    let rgb = decode_rgb_pixels(data, h, w)?;
    if orientation == Orientation::NoTransforms {
        return Ok((rgb, h, w));
    }
    let rgb = image::RgbImage::from_raw(w as u32, h as u32, rgb)
        .ok_or_else(|| MmError::invalid_input("image dimensions disagree with RGB buffer"))?;
    let mut img = image::DynamicImage::ImageRgb8(rgb);
    img.apply_orientation(orientation);
    Ok((img.into_rgb8().into_raw(), out_h, out_w))
}

/// Metadata-only dimensions after EXIF orientation, without decoding pixels.
///
/// Supports JPEG, PNG and WebP EXIF, including PNG tEXt/zTXt raw profiles.
/// PNG metadata may follow IDAT; compressed pixels are skipped. Legacy profile
/// text is capped at 1 MiB. Missing/malformed TIFF orientation tags are ignored;
/// container errors propagate. XMP-only orientation is not supported.
/// Encoded bytes remain unchanged.
pub fn dimensions_exif_transposed(data: &[u8]) -> Result<(usize, usize)> {
    let (h, w) = stored_dimensions(data)?;
    Ok(oriented_dimensions(h, w, exif_orientation(data)?))
}

fn oriented_dimensions(h: usize, w: usize, orientation: Orientation) -> (usize, usize) {
    match orientation {
        Orientation::Rotate90
        | Orientation::Rotate270
        | Orientation::Rotate90FlipH
        | Orientation::Rotate270FlipH => (w, h),
        _ => (h, w),
    }
}

fn exif_orientation(data: &[u8]) -> Result<Orientation> {
    if host::Format::sniff_extra(data).is_some() {
        return Ok(Orientation::NoTransforms);
    }
    let exif = match format(data)? {
        // Read APP1 without linking a second JPEG pixel decoder.
        ImageFormat::Jpeg => {
            return Ok(jpeg_exif(data)
                .and_then(Orientation::from_exif_chunk)
                .unwrap_or(Orientation::NoTransforms));
        }
        ImageFormat::Png => png_exif(data)?,
        fmt @ ImageFormat::WebP => {
            let mut reader = image::ImageReader::new(std::io::Cursor::new(data));
            reader.set_format(fmt);
            reader
                .into_decoder()
                .map_err(invalid("image metadata probe failed"))?
                .exif_metadata()
                .map_err(invalid("image EXIF probe failed"))?
        }
        ImageFormat::Tiff => {
            let reader =
                image::ImageReader::with_format(std::io::Cursor::new(data), ImageFormat::Tiff);
            return reader
                .into_decoder()
                .map_err(invalid("TIFF metadata probe failed"))?
                .orientation()
                .map_err(invalid("TIFF orientation probe failed"));
        }
        // GIF uses its first-frame canvas dimensions and has no EXIF.
        _ => None,
    };
    Ok(exif
        .as_deref()
        .and_then(|bytes| {
            // Pillow accepts both TIFF-only and JPEG-style EXIF WebP chunks.
            Orientation::from_exif_chunk(bytes.strip_prefix(b"Exif\0\0").unwrap_or(bytes))
        })
        .unwrap_or(Orientation::NoTransforms))
}

const PNG_EXIF_TEXT_LIMIT: usize = 1024 * 1024;
const PNG_EXIF_KEYWORD: &str = "Raw profile type exif";

fn png_exif(data: &[u8]) -> Result<Option<Vec<u8>>> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(data));
    decoder.set_ignore_iccp_chunk(true);
    let mut reader = decoder
        .read_info()
        .map_err(invalid("png metadata probe failed"))?;
    if let Some(exif) = &reader.info().exif_metadata {
        return Ok(Some(exif.to_vec()));
    }
    // Scan trailing metadata without inflating pixels. Header-only inputs
    // retain complete metadata read before EOF; other container errors fail.
    match reader.finish() {
        Ok(()) => {}
        Err(png::DecodingError::IoError(error))
            if error.kind() == std::io::ErrorKind::UnexpectedEof => {}
        Err(error) => return Err(invalid("png metadata probe failed")(error)),
    }
    png_raw_profile(reader.info())
}

fn png_raw_profile(info: &png::Info<'_>) -> Result<Option<Vec<u8>>> {
    let plain = info
        .uncompressed_latin1_text
        .iter()
        .rev()
        .find(|chunk| chunk.keyword == PNG_EXIF_KEYWORD);
    let compressed = info
        .compressed_latin1_text
        .iter()
        .rev()
        .find(|chunk| chunk.keyword == PNG_EXIF_KEYWORD);
    if plain.is_some() && compressed.is_some() {
        return Err(MmError::unsupported("png has competing EXIF text profiles"));
    }
    let text = if let Some(chunk) = plain {
        std::borrow::Cow::Borrowed(chunk.text.as_str())
    } else if let Some(chunk) = compressed {
        let mut chunk = chunk.clone();
        chunk
            .decompress_text_with_limit(PNG_EXIF_TEXT_LIMIT)
            .map_err(invalid("png EXIF text decode failed"))?;
        std::borrow::Cow::Owned(
            chunk
                .get_text()
                .map_err(invalid("png EXIF text decode failed"))?,
        )
    } else {
        return Ok(None);
    };
    if text.len() > PNG_EXIF_TEXT_LIMIT {
        return Err(MmError::limit_exceeded("png EXIF text exceeds 1 MiB"));
    }
    // Pillow ignores the three-line profile header and its declared byte count.
    let mut exif = Vec::new();
    let mut high = None;
    for byte in text.split('\n').skip(3).flat_map(str::bytes) {
        if byte.is_ascii_whitespace() {
            continue;
        }
        let nibble = match byte {
            b'0'..=b'9' => byte - b'0',
            b'a'..=b'f' => byte - b'a' + 10,
            b'A'..=b'F' => byte - b'A' + 10,
            _ => return Ok(None),
        };
        if let Some(previous) = high.take() {
            exif.push(previous * 16 + nibble);
        } else {
            high = Some(nibble);
        }
    }
    Ok(high.is_none().then_some(exif))
}

fn jpeg_exif(data: &[u8]) -> Option<&[u8]> {
    let mut remaining = data.strip_prefix(&[0xff, 0xd8])?;
    loop {
        // JPEG allows repeated 0xff fill bytes before a marker.
        remaining = remaining.strip_prefix(&[0xff])?;
        while remaining.first() == Some(&0xff) {
            remaining = &remaining[1..];
        }
        let (&marker, rest) = remaining.split_first()?;
        remaining = rest;
        match marker {
            0xda | 0xd9 => return None, // SOS/EOI: never inspect compressed pixels.
            0x01 | 0xd0..=0xd8 => continue, // Standalone markers have no length.
            _ => {}
        }
        let len = usize::from(u16::from_be_bytes(remaining.get(..2)?.try_into().ok()?));
        let payload = remaining.get(2..len)?;
        if marker == 0xe1
            && let Some(exif) = payload.strip_prefix(b"Exif\0\0")
        {
            return Some(exif);
        }
        remaining = remaining.get(len..)?;
    }
}

fn decode_jpeg(data: &[u8]) -> Result<Vec<u8>> {
    use turbojpeg::{Colorspace, PixelFormat};
    let header = turbojpeg::read_header(data).map_err(invalid("jpeg probe failed"))?;
    let cmyk = matches!(header.colorspace, Colorspace::CMYK | Colorspace::YCCK);
    let pixels = turbojpeg::decompress(
        data,
        if cmyk {
            PixelFormat::CMYK
        } else {
            PixelFormat::RGB
        },
    )
    .map_err(invalid("jpeg decode failed"))?
    .pixels;
    if !cmyk {
        return Ok(pixels);
    }

    // Pillow reads JPEG CMYK as inverted ("CMYK;I"), then applies its rounded
    // CMYK-to-RGB conversion. With inverted samples this is round(C * K / 255).
    let mut rgb = Vec::with_capacity(pixels.len() / 4 * 3);
    for pixel in pixels.chunks_exact(4) {
        for &component in &pixel[..3] {
            rgb.push(((u32::from(component) * u32::from(pixel[3]) + 127) / 255) as u8);
        }
    }
    Ok(rgb)
}

struct GifImage<'a> {
    decoder: gif::Decoder<&'a [u8]>,
    frame: gif::Frame<'static>,
}

impl<'a> GifImage<'a> {
    fn new(data: &'a [u8]) -> Result<Self> {
        let mut options = gif::DecodeOptions::new();
        options.set_color_output(gif::ColorOutput::Indexed);
        let mut decoder = options
            .read_info(data)
            .map_err(invalid("gif probe failed"))?;
        let frame = decoder
            .next_frame_info()
            .map_err(invalid("gif probe failed"))?
            .ok_or_else(|| MmError::invalid_input("gif has no image frame"))?
            .clone();
        if frame.width == 0 || frame.height == 0 {
            return Err(MmError::invalid_input("gif has an empty image frame"));
        }
        Ok(Self { decoder, frame })
    }

    fn dimensions(&self) -> (usize, usize) {
        // Pillow expands the canvas when the first frame extends past it.
        (
            usize::from(self.decoder.height())
                .max(usize::from(self.frame.top) + usize::from(self.frame.height)),
            usize::from(self.decoder.width())
                .max(usize::from(self.frame.left) + usize::from(self.frame.width)),
        )
    }

    fn decode_rgb(self) -> Result<Vec<u8>> {
        self.decode_pixels::<3>()
    }

    fn decode_rgba(self) -> Result<Vec<u8>> {
        self.decode_pixels::<4>()
    }

    fn decode_pixels<const CHANNELS: usize>(mut self) -> Result<Vec<u8>> {
        let (h, w) = self.dimensions();
        let mut indices = vec![0; usize::from(self.frame.width) * usize::from(self.frame.height)];
        self.decoder
            .read_into_buffer(&mut indices)
            .map_err(invalid("gif decode failed"))?;
        let palette = self
            .decoder
            .palette()
            .map_err(invalid("gif palette missing"))?;
        let color = |index: u8| {
            let start = usize::from(index) * 3;
            let rgb = palette
                .get(start..start + 3)
                .ok_or_else(|| MmError::invalid_input("gif palette index out of bounds"))?;
            Ok::<_, MmError>([
                rgb[0],
                rgb[1],
                rgb[2],
                if Some(index) == self.frame.transparent {
                    0
                } else {
                    255
                },
            ])
        };
        // Pillow fills the first canvas with the transparent index or zero,
        // ignoring the declared background. RGB conversion preserves its color.
        let background = color(self.frame.transparent.unwrap_or(0))?;
        let mut pixels = background[..CHANNELS].repeat(h * w);
        for (y, row) in indices
            .chunks_exact(usize::from(self.frame.width))
            .enumerate()
        {
            let start =
                ((y + usize::from(self.frame.top)) * w + usize::from(self.frame.left)) * CHANNELS;
            for (pixel, &index) in pixels[start..start + row.len() * CHANNELS]
                .chunks_exact_mut(CHANNELS)
                .zip(row)
            {
                pixel.copy_from_slice(&color(index)?[..CHANNELS]);
            }
        }
        Ok(pixels)
    }
}

/// Refuse the TIFF forms whose pixels Pillow converts other than the image
/// crate does: premultiplied alpha (`ExtraSamples` 1), `FillOrder` 2, planar
/// layout, JPEG compression, CMYK and 16-bit `WhiteIsZero`. The image crate's
/// TIFF decoder also panics on some planar tiles.
fn refuse_tiff_forms(data: &[u8]) -> Result<()> {
    if tiff_shorts(data, 338)?.is_some_and(|extra| extra.contains(&1)) {
        return Err(MmError::unsupported(
            "image: TIFF with premultiplied alpha is not supported",
        ));
    }
    if tiff_shorts(data, 266)?.is_some_and(|order| order != [1]) {
        return Err(MmError::unsupported(
            "image: TIFF with reversed bit fill order is not supported",
        ));
    }
    if tiff_shorts(data, 284)?.is_some_and(|planar| planar != [1]) {
        return Err(MmError::unsupported("image: planar TIFF is not supported"));
    }
    if tiff_shorts(data, 259)?.is_some_and(|c| c == [6] || c == [7]) {
        return Err(MmError::unsupported(
            "image: JPEG-compressed TIFF is not supported",
        ));
    }
    let photometric = tiff_shorts(data, 262)?;
    if photometric.as_deref() == Some(&[5]) {
        return Err(MmError::unsupported("image: CMYK TIFF is not supported"));
    }
    if photometric.as_deref() == Some(&[0])
        && tiff_shorts(data, 258)?.is_some_and(|b| b.contains(&16))
    {
        return Err(MmError::unsupported(
            "image: 16-bit WhiteIsZero TIFF is not supported",
        ));
    }
    Ok(())
}

/// Refuse PAM (P7) and a P2, P3, P5 or P6 maxval other than 255: the image
/// crate scales other maxvals with other rounding than Pillow. PBM stays.
fn refuse_pnm_forms(data: &[u8]) -> Result<()> {
    use image::codecs::pnm::{PnmDecoder, PnmSubtype};
    let decoder =
        PnmDecoder::new(std::io::Cursor::new(data)).map_err(invalid("PNM header probe failed"))?;
    let header = decoder.header();
    match header.subtype() {
        PnmSubtype::Bitmap(_) => Ok(()),
        PnmSubtype::ArbitraryMap => Err(MmError::unsupported("image: PAM is not supported")),
        _ if header.maximal_sample() != 255 => Err(MmError::unsupported(
            "image: PNM with a maxval other than 255 is not supported",
        )),
        _ => Ok(()),
    }
}

/// The SHORT values of `tag` in the first IFD, `None` when it is absent.
/// A duplicate tag, another field type or values past the input are refused.
fn tiff_shorts(data: &[u8], tag: u16) -> Result<Option<Vec<u16>>> {
    let le = data.starts_with(b"II");
    let u16_from = |b: &[u8]| {
        let b = [b[0], b[1]];
        if le {
            u16::from_le_bytes(b)
        } else {
            u16::from_be_bytes(b)
        }
    };
    let u16_at = |at: usize| data.get(at..at.checked_add(2)?).map(u16_from);
    let u32_at = |at: usize| {
        let b = data.get(at..at.checked_add(4)?)?.try_into().ok()?;
        Some(if le {
            u32::from_le_bytes(b)
        } else {
            u32::from_be_bytes(b)
        } as usize)
    };
    let malformed = || MmError::unsupported(format!("image: malformed TIFF tag {tag}"));
    let Some(ifd) = u32_at(4) else {
        return Ok(None);
    };
    let mut values = None;
    for i in 0..usize::from(u16_at(ifd).unwrap_or(0)) {
        let entry = ifd + 2 + 12 * i;
        match u16_at(entry) {
            None => break,
            Some(t) if t != tag => continue,
            Some(_) if values.is_some() || u16_at(entry + 2) != Some(3) => {
                return Err(malformed());
            }
            Some(_) => {}
        }
        let count = u32_at(entry + 4).ok_or_else(malformed)?;
        let at = if count <= 2 {
            entry + 8
        } else {
            u32_at(entry + 8).ok_or_else(malformed)?
        };
        let bytes = (count.checked_mul(2))
            .and_then(|len| data.get(at..at.checked_add(len)?))
            .ok_or_else(malformed)?;
        values = Some(bytes.chunks_exact(2).map(u16_from).collect());
    }
    Ok(values)
}

/// Pillow opens the largest ICO entry, then the one with the lowest color
/// depth. Give the decoder that entry alone: its PNG, or a one-entry ICO.
fn ico_entry(data: &[u8]) -> Result<std::borrow::Cow<'_, [u8]>> {
    if format(data)? != ImageFormat::Ico {
        return Ok(std::borrow::Cow::Borrowed(data));
    }
    let invalid = || MmError::invalid_input("ICO: truncated icon directory or payload");
    let entries = usize::from(u16::from_le_bytes(
        data.get(4..6).ok_or_else(invalid)?.try_into().unwrap(),
    ));
    let entries = data.get(6..6 + 16 * entries).ok_or_else(invalid)?;
    let size = |n: u8| if n == 0 { 256 } else { usize::from(n) };
    let entry = entries
        .chunks_exact(16)
        .min_by_key(|e| {
            let bpp = u32::from(u16::from_le_bytes(e[6..8].try_into().unwrap()));
            let colors = u32::from(e[2]).next_power_of_two().trailing_zeros();
            let depth = [bpp, colors].into_iter().find(|&d| d != 0).unwrap_or(256);
            (std::cmp::Reverse(size(e[0]) * size(e[1])), depth)
        })
        .ok_or_else(invalid)?;
    let len = u32::from_le_bytes(entry[8..12].try_into().unwrap()) as usize;
    let start = u32::from_le_bytes(entry[12..16].try_into().unwrap()) as usize;
    let payload = data
        .get(start..start.checked_add(len).ok_or_else(invalid)?)
        .ok_or_else(invalid)?;
    if payload.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Ok(std::borrow::Cow::Borrowed(payload));
    }
    Ok(std::borrow::Cow::Owned(
        [
            &data[..4],
            &[1, 0],
            &entry[..12],
            &22u32.to_le_bytes(),
            payload,
        ]
        .concat(),
    ))
}

/// `(height, width)` from the encoded header alone — no pixel decode (PIL's
/// lazy `Image.open(...).size`). Supplies
/// [`MediaMetadata::Image`](crate::processor::MediaMetadata::Image)
/// for pixel-free token accounting. A TIFF gives its oriented size, because
/// Pillow applies the TIFF orientation when it loads the pixels.
pub fn dimensions(data: &[u8]) -> Result<(usize, usize)> {
    if matches!(format(data), Ok(ImageFormat::Tiff)) {
        return dimensions_exif_transposed(data);
    }
    stored_dimensions(data)
}

fn stored_dimensions(data: &[u8]) -> Result<(usize, usize)> {
    if let Some(format) = host::Format::sniff_extra(data) {
        return format.dimensions(data);
    }
    let entry = ico_entry(data)?;
    let data = &*entry;
    let format = format(data)?;
    match format {
        ImageFormat::Tiff => refuse_tiff_forms(data)?,
        ImageFormat::Pnm => refuse_pnm_forms(data)?,
        _ => {}
    }
    let (w, h) = match format {
        ImageFormat::Jpeg => {
            let header = turbojpeg::read_header(data).map_err(invalid("jpeg probe failed"))?;
            (header.width, header.height)
        }
        ImageFormat::Gif => {
            let (h, w) = GifImage::new(data)?.dimensions();
            (w, h)
        }
        fmt => {
            let mut reader = image::ImageReader::new(std::io::Cursor::new(data));
            reader.set_format(fmt);
            let (w, h) = reader
                .into_dimensions()
                .map_err(invalid("image probe failed"))?;
            (w as usize, h as usize)
        }
    };
    Ok((h, w))
}

fn format(data: &[u8]) -> Result<ImageFormat> {
    match image::guess_format(data) {
        Ok(format) => Ok(format),
        Err(_) if tga::looks_like_tga(data) => Ok(ImageFormat::Tga),
        Err(error) => Err(invalid("unrecognized image format")(error)),
    }
}

fn invalid<E>(context: &'static str) -> impl Fn(E) -> MmError
where
    E: std::error::Error + Send + Sync + 'static,
{
    move |error| MmError::invalid_input_with_source(context, error)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::ImageEncoder;

    const JPEG: &[u8] = include_bytes!("../../tests/fixtures/decode/pillow_noise_13x9.jpg");
    /// `PIL.Image.open(JPEG).convert("RGB")`, Pillow 12 on libjpeg-turbo.
    const PILLOW_RGB: &[u8] = include_bytes!("../../tests/fixtures/decode/pillow_noise_13x9.rgb");

    fn encode(img: &image::DynamicImage, fmt: ImageFormat) -> Vec<u8> {
        let mut buf = std::io::Cursor::new(Vec::new());
        img.write_to(&mut buf, fmt).unwrap();
        buf.into_inner()
    }

    #[test]
    fn pixel_decode_preserves_the_reader_allocation_budget() {
        let bytes = encode(&image::DynamicImage::new_rgb8(2, 2), ImageFormat::Bmp);
        // A 12-byte image must fit exactly, but not fit in an 11-byte budget.
        for budget in [11, 12] {
            let mut reader = image::ImageReader::with_format(
                std::io::Cursor::new(bytes.as_slice()),
                ImageFormat::Bmp,
            );
            let mut limits = image::Limits::default();
            limits.max_alloc = Some(budget);
            reader.limits(limits);
            assert_eq!(
                decode_8bit(&bytes, reader).is_ok(),
                budget == 12,
                "budget {budget}"
            );
        }
    }

    #[test]
    fn jpeg_matches_pillow_byte_for_byte() {
        let (rgb, h, w) = decode_rgb(JPEG, &DecodeLimits::default()).unwrap();
        assert_eq!((h, w), (9, 13));
        assert_eq!(rgb, PILLOW_RGB);
        assert_eq!(dimensions(JPEG).unwrap(), (9, 13));
        assert_eq!(
            decode_rgb_exif_transposed(JPEG, &DecodeLimits::default()).unwrap(),
            (rgb, h, w)
        );
    }

    #[test]
    fn cmyk_and_ycck_jpeg_match_pillow() {
        for (jpeg, expected) in [
            (
                include_bytes!("../../tests/fixtures/decode/pillow_cmyk_13x9.jpg").as_slice(),
                include_bytes!("../../tests/fixtures/decode/pillow_cmyk_13x9.rgb").as_slice(),
            ),
            (
                include_bytes!("../../tests/fixtures/decode/turbojpeg_ycck_13x9.jpg").as_slice(),
                include_bytes!("../../tests/fixtures/decode/turbojpeg_ycck_13x9.rgb").as_slice(),
            ),
        ] {
            let (rgb, h, w) = decode_rgb(jpeg, &DecodeLimits::default()).unwrap();
            assert_eq!((h, w), (9, 13));
            assert_eq!(rgb, expected);
        }
    }

    #[test]
    fn gif_first_frame_canvas_matches_pillow() {
        for (gif, expected) in [
            (
                include_bytes!("../../tests/fixtures/decode/pillow_offset_8x8.gif").as_slice(),
                include_bytes!("../../tests/fixtures/decode/pillow_offset_8x8.rgb").as_slice(),
            ),
            (
                include_bytes!("../../tests/fixtures/decode/pillow_transparent_offset_8x8.gif")
                    .as_slice(),
                include_bytes!("../../tests/fixtures/decode/pillow_transparent_offset_8x8.rgb")
                    .as_slice(),
            ),
            (
                include_bytes!("../../tests/fixtures/decode/pillow_local_offset_8x8.gif")
                    .as_slice(),
                include_bytes!("../../tests/fixtures/decode/pillow_local_offset_8x8.rgb")
                    .as_slice(),
            ),
        ] {
            let (rgb, h, w) = decode_rgb(gif, &DecodeLimits::default()).unwrap();
            assert_eq!((h, w), (8, 8));
            assert_eq!(dimensions(gif).unwrap(), (h, w));
            assert_eq!(rgb, expected);
            assert_eq!(dimensions_exif_transposed(gif).unwrap(), (h, w));
        }
    }

    #[test]
    fn gif_limits_include_the_first_frame_extent_before_decoding() {
        let gif = include_bytes!("../../tests/fixtures/decode/pillow_expanded_6x6.gif");
        let expected = include_bytes!("../../tests/fixtures/decode/pillow_expanded_6x6.rgb");
        assert_eq!(dimensions(gif).unwrap(), (6, 6));
        let (rgb, h, w) = decode_rgb(gif, &DecodeLimits::default()).unwrap();
        assert_eq!((h, w), (6, 6));
        assert_eq!(rgb, expected);

        // Keep the logical screen, global palette, first frame descriptor and
        // LZW code size and first block length, but omit all compressed pixels.
        let header = &gif[..13 + 256 * 3 + 10 + 2];
        assert_eq!(dimensions(header).unwrap(), (6, 6));
        for limits in [
            DecodeLimits {
                max_width: Some(5),
                ..DecodeLimits::default()
            },
            DecodeLimits {
                max_height: Some(5),
                ..DecodeLimits::default()
            },
            DecodeLimits {
                max_pixels: Some(35),
                ..DecodeLimits::default()
            },
        ] {
            assert!(matches!(
                decode_rgb(header, &limits),
                Err(MmError::LimitExceeded { .. })
            ));
            assert!(matches!(
                decode_rgb_smart(header, &limits),
                Err(MmError::LimitExceeded { .. })
            ));
        }
    }

    /// Formats the Python (PIL) path accepts must decode, not reject.
    #[test]
    fn decodes_webp_bmp() {
        let img = image::DynamicImage::ImageRgb8(image::RgbImage::from_fn(6, 4, |x, y| {
            image::Rgb([x as u8 * 40, y as u8 * 60, 7])
        }));
        for fmt in [ImageFormat::WebP, ImageFormat::Bmp] {
            let (rgb, h, w) = decode_rgb(&encode(&img, fmt), &DecodeLimits::default()).unwrap();
            assert_eq!((h, w), (4, 6), "{fmt:?}");
            assert_eq!(rgb.len(), 4 * 6 * 3, "{fmt:?}");
            assert_eq!(dimensions(&encode(&img, fmt)).unwrap(), (4, 6), "{fmt:?}");
        }
    }

    fn png16(color: png::ColorType, samples: &[u16], trns: &[u16]) -> Vec<u8> {
        let be =
            |values: &[u16]| -> Vec<u8> { values.iter().flat_map(|v| v.to_be_bytes()).collect() };
        let mut png = Vec::new();
        let width = samples.len() / color.samples();
        let mut encoder = png::Encoder::new(&mut png, width as u32, 1);
        encoder.set_color(color);
        encoder.set_depth(png::BitDepth::Sixteen);
        if !trns.is_empty() {
            encoder.set_trns(be(trns));
        }
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(&be(samples)).unwrap();
        writer.finish().unwrap();
        png
    }

    // The expected bytes below are Pillow 12.3's for the same files.
    fn rgb(png: &[u8]) -> Vec<u8> {
        decode_rgb(png, &DecodeLimits::default()).unwrap().0
    }

    fn rgba(png: &[u8]) -> Vec<u8> {
        let image = decode_native(png, &DecodeLimits::default()).unwrap();
        assert!(image.alpha);
        image.pixels
    }

    #[test]
    fn png16_gray_clips_at_255() {
        let png = png16(
            png::ColorType::Grayscale,
            &[0, 0x80, 0xff, 0x100, 0xff00, 0xffff],
            &[],
        );
        assert_eq!(
            rgb(&png),
            [0, 128, 255, 255, 255, 255].map(|v| [v; 3]).concat()
        );
        assert!(
            !decode_native(&png, &DecodeLimits::default())
                .unwrap()
                .exact_resize
        );
    }

    #[test]
    fn png16_gray_alpha_keeps_the_high_byte() {
        let png = png16(
            png::ColorType::GrayscaleAlpha,
            &[0x12ff, 0x80ff, 0xff, 0xffff, 0xff00, 0],
            &[],
        );
        assert_eq!(rgb(&png), [0x12, 0, 0xff].map(|v| [v; 3]).concat());
        assert_eq!(
            rgba(&png),
            [0x12, 0x12, 0x12, 0x80, 0, 0, 0, 0xff, 0xff, 0xff, 0xff, 0]
        );
    }

    #[test]
    fn png16_rgb_keeps_the_high_byte() {
        let png = png16(
            png::ColorType::Rgb,
            &[0x1234, 0xff, 0xff00, 0x100, 0x80ff, 0xffff],
            &[],
        );
        assert_eq!(rgb(&png), [0x12, 0, 0xff, 1, 0x80, 0xff]);
    }

    #[test]
    fn png16_rgba_keeps_the_high_byte() {
        let samples = [0x1234, 0xff, 0xff00, 0x80ff, 0x100, 0x80ff, 0xffff, 0xff];
        let png = png16(png::ColorType::Rgba, &samples, &[]);
        assert_eq!(rgb(&png), [0x12, 0, 0xff, 1, 0x80, 0xff]);
        assert_eq!(rgba(&png), [0x12, 0, 0xff, 0x80, 1, 0x80, 0xff, 0]);
    }

    /// Pillow compares the low byte of each tRNS sample with the 8-bit pixel.
    #[test]
    fn png16_trns_matches_the_8bit_pixel() {
        let gray = png16(png::ColorType::Grayscale, &[44, 300, 0x2c2c], &[300]);
        assert_eq!(rgb(&gray), [44, 255, 255].map(|v| [v; 3]).concat());
        assert_eq!(
            rgba(&gray),
            [44, 44, 44, 0, 255, 255, 255, 255, 255, 255, 255, 255]
        );
        let samples = [0x1200, 0x3400, 0x5600, 0x12, 0x34, 0x56];
        let color = png16(png::ColorType::Rgb, &samples, &[0x12, 0x34, 0x56]);
        assert_eq!(rgb(&color), [0x12, 0x34, 0x56, 0, 0, 0]);
        let (smart, _, _) = decode_rgb_smart(&color, &DecodeLimits::default()).unwrap();
        assert_eq!(smart, [240, 240, 240, 0, 0, 0]);
    }

    #[test]
    fn limits_are_enforced_from_the_header() {
        let too_narrow = DecodeLimits {
            max_width: Some(12),
            ..DecodeLimits::default()
        };
        let too_many = DecodeLimits {
            max_pixels: Some(9 * 13 - 1),
            ..DecodeLimits::default()
        };
        for limits in [too_narrow, too_many] {
            assert!(matches!(
                decode_rgb(JPEG, &limits),
                Err(MmError::LimitExceeded { .. })
            ));
        }
        let exact = DecodeLimits {
            max_width: Some(13),
            max_height: Some(9),
            max_pixels: Some(9 * 13),
        };
        assert!(decode_rgb(JPEG, &exact).is_ok());
    }

    fn exif(orientation: u16, big_endian: bool) -> Vec<u8> {
        let mut tiff = if big_endian {
            b"MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01".to_vec()
        } else {
            b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0".to_vec()
        };
        tiff.extend(if big_endian {
            orientation.to_be_bytes()
        } else {
            orientation.to_le_bytes()
        });
        tiff.extend([0; 6]);
        tiff
    }

    fn with_exif(fmt: ImageFormat, exif: Vec<u8>) -> Vec<u8> {
        let pixels = (0..4)
            .flat_map(|y| (0..6).flat_map(move |x| [x * 40, y * 60, x + y * 10]))
            .collect::<Vec<u8>>();
        let mut bytes = Vec::new();
        match fmt {
            ImageFormat::Jpeg => {
                // Add metadata without re-encoding the existing JPEG fixture.
                bytes.extend(&JPEG[..2]);
                bytes.extend([0xff, 0xe1]);
                bytes.extend(((exif.len() + 8) as u16).to_be_bytes());
                bytes.extend(b"Exif\0\0");
                bytes.extend(exif);
                bytes.extend(&JPEG[2..]);
            }
            ImageFormat::Png => {
                let mut encoder = image::codecs::png::PngEncoder::new(&mut bytes);
                encoder.set_exif_metadata(exif).unwrap();
                encoder
                    .write_image(&pixels, 6, 4, image::ExtendedColorType::Rgb8)
                    .unwrap();
            }
            ImageFormat::WebP => {
                let mut encoder = image::codecs::webp::WebPEncoder::new_lossless(&mut bytes);
                encoder.set_exif_metadata(exif).unwrap();
                encoder
                    .write_image(&pixels, 6, 4, image::ExtendedColorType::Rgb8)
                    .unwrap();
            }
            _ => unreachable!(),
        }
        bytes
    }

    #[test]
    fn exif_dimensions_and_pixels_match_pillow() {
        for fmt in [ImageFormat::Jpeg, ImageFormat::Png, ImageFormat::WebP] {
            let (h, w, golden): (_, _, &[u8]) = if fmt == ImageFormat::Jpeg {
                (
                    9,
                    13,
                    include_bytes!("../../tests/fixtures/decode/pillow_exif_jpeg.rgb"),
                )
            } else {
                (
                    4,
                    6,
                    include_bytes!("../../tests/fixtures/decode/pillow_exif_lossless.rgb"),
                )
            };
            for big_endian in [false, true] {
                for tag in 0..=9 {
                    let bytes = with_exif(fmt, exif(tag, big_endian));
                    let expected_dimensions = if (5..=8).contains(&tag) {
                        (w, h)
                    } else {
                        (h, w)
                    };
                    let (rgb, out_h, out_w) =
                        decode_rgb_exif_transposed(&bytes, &DecodeLimits::default()).unwrap();
                    let index = if (1..=8).contains(&tag) { tag - 1 } else { 0 } as usize;
                    assert_eq!(
                        rgb,
                        golden[index * h * w * 3..(index + 1) * h * w * 3],
                        "{fmt:?}, tag={tag}, big_endian={big_endian}"
                    );
                    assert_eq!((out_h, out_w), expected_dimensions);
                    assert_eq!(
                        dimensions_exif_transposed(&bytes).unwrap(),
                        expected_dimensions
                    );
                }
            }
        }
    }

    #[test]
    fn prefixed_webp_and_malformed_exif() {
        let mut prefixed = b"Exif\0\0".to_vec();
        prefixed.extend(exif(6, false));
        assert_eq!(
            dimensions_exif_transposed(&with_exif(ImageFormat::WebP, prefixed)).unwrap(),
            (6, 4)
        );
        let mut bad_offset = exif(6, false);
        bad_offset[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        for fmt in [ImageFormat::Jpeg, ImageFormat::Png, ImageFormat::WebP] {
            for exif in [vec![], b"not TIFF".to_vec(), bad_offset.clone()] {
                let bytes = with_exif(fmt, exif);
                assert_eq!(
                    dimensions_exif_transposed(&bytes).unwrap(),
                    dimensions(&bytes).unwrap()
                );
            }
        }
    }

    #[test]
    fn oriented_limits_are_checked_before_pixels_are_decoded() {
        let mut bytes = with_exif(ImageFormat::Png, exif(6, false));
        let idat = bytes.windows(4).position(|chunk| chunk == b"IDAT").unwrap();
        bytes[idat + 4] = 0; // Broken compressed pixels; dimensions still work.
        assert!(decode_rgb(&bytes, &DecodeLimits::default()).is_err());
        assert_eq!(dimensions_exif_transposed(&bytes).unwrap(), (6, 4));
        let limits = DecodeLimits {
            max_height: Some(5),
            ..DecodeLimits::default()
        };
        assert!(matches!(
            decode_rgb_exif_transposed(&bytes, &limits),
            Err(MmError::LimitExceeded { .. })
        ));
        let valid = with_exif(ImageFormat::Png, exif(6, false));
        let limits = DecodeLimits {
            max_width: Some(4),
            max_height: Some(6),
            max_pixels: Some(24),
        };
        // The raw width is six; limits intentionally apply to the output width.
        assert!(decode_rgb_exif_transposed(&valid, &limits).is_ok());
    }

    #[test]
    fn jpeg_orientation_probe_stops_before_compressed_pixels() {
        let bytes = with_exif(ImageFormat::Jpeg, exif(6, false));
        let sos = bytes
            .windows(2)
            .position(|marker| marker == [0xff, 0xda])
            .unwrap();
        let len = usize::from(u16::from_be_bytes(
            bytes[sos + 2..sos + 4].try_into().unwrap(),
        ));
        let header = &bytes[..sos + 2 + len];
        assert_eq!(dimensions_exif_transposed(header).unwrap(), (13, 9));
        assert!(decode_rgb(header, &DecodeLimits::default()).is_err());
        // Opting into orientation must not change the raw JPEG APIs.
        assert_eq!(dimensions(&bytes).unwrap(), (9, 13));
        assert_eq!(
            decode_rgb(&bytes, &DecodeLimits::default()).unwrap().0,
            PILLOW_RGB
        );
    }

    fn png_with_profile(
        text: &str,
        compressed: bool,
        direct: bool,
        trailing: Option<bool>,
    ) -> Vec<u8> {
        let mut bytes = Vec::new();
        let mut encoder = png::Encoder::new(&mut bytes, 6, 4);
        encoder.set_color(png::ColorType::Rgb);
        if compressed {
            encoder
                .add_ztxt_chunk(PNG_EXIF_KEYWORD.into(), text.into())
                .unwrap();
        } else {
            encoder
                .add_text_chunk(PNG_EXIF_KEYWORD.into(), text.into())
                .unwrap();
        }
        let mut writer = encoder.write_header().unwrap();
        if direct {
            writer
                .write_chunk(png::chunk::eXIf, &exif(6, false))
                .unwrap();
        }
        writer.write_image_data(&[0; 72]).unwrap();
        if let Some(compressed) = trailing {
            let hex = exif(3, false)
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>();
            let profile = format!("\nexif\n0\n{hex}\n");
            if compressed {
                writer
                    .write_text_chunk(&png::text_metadata::ZTXtChunk::new(
                        PNG_EXIF_KEYWORD,
                        profile,
                    ))
                    .unwrap();
            } else {
                writer
                    .write_text_chunk(&png::text_metadata::TEXtChunk::new(
                        PNG_EXIF_KEYWORD,
                        profile,
                    ))
                    .unwrap();
            }
        }
        writer.finish().unwrap();
        bytes
    }

    #[test]
    fn legacy_png_profile_limits_and_malformed_text() {
        for compressed in [false, true] {
            let malformed = png_with_profile("\nexif\n1\nnot hex\n", compressed, false, None);
            assert_eq!(dimensions_exif_transposed(&malformed).unwrap(), (4, 6));
            let oversized = png_with_profile(
                &"0".repeat(PNG_EXIF_TEXT_LIMIT + 1),
                compressed,
                false,
                None,
            );
            assert!(dimensions_exif_transposed(&oversized).is_err());
        }
        let direct = png_with_profile("\nexif\n1\nnot hex\n", false, true, None);
        assert_eq!(dimensions_exif_transposed(&direct).unwrap(), (6, 4));
    }

    #[test]
    fn trailing_png_profiles_override_or_refuse_competing_encodings() {
        let hex = exif(6, false)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        let profile = format!("\nexif\n0\n{hex}\n");
        let plain = png_with_profile(&profile, false, false, Some(false));
        assert_eq!(dimensions_exif_transposed(&plain).unwrap(), (4, 6));
        let competing = png_with_profile(&profile, false, false, Some(true));
        assert!(matches!(
            dimensions_exif_transposed(&competing),
            Err(MmError::Unsupported { .. })
        ));
    }

    #[test]
    fn legacy_png_profiles_do_not_need_compressed_pixels() {
        for bytes in [
            include_bytes!("../../tests/fixtures/decode/pillow_raw_exif_tEXt_before_idat.png")
                .as_slice(),
            include_bytes!("../../tests/fixtures/decode/pillow_raw_exif_zTXt_before_idat.png")
                .as_slice(),
        ] {
            let idat = bytes.windows(4).position(|chunk| chunk == b"IDAT").unwrap();
            let header = &bytes[..idat + 4];
            assert_eq!(dimensions_exif_transposed(header).unwrap(), (6, 4));
            assert!(decode_rgb(header, &DecodeLimits::default()).is_err());
        }
        let plain = encode(&image::DynamicImage::new_rgb8(6, 4), ImageFormat::Png);
        let idat = plain.windows(4).position(|chunk| chunk == b"IDAT").unwrap();
        assert_eq!(
            dimensions_exif_transposed(&plain[..idat + 4]).unwrap(),
            (4, 6)
        );
    }

    #[test]
    fn legacy_png_metadata_skips_corrupt_idat_before_checking_limits() {
        let hex = exif(6, false)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        let profile = format!("\nexif\n0\n{hex}\n");
        for compressed in [false, true] {
            let mut bytes = Vec::new();
            let mut encoder = png::Encoder::new(&mut bytes, 6, 4);
            encoder.set_color(png::ColorType::Rgb);
            let mut writer = encoder.write_header().unwrap();
            // The writer supplies a correct CRC for deliberately invalid zlib.
            writer.write_chunk(png::chunk::IDAT, b"not zlib").unwrap();
            if compressed {
                writer
                    .write_text_chunk(&png::text_metadata::ZTXtChunk::new(
                        PNG_EXIF_KEYWORD,
                        &profile,
                    ))
                    .unwrap();
            } else {
                writer
                    .write_text_chunk(&png::text_metadata::TEXtChunk::new(
                        PNG_EXIF_KEYWORD,
                        &profile,
                    ))
                    .unwrap();
            }
            writer.finish().unwrap();
            assert!(decode_rgb(&bytes, &DecodeLimits::default()).is_err());
            assert_eq!(dimensions_exif_transposed(&bytes).unwrap(), (6, 4));
            let limits = DecodeLimits {
                max_height: Some(5),
                ..DecodeLimits::default()
            };
            assert!(matches!(
                decode_rgb_exif_transposed(&bytes, &limits),
                Err(MmError::LimitExceeded { .. })
            ));
        }
    }
    #[test]
    fn ico_opens_the_entry_pillow_opens() {
        fn ico(entries: &[(u8, u16, Vec<u8>)]) -> Vec<u8> {
            let mut out = vec![0, 0, 1, 0, entries.len() as u8, 0];
            let mut offset = 6 + 16 * entries.len();
            for (size, bpp, payload) in entries {
                out.extend_from_slice(&[*size, *size, 0, 0, 1, 0]);
                out.extend_from_slice(&bpp.to_le_bytes());
                out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
                out.extend_from_slice(&(offset as u32).to_le_bytes());
                offset += payload.len();
            }
            entries.iter().for_each(|e| out.extend_from_slice(&e.2));
            out
        }
        // A BMP entry is a DIB of twice the height, the AND mask after the pixels.
        fn bmp(img: image::DynamicImage) -> Vec<u8> {
            let mut dib = encode(&img, ImageFormat::Bmp).split_off(14);
            dib[8..12].copy_from_slice(&(2 * img.height()).to_le_bytes());
            dib.resize(
                dib.len() + (img.width().div_ceil(32) * 4 * img.height()) as usize,
                0,
            );
            dib
        }
        let gray =
            |s, v| image::DynamicImage::from(image::GrayImage::from_pixel(s, s, image::Luma([v])));
        let rgb =
            |s, v| image::DynamicImage::from(image::RgbImage::from_pixel(s, s, image::Rgb([v; 3])));
        for (entries, size, value) in [
            (
                vec![(32, 8, bmp(gray(32, 200))), (16, 24, bmp(rgb(16, 10)))],
                32,
                200,
            ),
            (
                vec![
                    (64, 8, bmp(gray(64, 90))),
                    (32, 32, encode(&rgb(32, 1), ImageFormat::Png)),
                ],
                64,
                90,
            ),
        ] {
            let data = ico(&entries);
            assert_eq!(dimensions(&data).unwrap(), (size, size));
            assert_eq!(
                decode_rgb(&data, &DecodeLimits::default()).unwrap(),
                (vec![value; size * size * 3], size, size)
            );
            for decode in [decode_rgb_smart, decode_rgb_on_white] {
                assert!(matches!(
                    decode(&data, &DecodeLimits::default()),
                    Err(MmError::Unsupported { .. })
                ));
            }
        }
    }

    /// An uncompressed 8-bit TIFF with `samples` per pixel and the extra
    /// IFD0 `tags` as (tag, type, count, value).
    fn tiff(
        size: (u32, u32),
        samples: u16,
        tags: &[(u16, u16, u32, u32)],
        pixels: &[u8],
    ) -> Vec<u8> {
        let (w, h) = size;
        let mut fields = vec![
            (256, 3, 1, w),
            (257, 3, 1, h),
            (258, 3, u32::from(samples), 8),
            (259, 3, 1, 1),
            (262, 3, 1, 2),
            (273, 4, 1, 0),
            (277, 3, 1, u32::from(samples)),
            (278, 3, 1, h),
            (279, 4, 1, pixels.len() as u32),
        ];
        fields.retain(|field| !tags.iter().any(|tag| tag.0 == field.0));
        fields.extend_from_slice(tags);
        fields.sort_by_key(|field| field.0);
        let bits_at = 8 + 2 + 12 * fields.len() as u32 + 4;
        let pixels_at = bits_at + 2 * u32::from(samples);
        let mut out = b"II\x2a\x00\x08\x00\x00\x00".to_vec();
        out.extend_from_slice(&(fields.len() as u16).to_le_bytes());
        for (tag, kind, count, value) in fields {
            let value = match tag {
                258 if count > 2 => bits_at,
                273 => pixels_at,
                _ => value,
            };
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(&kind.to_le_bytes());
            out.extend_from_slice(&count.to_le_bytes());
            out.extend_from_slice(&value.to_le_bytes());
        }
        out.extend_from_slice(&[0; 4]);
        out.extend_from_slice(&[8, 0].repeat(usize::from(samples)));
        out.extend_from_slice(pixels);
        out
    }

    #[test]
    fn unsupported_tiff_forms_are_refused() {
        let rgba = [100, 32, 64, 128].repeat(8);
        let straight = tiff(
            (4, 2),
            4,
            &[(266, 3, 1, 1), (284, 3, 1, 1), (338, 3, 1, 2)],
            &rgba,
        );
        assert_eq!(
            decode_rgb(&straight, &DecodeLimits::default()).unwrap(),
            ([100, 32, 64].repeat(8), 2, 4)
        );
        let white_is_zero = tiff((4, 2), 1, &[(262, 3, 1, 0)], &[0; 8]);
        assert_eq!(
            decode_rgb(&white_is_zero, &DecodeLimits::default()).unwrap(),
            (vec![255; 24], 2, 4)
        );
        for data in [
            tiff((4, 2), 4, &[(338, 3, 1, 1)], &rgba),
            tiff((4, 2), 4, &[(266, 3, 1, 2), (338, 3, 1, 2)], &rgba),
            tiff((4, 2), 4, &[(284, 3, 1, 2), (338, 3, 1, 2)], &rgba),
            tiff((4, 2), 4, &[(259, 3, 1, 7), (338, 3, 1, 2)], &rgba),
            tiff((4, 2), 4, &[(338, 3, 16_000_000, 2)], &rgba),
            tiff((4, 2), 4, &[(338, 4, 1, 2)], &rgba),
            tiff((4, 2), 4, &[(338, 3, 1, 2), (338, 3, 1, 2)], &rgba),
            tiff((4, 2), 4, &[(262, 3, 1, 5)], &[43, 43, 43, 193].repeat(8)),
            tiff((4, 2), 1, &[(258, 3, 1, 16), (262, 3, 1, 0)], &[0; 16]),
        ] {
            for decode in [decode_rgb, decode_rgb_smart, decode_rgb_on_white] {
                let refused = decode(&data, &DecodeLimits::default());
                assert!(
                    matches!(refused, Err(MmError::Unsupported { .. })),
                    "{refused:?}"
                );
            }
        }
    }

    #[test]
    fn pnm_with_another_maxval_or_pam_is_refused() {
        let ppm = |maxval: &str| [format!("P6\n4 2\n{maxval}\n").as_bytes(), &[1; 24]].concat();
        assert_eq!(
            decode_rgb(&ppm("255"), &DecodeLimits::default()).unwrap(),
            (vec![1; 24], 2, 4)
        );
        assert_eq!(
            decode_rgb(b"P4\n8 1\n\xf0", &DecodeLimits::default()).unwrap(),
            ([[0; 12], [255; 12]].concat(), 1, 8)
        );
        let repro = [b"P6\n64 32\n6\n".as_slice(), &[1; 6144]].concat();
        let pam = b"P7\nWIDTH 4\nHEIGHT 2\nDEPTH 3\nMAXVAL 255\nTUPLTYPE RGB\nENDHDR\n";
        for data in [
            repro,
            [b"P5\n4 2\n65535\n".as_slice(), &[1; 16]].concat(),
            [pam.as_slice(), &[1; 24]].concat(),
        ] {
            assert!(matches!(
                dimensions(&data),
                Err(MmError::Unsupported { .. })
            ));
            for decode in [decode_rgb, decode_rgb_smart, decode_rgb_on_white] {
                let refused = decode(&data, &DecodeLimits::default());
                assert!(
                    matches!(refused, Err(MmError::Unsupported { .. })),
                    "{refused:?}"
                );
            }
        }
    }

    #[test]
    fn tiff_orientation_applies_on_the_plain_path() {
        let mut pixels = [255, 0, 0].repeat(8);
        pixels[..3].copy_from_slice(&[0, 0, 255]);
        let data = tiff((4, 2), 3, &[(274, 3, 1, 6)], &pixels);
        assert_eq!(dimensions(&data).unwrap(), (4, 2));
        let mut rotated = [255, 0, 0].repeat(8);
        rotated[3..6].copy_from_slice(&[0, 0, 255]);
        assert_eq!(
            decode_rgb(&data, &DecodeLimits::default()).unwrap(),
            (rotated, 4, 2)
        );
        assert_eq!(dimensions_exif_transposed(&data).unwrap(), (4, 2));
    }

    #[test]
    fn sixteen_bit_tiff_keeps_the_high_byte() {
        let rgb = image::ImageBuffer::from_pixel(4, 2, image::Rgb([936u16, 65535, 255]));
        for img in [
            image::DynamicImage::ImageRgb16(rgb.clone()),
            image::DynamicImage::ImageRgba16(image::DynamicImage::ImageRgb16(rgb).into_rgba16()),
        ] {
            let data = encode(&img, ImageFormat::Tiff);
            let expected = ([3, 255, 0].repeat(8), 2, 4);
            assert_eq!(
                decode_rgb(&data, &DecodeLimits::default()).unwrap(),
                expected
            );
            assert_eq!(
                decode_rgb_smart(&data, &DecodeLimits::default()).unwrap(),
                expected
            );
            assert_eq!(
                decode_rgb_on_white(&data, &DecodeLimits::default()).unwrap(),
                expected
            );
        }
    }
}
