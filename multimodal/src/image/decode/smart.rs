// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Adapted from sgl-project/sglang PR #46563 (Apache-2.0), by Kan Wu and Zhihan Guo.

//! EXIF-aware alpha compositing used by SGLang's `smart_to_rgb`.

use super::{DecodeLimits, GifImage, decode_rgb_exif_transposed};
use crate::{MmError, buffers};
use image::ImageFormat;

/// `utils/common.py::smart_to_rgb`: EXIF transpose, then any alpha composited
/// onto a background that contrasts with the opaque edge pixels.
pub fn decode_rgb_smart(
    data: &[u8],
    limits: &DecodeLimits,
) -> Result<(Vec<u8>, usize, usize), MmError> {
    decode_composited(data, limits, contrast_background)
}

/// EXIF transpose, then any alpha composited onto white.
pub(super) fn decode_rgb_over_white(
    data: &[u8],
    limits: &DecodeLimits,
) -> Result<(Vec<u8>, usize, usize), MmError> {
    decode_composited(data, limits, |_, _, _| 255)
}

fn decode_composited(
    data: &[u8],
    limits: &DecodeLimits,
    background: fn(&[u8], usize, usize) -> u32,
) -> Result<(Vec<u8>, usize, usize), MmError> {
    let over = |rgba: &[u8], h: usize, w: usize| composite(rgba, background(rgba, h, w));
    let format = super::format(data)?;
    match format {
        // Keep Pillow's JPEG backend, including its CMYK conversion.
        ImageFormat::Jpeg => return decode_rgb_exif_transposed(data, limits),
        // dimensions() reads one ICO entry, but the image crate decodes another.
        ImageFormat::Ico => return Err(MmError::unsupported("image: ICO is not supported here")),
        ImageFormat::Tga if super::tga::declares_no_alpha(data) => {
            return decode_rgb_exif_transposed(data, limits);
        }
        ImageFormat::Tga if super::tga::five_bit_color(data) => {
            return Err(MmError::unsupported(
                "tga: the alpha bit of 5-bit color is not mirrored",
            ));
        }
        ImageFormat::Gif => {
            let gif = GifImage::new(data)?;
            let (h, w) = gif.dimensions();
            limits.check(h, w)?;
            let rgb = if gif.frame.transparent.is_some() {
                over(&gif.decode_rgba()?, h, w)?
            } else {
                gif.decode_rgb()?
            };
            return Ok((rgb, h, w));
        }
        _ => {}
    }

    let (stored_h, stored_w) = super::stored_dimensions(data)?;
    let orientation = super::exif_orientation(data)?;
    let (h, w) = super::oriented_dimensions(stored_h, stored_w, orientation);
    limits.check(h, w)?;
    // Retain alpha from this one pixel decode; do not decode again to recover
    // it after RGB conversion. A BMP has alpha only with an alpha bitmask.
    let mut image = if format == ImageFormat::WebP {
        super::webp::decode(data, stored_h, stored_w, true)?
    } else {
        super::decode_8bit(data, format, image::Limits::default())?
    };
    image.apply_orientation(orientation);
    let rgb = if image.color().has_alpha() {
        let rgba = image.into_rgba8().into_raw();
        let rgb = over(&rgba, h, w);
        match rgb {
            Ok(_) => buffers::give_back(rgba),
            Err(_) => buffers::discard(rgba),
        }
        rgb?
    } else {
        super::rgb8(image)?
    };
    Ok((rgb, h, w))
}

/// A background that contrasts with the opaque edge pixels.
fn contrast_background(rgba: &[u8], h: usize, w: usize) -> u32 {
    let alpha = |x: usize, y: usize| &rgba[(y * w + x) * 4..][..4];
    let rows = (0..w)
        .step_by((w / 20).max(1))
        .flat_map(|x| [(x, 0), (x, h - 1)]);
    let columns = (0..h)
        .step_by((h / 20).max(1))
        .flat_map(|y| [(0, y), (w - 1, y)]);
    let edges: Vec<&[u8]> = (rows.chain(columns))
        .map(|(x, y)| alpha(x, y))
        .filter(|pixel| pixel[3] > 128)
        .collect();
    let sum: usize = edges
        .iter()
        .flat_map(|pixel| &pixel[..3])
        .map(|&v| v as usize)
        .sum();
    match edges.len() {
        0 => 255,
        n if sum > 128 * 3 * n => 32,
        _ => 240,
    }
}

/// `background.paste(image, mask=alpha)`, with PIL's `BLEND` / `DIV255` rounding.
fn composite(rgba: &[u8], background: u32) -> Result<Vec<u8>, MmError> {
    let mut rgb = buffers::try_dirty(rgba.len() / 4 * 3)
        .map_err(|_| MmError::limit_exceeded("image decode: RGB allocation failed"))?;
    for (out, pixel) in rgb.chunks_exact_mut(3).zip(rgba.chunks_exact(4)) {
        let a = u32::from(pixel[3]);
        for (out, &c) in out.iter_mut().zip(&pixel[..3]) {
            let t = background * (255 - a) + u32::from(c) * a + 128;
            *out = (((t >> 8) + t) >> 8) as u8;
        }
    }
    Ok(rgb)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::DynamicImage;
    use std::io::Cursor;

    #[test]
    fn grayscale_and_rgba_alpha_use_the_same_pillow_compositing() {
        for (pixels, expected) in [
            ([200, 255, 20, 128], [200, 26]), // Bright edges select dark background.
            ([20, 255, 200, 128], [20, 220]), // Dark edges select light background.
            ([200, 0, 20, 128], [255, 137]),  // No opaque edges selects white.
        ] {
            let gray = image::GrayAlphaImage::from_raw(2, 1, pixels.to_vec()).unwrap();
            let gray = DynamicImage::ImageLumaA8(gray);
            let rgba = DynamicImage::ImageRgba8(gray.to_rgba8());
            for image in [gray, rgba] {
                let mut encoded = Cursor::new(Vec::new());
                image.write_to(&mut encoded, ImageFormat::Png).unwrap();
                let (rgb, h, w) =
                    decode_rgb_smart(encoded.get_ref(), &DecodeLimits::default()).unwrap();
                assert_eq!((h, w), (1, 2));
                assert_eq!(
                    rgb,
                    expected
                        .into_iter()
                        .flat_map(|v| [v; 3])
                        .collect::<Vec<_>>()
                );
            }
        }
    }

    #[test]
    fn transparent_gif_preserves_first_frame_offsets_and_expands_the_canvas() {
        let mut encoded = Vec::new();
        {
            let mut encoder =
                gif::Encoder::new(&mut encoded, 2, 2, &[1, 2, 3, 200, 200, 200]).unwrap();
            encoder
                .write_frame(&gif::Frame {
                    left: 1,
                    top: 1,
                    width: 2,
                    height: 1,
                    transparent: Some(0),
                    buffer: vec![1, 0].into(),
                    ..gif::Frame::default()
                })
                .unwrap();
        }
        let (rgb, h, w) = decode_rgb_smart(&encoded, &DecodeLimits::default()).unwrap();
        assert_eq!((h, w), (2, 3));
        let mut expected = vec![32; 2 * 3 * 3];
        expected[12..15].fill(200);
        assert_eq!(rgb, expected);
        assert!(matches!(
            decode_rgb_smart(
                &encoded,
                &DecodeLimits {
                    max_width: Some(2),
                    ..DecodeLimits::default()
                }
            ),
            Err(MmError::LimitExceeded { .. })
        ));
    }
}
