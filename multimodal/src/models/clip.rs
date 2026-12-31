// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Sizing and crop adapted from transformers' image_transforms.py and
// image_processing_backends.py (Apache-2.0), v5.19.0.

//! The CLIP image pipeline of transformers' `CLIPImageProcessor` (torchvision)
//! and `CLIPImageProcessorPil`: resize the short side to `shortest_edge`, center
//! crop to `crop_size` with zero padding where the resized image is smaller,
//! then rescale and normalize to planar `[3, H, W]` f32. A family whose HF
//! processor runs these steps, on the whole image or on each tile, calls
//! [`ClipPipeline::pixel_values`].

use std::borrow::Cow;

use crate::image::resize::try_resize_rgb_window;
use crate::models::qwen_vl::{Resampler, normalize_lut};
use crate::{MmError, Result, buffers, error_text};

/// A bound on the resized image, which is far larger than the file for a thin
/// image (1x3080 resizes to 336x1,034,880). It equals the largest image that
/// Pillow decodes (`2 * Image.MAX_IMAGE_PIXELS`).
pub(crate) const MAX_RESIZED_PIXELS: usize = 178_956_970;

pub struct ClipPipeline {
    shortest_edge: usize,
    crop_size: [usize; 2],
    resample: Resampler,
    lut: [[f32; 256]; 3],
}

impl ClipPipeline {
    /// `crop_size` is `[height, width]`; `resample` names the HF backend.
    pub fn new(
        shortest_edge: u32,
        crop_size: [u32; 2],
        image_mean: [f32; 3],
        image_std: [f32; 3],
        resample: Resampler,
    ) -> Result<Self> {
        let [crop_h, crop_w] = crop_size.map(|side| side as usize);
        if shortest_edge == 0 || crop_h == 0 || crop_w == 0 {
            return Err(MmError::invalid_input(
                "clip: shortest_edge and crop_size must be positive",
            ));
        }
        if crop_h
            .checked_mul(crop_w)
            .and_then(|n| n.checked_mul(3))
            .is_none()
        {
            return Err(MmError::invalid_input("clip: crop_size overflows usize"));
        }
        if image_mean.iter().any(|mean| !mean.is_finite())
            || image_std.iter().any(|std| !std.is_finite() || *std <= 0.0)
        {
            return Err(MmError::invalid_input(
                "clip: image_mean must be finite and image_std finite and positive",
            ));
        }
        Ok(Self {
            shortest_edge: shortest_edge as usize,
            crop_size: [crop_h, crop_w],
            resample,
            lut: core::array::from_fn(|c| normalize_lut(resample, image_mean[c], image_std[c])),
        })
    }

    /// The `[height, width]` of [`Self::pixel_values`].
    pub fn crop_size(&self) -> [usize; 2] {
        self.crop_size
    }

    /// `(height, width)` after the resize: HF's
    /// `get_resize_output_image_size(default_to_square=False)`, which truncates
    /// the long side.
    fn resized_size(&self, height: usize, width: usize) -> Result<(usize, usize)> {
        if height == 0 || width == 0 {
            return Err(MmError::invalid_input(error_text(format_args!(
                "clip: image sides must be positive"
            ))));
        }
        let (short, long) = if width <= height {
            (width, height)
        } else {
            (height, width)
        };
        let new_short = self.shortest_edge;
        let new_long = (new_short as f64 * long as f64 / short as f64).trunc();
        if new_short as f64 * new_long > MAX_RESIZED_PIXELS as f64 {
            return Err(MmError::limit_exceeded(error_text(format_args!(
                "clip: a {width}x{height} image resizes to more than {MAX_RESIZED_PIXELS} pixels"
            ))));
        }
        let new_long = new_long as usize;
        Ok(if width <= height {
            (new_long, new_short)
        } else {
            (new_short, new_long)
        })
    }

    /// Normalized planar `[3, crop_height, crop_width]` pixel values of an HWC
    /// RGB image.
    pub fn pixel_values(&self, rgb: &[u8], height: usize, width: usize) -> Result<Vec<f32>> {
        let [crop_h, crop_w] = self.crop_size;
        let mut pixel_values = buffers::try_dirty(3 * crop_h * crop_w)
            .map_err(|_| MmError::allocation_failed("clip: feature allocation failed"))?;
        self.pixel_values_into(rgb, height, width, &mut pixel_values)?;
        Ok(pixel_values)
    }

    /// [`Self::pixel_values`], written into `out` of `3 * crop_height * crop_width` values.
    pub(crate) fn pixel_values_into(
        &self,
        rgb: &[u8],
        height: usize,
        width: usize,
        out: &mut [f32],
    ) -> Result<()> {
        if height.checked_mul(width).and_then(|n| n.checked_mul(3)) != Some(rgb.len()) {
            return Err(MmError::invalid_input(error_text(format_args!(
                "clip: rgb length does not match height * width * 3"
            ))));
        }
        let (h, w) = self.resized_size(height, width)?;
        let [crop_h, crop_w] = self.crop_size;
        let (src_y, dst_y, rows) = crop_axis(h, crop_h, self.resample);
        let (src_x, dst_x, cols) = crop_axis(w, crop_w, self.resample);
        // The window the crop keeps, with its stride and origin in `resized`.
        let (resized, stride, src_y, src_x) = if (h, w) == (height, width) {
            (Cow::Borrowed(rgb), w, src_y, src_x)
        } else {
            let window = try_resize_rgb_window(
                rgb,
                height,
                width,
                h,
                w,
                self.resample.into(),
                src_y..src_y + rows,
                src_x..src_x + cols,
            )?;
            (Cow::Owned(window), cols, 0, 0)
        };
        self.normalize_window(
            &resized,
            stride,
            (src_y, src_x),
            (dst_y, dst_x),
            (rows, cols),
            out,
        );
        if let Cow::Owned(window) = resized {
            buffers::give_back(window);
        }
        Ok(())
    }

    /// The `(rows, cols)` window of `rgb` (`stride` pixels a row) at
    /// `(src_y, src_x)` normalized into `out`'s planar crop at `(dst_y, dst_x)`,
    /// with the zero pixel's values around it.
    pub(crate) fn normalize_window(
        &self,
        rgb: &[u8],
        stride: usize,
        (src_y, src_x): (usize, usize),
        (dst_y, dst_x): (usize, usize),
        (rows, cols): (usize, usize),
        out: &mut [f32],
    ) {
        let [crop_h, crop_w] = self.crop_size;
        let plane = crop_h * crop_w;
        let (red, rest) = out.split_at_mut(plane);
        let (green, blue) = rest.split_at_mut(plane);
        for (channel, lut) in [&mut *red, &mut *green, &mut *blue]
            .into_iter()
            .zip(&self.lut)
        {
            channel[..dst_y * crop_w].fill(lut[0]);
            channel[(dst_y + rows) * crop_w..].fill(lut[0]);
            for line in channel[dst_y * crop_w..(dst_y + rows) * crop_w].chunks_exact_mut(crop_w) {
                line[..dst_x].fill(lut[0]);
                line[dst_x + cols..].fill(lut[0]);
            }
        }
        let [r, g, b] = &self.lut;
        for y in 0..rows {
            let src = ((src_y + y) * stride + src_x) * 3;
            let dst = (dst_y + y) * crop_w + dst_x;
            let pixels = rgb[src..src + cols * 3].chunks_exact(3);
            let planes = (red[dst..dst + cols].iter_mut())
                .zip(&mut green[dst..dst + cols])
                .zip(&mut blue[dst..dst + cols]);
            for (((red, green), blue), px) in planes.zip(pixels) {
                (*red, *green, *blue) = (r[px[0] as usize], g[px[1] as usize], b[px[2] as usize]);
            }
        }
    }
}

/// One axis of the center crop: `(source start, destination start, length)`.
/// A side at least `crop` long starts at `(size - crop) / 2` on both backends.
/// A shorter side is centered in zeros, and the backends put an odd padding
/// pixel on opposite ends: torchvision's `center_crop` pads `pad / 2` before
/// the image, transformers' NumPy `center_crop` `ceil(pad / 2)`.
fn crop_axis(size: usize, crop: usize, resample: Resampler) -> (usize, usize, usize) {
    if size >= crop {
        return ((size - crop) / 2, 0, crop);
    }
    let pad = crop - size;
    let before = match resample {
        Resampler::AtenU8 => pad / 2,
        Resampler::Pil => pad.div_ceil(2),
    };
    (0, before, size)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_parameters_and_empty_images() {
        let new = |edge, crop, std| ClipPipeline::new(edge, crop, [0.5; 3], std, Resampler::Pil);
        assert!(new(0, [1, 1], [0.5; 3]).is_err());
        assert!(new(1, [0, 1], [0.5; 3]).is_err());
        assert!(new(1, [1, 1], [0.5, 0.0, 0.5]).is_err());
        assert!(new(1, [1, 1], [0.5, f32::NAN, 0.5]).is_err());
        let clip = new(1, [1, 1], [0.5; 3]).unwrap();
        assert!(clip.pixel_values(&[], 0, 5).is_err());
        assert!(clip.pixel_values(&[0; 5], 1, 2).is_err());
    }
}
