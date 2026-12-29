// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A resize that a host can run on each kept Qwen-VL video frame before the
//! checkpoint's video processor sizes the frames again with
//! [`Qwen3VlVideo`](super::Qwen3VlVideo).

use super::MAX_RATIO;
use crate::video::sample::EXACT_F64;
use crate::{MmError, Result, error_text};

/// `smart_resize` on one frame under a clip budget: each side a multiple of
/// `factor`, scaled into a pixel range. The range starts at `min_pixels`. It
/// ends at the smaller of `max_pixels` and the frame's share of `total_pixels`,
/// or at `trunc(min_pixels * 1.05)` when that is larger, even above
/// `max_pixels`. Rounding each side to `factor` can leave a frame outside that
/// range. The values are fixed per host: a request that sets a
/// frame count, a frame size or other pixel bounds needs more than this.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoPreResize {
    /// Each resized side is a multiple of this.
    pub factor: usize,
    /// A smaller frame scales up toward this many pixels.
    pub min_pixels: usize,
    /// A larger frame scales down toward this many pixels.
    pub max_pixels: usize,
    /// Pixel budget of the clip: each group of `frame_factor` kept frames gets
    /// an even share, as one frame. Pass 0 for a negative budget: both give the
    /// same sizes.
    pub total_pixels: usize,
    pub frame_factor: u64,
}

impl VideoPreResize {
    /// Refuses a zero factor or `min_pixels`, bounds out of order, and pixel
    /// bounds above 2^53, where `f64` math can differ from integer math.
    pub fn validate(&self) -> Result<()> {
        let exact = |pixels: usize| pixels as u64 <= EXACT_F64;
        if self.factor == 0
            || self.frame_factor == 0
            || self.min_pixels == 0
            || self.max_pixels < self.min_pixels
            || !(exact(self.max_pixels) && exact(self.total_pixels))
        {
            return Err(MmError::invalid_input(format!(
                "qwen_vl: invalid video pre-resize {self:?}"
            )));
        }
        Ok(())
    }

    /// The `(height, width)` that each of `num_frames` kept frames of
    /// `(height, width)` resizes to. The frame maximum shrinks as
    /// `total_pixels` spreads over more frames, and can be fractional. Pass the
    /// size that the host's decoder returns, after any rotation it applies, not
    /// the coded size from the container.
    ///
    /// Unlike HF's video resize, the bounds apply to one frame, and a side that
    /// floors to zero is not raised to `factor`: that size is an error here, as
    /// torchvision refuses it. More than 2^53 frames, or a frame that has or
    /// rounds to more than 2^53 pixels, is an error too.
    pub fn resize(&self, num_frames: usize, height: usize, width: usize) -> Result<(usize, usize)> {
        self.validate()?;
        if num_frames == 0 {
            return Err(MmError::invalid_input(
                "qwen_vl: video has no frames to resize",
            ));
        }
        if num_frames as u64 > EXACT_F64 {
            return Err(MmError::invalid_input(format!(
                "qwen_vl: a video of {num_frames} frames is out of range"
            )));
        }
        if height == 0 || width == 0 {
            return Err(MmError::invalid_input("empty video frame"));
        }
        let factor = self.factor;
        let rounded = |side: usize| {
            ((side as f64 / factor as f64).round_ties_even() as usize)
                .saturating_mul(factor)
                .max(factor)
        };
        let (mut h_bar, mut w_bar) = (rounded(height), rounded(width));
        let pixels = |h: usize, w: usize| h as u128 * w as u128;
        if pixels(height, width).max(pixels(h_bar, w_bar)) > u128::from(EXACT_F64) {
            return Err(MmError::invalid_input(format!(
                "qwen_vl: video frame {height}x{width} is out of range"
            )));
        }
        let (h, w, f) = (height as f64, width as f64, factor as f64);
        let ratio = h.max(w) / h.min(w);
        if ratio > MAX_RATIO {
            return Err(MmError::invalid_input(error_text(format_args!(
                "absolute aspect ratio must be smaller than {MAX_RATIO}, got {ratio}"
            ))));
        }
        let min_pixels = self.min_pixels as f64;
        let max_pixels = (self.max_pixels as f64)
            .min(self.total_pixels as f64 / num_frames as f64 * self.frame_factor as f64)
            .max((min_pixels * 1.05).trunc());
        let rounded_pixels = pixels(h_bar, w_bar) as f64;
        if rounded_pixels > max_pixels {
            let beta = (h * w / max_pixels).sqrt();
            h_bar = (h / beta / f).floor() as usize * factor;
            w_bar = (w / beta / f).floor() as usize * factor;
        } else if rounded_pixels < min_pixels {
            let beta = (min_pixels / (h * w)).sqrt();
            h_bar = (h * beta / f).ceil() as usize * factor;
            w_bar = (w * beta / f).ceil() as usize * factor;
        }
        if h_bar == 0 || w_bar == 0 {
            return Err(MmError::invalid_input(format!(
                "qwen_vl: the {height}x{width} video frame resizes to {h_bar}x{w_bar}"
            )));
        }
        Ok((h_bar, w_bar))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PRE_RESIZE: VideoPreResize = VideoPreResize {
        factor: 28,
        min_pixels: 128 * 28 * 28,
        max_pixels: 768 * 28 * 28,
        total_pixels: 90_316_800,
        frame_factor: 2,
    };

    #[test]
    fn invalid_values_and_inputs_are_errors() {
        let mut bad = vec![
            VideoPreResize {
                factor: 0,
                ..PRE_RESIZE
            },
            VideoPreResize {
                frame_factor: 0,
                ..PRE_RESIZE
            },
            VideoPreResize {
                min_pixels: 0,
                ..PRE_RESIZE
            },
            VideoPreResize {
                max_pixels: 1,
                ..PRE_RESIZE
            },
        ];
        if let Ok(total_pixels) = usize::try_from(EXACT_F64 + 1) {
            bad.push(VideoPreResize {
                total_pixels,
                ..PRE_RESIZE
            });
        }
        for values in bad {
            assert!(values.validate().is_err(), "{values:?}");
            assert!(values.resize(4, 240, 320).is_err(), "{values:?}");
        }
        assert_eq!(PRE_RESIZE.resize(4, 240, 320).unwrap(), (280, 392));
        assert!(PRE_RESIZE.resize(0, 240, 320).is_err());
        assert!(PRE_RESIZE.resize(4, 0, 320).is_err());
        if let Ok(frames) = usize::try_from(EXACT_F64 + 1) {
            assert!(PRE_RESIZE.resize(frames, 240, 320).is_err());
        }
    }
}
