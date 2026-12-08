// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SGLang's own Qwen-VL video step on its default processor
//! (`preprocess_video_sync` in SGLang's `qwen_vl_media_processing.py`): it
//! keeps some frames of the clip and resizes them. HF's processor then sizes
//! the kept frames again with [`Qwen3VlVideo`](super::Qwen3VlVideo).

use super::MAX_RATIO;
use crate::video::sample::linspace;
use crate::{MmError, Result};

/// The values that SGLang's Qwen-VL video step reads, as SGLang 1.0.0 defines
/// them in module constants: `FPS`, `FPS_MIN_FRAMES`, `FPS_MAX_FRAMES`,
/// `FRAME_FACTOR`, `IMAGE_FACTOR`, `VIDEO_MIN_PIXELS`, `VIDEO_MAX_PIXELS`
/// and `VIDEO_TOTAL_PIXELS` (which the `VIDEO_MAX_PIXELS` environment
/// variable sets). No checkpoint file holds them, so the caller passes them.
///
/// This step does not model a worker that sets `mm_process_config["video"]`.
/// That config can ask for `nframes` or `resized_height` and `resized_width`,
/// and an explicit `max_pixels` there caps the frame a second time. It does not
/// model `--enable-token-space-processor` either: that route picks and sizes
/// Qwen3-VL frames with its own rule.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SglangQwenVideoPreprocess {
    /// Frames to keep per second of video.
    pub fps: f64,
    /// Lower bound on the kept frame count, rounded up to `frame_factor`.
    pub min_frames: u64,
    /// Upper bound on the kept frame count, rounded down to `frame_factor`.
    pub max_frames: u64,
    /// The kept frame count is a multiple of this.
    pub frame_factor: u64,
    /// Each resized side is a multiple of this.
    pub image_factor: usize,
    /// Lower bound on the pixels of one resized frame.
    pub min_pixels: usize,
    /// Upper bound on the pixels of one resized frame.
    pub max_pixels: usize,
    /// Pixel budget of the clip: each group of `frame_factor` kept frames
    /// gets an even share, as one frame. A negative budget in SGLang gives the
    /// same sizes as 0: pass 0 for it.
    pub total_pixels: usize,
}

/// Frame and pixel counts up to this convert to `f64` exactly, so the float
/// arithmetic below equals SGLang's on Python integers.
const EXACT_F64: u64 = 1 << 53;

impl SglangQwenVideoPreprocess {
    /// Refuses a zero factor, `min_frames` or `min_pixels`, bounds out of
    /// order, an `fps` that is not positive and finite, and pixel bounds above
    /// 2^53, where `f64` math can differ from SGLang's integer math.
    /// `frame_indices` checks only the frame values, and `resize` only the
    /// pixel values and `frame_factor`.
    pub fn validate(&self) -> Result<()> {
        self.check_frames()?;
        self.check_pixels()
    }

    fn check_frames(&self) -> Result<()> {
        if self.frame_factor == 0
            || self.min_frames == 0
            || self.max_frames < self.min_frames
            || !(self.fps.is_finite() && self.fps > 0.0)
        {
            return Err(self.invalid());
        }
        Ok(())
    }

    fn check_pixels(&self) -> Result<()> {
        let exact = |pixels: usize| pixels as u64 <= EXACT_F64;
        if self.image_factor == 0
            || self.frame_factor == 0
            || self.min_pixels == 0
            || self.max_pixels < self.min_pixels
            || !(exact(self.max_pixels) && exact(self.total_pixels))
        {
            return Err(self.invalid());
        }
        Ok(())
    }

    fn invalid(&self) -> MmError {
        MmError::invalid_input(format!("qwen_vl: invalid SGLang video values {self:?}"))
    }

    /// The frames that SGLang keeps from a clip of `total_frames` frames at
    /// `source_fps`, as the worker's decoder reports them: torchcodec's frame
    /// count and `average_fps`, or decord's frame count and `get_avg_fps()`
    /// when torchcodec fails to import. The two decoders can report a different
    /// fps for one variable-rate clip.
    /// SGLang runs `smart_nframes`, then
    /// `np.unique(np.linspace(0, total_frames - 1, n, dtype=np.int64))`.
    ///
    /// HF keeps `int(total_frames / source_fps * self.fps)` frames instead, so
    /// the two can keep a different number of frames from the same clip. A clip
    /// with fewer than `frame_factor` frames is an error, as in SGLang, and so
    /// is a clip of more than 2^53 frames.
    pub fn frame_indices(&self, total_frames: u64, source_fps: f64) -> Result<Vec<u64>> {
        self.check_frames()?;
        if !(source_fps.is_finite() && source_fps > 0.0) {
            return Err(MmError::invalid_input(format!(
                "qwen_vl: SGLang video fps must be positive and finite, got {source_fps}"
            )));
        }
        if total_frames > EXACT_F64 {
            return Err(MmError::invalid_input(format!(
                "qwen_vl: a video of {total_frames} frames is out of range"
            )));
        }
        let factor = self.frame_factor;
        let min_frames = self.min_frames.div_ceil(factor).saturating_mul(factor);
        let max_frames = self.max_frames.min(total_frames) / factor * factor;
        let wanted = (total_frames as f64 / source_fps * self.fps)
            .max(min_frames as f64)
            .min(max_frames as f64);
        let n = (wanted / factor as f64).floor() as u64 * factor;
        if n < factor {
            return Err(MmError::invalid_input(format!(
                "qwen_vl: SGLang keeps no frames from a video of {total_frames} frames"
            )));
        }
        let mut indices = Vec::new();
        usize::try_from(n)
            .ok()
            .and_then(|len| indices.try_reserve_exact(len).ok())
            .ok_or_else(|| {
                MmError::limit_exceeded(format!(
                    "qwen_vl: cannot allocate {n} SGLang frame indices"
                ))
            })?;
        indices.extend(linspace(0, total_frames - 1, n));
        indices.dedup();
        Ok(indices)
    }

    /// The `(height, width)` that SGLang resizes each of `num_frames` kept
    /// frames of `(height, width)` to, with `smart_resize`. Its frame maximum
    /// shrinks as `total_pixels` spreads over more frames, and can be fractional.
    /// SGLang reads `height` and `width` from the decoded frames, so pass the
    /// size that the worker's decoder returns, after any rotation it applies,
    /// not the coded size from the container.
    ///
    /// Unlike HF's video resize, the bounds apply to one frame, and a side that
    /// floors to zero is not raised to `image_factor`: that size is an error
    /// here, and torchvision refuses it in SGLang. More than 2^53 frames, or a
    /// frame that has or rounds to more than 2^53 pixels, is an error too.
    pub fn resize(&self, num_frames: usize, height: usize, width: usize) -> Result<(usize, usize)> {
        self.check_pixels()?;
        if num_frames == 0 {
            return Err(MmError::invalid_input(
                "qwen_vl: SGLang video has no frames to resize",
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
        let factor = self.image_factor;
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
            return Err(MmError::invalid_input(format!(
                "absolute aspect ratio must be smaller than {MAX_RATIO}, got {ratio}"
            )));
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
                "qwen_vl: SGLang resizes the {height}x{width} frame to {h_bar}x{w_bar}"
            )));
        }
        Ok((h_bar, w_bar))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// SGLang 1.0.0's defaults.
    const SGLANG: SglangQwenVideoPreprocess = SglangQwenVideoPreprocess {
        fps: 2.0,
        min_frames: 4,
        max_frames: 768,
        frame_factor: 2,
        image_factor: 28,
        min_pixels: 128 * 28 * 28,
        max_pixels: 768 * 28 * 28,
        total_pixels: 90_316_800,
    };

    #[test]
    fn frame_and_pixel_values_fail_their_own_step() {
        let no_factor = SglangQwenVideoPreprocess {
            frame_factor: 0,
            ..SGLANG
        };
        assert!(no_factor.frame_indices(60, 30.0).is_err());
        assert!(no_factor.resize(4, 240, 320).is_err());
        let frames_only = [
            SglangQwenVideoPreprocess {
                max_frames: 3,
                ..SGLANG
            },
            SglangQwenVideoPreprocess {
                fps: f64::NAN,
                ..SGLANG
            },
        ];
        for bad in frames_only {
            assert!(bad.frame_indices(60, 30.0).is_err(), "{bad:?}");
            assert_eq!(bad.resize(4, 240, 320).unwrap(), (280, 392), "{bad:?}");
        }
        let mut pixels_only = vec![
            SglangQwenVideoPreprocess {
                image_factor: 0,
                ..SGLANG
            },
            SglangQwenVideoPreprocess {
                max_pixels: 1,
                ..SGLANG
            },
        ];
        if let Ok(total_pixels) = usize::try_from(EXACT_F64 + 1) {
            pixels_only.push(SglangQwenVideoPreprocess {
                total_pixels,
                ..SGLANG
            });
        }
        for bad in pixels_only {
            assert!(bad.resize(4, 240, 320).is_err(), "{bad:?}");
            assert_eq!(
                bad.frame_indices(60, 30.0).unwrap(),
                [0, 19, 39, 59],
                "{bad:?}"
            );
        }
        assert!(SGLANG.frame_indices(60, 0.0).is_err());
        assert!(SGLANG.frame_indices(EXACT_F64 + 1, 30.0).is_err());
        assert!(SGLANG.resize(0, 240, 320).is_err());
        if let Ok(frames) = usize::try_from(EXACT_F64 + 1) {
            assert!(SGLANG.resize(frames, 240, 320).is_err());
        }
    }

    #[test]
    fn frame_indices_that_cannot_be_allocated_exceed_the_limit() {
        let sglang = SglangQwenVideoPreprocess {
            max_frames: EXACT_F64,
            ..SGLANG
        };
        let picked = sglang.frame_indices(EXACT_F64, 1.0);
        assert!(
            matches!(picked, Err(MmError::LimitExceeded { .. })),
            "{picked:?}"
        );
    }
}
