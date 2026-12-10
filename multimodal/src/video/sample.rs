// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Frame rules: which source frames a model's processor keeps from a clip,
//! from the source frame count and rate alone. A host decodes the frames that
//! [`plan_frames`] returns, and a router lays out the prompt from them without
//! pixels.

use super::VideoOptions;
use crate::{MmError, Result};

/// Frame counts up to this convert to `f64` exactly.
pub(crate) const EXACT_F64: u64 = 1 << 53;

/// Which source frames a processor keeps from a clip.
/// [`ProcessorSpec::frame_rule`](crate::registry::ProcessorSpec::frame_rule)
/// gives the rule of a checkpoint's processor.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum FrameRule {
    Uniform(UniformFrames),
    GlmWalk(GlmWalk),
}

/// `fps` frames per second of source time, spread evenly over the clip,
/// within `min_frames..=max_frames`. When `min_frames` is above
/// `max_frames`, `max_frames` wins.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UniformFrames {
    pub fps: f64,
    pub min_frames: u64,
    pub max_frames: u64,
    pub count: CountRule,
    pub rounding: Rounding,
}

/// How [`UniformFrames`] turns `total_frames / source_fps * fps` into a frame
/// count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CountRule {
    /// Truncate, raise to `min_frames`, then cap at `max_frames` and at the
    /// clip's frame count. The count can be odd.
    Trunc,
    /// Clamp between `min_frames` rounded up and `max_frames` (first capped at
    /// the clip's frame count) rounded down to a multiple of the factor, then
    /// round down to a multiple. A clip that keeps fewer frames than the factor
    /// is an error.
    FloorToFactor(u64),
}

/// How each point of `linspace(0, total_frames - 1, n)` in `f64` becomes a
/// frame index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Rounding {
    /// Round half to even, as `np.linspace(...).round()` does.
    RoundF64,
    /// Truncate, as `np.linspace(..., dtype=np.int64)` does, then drop
    /// repeated indices.
    TruncF64Unique,
}

/// GLM-5.3-Flash's walk over the clip: the first frame at or after each
/// `1 / fps` boundary up to the last whole second, refilled by a truncated
/// linspace when that gives too few or too many, and repeated indices dropped.
/// That count is `trunc(duration * fps)`, at most `max_frames` and at least 1,
/// with `duration = total_frames / source_fps`. An odd count then repeats the
/// last frame, so a plan can hold `max_frames + 1` frames.
///
/// It equals transformers' `Glm5NextVideoProcessor.sample_frames` except on
/// clips shorter than `1 / fps`, where transformers keeps no frame and this
/// keeps the first frame twice.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlmWalk {
    pub fps: f64,
    pub max_frames: u32,
}

impl FrameRule {
    /// Refuses a rate that is not positive and finite, a `min_frames` or
    /// `max_frames` of 0, and a factor of 0.
    pub fn validate(&self) -> Result<()> {
        let rate = |fps: f64| fps.is_finite() && fps > 0.0;
        let valid = match self {
            FrameRule::Uniform(rule) => {
                rate(rule.fps)
                    && rule.min_frames > 0
                    && rule.max_frames > 0
                    && rule.count != CountRule::FloorToFactor(0)
            }
            FrameRule::GlmWalk(rule) => rate(rule.fps) && rule.max_frames > 0,
        };
        if !valid {
            return Err(MmError::invalid_input(format!(
                "invalid frame rule {self:?}"
            )));
        }
        Ok(())
    }

    /// The rule under a request's `options`, as the processors read them:
    /// `fps` replaces the rule's rate, and `max_frames` lowers the rule's cap
    /// but never raises it. `num_frames` is an error, because the rule picks
    /// the count.
    pub fn limit(&self, options: &VideoOptions) -> Result<Self> {
        self.validate()?;
        options.validate()?;
        if options.num_frames.is_some() {
            return Err(MmError::invalid_input(
                "video num_frames cannot be combined with the model's frame rule",
            ));
        }
        Ok(match *self {
            FrameRule::Uniform(rule) => FrameRule::Uniform(UniformFrames {
                fps: options.fps.unwrap_or(rule.fps),
                max_frames: options
                    .max_frames
                    .map_or(rule.max_frames, |max| max.min(rule.max_frames)),
                ..rule
            }),
            FrameRule::GlmWalk(rule) => FrameRule::GlmWalk(GlmWalk {
                fps: options.fps.unwrap_or(rule.fps),
                max_frames: options.max_frames.map_or(rule.max_frames, |max| {
                    u32::try_from(max).unwrap_or(u32::MAX).min(rule.max_frames)
                }),
            }),
        })
    }
}

/// The source frames that `rule` keeps from a clip of `total_frames` frames at
/// `source_fps`, in order. Pass what the host's decoder reports, such as
/// torchcodec's frame count and `average_fps`: two decoders can report a
/// different rate for one variable-rate clip. A clip of more than 2^53 frames
/// is an error, and a count that cannot be allocated exceeds the limit.
pub fn plan_frames(rule: &FrameRule, total_frames: u64, source_fps: f64) -> Result<Vec<u64>> {
    rule.validate()?;
    if total_frames == 0 {
        return Err(MmError::invalid_input("video has no frames"));
    }
    if total_frames > EXACT_F64 {
        return Err(MmError::invalid_input(format!(
            "a video of {total_frames} frames is out of range"
        )));
    }
    let duration = total_frames as f64 / source_fps;
    if !(source_fps.is_finite() && source_fps > 0.0 && duration.is_finite()) {
        return Err(MmError::invalid_input(format!(
            "video fps must be positive and finite, got {source_fps}"
        )));
    }
    match rule {
        FrameRule::Uniform(rule) => {
            let n = rule.frame_count(total_frames, duration)?;
            match rule.rounding {
                Rounding::RoundF64 => {
                    let mut indices = reserve(n)?;
                    indices.extend(rounded_linspace(total_frames, n));
                    Ok(indices)
                }
                Rounding::TruncF64Unique => distinct_linspace(0, total_frames - 1, n),
            }
        }
        FrameRule::GlmWalk(rule) => rule.frame_indices(total_frames, source_fps, duration),
    }
}

/// An empty list with room for `len` frame indices.
fn reserve(len: u64) -> Result<Vec<u64>> {
    let mut indices = Vec::new();
    usize::try_from(len)
        .ok()
        .and_then(|len| indices.try_reserve_exact(len).ok())
        .ok_or_else(|| MmError::limit_exceeded(format!("cannot allocate {len} frame indices")))?;
    Ok(indices)
}

impl UniformFrames {
    fn frame_count(&self, total_frames: u64, duration: f64) -> Result<u64> {
        let wanted = duration * self.fps;
        match self.count {
            // Python's `int` raises on an infinite count.
            CountRule::Trunc if !wanted.is_finite() => Err(MmError::invalid_input(format!(
                "a video of {total_frames} frames at {duration} s is out of range"
            ))),
            // `as` saturates, as Python's unbounded `int` does under the caps.
            CountRule::Trunc => Ok((wanted as u64)
                .max(self.min_frames)
                .min(self.max_frames)
                .min(total_frames)),
            CountRule::FloorToFactor(factor) => {
                let min_frames = self.min_frames.div_ceil(factor).saturating_mul(factor);
                let max_frames = self.max_frames.min(total_frames) / factor * factor;
                let wanted = wanted.max(min_frames as f64).min(max_frames as f64);
                let n = (wanted / factor as f64).floor() as u64 * factor;
                if n < factor {
                    return Err(MmError::invalid_input(format!(
                        "a video of {total_frames} frames keeps fewer than {factor} frames"
                    )));
                }
                Ok(n)
            }
        }
    }
}

impl GlmWalk {
    fn frame_indices(&self, total_frames: u64, fps: f64, duration: f64) -> Result<Vec<u64>> {
        let target_fps = self.fps;
        let extract = ((duration * target_fps) as u64)
            .min(u64::from(self.max_frames))
            .max(1);
        let (per_frame, interval, max_second) = (1.0 / fps, 1.0 / target_fps, duration.trunc());
        let reached = |index: u64, current: f64| index as f64 * per_frame >= current;
        // One frame per boundary before `max_second`, and one slot for the odd repeat.
        let boundaries = ((max_second * target_fps) as u64).saturating_add(2);
        let mut indices = reserve(boundaries.min(extract + 1).min(total_frames) + 1)?;
        let (mut next, mut current) = (0, 0.0);
        // Beyond `extract` picks, the linspace over the whole clip below replaces
        // them, so the walk stops there whatever the metadata claims.
        while indices.len() as u64 <= extract {
            let mut index = next.max(((current * fps).ceil() as u64).min(total_frames));
            while index > next && reached(index - 1, current) {
                index -= 1;
            }
            while index < total_frames && !reached(index, current) {
                index += 1;
            }
            if index == total_frames {
                break;
            }
            current += interval;
            indices
                .try_reserve(1)
                .map_err(|_| MmError::limit_exceeded("cannot allocate the GLM walk"))?;
            indices.push(index);
            if current >= max_second {
                break;
            }
            next = index + 1;
        }
        let kept = indices.len() as u64;
        if kept < extract {
            indices = distinct_linspace(indices[0], indices[indices.len() - 1], extract)?;
        } else if kept > extract {
            indices = distinct_linspace(0, total_frames - 1, extract)?;
        }
        if indices.len() % 2 == 1 {
            indices
                .try_reserve_exact(1)
                .map_err(|_| MmError::limit_exceeded("cannot allocate the GLM walk"))?;
            indices.push(indices[indices.len() - 1]);
        }
        Ok(indices)
    }
}

/// Point `i` of `np.linspace(start, end, num)` in `f64`.
fn point(start: u64, end: u64, num: u64, i: u64) -> f64 {
    if i == num - 1 && num > 1 {
        return end as f64;
    }
    let step = if num == 1 {
        0.0
    } else {
        (end - start) as f64 / (num - 1) as f64
    };
    // numpy multiplies by the step and pins the last point; `end * i / (num - 1)`
    // differs on exact halves (26 frames, 23 samples, i = 11).
    i as f64 * step + start as f64
}

/// The distinct values of `np.linspace(start, end, num, dtype=int)`, in order.
/// `num` can far exceed the span, so a binary search finds each next value.
fn distinct_linspace(start: u64, end: u64, num: u64) -> Result<Vec<u64>> {
    let at = |i: u64| point(start, end, num, i) as u64;
    let mut indices = reserve(num.min(end - start + 1))?;
    let mut i = 0;
    loop {
        let value = at(i);
        indices.push(value);
        if value >= end || i + 1 == num {
            return Ok(indices);
        }
        // The last point is `end`, above `value`.
        let (mut low, mut high) = (i + 1, num - 1);
        if at(low) > value {
            high = low;
        }
        while low < high {
            let middle = low + (high - low) / 2;
            if at(middle) > value {
                high = middle;
            } else {
                low = middle + 1;
            }
        }
        i = low;
    }
}

/// `np.linspace(0, total - 1, n).round()`: halves rounded to even. `total` and
/// `n` are at least 1.
pub(crate) fn rounded_linspace(total: u64, n: u64) -> impl Iterator<Item = u64> {
    // `total - 1` is rounded to an `f64` (from 2^53 up), which may round up.
    (0..n).map(move |i| (point(0, total - 1, n, i).round_ties_even() as u64).min(total - 1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::qwen_vl::QWEN3_VL_FRAMES;

    const fn walk(fps: f64, max_frames: u32) -> FrameRule {
        FrameRule::GlmWalk(GlmWalk { fps, max_frames })
    }

    const ODD_ROUND: FrameRule = FrameRule::Uniform(QWEN3_VL_FRAMES);

    fn glm(total_frames: u64, fps: f64, target_fps: f64, max_frames: u32) -> Vec<u64> {
        plan_frames(&walk(target_fps, max_frames), total_frames, fps).unwrap()
    }

    #[test]
    fn max_frames_wins_over_a_higher_min_frames() {
        let crossed = FrameRule::Uniform(UniformFrames {
            max_frames: 2,
            ..QWEN3_VL_FRAMES
        });
        assert_eq!(plan_frames(&crossed, 60, 30.0).unwrap(), [0, 59]);
    }

    #[test]
    fn invalid_rules_and_clocks_are_errors() {
        let bad = |fps, min_frames, count| {
            FrameRule::Uniform(UniformFrames {
                fps,
                min_frames,
                count,
                ..QWEN3_VL_FRAMES
            })
        };
        for rule in [
            bad(0.0, 4, CountRule::Trunc),
            bad(f64::NAN, 4, CountRule::Trunc),
            bad(2.0, 0, CountRule::Trunc),
            bad(2.0, 4, CountRule::FloorToFactor(0)),
            walk(0.0, 2048),
            walk(2.0, 0),
        ] {
            assert!(plan_frames(&rule, 60, 30.0).is_err(), "{rule:?}");
            assert!(rule.limit(&VideoOptions::default()).is_err(), "{rule:?}");
        }
        // At 1e-309 fps the duration is infinite; at 3e-308 the duration is
        // finite and the count is infinite.
        for (frames, fps) in [
            (0, 30.0),
            (60, 0.0),
            (60, f64::NAN),
            (1, 1e-309),
            (4, 3e-308),
            (EXACT_F64 + 1, 30.0),
        ] {
            assert!(
                plan_frames(&ODD_ROUND, frames, fps).is_err(),
                "{frames} {fps}"
            );
        }
    }

    #[test]
    fn frame_indices_that_cannot_be_allocated_exceed_the_limit() {
        let rule = FrameRule::Uniform(UniformFrames {
            fps: 1.0,
            min_frames: 1,
            max_frames: EXACT_F64,
            count: CountRule::FloorToFactor(2),
            rounding: Rounding::TruncF64Unique,
        });
        let picked = plan_frames(&rule, EXACT_F64, 1.0);
        assert!(
            matches!(picked, Err(MmError::LimitExceeded { .. })),
            "{picked:?}"
        );
    }

    #[test]
    fn a_request_replaces_the_rate_and_lowers_the_cap() {
        let options = |fps, max_frames, num_frames| VideoOptions {
            fps,
            max_frames,
            num_frames,
        };
        assert_eq!(
            ODD_ROUND.limit(&options(Some(4.0), Some(2), None)).unwrap(),
            FrameRule::Uniform(UniformFrames {
                fps: 4.0,
                max_frames: 2,
                ..QWEN3_VL_FRAMES
            })
        );
        assert_eq!(
            ODD_ROUND.limit(&options(None, Some(10_000), None)).unwrap(),
            ODD_ROUND
        );
        assert_eq!(
            ODD_ROUND.limit(&VideoOptions::default()).unwrap(),
            ODD_ROUND
        );
        assert_eq!(
            walk(2.0, 2048)
                .limit(&options(Some(4.0), Some(u64::MAX), None))
                .unwrap(),
            walk(4.0, 2048)
        );
        assert_eq!(
            walk(2.0, 2048)
                .limit(&options(None, Some(4), None))
                .unwrap(),
            walk(2.0, 4)
        );
        assert!(ODD_ROUND.limit(&options(None, None, Some(8))).is_err());
        assert!(ODD_ROUND.limit(&options(Some(-2.0), None, None)).is_err());
    }

    #[test]
    fn glm_walk_picks_one_frame_per_half_second() {
        assert_eq!(glm(90, 30.0, 2.0, 2048), [0, 15, 30, 45, 60, 75]);
    }

    #[test]
    fn glm_walk_refills_deduplicates_and_evens_the_count() {
        // 2.5 s: the loop stops at 2 s with 4 frames, linspace refills 5, and
        // the odd count repeats the last.
        assert_eq!(glm(25, 10.0, 2.0, 2048), [0, 3, 7, 11, 15, 15]);
        // 1 fps source: linspace repeats frames, which are then removed.
        assert_eq!(glm(4, 1.0, 2.0, 2048), [0, 1, 2, 3]);
        // Under 0.5 s: one frame, kept twice.
        assert_eq!(glm(6, 30.0, 2.0, 2048), [0, 0]);
        // max_frames caps the count: linspace over the whole clip.
        assert_eq!(glm(300, 30.0, 2.0, 4), [0, 99, 199, 299]);
    }

    #[test]
    fn glm_walk_jumps_between_boundaries_on_huge_metadata() {
        assert_eq!(
            glm(1_000_000_000_000, 1e9, 2.0, 2048),
            (0..2000).map(|i| i * 500_000_000).collect::<Vec<_>>()
        );
        // A rate far above the clock keeps the one frame.
        assert_eq!(glm(1, 1.0, 1e20, 2048), [0, 0]);
        // 1e12 boundaries: the walk stops past max_frames picks.
        assert_eq!(
            glm(1_000_000_000_000, 1.0, 2.0, 2048),
            distinct_linspace(0, 999_999_999_999, 2048).unwrap()
        );
    }

    #[test]
    fn distinct_linspace_jumps_over_repeated_points() {
        // Past 2^52 the f64 points round to two integers.
        assert_eq!(
            distinct_linspace(1 << 52, (1 << 52) + 1, u32::MAX.into()).unwrap(),
            [1 << 52, (1 << 52) + 1]
        );
    }

    /// The reference walk on 197 cases, as
    /// `tests/fixtures/video/generate.py` records it.
    #[test]
    fn glm_walk_matches_the_reference() {
        let table = include_str!("../../tests/fixtures/video/glm_walk_frames.txt");
        for line in table.lines() {
            let (case, picks) = line.split_once(": ").unwrap();
            let case: Vec<&str> = case.split(' ').collect();
            let picked = glm(
                case[0].parse().unwrap(),
                case[1].parse().unwrap(),
                case[2].parse().unwrap(),
                case[3].parse().unwrap(),
            );
            let want: Vec<u64> = picks.split(' ').map(|i| i.parse().unwrap()).collect();
            assert_eq!(picked, want, "{line}");
        }
        assert_eq!(table.lines().count(), 197);
    }
}
