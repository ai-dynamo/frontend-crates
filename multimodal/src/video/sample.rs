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
    Stride(StrideFrames),
    Linspace(LinspaceFrames),
    Midpoints(Midpoints),
}

/// `fps` frames per second of source time, spread evenly over the clip,
/// within `min_frames..=max_frames`. When `min_frames` is above
/// `max_frames`, `max_frames` wins.
#[derive(Clone, Copy, Debug, PartialEq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UniformFrames {
    pub fps: f64,
    pub min_frames: u64,
    pub max_frames: u64,
    /// A frame count that replaces `fps` and `min_frames`, as a request's
    /// `num_frames` does. [`CountRule`] says how it becomes the count. A count
    /// above `max_frames`, before or after that rounding, is `LimitExceeded`.
    pub num_frames: Option<u64>,
    pub count: CountRule,
    pub rounding: Rounding,
}

/// How [`UniformFrames`] turns `total_frames / source_fps * fps` into a frame
/// count.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum CountRule {
    /// Truncate, raise to `min_frames`, then cap at `max_frames` and at the
    /// clip's frame count. The count can be odd. A `num_frames` is the count,
    /// even above the clip's frame count, as in HF's `sample_frames`.
    Trunc,
    /// Clamp between `min_frames` rounded up and `max_frames` (first capped at
    /// the clip's frame count) rounded down to a multiple of the factor, then
    /// round down to a multiple. A clip that keeps fewer frames than the factor
    /// is an error. A `num_frames` is rounded to the nearest multiple, a tie to
    /// the even quotient as in qwen-vl-utils' `smart_nframes`, and must be
    /// from the factor up to the clip's frame count.
    FloorToFactor(u64),
}

/// How each point of `linspace(0, total_frames - 1, n)` becomes a frame index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Rounding {
    /// Round half to even, as `np.linspace(...).round()` does.
    RoundF64,
    /// Round half to even the points of an `f32` linspace, as
    /// `torch.linspace(...).round()` does in torch 2.15's AVX2 CPU kernels,
    /// where each point of the upper half is one fused multiply-add. Its scalar
    /// kernels can round a point the other way. A clip of more than 2^24 frames
    /// is an error.
    RoundF32,
    /// Truncate, as `np.linspace(..., dtype=np.int64)` does, then drop
    /// repeated indices.
    TruncF64Unique,
}

/// GLM-5.3-Flash's walk over the clip: the first frame at or after each
/// `1 / (fps * step_divisor)` boundary up to the last whole second of the
/// clip's duration, refilled by a truncated linspace when that gives too few or
/// too many, and repeated indices dropped. That count is
/// `trunc(duration * fps)`, at most `max_frames`. A clip with fewer frames than
/// that count, or a count of 0, follows `sparse_clip`. An odd count then
/// repeats the last frame, so a plan can hold `max_frames + 1` frames.
///
/// With [`SparseClip::KeepAll`] and `step_divisor` 1 it equals transformers'
/// `Glm5NextVideoProcessor.sample_frames`, and with `step_divisor` 2 vLLM's
/// `Glm5NextVideoBackend` (04493a5).
#[derive(Clone, Copy, Debug, PartialEq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GlmWalk {
    pub fps: f64,
    pub max_frames: u32,
    pub step_divisor: u32,
    pub sparse_clip: SparseClip,
}

/// vLLM's two steps for HY4-VL. Its `opencv` loader keeps `loader_frames`
/// frames, and with `loader_fps` at most that many per second of the clip, on
/// a truncated linspace. When the loader keeps every frame, the processor then
/// keeps `trunc(duration * fps)` frames, within `min_frames..=max_frames` and
/// at most the clip's frame count: the midpoint of each of that many equal
/// segments, each end rounded half to even, so a slow clip repeats a frame.
/// Parity reference: vLLM 0.35.0 `VideoBackend.compute_frames_index_to_sample`,
/// then `HYV4VLVideoProcessor.sample_frames`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Midpoints {
    pub loader_frames: u64,
    pub loader_fps: Option<f64>,
    pub fps: f64,
    pub min_frames: u64,
    pub max_frames: u64,
}

/// What [`GlmWalk`] keeps of a clip with fewer frames than its count.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum SparseClip {
    /// Every frame. A count of 0, from a clip shorter than `1 / fps`, keeps no
    /// frame. Parity reference: transformers 528c2671, vLLM 04493a5, and SGLang
    /// 25c1c439 when its merged `max_frames` is null.
    KeepAll,
    /// What the walk keeps, as of any other clip. The walk stops at the last
    /// whole second, so it can drop the frames after it. A count of 0 becomes 1.
    /// Parity reference: SGLang 25c1c439 when its merged `max_frames` (video
    /// processor, then deployment, then request) is not null.
    Walk,
}

/// What a request `fps` does to a rule's rate in [`FrameRule::limit`]. The
/// host picks it: the checkpoint's processor replaces the rate, and a
/// deployment can cap it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RequestFps {
    /// The request rate replaces the rule's. Parity reference: transformers
    /// 528c2671, and vLLM 04493a5 once the host lowers `VideoOptions::fps` to
    /// that worker's cap (30 for Qwen3-VL).
    Replace,
    /// The lower of the two rates applies, so a request cannot raise the
    /// rule's rate. Parity reference: SGLang 25c1c439 for GLM-5.3-Flash.
    AtMost,
}

/// `num_frames` frames, frame `i` at `floor(i * total_frames / num_frames)`, as
/// transformers' `default_sample_indices_fn` picks a fixed count
/// (`np.arange(num_frames) * total_frames // num_frames`). A clip with fewer
/// frames is an error, as in transformers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StrideFrames {
    pub num_frames: u64,
}

/// vLLM's default video loader: `n = min(num_frames, total_frames,
/// trunc(duration * fps))`, at least 1, then `np.linspace(0, total_frames - 1,
/// n)` truncated. A `None` field sets no bound. Parity reference: vLLM
/// v0.35.0's `VideoBackend.compute_frames_index_to_sample`
/// (`vllm/multimodal/video.py`), the loader that `VLLM_VIDEO_LOADER_BACKEND`
/// names by default (`opencv`).
///
/// [`Self::vllm`] gives the rule for a deployment's and a request's
/// `media_io_kwargs`, and [`Self::sglang`] the rule of SGLang's
/// `sample_video_frames`, which has the same arithmetic.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinspaceFrames {
    pub num_frames: Option<u64>,
    pub fps: Option<f64>,
}

/// The `video` map of vLLM's `media_io_kwargs`, as far as its default video
/// loader reads it: the deployment's (`--media-io-kwargs`) or a request's. A
/// key that the map does not hold is `None` (so is a JSON `null`), which is
/// not the same as a key set to `-1`: vLLM's merge asks which keys a request
/// holds. Other keys are ignored: that loader reads no `max_frames`.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Deserialize)]
pub struct VllmLoaderOptions {
    /// The most frames to keep. `0` or less keeps every frame, as vLLM's
    /// `-1` does.
    #[serde(default)]
    pub num_frames: Option<i64>,
    /// Frames to keep per second of video. `0` or less sets no rate.
    #[serde(default)]
    pub fps: Option<f64>,
}

impl LinspaceFrames {
    /// The `num_frames` of vLLM's `VideoMediaIO` when no map sets one.
    pub const VLLM_NUM_FRAMES: i64 = 32;

    /// The rule that vLLM's default video loader follows for a `deployment`'s
    /// and a `request`'s `media_io_kwargs["video"]`. Parity reference: vLLM
    /// v0.35.0, `VideoMediaIO.merge_kwargs` and `VideoMediaIO.__init__`
    /// (`vllm/multimodal/media/video.py`), then `VideoBackend.load_bytes`
    /// (`vllm/multimodal/video.py`):
    ///
    /// * a request key replaces the deployment's;
    /// * a request that holds `num_frames` and no `fps` drops the
    ///   deployment's `fps`, and one that holds `fps` and no `num_frames`
    ///   drops the deployment's `num_frames`;
    /// * `num_frames` is then [`Self::VLLM_NUM_FRAMES`] when no map is left
    ///   holding one (so a request `fps` alone samples under a cap of 32,
    ///   whatever the deployment set), and `fps` is unset;
    /// * a value of `0` or less sets no bound.
    ///
    /// A host that decodes for a vLLM worker passes the worker's own
    /// deployment map. Errors ([`MmError::InvalidInput`]): an `fps` that is
    /// not finite, where vLLM raises too.
    pub fn vllm(deployment: &VllmLoaderOptions, request: &VllmLoaderOptions) -> Result<Self> {
        let mut num_frames = request.num_frames.or(deployment.num_frames);
        let mut fps = request.fps.or(deployment.fps);
        match (request.num_frames, request.fps) {
            (Some(_), None) => fps = None,
            (None, Some(_)) => num_frames = None,
            _ => {}
        }
        let num_frames = num_frames.unwrap_or(Self::VLLM_NUM_FRAMES);
        if fps.is_some_and(|fps| !fps.is_finite()) {
            return Err(MmError::invalid_input(format!(
                "video fps must be finite, got {fps:?}"
            )));
        }
        Ok(Self {
            num_frames: u64::try_from(num_frames).ok().filter(|n| *n > 0),
            fps: fps.filter(|fps| *fps > 0.0),
        })
    }

    /// The rule of SGLang's `sample_video_frames(video, desired_fps,
    /// max_frames)` for a clip that its decoder reports at `source_fps`: at
    /// most `max_frames` frames, at `desired_fps` or the clip's own rate,
    /// whichever is lower. Parity reference: SGLang v1.0.0,
    /// `python/sglang/srt/multimodal/media_io.py`. Plan it with the frame
    /// count and `average_fps` that torchcodec reports and no duration, as
    /// SGLang takes the duration to be their quotient. A clip whose rate the
    /// decoder reports as 0 keeps its first frame in SGLang; here it is an
    /// error, as for every rule.
    pub fn sglang(desired_fps: f64, max_frames: u64, source_fps: f64) -> Self {
        Self {
            num_frames: Some(max_frames),
            fps: Some(desired_fps.min(source_fps)),
        }
    }
}

impl FrameRule {
    /// Refuses a rate that is not positive and finite, and a frame count,
    /// factor or step divisor of 0.
    pub fn validate(&self) -> Result<()> {
        let rate = |fps: f64| fps.is_finite() && fps > 0.0;
        let valid = match self {
            FrameRule::Uniform(rule) => {
                rate(rule.fps)
                    && rule.min_frames > 0
                    && rule.max_frames > 0
                    && rule.num_frames != Some(0)
                    && rule.count != CountRule::FloorToFactor(0)
            }
            FrameRule::GlmWalk(rule) => {
                rate(rule.fps) && rule.max_frames > 0 && rule.step_divisor > 0
            }
            FrameRule::Stride(rule) => rule.num_frames > 0,
            FrameRule::Linspace(rule) => rule.num_frames != Some(0) && rule.fps.is_none_or(rate),
            FrameRule::Midpoints(rule) => {
                rule.loader_frames > 0
                    && rule.loader_fps.is_none_or(rate)
                    && rate(rule.fps)
                    && rule.min_frames > 0
                    && rule.max_frames > 0
            }
        };
        if !valid {
            return Err(MmError::invalid_input(format!(
                "invalid frame rule {self:?}"
            )));
        }
        Ok(())
    }

    /// The rule under a request's `options`: `fps` changes the rule's rate as
    /// `request_fps` says, `max_frames` lowers the rule's cap but never raises
    /// it, and `num_frames` sets [`UniformFrames::num_frames`]. The GLM walk
    /// has no count to set and ignores `num_frames`, as HF's GLM processor does.
    /// The stride rule takes `num_frames` as its count and refuses `fps`, as
    /// transformers refuses `fps` next to a `num_frames`. The linspace rule
    /// takes a request `num_frames` in place of its own and a request `fps` as
    /// its rate.
    /// [`Midpoints`] takes `fps` and `num_frames` as its loader takes vLLM's
    /// `media_io_kwargs`: `fps` sets `loader_fps`, and `num_frames` replaces
    /// `loader_frames`. vLLM's loader ignores a `max_frames` there, so a host
    /// that follows vLLM leaves it out of the options and sets `max_frames`
    /// only as its own frame cap, which lowers `loader_frames` and `max_frames`.
    /// Under [`VideoOptions::all_frames`], both drop the loader's own count.
    pub fn limit(&self, options: &VideoOptions, request_fps: RequestFps) -> Result<Self> {
        self.validate()?;
        options.validate()?;
        let rate = |rule_fps: f64| {
            options.fps.map_or(rule_fps, |fps| match request_fps {
                RequestFps::Replace => fps,
                RequestFps::AtMost => fps.min(rule_fps),
            })
        };
        let count = |rule_frames: Option<u64>| {
            (options.num_frames).or(rule_frames.filter(|_| !options.all_frames))
        };
        Ok(match *self {
            FrameRule::Uniform(rule) => FrameRule::Uniform(UniformFrames {
                fps: rate(rule.fps),
                max_frames: options
                    .max_frames
                    .map_or(rule.max_frames, |max| max.min(rule.max_frames)),
                num_frames: options.num_frames.or(rule.num_frames),
                ..rule
            }),
            FrameRule::GlmWalk(rule) => FrameRule::GlmWalk(GlmWalk {
                fps: rate(rule.fps),
                max_frames: options.max_frames.map_or(rule.max_frames, |max| {
                    u32::try_from(max).unwrap_or(u32::MAX).min(rule.max_frames)
                }),
                ..rule
            }),
            FrameRule::Stride(_) if options.fps.is_some() => {
                return Err(MmError::invalid_input(
                    "the stride rule samples a frame count and takes no video fps",
                ));
            }
            FrameRule::Stride(rule) => FrameRule::Stride(StrideFrames {
                num_frames: (options.num_frames.unwrap_or(rule.num_frames))
                    .min(options.max_frames.unwrap_or(u64::MAX)),
            }),
            FrameRule::Linspace(rule) => {
                let num_frames = count(rule.num_frames);
                FrameRule::Linspace(LinspaceFrames {
                    num_frames: options.max_frames.map_or(num_frames, |max| {
                        Some(num_frames.map_or(max, |n| n.min(max)))
                    }),
                    fps: rule.fps.map_or(options.fps, |fps| Some(rate(fps))),
                })
            }
            FrameRule::Midpoints(rule) => {
                let cap = |frames: u64| options.max_frames.map_or(frames, |max| max.min(frames));
                FrameRule::Midpoints(Midpoints {
                    loader_frames: cap(count(Some(rule.loader_frames)).unwrap_or(u64::MAX)),
                    loader_fps: rule.loader_fps.map(rate).or(options.fps),
                    max_frames: cap(rule.max_frames),
                    ..rule
                })
            }
        })
    }
}

/// The source frames that `rule` keeps from a clip of `total_frames` frames at
/// `source_fps`, in order. Pass what the host's decoder reports, such as
/// torchcodec's frame count, `average_fps` and duration: two decoders can
/// report a different rate for one variable-rate clip. The GLM walk and the
/// linspace rule read `duration`. Without one, the walk takes
/// `round((total_frames - 1) / source_fps) + 1` seconds, as the references do,
/// and the linspace rule `total_frames / source_fps`. A clip of more than 2^53
/// frames is an error, and a count that cannot be allocated exceeds the limit.
pub fn plan_frames(
    rule: &FrameRule,
    total_frames: u64,
    source_fps: f64,
    duration: Option<f64>,
) -> Result<Vec<u64>> {
    rule.validate()?;
    if total_frames == 0 {
        return Err(MmError::invalid_input("video has no frames"));
    }
    if total_frames > EXACT_F64 {
        return Err(MmError::invalid_input(format!(
            "a video of {total_frames} frames is out of range"
        )));
    }
    let seconds = total_frames as f64 / source_fps;
    if !(source_fps.is_finite() && source_fps > 0.0 && seconds.is_finite()) {
        return Err(MmError::invalid_input(format!(
            "video fps must be positive and finite, got {source_fps}"
        )));
    }
    match rule {
        FrameRule::Uniform(rule) => {
            let n = rule.frame_count(total_frames, seconds)?;
            match rule.rounding {
                Rounding::RoundF64 => {
                    let mut indices = reserve(n)?;
                    indices.extend(rounded_linspace(total_frames, n));
                    Ok(indices)
                }
                Rounding::RoundF32 => {
                    if total_frames > 1 << 24 {
                        return Err(MmError::invalid_input(format!(
                            "a video of {total_frames} frames is out of range for f32 rounding"
                        )));
                    }
                    let mut indices = reserve(n)?;
                    indices.extend(rounded_f32_linspace(total_frames, n));
                    Ok(indices)
                }
                Rounding::TruncF64Unique => distinct_linspace(0, total_frames - 1, n),
            }
        }
        FrameRule::GlmWalk(rule) => {
            let duration = match duration {
                Some(seconds) => checked_duration(seconds)?,
                None => ((total_frames - 1) as f64 / source_fps).round_ties_even() + 1.0,
            };
            rule.frame_indices(total_frames, source_fps, duration)
        }
        FrameRule::Stride(rule) => {
            let n = rule.num_frames;
            if total_frames < n {
                return Err(MmError::invalid_input(format!(
                    "a video of {total_frames} frames has fewer than the {n} frames to sample"
                )));
            }
            let mut indices = reserve(n)?;
            indices.extend(
                (0..n).map(|i| (u128::from(i) * u128::from(total_frames) / u128::from(n)) as u64),
            );
            Ok(indices)
        }
        FrameRule::Linspace(rule) => {
            let seconds = duration
                .map(checked_duration)
                .transpose()?
                .unwrap_or(seconds);
            let mut n = rule
                .num_frames
                .map_or(total_frames, |n| n.min(total_frames));
            if let Some(fps) = rule.fps {
                n = n.min((seconds * fps) as u64);
            }
            distinct_linspace(0, total_frames - 1, n.max(1))
        }
        FrameRule::Midpoints(rule) => rule.frame_indices(total_frames, seconds),
    }
}

fn checked_duration(seconds: f64) -> Result<f64> {
    if seconds.is_finite() && seconds > 0.0 {
        return Ok(seconds);
    }
    Err(MmError::invalid_input(format!(
        "video duration must be positive and finite, got {seconds}"
    )))
}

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
        if let Some(n) = self.num_frames {
            let rounded = match self.count {
                CountRule::Trunc => n,
                CountRule::FloorToFactor(factor) => {
                    ((n as f64 / factor as f64).round_ties_even() as u64).saturating_mul(factor)
                }
            };
            let count = n.max(rounded);
            if count > self.max_frames {
                return Err(MmError::limit_exceeded(format!(
                    "{count} video frames exceed the cap of {}",
                    self.max_frames
                )));
            }
            if let CountRule::FloorToFactor(factor) = self.count
                && !(factor..=total_frames).contains(&rounded)
            {
                return Err(MmError::invalid_input(format!(
                    "{n} video frames round to {rounded}, outside {factor}..={total_frames}"
                )));
            }
            return Ok(rounded);
        }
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
        let wanted = duration * target_fps;
        // Python's `int` raises on an infinite count.
        if !wanted.is_finite() {
            return Err(MmError::invalid_input(format!(
                "a video of {total_frames} frames at {duration} s is out of range"
            )));
        }
        let extract = match (wanted as u64).min(u64::from(self.max_frames)) {
            0 if self.sparse_clip == SparseClip::KeepAll => return Ok(Vec::new()),
            extract => extract.max(1),
        };
        if self.sparse_clip == SparseClip::KeepAll && total_frames < extract {
            let mut indices = reserve(total_frames + 1)?;
            indices.extend(0..total_frames);
            if total_frames % 2 == 1 {
                indices.push(total_frames - 1);
            }
            return Ok(indices);
        }
        let rate = target_fps * f64::from(self.step_divisor);
        let (per_frame, interval, max_second) = (1.0 / fps, 1.0 / rate, duration.trunc());
        let reached = |index: u64, current: f64| index as f64 * per_frame >= current;
        // One frame per boundary before `max_second`, and one slot for the odd repeat.
        let boundaries = ((max_second * rate) as u64).saturating_add(2);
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

impl Midpoints {
    /// `seconds` is the clip's duration as vLLM's `opencv` loader reports it:
    /// the frame count over the source rate.
    fn frame_indices(&self, total_frames: u64, seconds: f64) -> Result<Vec<u64>> {
        let kept = (self.loader_frames.min(total_frames))
            .min(
                self.loader_fps
                    .map_or(u64::MAX, |fps| (seconds * fps) as u64),
            )
            .max(1);
        if kept < total_frames {
            if kept > self.max_frames {
                return Err(MmError::invalid_input(format!(
                    "the loader keeps {kept} frames, over max_frames {}",
                    self.max_frames
                )));
            }
            return distinct_linspace(0, total_frames - 1, kept);
        }
        let count = ((seconds * self.fps) as u64)
            .min(self.max_frames)
            .max(self.min_frames)
            .min(total_frames);
        let segment = (total_frames - 1) as f64 / count as f64;
        let end = |i: u64| (segment * i as f64).round_ties_even() as u64;
        let mut indices = reserve(count)?;
        indices.extend((0..count).map(|i| ((end(i) + end(i + 1)) / 2).min(total_frames - 1)));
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

/// `torch.linspace(0, total - 1, n).round()` in `f32`. `total` is at least 1
/// and at most 2^24, so `total - 1` is exact.
fn rounded_f32_linspace(total: u64, n: u64) -> impl Iterator<Item = u64> {
    let end = (total - 1) as f32;
    let step = end / (n - 1) as f32;
    (0..n).map(move |i| {
        let point = if n == 1 {
            0.0
        } else if i < n / 2 {
            step * i as f32
        } else {
            (-step).mul_add((n - 1 - i) as f32, end)
        };
        point.round_ties_even() as u64
    })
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
        FrameRule::GlmWalk(GlmWalk {
            fps,
            max_frames,
            step_divisor: 1,
            sparse_clip: SparseClip::KeepAll,
        })
    }

    const ODD_ROUND: FrameRule = FrameRule::Uniform(QWEN3_VL_FRAMES);

    fn glm(total_frames: u64, fps: f64, target_fps: f64, max_frames: u32) -> Vec<u64> {
        plan_frames(
            &walk(target_fps, max_frames),
            total_frames,
            fps,
            Some(total_frames as f64 / fps),
        )
        .unwrap()
    }

    #[test]
    fn max_frames_wins_over_a_higher_min_frames() {
        let crossed = FrameRule::Uniform(UniformFrames {
            max_frames: 2,
            ..QWEN3_VL_FRAMES
        });
        assert_eq!(plan_frames(&crossed, 60, 30.0, None).unwrap(), [0, 59]);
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
            FrameRule::Uniform(UniformFrames {
                num_frames: Some(0),
                ..QWEN3_VL_FRAMES
            }),
            walk(0.0, 2048),
            walk(2.0, 0),
            FrameRule::GlmWalk(GlmWalk {
                fps: 2.0,
                max_frames: 2048,
                step_divisor: 0,
                sparse_clip: SparseClip::KeepAll,
            }),
        ] {
            assert!(plan_frames(&rule, 60, 30.0, None).is_err(), "{rule:?}");
            assert!(
                rule.limit(&VideoOptions::default(), RequestFps::Replace)
                    .is_err(),
                "{rule:?}"
            );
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
                plan_frames(&ODD_ROUND, frames, fps, None).is_err(),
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
            num_frames: None,
            count: CountRule::FloorToFactor(2),
            rounding: Rounding::TruncF64Unique,
        });
        let picked = plan_frames(&rule, EXACT_F64, 1.0, None);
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
            all_frames: false,
        };
        assert_eq!(
            ODD_ROUND
                .limit(&options(Some(4.0), Some(2), None), RequestFps::Replace)
                .unwrap(),
            FrameRule::Uniform(UniformFrames {
                fps: 4.0,
                max_frames: 2,
                ..QWEN3_VL_FRAMES
            })
        );
        assert_eq!(
            ODD_ROUND
                .limit(&options(None, Some(10_000), None), RequestFps::Replace)
                .unwrap(),
            ODD_ROUND
        );
        assert_eq!(
            ODD_ROUND
                .limit(&VideoOptions::default(), RequestFps::Replace)
                .unwrap(),
            ODD_ROUND
        );
        assert_eq!(
            walk(2.0, 2048)
                .limit(
                    &options(Some(4.0), Some(u64::MAX), None),
                    RequestFps::Replace
                )
                .unwrap(),
            walk(4.0, 2048)
        );
        assert_eq!(
            walk(2.0, 2048)
                .limit(&options(None, Some(4), None), RequestFps::Replace)
                .unwrap(),
            walk(2.0, 4)
        );
        assert_eq!(
            ODD_ROUND
                .limit(&options(None, None, Some(8)), RequestFps::Replace)
                .unwrap(),
            FrameRule::Uniform(UniformFrames {
                num_frames: Some(8),
                ..QWEN3_VL_FRAMES
            })
        );
        assert_eq!(
            walk(2.0, 2048)
                .limit(&options(None, None, Some(8)), RequestFps::Replace)
                .unwrap(),
            walk(2.0, 2048)
        );
        assert!(
            ODD_ROUND
                .limit(&options(Some(-2.0), None, None), RequestFps::Replace)
                .is_err()
        );
    }

    #[test]
    fn a_request_rate_follows_request_fps() {
        let request = |fps| VideoOptions {
            fps: Some(fps),
            ..VideoOptions::default()
        };
        let rate =
            |rule: FrameRule, fps, request_fps| rule.limit(&request(fps), request_fps).unwrap();
        assert_eq!(
            rate(walk(2.0, 2048), 4.0, RequestFps::Replace),
            walk(4.0, 2048)
        );
        assert_eq!(
            rate(walk(2.0, 2048), 4.0, RequestFps::AtMost),
            walk(2.0, 2048)
        );
        assert_eq!(
            rate(walk(2.0, 2048), 1.0, RequestFps::AtMost),
            walk(1.0, 2048)
        );
        assert_eq!(rate(ODD_ROUND, 4.0, RequestFps::AtMost), ODD_ROUND);
    }

    #[test]
    fn a_requested_count_ignores_the_bounds_or_rounds_to_the_factor() {
        let count = |num_frames, count| {
            let rule = FrameRule::Uniform(UniformFrames {
                num_frames: Some(num_frames),
                count,
                ..QWEN3_VL_FRAMES
            });
            plan_frames(&rule, 3, 30.0, None).map(|picked| picked.len())
        };
        assert_eq!(count(1, CountRule::Trunc).unwrap(), 1);
        assert_eq!(count(5, CountRule::Trunc).unwrap(), 5);
        // A tie rounds to the even quotient: 1 -> 0 and 3 -> 4, both refused.
        assert_eq!(count(2, CountRule::FloorToFactor(2)).unwrap(), 2);
        assert!(count(1, CountRule::FloorToFactor(2)).is_err());
        assert!(count(3, CountRule::FloorToFactor(2)).is_err());
        assert!(count(u64::MAX - 1, CountRule::FloorToFactor(u64::MAX)).is_err());
        assert!(matches!(
            count(769, CountRule::Trunc),
            Err(MmError::LimitExceeded { .. })
        ));
        let rounded_past_the_cap = FrameRule::Uniform(UniformFrames {
            max_frames: 7,
            num_frames: Some(7),
            count: CountRule::FloorToFactor(2),
            ..QWEN3_VL_FRAMES
        });
        assert!(matches!(
            plan_frames(&rounded_past_the_cap, 60, 30.0, None),
            Err(MmError::LimitExceeded { .. })
        ));
    }

    #[test]
    fn round_f32_refuses_clips_past_f32_precision() {
        let rule = FrameRule::Uniform(UniformFrames {
            num_frames: Some(1),
            rounding: Rounding::RoundF32,
            ..QWEN3_VL_FRAMES
        });
        assert_eq!(plan_frames(&rule, 1 << 24, 30.0, None).unwrap(), [0]);
        assert!(plan_frames(&rule, (1 << 24) + 1, 30.0, None).is_err());
    }

    #[test]
    fn glm_walk_picks_one_frame_per_half_second() {
        assert_eq!(glm(90, 30.0, 2.0, 2048), [0, 15, 30, 45, 60, 75]);
        // Quarter steps pick more than 6 frames, so the linspace replaces them.
        let quarter = FrameRule::GlmWalk(GlmWalk {
            fps: 2.0,
            max_frames: 2048,
            step_divisor: 2,
            sparse_clip: SparseClip::KeepAll,
        });
        assert_eq!(
            plan_frames(&quarter, 90, 30.0, Some(3.0)).unwrap(),
            [0, 17, 35, 53, 71, 89]
        );
    }

    #[test]
    fn glm_walk_refills_deduplicates_and_evens_the_count() {
        // 2.5 s: the loop stops at 2 s with 4 frames, linspace refills 5, and
        // the odd count repeats the last.
        assert_eq!(glm(25, 10.0, 2.0, 2048), [0, 3, 7, 11, 15, 15]);
        // 1 fps source: linspace repeats frames, which are then removed.
        assert_eq!(glm(4, 1.0, 2.0, 2048), [0, 1, 2, 3]);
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
        // An infinite count is an error, as Python's `int` raises.
        assert!(plan_frames(&walk(1e300, 3), 2, 1e-20, None).is_err());
        assert!(plan_frames(&walk(2.0, 2048), 60, 30.0, Some(f64::NAN)).is_err());
        // 1e12 boundaries: the walk stops past max_frames picks.
        assert_eq!(
            glm(1_000_000_000_000, 1.0, 2.0, 2048),
            distinct_linspace(0, 999_999_999_999, 2048).unwrap()
        );
    }

    #[test]
    fn stride_takes_a_fixed_count() {
        let stride = |num_frames| FrameRule::Stride(StrideFrames { num_frames });
        assert_eq!(
            plan_frames(&stride(4), 10, 25.0, None).unwrap(),
            [0, 2, 5, 7]
        );
        assert!(plan_frames(&stride(32), 10, 25.0, None).is_err());
        let request = |fps, max_frames, num_frames| VideoOptions {
            fps,
            max_frames,
            num_frames,
            all_frames: false,
        };
        let rule = stride(32);
        assert_eq!(
            rule.limit(&request(None, None, Some(8)), RequestFps::Replace)
                .unwrap(),
            stride(8)
        );
        assert_eq!(
            rule.limit(&request(None, Some(4), None), RequestFps::Replace)
                .unwrap(),
            stride(4)
        );
        assert!(
            rule.limit(&request(Some(1.0), None, None), RequestFps::Replace)
                .is_err()
        );
        assert!(stride(0).validate().is_err());
    }

    #[test]
    fn linspace_follows_the_vllm_loader() {
        let linspace = |num_frames, fps| FrameRule::Linspace(LinspaceFrames { num_frames, fps });
        let request = |fps, num_frames| VideoOptions {
            fps,
            num_frames,
            ..VideoOptions::default()
        };
        let limit = |options| {
            linspace(Some(32), None)
                .limit(&options, RequestFps::Replace)
                .unwrap()
        };
        assert_eq!(
            limit(request(Some(4.0), None)),
            linspace(Some(32), Some(4.0))
        );
        assert_eq!(limit(request(None, Some(40))), linspace(Some(40), None));
        assert_eq!(limit(request(None, None)), linspace(Some(32), None));
        let sent = |json| limit(serde_json::from_str(json).unwrap());
        assert_eq!(sent(r#"{"num_frames": -1}"#), linspace(None, None));
        assert_eq!(
            sent(r#"{"num_frames": -1, "fps": 4}"#),
            linspace(None, Some(4.0))
        );
        // 9 frames at an average 10 fps that the decoder reports as 1 s long.
        let rule = linspace(None, Some(4.0));
        assert_eq!(
            plan_frames(&rule, 9, 10.0, Some(1.0)).unwrap(),
            [0, 2, 5, 8]
        );
        assert_eq!(plan_frames(&rule, 9, 10.0, None).unwrap(), [0, 4, 8]);
        // vLLM keeps its 32 frames under a request rate: a 125 s clip at 1 fps.
        let at_1_fps = limit(request(Some(1.0), None));
        assert_eq!(
            plan_frames(&at_1_fps, 3750, 30.0, Some(125.0))
                .unwrap()
                .len(),
            32
        );
        assert_eq!(
            plan_frames(&linspace(Some(40), None), 34, 30.0, None).unwrap(),
            (0..34).collect::<Vec<_>>()
        );
        assert!(linspace(Some(0), None).validate().is_err());
    }

    /// What the engines' own loader functions keep, as
    /// `tests/fixtures/video/generate.py` records it from vLLM v0.35.0 and
    /// SGLang v1.0.0.
    #[test]
    fn loader_rules_match_the_engines() {
        let table = include_str!("../../tests/fixtures/video/engine_loader_frames.txt");
        let option = |text: &str| (text != "-").then(|| text.parse::<f64>().unwrap());
        for line in table.lines() {
            let (case, picks) = line.split_once(':').unwrap();
            let case: Vec<&str> = case.split(' ').collect();
            let (frames, fps): (u64, f64) = (case[1].parse().unwrap(), case[2].parse().unwrap());
            let (rule, source_fps) = match case[0] {
                // `VideoMediaIO.merge_kwargs`, then `VideoBackend`.
                "vllm" => {
                    let map = |num_frames: &str, fps: &str| VllmLoaderOptions {
                        num_frames: option(num_frames).map(|n| n as i64),
                        fps: option(fps),
                    };
                    let rule = LinspaceFrames::vllm(&map(case[3], case[4]), &map(case[5], case[6]));
                    (FrameRule::Linspace(rule.unwrap()), fps)
                }
                // `Qwen3VLVideoBackend`: the request rate is capped at 30, and
                // a clip of unknown rate is taken to run at 24 fps.
                "vllm_qwen3_vl" => {
                    let request: f64 = case[3].parse().unwrap();
                    let rule = UniformFrames {
                        fps: request.min(30.0),
                        ..QWEN3_VL_FRAMES
                    };
                    let source_fps = if fps > 0.0 { fps } else { 24.0 };
                    (FrameRule::Uniform(rule), source_fps)
                }
                // `sample_video_frames`.
                "sglang" => {
                    let desired: f64 = case[3].parse().unwrap();
                    let max_frames: u64 = case[4].parse().unwrap();
                    let rule = LinspaceFrames::sglang(desired, max_frames, fps);
                    (FrameRule::Linspace(rule), fps)
                }
                other => panic!("unknown loader {other}"),
            };
            let picked = plan_frames(&rule, frames, source_fps, None).unwrap();
            let want: Vec<u64> = picks
                .split_whitespace()
                .map(|i| i.parse().unwrap())
                .collect();
            assert_eq!(picked, want, "{line}");
        }
        assert_eq!(table.lines().count(), 358);
    }

    #[test]
    fn vllm_merges_a_request_into_the_deployment_options() {
        let map = |num_frames, fps| VllmLoaderOptions { num_frames, fps };
        let rule = |deployment, request| LinspaceFrames::vllm(&deployment, &request).unwrap();
        let linspace = |num_frames, fps| LinspaceFrames { num_frames, fps };
        let none = map(None, None);
        // No map sets a count: `VideoMediaIO`'s own 32.
        assert_eq!(rule(none, none), linspace(Some(32), None));
        assert_eq!(rule(map(Some(8), None), none), linspace(Some(8), None));
        // A request rate alone drops the deployment's count, back to 32.
        assert_eq!(
            rule(map(Some(8), None), map(None, Some(1.0))),
            linspace(Some(32), Some(1.0))
        );
        // A request count alone drops the deployment's rate.
        assert_eq!(
            rule(map(Some(8), Some(1.0)), map(Some(4), None)),
            linspace(Some(4), None)
        );
        // Both in the request: both apply, and the lower count wins later.
        assert_eq!(
            rule(map(Some(8), Some(1.0)), map(Some(4), Some(2.0))),
            linspace(Some(4), Some(2.0))
        );
        // -1 and 0 set no bound, and still count as keys the request holds.
        assert_eq!(rule(none, map(Some(-1), None)), linspace(None, None));
        assert_eq!(
            rule(map(Some(8), Some(1.0)), map(None, Some(-1.0))),
            linspace(Some(32), None)
        );
        assert_eq!(rule(map(Some(0), Some(0.0)), none), linspace(None, None));
        for fps in [f64::NAN, f64::INFINITY] {
            assert!(LinspaceFrames::vllm(&none, &map(None, Some(fps))).is_err());
        }
        // The request map as it arrives, other keys ignored.
        let request: VllmLoaderOptions =
            serde_json::from_str(r#"{"fps": 1, "num_frames": null, "max_frames": 4}"#).unwrap();
        assert_eq!(request, map(None, Some(1.0)));
    }

    #[test]
    fn midpoints_follow_the_vllm_loader() {
        let rule = FrameRule::Midpoints(Midpoints {
            loader_frames: 32,
            loader_fps: None,
            fps: 2.0,
            min_frames: 2,
            max_frames: 1024,
        });
        // The clip of the `io_over_max_frames` case: 1200 frames at 30 fps.
        let plan = |num_frames| {
            let options = VideoOptions {
                num_frames: Some(num_frames),
                ..VideoOptions::default()
            };
            plan_frames(
                &rule.limit(&options, RequestFps::Replace)?,
                1200,
                30.0,
                None,
            )
        };
        assert!(matches!(plan(1025), Err(MmError::InvalidInput { .. })));
        assert_eq!(plan(1024).unwrap().len(), 1024);
        // The loader keeps every frame, so the processor takes 2 per second.
        assert_eq!(plan(1200).unwrap().len(), 80);
        // A sent `-1` keeps every frame of a 90-frame clip at 30 fps, and an
        // omitted `num_frames` keeps 32.
        let sent = |json| {
            let options: VideoOptions = serde_json::from_str(json).unwrap();
            plan_frames(
                &rule.limit(&options, RequestFps::Replace).unwrap(),
                90,
                30.0,
                None,
            )
            .unwrap()
        };
        assert_eq!(sent(r#"{"num_frames": -1}"#), [7, 22, 37, 51, 66, 81]);
        assert_eq!(sent("{}").len(), 32);
        assert_eq!(sent(r#"{"num_frames": -1, "fps": 15}"#).len(), 45);
        assert_eq!(sent(r#"{"fps": 15}"#).len(), 32);
        // A `max_frames` is the host's own cap, which vLLM's loader does not read.
        assert_eq!(sent(r#"{"fps": 15, "max_frames": 8}"#).len(), 8);
    }

    #[test]
    fn distinct_linspace_jumps_over_repeated_points() {
        // Past 2^52 the f64 points round to two integers.
        assert_eq!(
            distinct_linspace(1 << 52, (1 << 52) + 1, u32::MAX.into()).unwrap(),
            [1 << 52, (1 << 52) + 1]
        );
    }

    /// The reference walks on 621 cases, as
    /// `tests/fixtures/video/generate.py` records it.
    #[test]
    fn glm_walk_matches_the_reference() {
        let table = include_str!("../../tests/fixtures/video/glm_walk_frames.txt");
        for line in table.lines() {
            let (case, picks) = line.split_once(':').unwrap();
            let case: Vec<&str> = case.split(' ').collect();
            let (frames, fps): (u64, f64) = (case[0].parse().unwrap(), case[1].parse().unwrap());
            let duration = match case.get(6) {
                None => Some(frames as f64 / fps),
                Some(&"none") => None,
                Some(seconds) => Some(seconds.parse().unwrap()),
            };
            let rule = FrameRule::GlmWalk(GlmWalk {
                fps: case[2].parse().unwrap(),
                max_frames: case[3].parse().unwrap(),
                step_divisor: case[4].parse().unwrap(),
                sparse_clip: match case[5] {
                    "keep_all" => SparseClip::KeepAll,
                    "walk" => SparseClip::Walk,
                    other => panic!("unknown sparse_clip {other}"),
                },
            });
            let picked = plan_frames(&rule, frames, fps, duration).unwrap();
            let want: Vec<u64> = picks
                .split_whitespace()
                .map(|i| i.parse().unwrap())
                .collect();
            assert_eq!(picked, want, "{line}");
        }
        assert_eq!(table.lines().count(), 621);
    }
}
