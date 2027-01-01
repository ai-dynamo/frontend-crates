// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Video decoding to sampled RGB frames on NVIDIA GPUs through NVDEC, with
//! VP8 and VP9 also on the CPU through libvpx.
//!
//! [`probe`] reads a clip's container and reports its codec, coded size,
//! duration and frame count. [`decode_frames`] decodes it and keeps the frames
//! the caller names, each resized to one size if asked, as [`VideoFrames`];
//! [`decode_sampled`] is the common case of `num_frames` frames spread evenly
//! over the clip. All take the clip as a slice; the `_from` variants take any
//! [`ByteSource`], such as a file or a ranged download. A caller that needs
//! the clip's [`VideoInfo`] to choose its frames opens a [`Video`] once and
//! decodes from it, so the container is demuxed once, not once to probe and
//! again to decode.
//!
//! Which frames to keep and what size they should be are the caller's
//! decisions: a model's sampling rule and pixel budget turn into frame indices
//! and a [`Fit`], and this module applies them without knowing the model. The resize is the crate's bit-exact [`resize_rgb`], run on each
//! sampled frame as it is decoded, so full-size frames are never all held at
//! once.
//!
//! Containers: MP4 (ISO BMFF) through this crate's own demuxer (see `mp4`),
//! WebM and Matroska through `matroska-demuxer`. Codecs: H.264, HEVC, VP8, VP9
//! and AV1, 8-bit 4:2:0.
//!
//! Decoding runs in NVIDIA's driver when it can: `libcuda.so.1` and
//! `libnvcuvid.so.1` are loaded at runtime (see `nvdec`) and GPU 0 is used.
//! When NVDEC cannot decode a VP8 or VP9 stream (no usable GPU, a GPU without the
//! codec, or VP8, which NVDEC is not used for), it is decoded by libvpx, also
//! loaded at runtime (see `vpx`): on the calling thread, or with the crate's
//! pool armed (`execution::init_pool`), one key-frame segment per pool thread.
//! Nothing is linked at build time and no decoder ships in this crate. Without
//! a decoder for the stream, decoding returns [`MmError::Unsupported`].
//!
//! A host decides which codecs it accepts and which decoder may run in its
//! [`VideoDecodeLimits`]: [`VideoDecodeLimits::codecs`] refuses the others
//! from the container alone, and [`VideoDecodeLimits::backend`] keeps a
//! decode on the CPU ([`VideoBackend::Cpu`], which never loads the NVIDIA
//! driver) or on NVDEC. The defaults accept every codec and pick the decoder
//! as above.
//!
//! 64-bit Linux only: the driver and libvpx structures are transcribed for
//! the 64-bit (LP64) layout, and their layout checks fail the build on 32-bit
//! Linux. On other operating systems decoding returns
//! [`MmError::Unsupported`].
//!
//! YUV to RGB follows the bitstream's colour tags: BT.709, or BT.601 when the
//! bitstream says BT.601 or nothing (FFmpeg's default for untagged video), in
//! limited or full range. Other matrices are refused rather than guessed.
//! Container-level colour tags (MP4 `colr`, Matroska `Colour`) are not read.
//! Interlaced content is not deinterlaced.
//!
//! Times are player times: the first shown frame is at
//! [`VideoInfo::start_time`], which an MP4 edit list's delay or a WebM /
//! Matroska clip's first timestamp sets. An MP4 edit list also hides the
//! frames it cuts, a frame that starts before the edit among them, as
//! FFmpeg's demuxer drops it; one that a player would have to seek within
//! (rows that go back, repeat or skip media, or a rate other than 1) is
//! refused.
//!
//! A host that decodes for an engine's worker keeps the frames the engine's
//! own video loader would keep. [`VideoInfo::loader_facts`] gives the frame
//! count, rate and duration that the loader's library (OpenCV for vLLM,
//! torchcodec for SGLang) reports for the clip, and the loader's frame rule
//! (`video::sample`) turns them and the request's options into the frame
//! indices to decode.
//!
//! The container's own numbers are exact, without decoding: the time of
//! every shown frame in ticks ([`Video::frame_ticks`]) of the track's time
//! base ([`VideoInfo::time_base`]), the video track's duration in ticks
//! ([`VideoInfo::duration_ticks`]) and its frame rate as the reduced fraction
//! FFmpeg reports ([`VideoInfo::frame_rate`]). The `f64` seconds
//! ([`Video::frame_times`], [`VideoInfo::video_duration`],
//! [`VideoInfo::declared_fps`]) are the same values rounded.
//!
//! A decode fails as a whole when a frame the caller asked for cannot be
//! decoded, as SGLang's loader does. [`Video::decode_lenient`] is the other
//! choice, as vLLM's default loader does: it returns the frames whose data
//! did decode, with their indices, and says how many it dropped and why;
//! [`Video::open_lenient`] opens an MP4 whose media data is cut short as the
//! frames that arrived. See [`LenientFrames`] for which frames are kept.
//!
//! Decoding blocks the calling thread. Frames depend on earlier frames, so a
//! sampled frame is decoded from the last keyframe before it; groups of
//! pictures that hold no sampled frame are skipped, never read or decoded
//! (keyframes are checked in the bitstream first, else the whole stream is
//! decoded). Only the sampled frames are copied off the GPU and converted.
//!
//! Memory: MP4 is read through the [`ByteSource`] as it is decoded, one packet
//! at a time, so only its index (sample tables) is held; a libvpx decode on
//! an armed pool reads the packets of the segments in flight ahead, as many
//! segments as fit the room `max_output_bytes` leaves. When fewer than two
//! segments fit, it decodes one packet at a time. WebM
//! and Matroska packets are read into memory while the file is demuxed, so
//! those hold the whole video next to the source. A VP8 or VP9 clip is also
//! read once in full before decoding, to find which packets display a frame
//! and what colour VP9 declares.

// Decoding is Linux-only; elsewhere the decode path is compiled out.
#![cfg_attr(not(target_os = "linux"), allow(dead_code))]

use crate::execution;
use crate::frames::{VideoFrames, VideoTiming};
use crate::image::resize::{Resample, try_resize_rgb};
use crate::{MmError, Result};
use std::sync::mpsc;

mod matroska;
mod mp4;
#[cfg(target_os = "linux")]
mod nvdec;
#[cfg(target_os = "linux")]
mod seek;
mod source;
#[cfg(target_os = "linux")]
mod vpx;

pub use source::ByteSource;
use source::SourceReader;

/// A video codec found in a container.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum VideoCodec {
    Vp8,
    Vp9,
    Av1,
    H264,
    Hevc,
}

impl VideoCodec {
    /// Every codec, for listing a [`VideoCodecs`] set.
    const EVERY: [Self; 5] = [Self::Vp8, Self::Vp9, Self::Av1, Self::H264, Self::Hevc];

    fn name(self) -> &'static str {
        match self {
            Self::Vp8 => "VP8",
            Self::Vp9 => "VP9",
            Self::Av1 => "AV1",
            Self::H264 => "H.264",
            Self::Hevc => "HEVC",
        }
    }

    /// The codec's bit in a [`VideoCodecs`] set.
    const fn bit(self) -> u8 {
        1 << self as u8
    }
}

/// A set of [`VideoCodec`]s: the codecs a host accepts
/// ([`VideoDecodeLimits::codecs`]).
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct VideoCodecs(u8);

impl VideoCodecs {
    /// Every codec this crate decodes, and any it decodes later.
    pub const ALL: Self = Self(u8::MAX);

    /// Only `codecs`: `VideoCodecs::only(&[VideoCodec::Vp8, VideoCodec::Vp9])`.
    /// An empty list accepts no video.
    pub const fn only(codecs: &[VideoCodec]) -> Self {
        let mut bits = 0;
        let mut i = 0;
        while i < codecs.len() {
            bits |= codecs[i].bit();
            i += 1;
        }
        Self(bits)
    }

    /// Whether the set holds `codec`.
    pub const fn contains(self, codec: VideoCodec) -> bool {
        self.0 & codec.bit() != 0
    }

    /// The names of the codecs in the set, for an error message.
    fn names(self) -> String {
        let names: Vec<&str> = VideoCodec::EVERY
            .into_iter()
            .filter(|codec| self.contains(*codec))
            .map(VideoCodec::name)
            .collect();
        if names.is_empty() {
            "none".into()
        } else {
            names.join(", ")
        }
    }
}

impl Default for VideoCodecs {
    /// [`Self::ALL`].
    fn default() -> Self {
        Self::ALL
    }
}

impl std::fmt::Debug for VideoCodecs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "VideoCodecs({})", self.names())
    }
}

/// Which decoder a decode may use ([`VideoDecodeLimits::backend`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum VideoBackend {
    /// NVDEC when it can decode the stream; libvpx for VP8, and for VP9 when
    /// NVDEC cannot (see the module documentation). Loads the NVIDIA driver
    /// libraries and creates a CUDA context on GPU 0 when they are present,
    /// for every codec but VP8.
    #[default]
    Auto,
    /// libvpx on the CPU only, so VP8 and VP9 only: any other codec is
    /// [`MmError::Unsupported`]. Never loads `libcuda` or `libnvcuvid` and
    /// never creates a CUDA context, whatever GPU the process can see.
    Cpu,
    /// NVDEC only: a stream it cannot decode (VP8, no driver, a GPU without
    /// the codec) is [`MmError::Unsupported`], never decoded on the CPU.
    Hardware,
}

/// A positive fraction in lowest terms, as FFmpeg's `AVRational` holds a time
/// base or a frame rate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rational {
    pub num: u64,
    pub den: u64,
}

impl Rational {
    /// `num / den` in `f64`, as FFmpeg's `av_q2d` and OpenCV's `r2d` compute
    /// it.
    pub fn as_f64(self) -> f64 {
        self.num as f64 / self.den as f64
    }

    /// `num / den` in lowest terms with neither term above `max`: the nearest
    /// such fraction when the exact one has a larger term. FFmpeg's
    /// `av_reduce` (`libavutil/rational.c`, n6.1.1 and n8.0), for positive
    /// terms.
    fn reduce(mut num: u64, mut den: u64, max: u64) -> Self {
        let gcd = {
            let (mut a, mut b) = (num, den);
            while b != 0 {
                (a, b) = (b, a % b);
            }
            a.max(1)
        };
        (num, den) = (num / gcd, den / gcd);
        if num <= max && den <= max {
            return Self { num, den };
        }
        // Continued fractions: `a1` is the last convergent within `max`.
        let (mut a0, mut a1) = ((0u64, 1u64), (1u64, 0u64));
        while den != 0 {
            let x = num / den;
            let next_den = num - den * x;
            let a2 = (
                x.saturating_mul(a1.0).saturating_add(a0.0),
                x.saturating_mul(a1.1).saturating_add(a0.1),
            );
            if a2.0 > max || a2.1 > max {
                // `a0` is within `max`; a zero term of `a1` sets no bound.
                let mut x = (max - a0.0).checked_div(a1.0).unwrap_or(x);
                if let Some(bound) = (max - a0.1).checked_div(a1.1) {
                    x = x.min(bound);
                }
                let (den, num) = (u128::from(den), u128::from(num));
                let (x, a1d, a0d) = (u128::from(x), u128::from(a1.1), u128::from(a0.1));
                if den * (2 * x * a1d + a0d) > num * a1d {
                    let x = x as u64;
                    a1 = (x * a1.0 + a0.0, x * a1.1 + a0.1);
                }
                break;
            }
            (a0, a1) = (a1, a2);
            (num, den) = (den, next_den);
        }
        Self {
            num: a1.0,
            den: a1.1,
        }
    }
}

/// The library an engine's video loader reads a clip's frame count, rate and
/// duration from, for [`VideoInfo::loader_facts`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LoaderLibrary {
    /// OpenCV's `VideoCapture` on FFmpeg, as vLLM's default video backend
    /// reads it.
    OpenCv,
    /// torchcodec's `VideoDecoder` in its default exact seek mode, as SGLang
    /// and vLLM's `torchcodec` video backend read it.
    TorchCodec,
}

/// What an engine's video loader takes a clip to be before it picks frames:
/// vLLM's `VideoSourceMetadata`. Pass the three to
/// [`plan_frames`](crate::video::sample::plan_frames) with the loader's frame
/// rule, and report them to the worker with the kept frame indices, as the
/// loader's metadata does (`total_num_frames`, `fps`, `duration`).
///
/// `total_frames` is the loader's count, which is not always
/// [`VideoInfo::frame_count`]: see [`VideoInfo::loader_facts`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoaderFacts {
    pub total_frames: u64,
    pub fps: f64,
    pub duration: f64,
}

/// What [`probe`] learns from the container, without decoding.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct VideoInfo {
    pub codec: VideoCodec,
    /// Coded frame size, from the codec's sample entry or track header (not
    /// the display size, which differs for non-square pixels). A rotation in
    /// an MP4 track's matrix is not applied: the frames decode as coded,
    /// where vLLM's loader and torchcodec return them turned.
    pub width: u32,
    pub height: u32,
    /// Player time of the first shown frame, in seconds: the delay an MP4 edit
    /// list puts before the media, or a WebM / Matroska clip's first
    /// timestamp; 0 when the video starts at once. Frame timestamps are
    /// player times, so the first is `start_time`.
    pub start_time: f64,
    /// Seconds the video lasts, from `start_time`. For MP4, how long the
    /// shown frames last (the edit list's window, else the frames' own
    /// times). For WebM / Matroska, the Segment's `Duration` when it ends
    /// after the last frame starts, so it also covers an audio track that
    /// outlasts the video; else [`Self::video_duration`].
    pub duration: f64,
    /// Seconds from the first shown frame to the end of the last one, by the
    /// video track's own packets. MP4: the same as [`Self::duration`]. WebM /
    /// Matroska: the latest end of a shown frame, by its `BlockDuration` or
    /// the track's `DefaultDuration`, when one ends after the last frame
    /// starts; else the last frame is taken to last as long as the average
    /// gap between frames. The Segment's `Duration` is not used.
    pub video_duration: f64,
    /// Frames per second, from the frame count and [`Self::duration`].
    pub fps: f64,
    /// The frame rate the container declares for the track, if it declares
    /// one: for WebM / Matroska, one frame per `DefaultDuration`; for MP4, the
    /// media timescale over the sample duration, when `stts` gives every
    /// sample the same one (a single run, or a single run and then one last
    /// sample). `None` otherwise (a variable-rate or fragmented MP4, a
    /// Matroska track without `DefaultDuration`).
    ///
    /// These are the cases in which FFmpeg's demuxers set a stream's
    /// `r_frame_rate` themselves (the Matroska one only between 5 and 1000
    /// fps); elsewhere FFmpeg estimates the rate from the timestamps, which
    /// is not reproduced here.
    pub declared_fps: Option<f64>,
    /// torchcodec's `average_fps`: packets over the span from the earliest
    /// packet time to the latest packet end, in the container's time units.
    /// MP4 reports [`Self::fps`], which differs from torchcodec for variable
    /// frame rates, edit-list delays, and B-frames under 1000 ticks per second.
    /// For Matroska, FFmpeg's duration for a block with none (when the track
    /// has no DefaultDuration), lacing, `FrameRate` and `TrackTimestampScale`
    /// are not reproduced, and packets that span no time give [`Self::fps`],
    /// not the header rate.
    pub average_fps: f64,
    /// Frames in the first video track the container marks for display: the
    /// frames a player built on FFmpeg shows. An MP4 edit list cuts frames,
    /// and a VP8 or VP9 packet can hold only hidden frames. The invisible
    /// flag of a Matroska block does not hide its frame, because FFmpeg does
    /// not read the flag.
    pub frame_count: u64,
    /// Seconds per tick of the track's clock, in which [`Video::frame_ticks`]
    /// and [`Self::duration_ticks`] count: for MP4, 1 over the media
    /// timescale; for WebM / Matroska, the Segment's `TimestampScale` over
    /// 10^9. This is the stream time base FFmpeg's demuxers set (a Matroska
    /// `TrackTimestampScale` other than 1 is not reproduced).
    pub time_base: Rational,
    /// [`Self::video_duration`] in ticks of [`Self::time_base`], exact.
    /// `None` when it is not a whole number of ticks (an MP4 edit list that
    /// ends between two ticks), or when the container does not say when the
    /// last frame ends (a WebM / Matroska track without `BlockDuration` or
    /// `DefaultDuration`, where `video_duration` is an estimate). A Matroska
    /// frame without a `BlockDuration` lasts the `DefaultDuration` in whole
    /// ticks, rounded down, as in FFmpeg's demuxer.
    pub duration_ticks: Option<u64>,
    /// The average frame rate as FFmpeg's demuxers set a stream's
    /// `avg_frame_rate` from the container alone, which is what OpenCV
    /// reports as `CAP_PROP_FPS`: for MP4, the media timescale times the
    /// `stts` sample count over the sum of the `stts` sample durations
    /// (`mov_read_header`); for WebM / Matroska, 10^9 over the track's
    /// `DefaultDuration`, as the nearest fraction with terms up to 30000
    /// (`matroska_parse_tracks`), so 16,666,666 ns is 60 and not
    /// 60.0000024. `None` where FFmpeg estimates the rate from the packets
    /// instead, which is not reproduced: a fragmented MP4, and a Matroska
    /// track without `DefaultDuration`.
    pub frame_rate: Option<Rational>,
    /// torchcodec's `duration_seconds` after its scan, when the packet times
    /// give [`Self::average_fps`]: the span that rate is counted over.
    packet_span: Option<f64>,
    /// The frame count of [`LoaderLibrary::OpenCv`]; see
    /// `Track::opencv_frames`.
    opencv_frames: u64,
}

impl VideoInfo {
    /// The frame count, rate and duration that an engine's video loader reads
    /// from `library` for this video, before it picks frames.
    ///
    /// [`LoaderLibrary::OpenCv`], as vLLM v0.35.0's
    /// `OpenCVVideoBackendMixin.get_video_metadata` computes them on OpenCV
    /// 5.1.0: a frame count, [`Self::frame_rate`] as a float, and their
    /// quotient.
    ///
    /// The frame count is the container's, not [`Self::frame_count`]. vLLM
    /// starts from OpenCV's `CAP_PROP_FRAME_COUNT`: for MP4 the samples the
    /// sample tables list, shown or not; for WebM / Matroska the Segment's
    /// `Duration` times the frame rate, rounded half up (the `Duration`
    /// counts from 0, also when the first frame comes later). It replaces
    /// that count by the frames it can present only when the count is above
    /// them by two or more, and a file without a count (a WebM / Matroska
    /// file without a `Duration`) has as many frames as the video track has
    /// packets. So `total_frames` equals `frame_count` for most files, and is
    /// one above it for an MP4 whose edit list cuts one frame and for a WebM
    /// whose first frame comes half a frame or more after 0. It is below
    /// `frame_count` when a WebM's `Duration` ends before its last frame.
    ///
    /// A frame rule over `total_frames` can then pick a frame that the video
    /// does not have. vLLM's reader skips a frame it cannot read and leaves
    /// it out of `frames_indices`; [`Video::decode_lenient`] drops such an
    /// index the same way, and a strict decode refuses it.
    ///
    /// The frames vLLM can present are where OpenCV's seek to the end of the
    /// video leaves it, a number OpenCV takes from a timestamp and the frame
    /// rate. For evenly spaced frames that is `frame_count`. For a video with
    /// uneven frame times it can be another number, above or below
    /// `frame_count`, and `total_frames` follows it as vLLM does.
    ///
    /// Two limits. Where `frame_rate` is `None`, FFmpeg estimates the rate,
    /// and this reports [`Self::fps`] and counts the shown frames. For a
    /// fragmented MP4 FFmpeg estimates the count, and this counts the shown
    /// frames.
    ///
    /// [`LoaderLibrary::TorchCodec`], as SGLang v1.0.0's `VideoDecoderWrapper`
    /// (`len`, `avg_fps`) and vLLM v0.35.0's
    /// `TorchCodecVideoBackendMixin.get_torchcodec_metadata` read torchcodec
    /// 0.17: the shown frames, [`Self::average_fps`] with its documented
    /// limits, and the span that rate is counted over (else
    /// [`Self::duration`]).
    pub fn loader_facts(&self, library: LoaderLibrary) -> LoaderFacts {
        match library {
            LoaderLibrary::OpenCv => {
                let fps = self.frame_rate.map_or(self.fps, Rational::as_f64);
                LoaderFacts {
                    total_frames: self.opencv_frames,
                    fps,
                    duration: self.opencv_frames as f64 / fps,
                }
            }
            LoaderLibrary::TorchCodec => LoaderFacts {
                total_frames: self.frame_count,
                fps: self.average_fps,
                duration: self.packet_span.unwrap_or(self.duration),
            },
        }
    }
}

/// What a host lets a decode take in and use: bounds checked before anything
/// large is allocated, the codecs accepted and the decoder that may run.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct VideoDecodeLimits {
    /// Largest frame accepted, from the container and from each keyframe
    /// header before it is decoded.
    pub max_width: u32,
    pub max_height: u32,
    /// Cap on the returned RGB frames, in bytes.
    pub max_output_bytes: usize,
    /// Largest WebM / Matroska file accepted, in bytes: its demuxer allocates
    /// each block as it reads it and holds the video packets, so a file over
    /// this is refused before it is opened. While such a file is open the
    /// packets take about its size; the packet list (at most 2^23 entries)
    /// and the demuxer's index tables (read from at most 1 MiB of the file)
    /// come on top.
    /// MP4 is not bound by it (it keeps its sample tables and reads packets
    /// as they are decoded); `probe` applies the default. Its peak memory
    /// grows with the sample count, not the file size: measured at about 70
    /// bytes per sample while probing and 85 during a CPU decode (NVDEC not
    /// measured), so a file of one-byte samples takes about 70 times its
    /// size; at the cap of 2^23 samples, about 590 MB to probe and 710 MB to
    /// decode on the CPU. This is outside `max_output_bytes`.
    pub max_input_bytes: usize,
    /// The codecs accepted. A video in any other codec is refused with
    /// [`MmError::Unsupported`], naming its codec and the ones accepted, as
    /// soon as the container says what it holds: by [`Video::open`], and by
    /// every decode before a decoder is created or a driver library loaded.
    /// [`probe`] is not bound by it, so a host can still report what it
    /// refuses.
    pub codecs: VideoCodecs,
    /// The decoder that may run; see [`VideoBackend`].
    pub backend: VideoBackend,
}

impl Default for VideoDecodeLimits {
    /// 8192 x 8192 frames, 512 MiB of output (the decoded-frame budget
    /// `ai-dynamo/dynamo` uses for video) and a 512 MiB WebM / Matroska file;
    /// every codec, on [`VideoBackend::Auto`].
    fn default() -> Self {
        Self {
            max_width: 8192,
            max_height: 8192,
            max_output_bytes: 512 << 20,
            max_input_bytes: 512 << 20,
            codecs: VideoCodecs::ALL,
            backend: VideoBackend::Auto,
        }
    }
}

/// Refuse a video whose codec `limits` does not accept.
fn check_codec(codec: VideoCodec, limits: &VideoDecodeLimits) -> Result<()> {
    if limits.codecs.contains(codec) {
        return Ok(());
    }
    Err(MmError::unsupported(format!(
        "{} video is not accepted: the codecs accepted are {}",
        codec.name(),
        limits.codecs.names()
    )))
}

/// How frames are sized for a model: from the clip's frame size and the
/// number of frames kept, the one size every returned frame is resized to,
/// and the resampler to do it with. The decoder applies the answer without
/// knowing the model. [`FrameResize`] is a size chosen already;
/// `models::qwen_vl::Qwen3VlVideoFit` is HF's Qwen3-VL (and Cosmos3) rule
/// under a request budget; a consumer implements this for any other model.
pub trait Fit {
    /// `(width, height)` for each of `num_frames` frames of a `width` x
    /// `height` clip. Bounded by [`VideoDecodeLimits`] like the source.
    fn fit(&self, num_frames: usize, width: u32, height: u32) -> Result<(u32, u32)>;
    /// The resampler, which decides the bytes: PIL and torchvision differ.
    fn filter(&self) -> Resample;
}

/// A size every returned frame is resized to, chosen by the caller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameResize {
    pub width: u32,
    pub height: u32,
    pub filter: Resample,
}

impl Fit for FrameResize {
    fn fit(&self, _num_frames: usize, _width: u32, _height: u32) -> Result<(u32, u32)> {
        Ok((self.width, self.height))
    }

    fn filter(&self) -> Resample {
        self.filter
    }
}

/// The most packets a track may have: `mp4::MAX_SAMPLES`, applied to Matroska
/// too, where packets are read into memory as the file is demuxed.
const MAX_PACKETS: usize = 1 << 23;

/// Where a packet's bytes are.
enum Payload {
    /// In the video source, read when the packet is decoded.
    Source { offset: u64, len: usize },
    /// Already read, by a demuxer that cannot say where they are.
    Owned(Vec<u8>),
}

/// One compressed frame, in decode order.
struct Packet {
    payload: Payload,
    pts: f64,
    /// `pts` in ticks of the track's time base, from any fixed origin.
    ticks: i64,
    /// Whether the decoder will output a frame for this packet. `false` only
    /// for a VP8 or VP9 packet whose frames are all hidden (`show_frame = 0`).
    displays: bool,
    /// Whether the output frame belongs to the video: `false` for an MP4
    /// sample that an edit list cuts and for a packet that displays nothing.
    /// Every packet a decode passes is decoded, since later frames may
    /// reference it.
    shown: bool,
    /// Whether the container marks the packet a keyframe, where a decode may
    /// start. Unchecked until a decode starts there (see `seek`).
    sync: bool,
}

impl Packet {
    fn new(
        payload: Payload,
        (pts, ticks): (f64, i64),
        displays: bool,
        cut: bool,
        sync: bool,
    ) -> Self {
        Self {
            payload,
            pts,
            ticks,
            displays,
            shown: displays && !cut,
            sync,
        }
    }
}

/// The frame count a container gives for its video track, as OpenCV 5.1.0
/// reports it in `CAP_PROP_FRAME_COUNT` (`CvCapture_FFMPEG::get_total_frames`
/// in `cap_ffmpeg_impl.hpp`: the stream's `nb_frames`, else the file's
/// duration times the frame rate, rounded half up).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ContainerFrames {
    /// The count, at least 1.
    Count(u64),
    /// The container gives none (OpenCV reports 0 or less).
    Missing,
    /// FFmpeg estimates what the count is made of, which is not reproduced.
    Estimated,
}

impl ContainerFrames {
    /// A WebM / Matroska file's count: its Segment `Duration` (in
    /// `timestamp_scale` ns) times the frame rate. FFmpeg n6.1.1 keeps the
    /// `Duration` in whole microseconds, truncated (`matroska_read_header`),
    /// and reports no duration for 0; OpenCV takes a duration under 25 us
    /// for none.
    fn matroska(duration: Option<f64>, timestamp_scale: u64, rate: Option<Rational>) -> Self {
        let micros = duration.map_or(0, |d| (d * timestamp_scale as f64 * 1000.0 / 1e6) as i64);
        let seconds = micros as f64 / 1e6;
        if seconds < 0.000_025 {
            return Self::Missing;
        }
        let Some(rate) = rate else {
            return Self::Estimated;
        };
        match (seconds * rate.as_f64() + 0.5).floor() {
            count if count >= 1.0 => Self::Count(count as u64),
            _ => Self::Missing,
        }
    }
}

/// A demuxed video track.
struct Track<'a> {
    codec: VideoCodec,
    width: u32,
    height: u32,
    start_time: f64,
    duration: f64,
    /// [`VideoInfo::video_duration`].
    video_duration: f64,
    /// [`VideoInfo::declared_fps`].
    declared_fps: Option<f64>,
    /// The codec configuration record: `avcC` (H.264), `hvcC` (HEVC) or `av1C`
    /// (AV1), from the MP4 sample entry or Matroska `CodecPrivate`.
    config: Option<Vec<u8>>,
    /// Whether H.264 / HEVC parameter sets may also travel in the packets: an
    /// MP4 `hev1` sample entry, or Matroska (`avc1` and `hvc1` keep them all
    /// in the configuration record).
    inband_parameter_sets: bool,
    packets: Vec<Packet>,
    /// What a VP9 track's keyframes declare, found while demuxing.
    vp9_colour: Vp9Colour,
    /// [`VideoInfo::average_fps`] and the span it is counted over, when the
    /// container's packet times give them.
    average_fps: Option<(f64, f64)>,
    /// [`VideoInfo::time_base`].
    time_base: Rational,
    /// [`VideoInfo::duration_ticks`].
    duration_ticks: Option<u64>,
    /// [`VideoInfo::frame_rate`].
    frame_rate: Option<Rational>,
    /// The frame count the container gives.
    container_frames: ContainerFrames,
    source: &'a dyn ByteSource,
}

impl Track<'_> {
    /// The bytes of `packet`: its own, or read from the source into `buffer`.
    fn packet_bytes<'b>(&'b self, packet: &'b Packet, buffer: &'b mut Vec<u8>) -> Result<&'b [u8]> {
        match &packet.payload {
            Payload::Owned(data) => Ok(data),
            Payload::Source { offset, len } => {
                // A source that no longer holds a packet its index listed
                // when the video was opened: bad input, whatever the
                // source's own error for a read past its end would be.
                if offset.saturating_add(*len as u64) > self.source.len() {
                    return Err(MmError::invalid_input(
                        "a video packet lies outside the video",
                    ));
                }
                buffer.resize(*len, 0);
                self.source
                    .read_at(*offset, buffer)
                    .map_err(|e| read_error(e, "a video packet"))?;
                Ok(buffer)
            }
        }
    }

    fn info(&self) -> VideoInfo {
        let frame_count = self.packets.iter().filter(|p| p.shown).count() as u64;
        let fps = frame_count as f64 / self.duration;
        VideoInfo {
            codec: self.codec,
            width: self.width,
            height: self.height,
            start_time: self.start_time,
            duration: self.duration,
            video_duration: self.video_duration,
            fps,
            declared_fps: self.declared_fps,
            average_fps: self.average_fps.map_or(fps, |(rate, _)| rate),
            frame_count,
            time_base: self.time_base,
            duration_ticks: self.duration_ticks,
            frame_rate: self.frame_rate,
            packet_span: self.average_fps.map(|(_, span)| span),
            opencv_frames: self.opencv_frames(frame_count),
        }
    }

    /// The frames vLLM v0.35.0's `OpenCVVideoBackendMixin.get_video_metadata`
    /// takes the video to have, on OpenCV 5.1.0; `shown` is the frame count.
    ///
    /// It keeps the container's count unless OpenCV can present fewer frames
    /// by two or more ("a one-frame tolerance keeps mere header miscounts
    /// from being corrected"), and counts the packets of a container that
    /// gives no count. The frames OpenCV can present are where a seek to the
    /// end of the video leaves it (`CvCapture_FFMPEG::seek` in
    /// `cap_ffmpeg_impl.hpp`): it seeks 16 frames before the end, by the
    /// frame rate, to the key frame at or before that time, numbers that
    /// frame by its timestamp and the frame rate, and reads on, counting,
    /// until the count is reached or the video ends. For evenly spaced
    /// frames that is the shown frames. For uneven ones it is not, and vLLM
    /// then takes that number, or keeps the container's count when the read
    /// stopped before the end of the video.
    fn opencv_frames(&self, shown: u64) -> u64 {
        let (count, fps) = match (self.container_frames, self.frame_rate) {
            (ContainerFrames::Missing, _) => return self.packets.len() as u64,
            (ContainerFrames::Count(count), Some(rate)) if count > 1 => (count, rate.as_f64()),
            (ContainerFrames::Count(count), Some(_)) => return count,
            // FFmpeg estimates the rate or the count.
            (ContainerFrames::Count(_) | ContainerFrames::Estimated, _) => return shown,
        };
        let tick = self.time_base.as_f64();
        let frames = || (self.packets.iter().filter(|p| p.shown)).map(|p| (p.ticks, p.sync));
        let Some(first) = frames().map(|(ticks, _)| ticks).min() else {
            return count;
        };
        // The key frame at or before the time of frame `count - 16`.
        let before = (count.saturating_sub(16) as f64 / fps / tick + 0.5) as i64;
        let limit = first.saturating_add(before);
        let key = frames()
            .filter(|(ticks, sync)| *sync && *ticks <= limit)
            .map(|(ticks, _)| ticks)
            .max()
            .unwrap_or(first);
        let at_key = (fps * (key.abs_diff(first) as f64 * tick) + 0.5) as u64;
        // The frames after it, read until frame `count - 1`.
        let after = frames().filter(|(ticks, _)| *ticks > key).count() as u64;
        let read = after.min((count - 1).saturating_sub(at_key));
        let presentable = at_key + read + 1;
        if read == after && presentable < count - 1 {
            presentable
        } else {
            count
        }
    }

    /// The time of each shown frame in ticks of the time base, counted from
    /// the first shown frame, in display order (as [`Self::shown_times`]).
    fn shown_ticks(&self) -> Vec<u64> {
        let mut ticks: Vec<i64> = (self.packets.iter().filter(|p| p.shown))
            .map(|p| p.ticks)
            .collect();
        if reorders(self.codec) {
            ticks.sort_unstable();
        }
        let first = ticks.iter().copied().min().unwrap_or(0);
        ticks.into_iter().map(|t| t.abs_diff(first)).collect()
    }

    /// The player time of each shown frame, in display order: the order the
    /// decoders count shown frames in (`seek::Order`).
    fn shown_times(&self) -> Vec<f64> {
        let mut times: Vec<f64> = (self.packets.iter().filter(|p| p.shown))
            .map(|p| p.pts)
            .collect();
        if reorders(self.codec) {
            times.sort_by(f64::total_cmp);
        }
        times
    }
}

/// Whether the codec's frames can display in another order than they decode
/// in (H.264 and HEVC B-frames). The others display in decode order.
fn reorders(codec: VideoCodec) -> bool {
    matches!(codec, VideoCodec::H264 | VideoCodec::Hevc)
}

/// Read the container and describe its first video track.
pub fn probe(bytes: &[u8]) -> Result<VideoInfo> {
    probe_from(&bytes)
}

/// [`probe`] for a video in any [`ByteSource`].
pub fn probe_from(source: &dyn ByteSource) -> Result<VideoInfo> {
    Ok(Video::open(source, &VideoDecodeLimits::default())?.info())
}

/// A video whose container has been read: its [`VideoInfo`], and the frames
/// it decodes to. Open once, decide which frames to keep from `info`, then
/// `decode`; [`probe`] followed by [`decode_frames`] reads the container
/// twice (for WebM / Matroska, every packet twice).
///
/// `limits.max_input_bytes` and `limits.codecs` apply when the video is
/// opened; `limits.codecs` again, the frame-size and output limits and
/// `limits.backend` apply to each decode.
pub struct Video<'a> {
    track: Track<'a>,
}

impl<'a> Video<'a> {
    /// Read the container of a video in any [`ByteSource`] (for one in
    /// memory, `&bytes`), which the decode reads packets from later. Errors
    /// as [`decode_frames_from`] before decoding: an unreadable container, or
    /// a source that ends before its declared length, is
    /// [`MmError::InvalidInput`]; a source whose reads fail
    /// [`MmError::Internal`]; a codec the crate does not handle, or one
    /// `limits.codecs` leaves out, [`MmError::Unsupported`]; a WebM /
    /// Matroska file over `limits.max_input_bytes`
    /// [`MmError::LimitExceeded`].
    pub fn open(source: &'a dyn ByteSource, limits: &VideoDecodeLimits) -> Result<Self> {
        let track = demux_with(source, limits.max_input_bytes, false)?;
        check_codec(track.codec, limits)?;
        Ok(Self { track })
    }

    /// [`Self::open`] that also opens an MP4 whose media data is cut short,
    /// as a download that stopped early leaves it, when the file's index
    /// survived (a `moov` box before the media data, or fragments).
    ///
    /// The video is then the samples that arrived whole, in decode order up
    /// to the first that did not: [`Self::info`] counts only those frames
    /// and ends with the last of them, so a frame rule spreads its picks
    /// over frames that exist, and every decode works as on a whole file.
    /// Of a fragmented MP4, a last fragment whose `moof` box is cut is left
    /// out. The rate the container declares ([`VideoInfo::frame_rate`],
    /// [`VideoInfo::declared_fps`]) is still the whole file's.
    ///
    /// This is how the engines' loaders see such a file. vLLM v0.35.0's
    /// OpenCV reader lowers its frame count to the frames it can present
    /// (`OpenCVVideoBackendMixin.get_video_metadata`) and samples over them;
    /// torchcodec counts the packets it can read. Run on `gop_vp9.mp4` with
    /// its index first and cut 100 bytes before its end, where 37 of 40
    /// samples are whole, vLLM's loader returned 37 frames, as this does. For
    /// some cuts FFmpeg also decodes the sample that is cut, and both
    /// libraries then count one frame more, with damaged pixels (25 for a
    /// cut that leaves 24 whole); that frame is not reproduced.
    ///
    /// It also opens a VP8 or VP9 video, in either container, with a packet
    /// whose header does not parse. That packet counts as one shown frame,
    /// and a lenient decode drops it with the frames that follow up to the
    /// next key frame; a strict decode that reaches it fails. vLLM's loader,
    /// run on `gop_vp9.mp4` and `gop_vp9.webm` with the last byte of packet
    /// 11 set to `0xdf` (a superframe index that does not fit the packet),
    /// returned frames 0 to 10 and 16 to 39 of the 40, as a lenient decode of
    /// this video does.
    ///
    /// Everything else is refused as by `open`: an MP4 cut inside its `moov`
    /// box, or with the `moov` box after media data that is cut (it is
    /// gone), a sample that lies anywhere else outside the media data, a file
    /// of which no sample arrived, and any truncated WebM / Matroska file.
    /// (FFmpeg reads a WebM cut inside its clusters as a shorter video; that
    /// is not reproduced.)
    pub fn open_lenient(source: &'a dyn ByteSource, limits: &VideoDecodeLimits) -> Result<Self> {
        let track = demux_with(source, limits.max_input_bytes, true)?;
        check_codec(track.codec, limits)?;
        Ok(Self { track })
    }

    /// What [`probe`] reports.
    pub fn info(&self) -> VideoInfo {
        self.track.info()
    }

    /// The presentation time of every shown frame, in seconds, in display
    /// order: entry `i` is the time of frame index `i` as [`Self::decode`]
    /// takes it, and the timestamp that decode returns for it, so the list
    /// has [`VideoInfo::frame_count`] entries. Read from the container;
    /// nothing is decoded.
    ///
    /// These are player times: the first is [`VideoInfo::start_time`].
    /// Subtract it for times from the first frame. They are rounded to
    /// `f64`; [`Self::frame_ticks`] has the exact values.
    pub fn frame_times(&self) -> Vec<f64> {
        self.track.shown_times()
    }

    /// The presentation time of every shown frame in ticks of
    /// [`VideoInfo::time_base`], counted from the first shown frame, in
    /// display order: entry `i` belongs to frame index `i`, and the first
    /// entry is 0. These are the container's own integers, so a host that
    /// needs an exact time computes it from them, where
    /// [`Self::frame_times`] has already rounded to `f64` seconds. The first
    /// frame itself is at [`VideoInfo::start_time`].
    pub fn frame_ticks(&self) -> Vec<u64> {
        self.track.shown_ticks()
    }

    /// [`decode_frames`] of this video.
    pub fn decode(
        &self,
        indices: &[u64],
        fit: Option<&dyn Fit>,
        limits: &VideoDecodeLimits,
    ) -> Result<VideoFrames> {
        self.decode_with(indices, fit, limits, RgbConversion::Float)
    }

    /// [`Self::decode`] with the YUV to RGB `conversion`.
    pub fn decode_with(
        &self,
        indices: &[u64],
        fit: Option<&dyn Fit>,
        limits: &VideoDecodeLimits,
        conversion: RgbConversion,
    ) -> Result<VideoFrames> {
        check_indices(indices)?;
        let backend = backend_of(limits);
        decode_indices(&self.track, indices, fit, limits, conversion, backend)
    }

    /// [`Self::decode_with`] that returns the frames that decoded when the
    /// data of some does not decode, instead of failing: see
    /// [`LenientFrames`] for which are kept.
    ///
    /// An index at or past [`VideoInfo::frame_count`] names a frame the video
    /// does not have. It is dropped like a frame that cannot be read, as
    /// vLLM's reader skips a frame it cannot grab: the frame count of
    /// [`VideoInfo::loader_facts`] for [`LoaderLibrary::OpenCv`] can be above
    /// `frame_count`, and a frame rule over it then picks such a frame.
    ///
    /// What is wrong before any frame is decoded still fails, with the errors
    /// of [`decode_frames`]: the indices (none given, out of order, or none
    /// that names a frame of the video), the limits, a refused codec, a
    /// missing decoder, what `fit` returns. During the decode, only data that
    /// does not decode ([`MmError::InvalidInput`]) drops frames. A frame over
    /// a limit or larger than the container declares
    /// ([`MmError::LimitExceeded`]), a stream the decoder does not support or
    /// a frame of another size than the container declares
    /// ([`MmError::Unsupported`]) and a failure that is not the video's
    /// ([`MmError::Internal`]: the source's reads, memory, the driver) fail
    /// the decode. When no frame at all decodes, the error is the first
    /// frame's failure. `fit` is asked with the number of frames asked for,
    /// and the output limit counts them all.
    pub fn decode_lenient(
        &self,
        indices: &[u64],
        fit: Option<&dyn Fit>,
        limits: &VideoDecodeLimits,
        conversion: RgbConversion,
    ) -> Result<LenientFrames> {
        check_indices(indices)?;
        // Past the last frame: refused when the first index is, else dropped
        // by the decode.
        check_last_index(&indices[..1], self.track.info().frame_count)?;
        let backend = backend_of(limits);
        decode_demuxed_as(&self.track, indices, fit, limits, conversion, backend, true)
    }

    /// [`decode_sampled`] of this video.
    pub fn decode_sampled(
        &self,
        num_frames: u64,
        limits: &VideoDecodeLimits,
    ) -> Result<VideoFrames> {
        check_count(num_frames)?;
        decode_count(&self.track, num_frames, limits, backend_of(limits))
    }
}

/// How decoded YUV becomes RGB.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RgbConversion {
    /// The BT.601 / BT.709 equations in f32, chroma by nearest neighbour.
    Float,
    /// FFmpeg 6.1 swscale's x86 SIMD converter (`yuv420_rgb24_ssse3`): 16-bit
    /// fixed point, chroma by nearest neighbour. These are the frames the
    /// engines' loader libraries return on x86-64 for a video of even height
    /// and any width, odd widths included: torchcodec 0.17's CPU decoder, and
    /// OpenCV 5.1.0's `VideoCapture` (in BGR order, which vLLM's loader
    /// swaps).
    ///
    /// A video of odd height is refused ([`MmError::Unsupported`], before
    /// anything is decoded, by a lenient decode too). Swscale converts such
    /// frames with its scaler instead, which interpolates the chroma, and
    /// that is not reproduced. It is not one result either: OpenCV and
    /// torchcodec ask the scaler for different filters and return different
    /// pixels for the same odd-height frame.
    ///
    /// A host that must decode such a video asks for [`RgbConversion::Float`],
    /// which converts any size. Its frames are then no engine's bytes: they
    /// show the same picture with small differences in pixel values.
    Swscale,
}

/// What [`Video::decode_lenient`] kept of the frames it was asked for.
///
/// The mode exists because an engine's loader has it: vLLM's default video
/// loader returns the frames it could read and lists their indices
/// (`frames_indices`), where a frame that cannot be read is skipped
/// (v0.35.0, `OpenCVVideoBackendMixin._read_frames_no_recovery`). SGLang's
/// loader and vLLM's torchcodec backend fail instead, which is
/// [`Video::decode`].
///
/// A frame is kept when its packet, and every packet before it back to its
/// key frame, decoded without a failure: it is the frame a strict decode
/// returns for that index. So when the data of a packet does not decode, the
/// frames asked for from that packet up to the next key frame are dropped,
/// and decoding goes on from that key frame. Frames before the failure, and
/// frames in later groups of pictures, are kept. At least one frame is kept:
/// when none is, [`Video::decode_lenient`] returns the failure. A frame asked
/// for past the last frame of the video is dropped too, as a frame vLLM's
/// reader cannot grab.
///
/// vLLM's loader keeps the same frames where FFmpeg refuses the packet: run
/// on `gop_vp9.mp4` (40 frames, a key frame every 8) with every byte of
/// sample 11 but the first set to zero, it returned frames 0 to 10 and 16 to
/// 39, as this does. Where FFmpeg decodes a damaged packet without an error (the same
/// sample with its second half zeroed), vLLM returns all 40 frames, five of
/// them with damaged pixels; what libvpx does with such a packet decides
/// here. A frame of another size than the container declares is not a frame
/// that fails to decode: OpenCV scales it to the declared size and
/// torchcodec fails. Scaling is not reproduced, so a decode that reaches
/// such a frame fails here in either mode and on either decoder:
/// [`MmError::LimitExceeded`] for a larger frame, [`MmError::Unsupported`]
/// for any other. Frames of the declared size in another group of pictures
/// still decode when they are asked for alone.
///
/// This is how a CPU (libvpx) decode behaves. A decode on NVDEC stops at its
/// first failure: it keeps the frames delivered before it and drops the rest.
#[derive(Debug)]
#[non_exhaustive]
pub struct LenientFrames {
    /// The frames that decoded, in the order asked for. Their timestamps are
    /// [`VideoFrames::timestamps`].
    pub frames: VideoFrames,
    /// The frame index of each frame in `frames`: the indices asked for,
    /// without the dropped ones (an index asked for twice is kept or dropped
    /// twice).
    pub indices: Vec<u64>,
    /// How many of the frames asked for were dropped.
    pub dropped: usize,
    /// Why the first dropped frame was dropped; `None` when none was.
    pub first_failure: Option<MmError>,
}

/// Decode `bytes` and keep the shown frames at `indices` (counted from 0 in
/// display order, as [`VideoInfo::frame_count`] counts them), in that order,
/// each resized to the size `fit` gives, if any. An index may repeat; the
/// list must not decrease, since frames are kept as they are decoded.
///
/// Errors: [`MmError::Unsupported`] for a codec `limits.codecs` leaves out,
/// for a stream neither NVDEC (no usable GPU, or a GPU without the codec) nor,
/// for VP8 and VP9, libvpx (not installed) can decode here, or the one
/// decoder `limits.backend` allows cannot, for anything other than 8-bit
/// 4:2:0 in a supported colour matrix, and for a frame of another size than
/// the container declares (a video that changes its resolution);
/// [`MmError::LimitExceeded`] when a source or resized frame, or the output,
/// exceeds `limits`, and for a frame larger than the container declares;
/// [`MmError::InvalidInput`] for an unreadable container or bitstream, no
/// indices, an index past the last frame or out of order, or an empty resize;
/// and whatever `fit` returns.
pub fn decode_frames(
    bytes: &[u8],
    indices: &[u64],
    fit: Option<&dyn Fit>,
    limits: &VideoDecodeLimits,
) -> Result<VideoFrames> {
    decode_frames_from(&bytes, indices, fit, limits)
}

/// [`decode_frames`] for a video in any [`ByteSource`]; same errors, plus
/// [`MmError::Internal`] when the source itself fails, whether while a packet,
/// an MP4 box or the Matroska structure is read. A source that ends before its
/// declared length, and a container the parser cannot read, are
/// [`MmError::InvalidInput`], as for a slice.
pub fn decode_frames_from(
    source: &dyn ByteSource,
    indices: &[u64],
    fit: Option<&dyn Fit>,
    limits: &VideoDecodeLimits,
) -> Result<VideoFrames> {
    decode_frames_with(source, indices, fit, limits, backend_of(limits))
}

/// Decode `bytes` and keep `num_frames` frames spread evenly over the clip,
/// at the source size: [`decode_frames`] at indices
/// `round(linspace(0, frame_count - 1, num_frames))`, with its errors (zero
/// frames, more than the clip shows or more than the frame cap are
/// `InvalidInput`).
pub fn decode_sampled(
    bytes: &[u8],
    num_frames: u64,
    limits: &VideoDecodeLimits,
) -> Result<VideoFrames> {
    decode_sampled_from(&bytes, num_frames, limits)
}

/// [`decode_sampled`] for a video in any [`ByteSource`], with the errors of
/// [`decode_frames_from`].
pub fn decode_sampled_from(
    source: &dyn ByteSource,
    num_frames: u64,
    limits: &VideoDecodeLimits,
) -> Result<VideoFrames> {
    decode_sampled_with(source, num_frames, limits, backend_of(limits))
}

/// A decoder: decodes a track and feeds its displayed frames to the sampler.
type Backend = fn(&Track<'_>, &mut Sampler<'_>) -> Result<()>;

/// NVDEC, or for VP8 and VP9 libvpx when NVDEC cannot decode the stream. A
/// broken or oversized stream is not decoded twice: only
/// [`MmError::Unsupported`] moves to the CPU.
#[cfg(target_os = "linux")]
fn decode_track(track: &Track<'_>, sampler: &mut Sampler<'_>) -> Result<()> {
    gpu_then_cpu(track, sampler, nvdec::decode, vpx::decode)
}

/// `gpu`, and `cpu` for VP8 and VP9 only when `gpu` returns `Unsupported`.
#[cfg(target_os = "linux")]
fn gpu_then_cpu(
    track: &Track<'_>,
    sampler: &mut Sampler<'_>,
    gpu: Backend,
    cpu: Backend,
) -> Result<()> {
    match gpu(track, sampler) {
        Err(MmError::Unsupported { message, .. })
            if matches!(track.codec, VideoCodec::Vp8 | VideoCodec::Vp9) =>
        {
            sampler.restart()?;
            cpu(track, sampler).map_err(|e| match e {
                MmError::Unsupported { message: cpu, .. } => {
                    MmError::unsupported(format!("{message}; {cpu}"))
                }
                e => e,
            })
        }
        result => result,
    }
}

#[cfg(not(target_os = "linux"))]
fn decode_track(_: &Track<'_>, _: &mut Sampler<'_>) -> Result<()> {
    Err(MmError::unsupported(
        "video decoding is only built on Linux",
    ))
}

/// The decoder `limits.backend` allows.
#[cfg(target_os = "linux")]
fn backend_of(limits: &VideoDecodeLimits) -> Backend {
    match limits.backend {
        VideoBackend::Auto => decode_track,
        VideoBackend::Cpu => cpu_only,
        VideoBackend::Hardware => nvdec::decode,
    }
}

#[cfg(not(target_os = "linux"))]
fn backend_of(_: &VideoDecodeLimits) -> Backend {
    decode_track
}

/// Why this host cannot decode VP8 and VP9 on the CPU, or `None` when it can.
///
/// The CPU decoder is libvpx, loaded at run time (`libvpx.so.9`, `.8`, `.7`
/// or `libvpx.so`). A decode on a host without it fails with
/// [`MmError::Unsupported`], the same kind of error as a video this crate
/// does not decode, because for the caller of one decode both mean "not
/// here". A host asks this to tell them apart: `Some` is its own deployment
/// (the library is not installed, or it is a libvpx with another decoder
/// ABI), and with `None` an `Unsupported` from [`VideoBackend::Cpu`] is about
/// the video. The answer is the library's for the life of the process: it is
/// loaded once. Nothing of NVDEC is touched.
pub fn cpu_decoder_unavailable() -> Option<String> {
    #[cfg(target_os = "linux")]
    return vpx::unavailable();
    #[cfg(not(target_os = "linux"))]
    Some("video decoding is only built on Linux".into())
}

/// libvpx, and nothing else: a codec it does not decode is refused here,
/// before libvpx is loaded, and no path from here reaches `nvdec::decode`,
/// the only caller of the NVIDIA driver.
#[cfg(target_os = "linux")]
fn cpu_only(track: &Track<'_>, sampler: &mut Sampler<'_>) -> Result<()> {
    if !matches!(track.codec, VideoCodec::Vp8 | VideoCodec::Vp9) {
        return Err(MmError::unsupported(format!(
            "{} is not decoded on the CPU, and this decode may not use NVDEC",
            track.codec.name()
        )));
    }
    vpx::decode(track, sampler)
}

fn decode_sampled_with(
    source: &dyn ByteSource,
    num_frames: u64,
    limits: &VideoDecodeLimits,
    backend: Backend,
) -> Result<VideoFrames> {
    // Checked before the container is read: a bad count is a cheap error.
    check_count(num_frames)?;
    let track = demux_with(source, limits.max_input_bytes, false)?;
    decode_count(&track, num_frames, limits, backend)
}

/// What a frame count must satisfy before any video is known.
fn check_count(num_frames: u64) -> Result<()> {
    if num_frames == 0 {
        return Err(MmError::invalid_input("num_frames must be at least 1"));
    }
    // As for a list of indices: no video has more frames than this.
    if num_frames > MAX_PACKETS as u64 {
        return Err(MmError::invalid_input(format!(
            "more than {MAX_PACKETS} frames requested"
        )));
    }
    Ok(())
}

/// Decode `num_frames` evenly spaced frames of a demuxed track.
fn decode_count(
    track: &Track<'_>,
    num_frames: u64,
    limits: &VideoDecodeLimits,
    backend: Backend,
) -> Result<VideoFrames> {
    let targets = sample_indices(track.info().frame_count, num_frames)?;
    decode_demuxed(track, &targets, None, limits, RgbConversion::Float, backend)
}

fn decode_frames_with(
    source: &dyn ByteSource,
    indices: &[u64],
    fit: Option<&dyn Fit>,
    limits: &VideoDecodeLimits,
    backend: Backend,
) -> Result<VideoFrames> {
    // Checked before the container is read: a bad list is a cheap error.
    check_indices(indices)?;
    let track = demux_with(source, limits.max_input_bytes, false)?;
    decode_indices(&track, indices, fit, limits, RgbConversion::Float, backend)
}

/// What a list of frame indices must satisfy before any video is known.
fn check_indices(indices: &[u64]) -> Result<()> {
    if indices.is_empty() {
        return Err(MmError::invalid_input("no frame indices given"));
    }
    // Keeps the timestamps (8 bytes a frame) within reason whatever the
    // frame size: no video has more frames than this.
    if indices.len() > MAX_PACKETS {
        return Err(MmError::invalid_input(format!(
            "more than {MAX_PACKETS} frame indices"
        )));
    }
    if indices.windows(2).any(|pair| pair[1] < pair[0]) {
        return Err(MmError::invalid_input(
            "frame indices must not decrease (frames are kept in display order)",
        ));
    }
    Ok(())
}

/// Decode the frames at `indices` (already checked by [`check_indices`]) of a
/// demuxed track.
fn decode_indices(
    track: &Track<'_>,
    indices: &[u64],
    fit: Option<&dyn Fit>,
    limits: &VideoDecodeLimits,
    conversion: RgbConversion,
    backend: Backend,
) -> Result<VideoFrames> {
    check_last_index(indices, track.info().frame_count)?;
    decode_demuxed(track, indices, fit, limits, conversion, backend)
}

/// Refuse indices (non-decreasing) that name a frame the video does not have.
fn check_last_index(indices: &[u64], frame_count: u64) -> Result<()> {
    if let Some(&last) = indices.last()
        && last >= frame_count
    {
        return Err(MmError::invalid_input(format!(
            "frame index {last} is past the last frame of a video with {frame_count}"
        )));
    }
    Ok(())
}

/// Decode `track` and keep the shown frames at `targets`, resized if asked.
fn decode_demuxed(
    track: &Track<'_>,
    targets: &[u64],
    fit: Option<&dyn Fit>,
    limits: &VideoDecodeLimits,
    conversion: RgbConversion,
    backend: Backend,
) -> Result<VideoFrames> {
    decode_demuxed_as(track, targets, fit, limits, conversion, backend, false).map(|kept| {
        debug_assert_eq!(kept.dropped, 0);
        kept.frames
    })
}

/// [`decode_demuxed`], failing on the first frame that does not decode or,
/// when `lenient`, keeping the frames that do (see [`LenientFrames`]). Only a
/// lenient decode may ask for frames past the last one (after one that the
/// video has): they are dropped.
fn decode_demuxed_as(
    track: &Track<'_>,
    targets: &[u64],
    fit: Option<&dyn Fit>,
    limits: &VideoDecodeLimits,
    conversion: RgbConversion,
    backend: Backend,
    lenient: bool,
) -> Result<LenientFrames> {
    // From the container alone, before any decoder or driver is touched.
    check_codec(track.codec, limits)?;
    // Refused once here rather than by each decoder in turn.
    track.vp9_colour.get()?;
    let info = track.info();
    check_size(info.width, info.height, limits)?;
    if conversion == RgbConversion::Swscale && info.height % 2 == 1 {
        return Err(MmError::unsupported(format!(
            "{}x{} video has an odd height: FFmpeg's swscale converts such frames with its scaler, which is not reproduced",
            info.width, info.height
        )));
    }
    // The size of every returned frame, asked of `fit` once the source size
    // is known and checked like the source.
    let resize = match fit {
        Some(fit) => {
            let (width, height) = fit.fit(targets.len(), info.width, info.height)?;
            check_size(width, height, limits).map_err(|e| match e {
                MmError::LimitExceeded { .. } => MmError::limit_exceeded(format!(
                    "{width}x{height} resize target exceeds the {}x{} decode limit",
                    limits.max_width, limits.max_height
                )),
                _ => MmError::invalid_input("resize target has an empty side"),
            })?;
            Some(FrameResize {
                width,
                height,
                filter: fit.filter(),
            })
        }
        None => None,
    };
    let (out_width, out_height) = resize.map_or((info.width, info.height), |r| (r.width, r.height));
    let too_big = || {
        MmError::limit_exceeded(format!(
            "{} frames of {out_width}x{out_height} exceed the {} byte output limit",
            targets.len(),
            limits.max_output_bytes
        ))
    };
    (out_width as usize)
        .checked_mul(out_height as usize)
        .and_then(|n| n.checked_mul(3))
        .and_then(|n| n.checked_mul(targets.len()))
        .filter(|n| *n <= limits.max_output_bytes)
        .ok_or_else(too_big)?;

    let room =
        limits.max_output_bytes - out_width as usize * out_height as usize * 3 * targets.len();

    // The frames asked for that the video has; the others are never decoded.
    let have = targets.partition_point(|target| *target < info.frame_count);
    let mut sampler = Sampler {
        targets: &targets[..have],
        next: 0,
        width: info.width,
        height: info.height,
        limits: *limits,
        resize,
        conversion,
        // Grow frame by frame: nothing large is reserved before decoding.
        rgb: Vec::new(),
        full: Vec::new(),
        timestamps: Vec::with_capacity(targets.len()),
        room,
        batch: pool_batch(execution::threads(), room, info.width, info.height),
        sent: Vec::new(),
        appended: 0,
        in_flight: 0,
        results: std::sync::mpsc::channel(),
        lenient,
        indices: Vec::new(),
        dropped: 0,
        failure: None,
    };
    let decoded = backend(track, &mut sampler);
    if lenient || decoded.is_ok() {
        sampler.flush()?;
    }
    // A decoder that stops at a failure leaves the rest undecoded.
    if let Err(error) = decoded {
        sampler.fail(error, Some(u64::MAX))?;
    }
    if let Some(missing) = sampler.targets.get(sampler.next) {
        let error = MmError::invalid_input(format!(
            "frame {missing} of the {} the video declares did not decode",
            info.frame_count
        ));
        sampler.fail(error, Some(u64::MAX))?;
    }
    if let Some(past) = targets.get(have) {
        sampler.dropped += targets.len() - have;
        sampler.failure.get_or_insert_with(|| {
            MmError::invalid_input(format!(
                "frame index {past} is past the last frame of a video with {}",
                info.frame_count
            ))
        });
    }
    if sampler.timestamps.is_empty()
        && let Some(error) = sampler.failure.take()
    {
        return Err(error);
    }
    let frames = VideoFrames::new(
        out_width as usize,
        out_height as usize,
        sampler.rgb,
        VideoTiming {
            timestamps: sampler.timestamps,
            source_fps: info.fps,
            source_start: info.start_time,
            source_duration: info.duration,
        },
    )?;
    Ok(LenientFrames {
        frames,
        indices: sampler.indices,
        dropped: sampler.dropped,
        first_failure: sampler.failure,
    })
}

fn check_size(width: u32, height: u32, limits: &VideoDecodeLimits) -> Result<()> {
    if width == 0 || height == 0 {
        return Err(MmError::invalid_input(
            "video track has an empty frame size",
        ));
    }
    if width > limits.max_width || height > limits.max_height {
        return Err(MmError::limit_exceeded(format!(
            "{width}x{height} video exceeds the {}x{} decode limit",
            limits.max_width, limits.max_height
        )));
    }
    Ok(())
}

/// The `n` frame indices [`decode_sampled`] keeps out of `total`:
/// `round(linspace(0, total - 1, n))`, ties to even, as the HF and Dynamo
/// samplers pick frames. `n` must be at least 1 and at most `total` (and the
/// frame cap), else [`MmError::InvalidInput`].
pub fn sample_indices(total: u64, n: u64) -> Result<Vec<u64>> {
    check_count(n)?;
    if n > total {
        return Err(MmError::invalid_input(format!(
            "cannot sample {n} frames from a video with {total}"
        )));
    }
    Ok(crate::video::sample::rounded_linspace(total, n).collect())
}

/// Collects the sampled frames as displayed frames arrive, each with its
/// index among the video's shown frames. A decode that skips ahead (see
/// `seek`) never delivers a frame it skipped, and any frame it delivers that
/// is not the next sampled one is ignored.
struct Sampler<'t> {
    targets: &'t [u64],
    next: usize,
    width: u32,
    height: u32,
    limits: VideoDecodeLimits,
    /// The size every kept frame is resized to, if any.
    resize: Option<FrameResize>,
    conversion: RgbConversion,
    rgb: Vec<u8>,
    /// One frame at the source size, when frames are resized.
    full: Vec<u8>,
    timestamps: Vec<f64>,
    /// Bytes the output limit leaves for frames held between decode and
    /// `rgb`.
    room: usize,
    /// Kept frames converted on the CPU pool at a time, while decoding goes
    /// on; 1 converts each frame on the caller as it arrives. It is 1 on a
    /// pool thread, so a caller never waits on the pool from inside it.
    batch: usize,
    /// Each kept frame sent to the pool: its repeat count, and its RGB once back.
    sent: Vec<(usize, Option<Vec<u8>>)>,
    /// The frames of `sent` already in `rgb`.
    appended: usize,
    in_flight: usize,
    results: (mpsc::Sender<Converted>, mpsc::Receiver<Converted>),
    /// Whether a frame that fails to decode is dropped rather than failing
    /// the decode (see [`LenientFrames`]). A decoder that can go on after a
    /// failure reports it with [`Self::fail`]; one that returns the error
    /// has stopped there.
    lenient: bool,
    /// The frame index of each kept frame, one per timestamp.
    indices: Vec<u64>,
    /// Sampled frames dropped by [`Self::fail`], and the first failure.
    dropped: usize,
    failure: Option<MmError>,
}

/// A frame converted on the pool: its index in `Sampler::sent` and its RGB.
type Converted = (usize, std::thread::Result<Result<Vec<u8>>>);

impl Sampler<'_> {
    fn done(&self) -> bool {
        self.next == self.targets.len()
    }

    /// Forget every frame, for a decode that starts over.
    fn restart(&mut self) -> Result<()> {
        self.flush()?;
        self.next = 0;
        self.rgb.clear();
        self.timestamps.clear();
        self.sent.clear();
        self.appended = 0;
        self.indices.clear();
        self.dropped = 0;
        self.failure = None;
        Ok(())
    }

    /// Take a failure to decode: drop the sampled frames not yet kept, up to
    /// shown frame `through` (none for `None`), and remember the first
    /// failure. Returns the error instead when the decode is not lenient, or
    /// when the failure is not data that does not decode
    /// ([`MmError::InvalidInput`]): a limit, something unsupported and a
    /// failure that is not the video's fail any decode.
    fn fail(&mut self, error: MmError, through: Option<u64>) -> Result<()> {
        if !self.lenient || !matches!(error, MmError::InvalidInput { .. }) {
            return Err(error);
        }
        while (self.targets.get(self.next)).is_some_and(|t| Some(*t) <= through) {
            self.next += 1;
            self.dropped += 1;
        }
        self.failure.get_or_insert(error);
        Ok(())
    }

    /// Whether shown frame `index` is the next sampled one.
    fn wants(&self, index: u64) -> bool {
        self.targets.get(self.next) == Some(&index)
    }

    /// Take shown frame `index`: convert it, and resize it if asked, if it is
    /// the next sampled one (kept again if the index repeats).
    fn push(&mut self, picture: &Nv12<'_>, pts: f64, index: u64) -> Result<()> {
        if (picture.width, picture.height) != (self.width, self.height) {
            return Err(MmError::invalid_input(format!(
                "frame size changed mid-stream from {}x{} to {}x{}",
                self.width, self.height, picture.width, picture.height
            )));
        }
        if !self.wants(index) {
            return Ok(());
        }
        let copies = self.take(pts, index);
        if self.batch == 1 {
            let start = self.rgb.len();
            convert_frame(
                picture,
                self.resize,
                self.conversion,
                &mut self.full,
                &mut self.rgb,
            )?;
            let end = self.rgb.len();
            for _ in 1..copies {
                self.rgb.extend_from_within(start..end);
            }
        } else {
            let slot = self.sent.len();
            self.sent.push((copies, None));
            let (picture, resize, conversion) =
                (QueuedPicture::new(picture), self.resize, self.conversion);
            let done = self.results.0.clone();
            execution::spawn(move || {
                let rgb = std::panic::catch_unwind(move || {
                    let mut rgb = Vec::new();
                    convert_frame(
                        &picture.view(),
                        resize,
                        conversion,
                        &mut Vec::new(),
                        &mut rgb,
                    )?;
                    Ok(rgb)
                });
                let _ = done.send((slot, rgb));
            });
            self.in_flight += 1;
            if self.in_flight == self.batch {
                self.receive()?;
            }
        }
        Ok(())
    }

    /// Take shown frame `index`, already converted to `rgb`, if it is the
    /// next sampled one.
    fn push_rgb(&mut self, rgb: &[u8], pts: f64, index: u64) {
        for _ in 0..self.take(pts, index) {
            self.rgb.extend_from_slice(rgb);
        }
    }

    /// The times shown frame `index` is sampled from here on, with their
    /// timestamps recorded: 0 when it is not the next sampled one.
    fn take(&mut self, pts: f64, index: u64) -> usize {
        let mut copies = 0;
        while self.targets.get(self.next) == Some(&index) {
            self.timestamps.push(pts);
            self.indices.push(index);
            self.next += 1;
            copies += 1;
        }
        copies
    }

    fn flush(&mut self) -> Result<()> {
        while self.in_flight > 0 {
            self.receive()?;
        }
        Ok(())
    }

    /// Wait for one converted frame, then append the frames now back in order.
    fn receive(&mut self) -> Result<()> {
        let Ok((slot, rgb)) = self.results.1.recv() else {
            unreachable!("the sampler holds a sender");
        };
        self.in_flight -= 1;
        self.sent[slot].1 = Some(rgb.unwrap_or_else(|panic| std::panic::resume_unwind(panic))?);
        while let Some((copies, Some(rgb))) = self.sent.get_mut(self.appended) {
            for _ in 0..*copies {
                self.rgb.extend_from_slice(rgb);
            }
            *rgb = Vec::new();
            self.appended += 1;
        }
        Ok(())
    }
}

/// Append `picture` as RGB, resized if asked; `full` holds the source-size
/// frame meanwhile.
fn convert_frame(
    picture: &Nv12<'_>,
    resize: Option<FrameResize>,
    conversion: RgbConversion,
    full: &mut Vec<u8>,
    out: &mut Vec<u8>,
) -> Result<()> {
    match resize {
        None => picture.to_rgb(out, conversion),
        Some(r) => {
            full.clear();
            picture.to_rgb(full, conversion);
            out.extend_from_slice(&try_resize_rgb(
                full,
                picture.height as usize,
                picture.width as usize,
                r.height as usize,
                r.width as usize,
                r.filter,
            )?);
        }
    }
    Ok(())
}

/// A kept [`Nv12`] picture copied out of the decoder, for a later conversion.
struct QueuedPicture {
    width: u32,
    height: u32,
    y: Vec<u8>,
    uv: Vec<u8>,
    y_stride: usize,
    uv_stride: usize,
    matrix: Matrix,
    full_range: bool,
}

impl QueuedPicture {
    /// The length and count of the luma rows, then of the chroma rows, that
    /// `new` keeps of a `width` x `height` picture: the visible rows, without
    /// the decoder's row padding.
    fn rows(width: u32, height: u32) -> [(usize, usize); 2] {
        let (width, height) = (width as usize, height as usize);
        [
            (width, height),
            (width.next_multiple_of(2), height.div_ceil(2)),
        ]
    }

    fn new(picture: &Nv12<'_>) -> Self {
        let [luma, chroma] = Self::rows(picture.width, picture.height);
        let keep = |plane: &[u8], stride: usize, (len, count): (usize, usize)| {
            let mut out = Vec::with_capacity(len * count);
            for row in 0..count {
                out.extend_from_slice(&plane[row * stride..][..len]);
            }
            out
        };
        Self {
            width: picture.width,
            height: picture.height,
            y: keep(picture.y, picture.y_stride, luma),
            uv: keep(picture.uv, picture.uv_stride, chroma),
            y_stride: luma.0,
            uv_stride: chroma.0,
            matrix: picture.matrix,
            full_range: picture.full_range,
        }
    }

    fn view(&self) -> Nv12<'_> {
        Nv12 {
            width: self.width,
            height: self.height,
            y: &self.y,
            uv: &self.uv,
            y_stride: self.y_stride,
            uv_stride: self.uv_stride,
            matrix: self.matrix,
            full_range: self.full_range,
        }
    }
}

/// Kept frames converted on the pool at a time: at most one per thread, as
/// many as `room` holds with each frame's queued picture and source-size RGB,
/// and at least 1, which converts on the caller.
fn pool_batch(threads: usize, room: usize, width: u32, height: u32) -> usize {
    let queued = QueuedPicture::rows(width, height)
        .iter()
        .map(|&(len, count)| len * count)
        .fold(
            (width as usize * height as usize).saturating_mul(3),
            usize::saturating_add,
        );
    threads.min(room / queued).max(1)
}

// ---------------------------------------------------------------------------
// Demux
// ---------------------------------------------------------------------------

/// A failed read from the source: a short source is a bad file, anything else
/// is the source's own failure.
fn read_error(e: std::io::Error, what: &str) -> MmError {
    if e.kind() == std::io::ErrorKind::UnexpectedEof {
        MmError::invalid_input_with_source(format!("{what} lies outside the video"), e)
    } else {
        MmError::internal_with_source(format!("cannot read {what} from the video source"), e)
    }
}

/// [`demux_with`] under the default input limit.
#[cfg(test)]
fn demux(source: &dyn ByteSource) -> Result<Track<'_>> {
    demux_with(source, VideoDecodeLimits::default().max_input_bytes, false)
}

/// Read the container's video track. A WebM / Matroska file, whose packets
/// are held in memory, must be at most `max_input_bytes`; MP4 holds none.
/// `cut_short` also reads an MP4 whose media data ends early, and a VP8 or
/// VP9 packet whose header does not parse (see [`Video::open_lenient`]).
fn demux_with(
    source: &dyn ByteSource,
    max_input_bytes: usize,
    cut_short: bool,
) -> Result<Track<'_>> {
    let mut magic = [0u8; 8];
    let magic = &mut magic[..source.len().min(8) as usize];
    source
        .read_at(0, magic)
        .map_err(|e| read_error(e, "the container header"))?;
    let track = if magic.get(4..8) == Some(b"ftyp") {
        demux_mp4(source, cut_short)?
    } else if magic.starts_with(&[0x1A, 0x45, 0xDF, 0xA3]) {
        demux_matroska(source, max_input_bytes, cut_short)?
    } else {
        return Err(MmError::invalid_input(
            "unrecognised video container: expected MP4, WebM or Matroska",
        ));
    };
    if !track.packets.iter().any(|p| p.shown) {
        return Err(MmError::invalid_input("video track has no frames"));
    }
    if !(track.duration.is_finite() && track.duration > 0.0) {
        return Err(MmError::invalid_input("video duration is unknown or zero"));
    }
    Ok(track)
}

/// Whether a VP8 or VP9 packet outputs a frame (`true` for other codecs), and
/// for VP9 the colour its keyframes declare.
fn packet_displays(codec: VideoCodec, packet: &[u8], vp9_colour: &mut Vp9Colour) -> Result<bool> {
    match codec {
        VideoCodec::Vp8 => Ok(vp8_packet_displays(packet)),
        VideoCodec::Vp9 => {
            vp9_colour.note(packet);
            vp9_packet_displays(packet)
        }
        _ => Ok(true),
    }
}

fn demux_mp4(source: &dyn ByteSource, cut_short: bool) -> Result<Track<'_>> {
    let mut movie = mp4::read(source, cut_short)?;
    if cut_short {
        // The video is the samples that arrived whole, in decode order up to
        // the first that did not: what FFmpeg's demuxer reads of such a file
        // before its reads fail, less the sample that is cut.
        let arrived = (movie.samples.iter())
            .position(|s| s.offset.saturating_add(u64::from(s.size)) > source.len())
            .unwrap_or(movie.samples.len());
        movie.samples.truncate(arrived);
    }
    let codec = movie.codec;
    // Only VP8 and VP9 need a look inside the packets, for hidden frames and
    // colour, before the edit list is applied; the other codecs' packets are
    // not read until they are decoded.
    let mut vp9_colour = Vp9Colour::default();
    if matches!(codec, VideoCodec::Vp8 | VideoCodec::Vp9) {
        let mut scratch = Vec::new();
        for sample in &mut movie.samples {
            scratch.resize(sample.size as usize, 0);
            source
                .read_at(sample.offset, &mut scratch)
                .map_err(|e| read_error(e, "a video packet"))?;
            let displays = packet_displays(codec, &scratch, &mut vp9_colour);
            // A lenient open keeps a packet that does not parse as a frame,
            // which the decode then drops.
            sample.displays = if cut_short {
                displays.unwrap_or(true)
            } else {
                displays?
            };
        }
    }
    let video = movie.finish()?;
    let timescale = video.timescale as f64;
    // Samples are in decode order, which is what the decoders need.
    let mut packets = Vec::with_capacity(video.samples.len());
    for sample in &video.samples {
        let payload = Payload::Source {
            offset: sample.offset,
            len: sample.size as usize,
        };
        let pts = video.start_time + sample.cts as f64 / timescale;
        packets.push(Packet::new(
            payload,
            (pts, sample.cts),
            sample.displays,
            !sample.shown,
            sample.sync,
        ));
    }
    Ok(Track {
        codec,
        width: video.width,
        height: video.height,
        start_time: video.start_time,
        duration: video.duration,
        // An MP4's duration is already its video track's: the shown frames'.
        video_duration: video.duration,
        declared_fps: video.declared_fps,
        config: match codec {
            VideoCodec::H264 | VideoCodec::Hevc | VideoCodec::Av1 => video.config,
            _ => None,
        },
        inband_parameter_sets: video.inband_parameter_sets,
        packets,
        vp9_colour,
        average_fps: None,
        time_base: Rational {
            num: 1,
            den: video.timescale,
        },
        duration_ticks: video.duration_ticks,
        // FFmpeg's `mov_read_header`: `av_reduce` within `INT_MAX`.
        frame_rate: video
            .frame_rate
            .map(|(num, den)| Rational::reduce(num, den, i32::MAX as u64)),
        // FFmpeg's `nb_frames`: every sample of the tables, also in a file
        // that is cut short.
        container_frames: video
            .table_samples
            .map_or(ContainerFrames::Estimated, ContainerFrames::Count),
        source,
    })
}

fn demux_matroska(
    source: &dyn ByteSource,
    max_input_bytes: usize,
    lenient: bool,
) -> Result<Track<'_>> {
    use matroska_demuxer::{DemuxError, Frame, MatroskaFile, TrackType};
    let (reader, failure) = SourceReader::new(source);
    // The demuxer's own failures are bad input. A failure of the source under
    // it keeps its I/O meaning (a short source is bad input, anything else is
    // the source's own failure, `Internal`, as for MP4), whether the demuxer
    // passes it on or reports something else in its place (while opening, it
    // turns one into "no cluster found"): the reader remembers it.
    let invalid = |e: DemuxError| match (failure.take(), e) {
        (Some(io), _) | (None, DemuxError::IoError(io)) => {
            read_error(io, "the WebM / Matroska file")
        }
        (None, e) => MmError::invalid_input_with_source("unreadable WebM / Matroska", e),
    };
    // The demuxer allocates every block it reads, of any track, and every
    // binary or string field, checking each declared size only against the
    // bytes left in the file. Bounding the file before it is opened bounds
    // each of those payloads (its own bookkeeping it sizes as it goes).
    if source.len() > max_input_bytes as u64 {
        return Err(MmError::limit_exceeded(format!(
            "{} byte WebM / Matroska file exceeds the {max_input_bytes} byte input limit",
            source.len()
        )));
    }
    // What the demuxer would loop on, panic on or index without bound, while
    // opening the file or reading its frames.
    let durations = matroska::check(source)?;
    let mut file = MatroskaFile::open(reader).map_err(invalid)?;
    let entry = file
        .tracks()
        .iter()
        .find(|t| t.track_type() == TrackType::Video)
        .ok_or_else(|| MmError::invalid_input("WebM / Matroska file has no video track"))?;
    let codec = match entry.codec_id() {
        "V_VP8" => VideoCodec::Vp8,
        "V_VP9" => VideoCodec::Vp9,
        "V_AV1" => VideoCodec::Av1,
        "V_MPEG4/ISO/AVC" => VideoCodec::H264,
        "V_MPEGH/ISO/HEVC" => VideoCodec::Hevc,
        other => {
            return Err(MmError::unsupported(format!(
                "unsupported Matroska video codec {other}"
            )));
        }
    };
    let size =
        |v: u64| u32::try_from(v).map_err(|_| MmError::invalid_input("video size out of range"));
    let (width, height) = entry
        .video()
        .map(|v| (v.pixel_width().get(), v.pixel_height().get()))
        .ok_or_else(|| MmError::invalid_input("Matroska video track has no size"))?;
    let (width, height) = (size(width)?, size(height)?);
    let number = entry.track_number().get();
    let config = entry.codec_private().map(<[u8]>::to_vec);
    // Timestamps and block durations are in units of `timestamp_scale`
    // nanoseconds; DefaultDuration is in nanoseconds.
    let timestamp_scale = file.info().timestamp_scale().get();
    let scale = timestamp_scale as f64 / 1e9;
    let default_duration = entry.default_duration().map(|ns| ns.get() as f64 / 1e9);
    let declared_fps = entry.default_duration().map(|ns| 1e9 / ns.get() as f64);
    let entry_default_duration = entry.default_duration().map(|ns| ns.get());
    let segment_duration = file.info().duration();
    let declared = segment_duration.map(|d| d * scale);

    let mut packets = Vec::new();
    let mut vp9_colour = Vp9Colour::default();
    // The latest end time of a shown frame, when the file says how long frames
    // last (the last packet need not be the last frame when frames reorder).
    let mut last_end: Option<f64> = None;
    // Bytes of packets held so far. The demuxer checks each block's declared
    // size against the bytes left in the file before it allocates, so no
    // packet outgrows the file, and the packets of a file never outgrow it
    // either (kept explicit here, with the packet count under the MP4 sample
    // cap); the file itself is under `max_input_bytes`, checked above.
    let mut held: u64 = 0;
    // FFmpeg's matroskadec: a block without a nonzero duration lasts
    // DefaultDuration, truncated to whole timestamp units.
    let default_units = entry
        .default_duration()
        .map_or(0, |ns| ns.get() / timestamp_scale);
    let (mut first_ts, mut end_ts) = (u64::MAX, 0);
    // The same for the shown frames only, where the file says when one ends.
    let mut shown_end_ts: Option<u64> = None;
    let mut frame = Frame::default();
    let mut frames = 0;
    while file.next_frame(&mut frame).map_err(invalid)? {
        // Taken, as the demuxer refuses a BlockDuration while the frame holds
        // one. It drops one that comes before its Block: the walk has those.
        let demuxed = frame.duration.take();
        let key = (frame.track, frame.timestamp, frames);
        frames += 1;
        if frame.track != number {
            continue;
        }
        let duration = demuxed.or_else(|| durations.get(&key).copied());
        let end = frame
            .timestamp
            .saturating_add(duration.filter(|&d| d != 0).unwrap_or(default_units));
        first_ts = first_ts.min(frame.timestamp);
        end_ts = end_ts.max(end);
        let end_ts_of_frame = end;
        held += frame.data.len() as u64;
        if packets.len() >= MAX_PACKETS || held > source.len() {
            return Err(MmError::invalid_input(
                "WebM / Matroska file has more packets, or packet bytes, than it can hold",
            ));
        }
        let pts = frame.timestamp as f64 * scale;
        let ticks = i64::try_from(frame.timestamp)
            .map_err(|_| MmError::invalid_input("video timestamp out of range"))?;
        let displays = packet_displays(codec, &frame.data, &mut vp9_colour);
        // As for MP4: a lenient open keeps a packet that does not parse.
        let displays = if lenient {
            displays.unwrap_or(true)
        } else {
            displays?
        };
        let packet = Packet::new(
            Payload::Owned(std::mem::take(&mut frame.data)),
            (pts, ticks),
            displays,
            // A block's invisible flag hides nothing: FFmpeg's demuxer does
            // not read it, so the engines' loaders show the frame.
            false,
            // A Block in a BlockGroup has no keyframe flag: not a start.
            frame.is_keyframe == Some(true),
        );
        if packet.shown {
            let end = duration
                .map(|d| pts + d as f64 * scale)
                .or_else(|| default_duration.map(|d| pts + d));
            if let Some(end) = end {
                last_end = Some(last_end.map_or(end, |e: f64| e.max(end)));
            }
            if duration.is_some_and(|d| d != 0) || default_units != 0 {
                shown_end_ts =
                    Some(shown_end_ts.map_or(end_ts_of_frame, |e| e.max(end_ts_of_frame)));
            }
        }
        packets.push(packet);
    }
    // The demuxer takes a read that fails on an element header for the end of
    // the file; the reader remembers it, so a source failure is never a
    // shorter video.
    if let Some(e) = failure.take() {
        return Err(read_error(e, "the WebM / Matroska file"));
    }
    // Timestamps stay player times: a clip whose first frame is at 5 s starts
    // at 5 s (`start_time`) and lasts 1 s, not 6.
    let shown: Vec<f64> = packets.iter().filter(|p| p.shown).map(|p| p.pts).collect();
    let first = shown.iter().copied().fold(f64::INFINITY, f64::min);
    let first = if first.is_finite() { first } else { 0.0 };
    if first < 0.0 {
        return Err(MmError::invalid_input("video starts before time 0"));
    }
    let last = shown.iter().copied().fold(first, f64::max) - first;
    // The segment duration and block end times are measured from the segment
    // start; the duration is measured from the first shown frame.
    let last_end = last_end.map(|end| end - first);
    let duration = matroska_duration(declared.map(|d| d - first), last_end, last, shown.len());
    // The same without the segment duration, which also covers other tracks.
    let video_duration = matroska_duration(None, last_end, last, shown.len());
    let average_fps = packet_rate(packets.len(), first_ts, end_ts, timestamp_scale);
    // In ticks: from the first shown frame to the latest end of a shown
    // frame, when that is after the last shown frame starts.
    let shown_ticks = || packets.iter().filter(|p| p.shown).map(|p| p.ticks);
    let (first_tick, last_tick) = (shown_ticks().min(), shown_ticks().max());
    let duration_ticks = match (shown_end_ts, first_tick, last_tick) {
        (Some(end), Some(first), Some(last)) => i64::try_from(end)
            .ok()
            .filter(|end| *end > last)
            .map(|end| end.abs_diff(first)),
        _ => None,
    };
    // FFmpeg's `matroska_parse_tracks`: `av_reduce` within 30000.
    let frame_rate = entry_default_duration.map(|ns| Rational::reduce(1_000_000_000, ns, 30_000));
    Ok(Track {
        codec,
        width,
        height,
        start_time: first,
        duration,
        video_duration,
        declared_fps,
        config,
        inband_parameter_sets: matches!(codec, VideoCodec::H264 | VideoCodec::Hevc),
        packets,
        vp9_colour,
        average_fps,
        time_base: Rational::reduce(timestamp_scale, 1_000_000_000, u64::MAX),
        duration_ticks,
        frame_rate,
        container_frames: ContainerFrames::matroska(segment_duration, timestamp_scale, frame_rate),
        source,
    })
}

/// torchcodec's `average_fps` after its scan: `count` packets over
/// `[first, end)` in units of `timestamp_scale` ns, each in f64 seconds.
fn packet_rate(count: usize, first: u64, end: u64, timestamp_scale: u64) -> Option<(f64, f64)> {
    // torchcodec's `units * num / den` in FFmpeg's time base, `timestamp_scale`
    // / 1e9 in lowest terms: exact where `units * timestamp_scale` is not.
    let (mut gcd, mut rest) = (timestamp_scale, 1_000_000_000);
    while rest != 0 {
        (gcd, rest) = (rest, gcd % rest);
    }
    let (num, den) = (timestamp_scale / gcd, 1_000_000_000 / gcd);
    let seconds = |units: u64| units as f64 * num as f64 / den as f64;
    let span = seconds(end) - seconds(first);
    (span > 0.0).then(|| (count as f64 / span, span))
}

/// A Matroska clip's duration from the segment duration or the latest frame
/// end the blocks give, whichever comes first and ends after the last shown
/// frame starts (at `last`). Otherwise the last frame is assumed to last as
/// long as the average gap between `frames` frames.
fn matroska_duration(
    declared: Option<f64>,
    last_end: Option<f64>,
    last: f64,
    frames: usize,
) -> f64 {
    declared
        .filter(|d| *d > last)
        .or(last_end.filter(|end| *end > last))
        .unwrap_or_else(|| last + last / frames.saturating_sub(1).max(1) as f64)
}

// ---------------------------------------------------------------------------
// YUV to RGB
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Matrix {
    Bt601,
    Bt709,
}

/// One decoded 8-bit 4:2:0 picture in NV12 layout: a luma plane, then one
/// plane of interleaved U/V samples, each with its own row stride.
struct Nv12<'a> {
    width: u32,
    height: u32,
    y: &'a [u8],
    uv: &'a [u8],
    y_stride: usize,
    uv_stride: usize,
    matrix: Matrix,
    full_range: bool,
}

impl Nv12<'_> {
    /// Append `height * width * 3` RGB bytes. Chroma is sampled by nearest
    /// neighbour (each 2x2 block shares one chroma sample).
    fn to_rgb(&self, out: &mut Vec<u8>, conversion: RgbConversion) {
        match conversion {
            RgbConversion::Float => self.convert(out, float_pixel(self.matrix, self.full_range)),
            RgbConversion::Swscale => {
                self.convert(out, swscale_pixel(self.matrix, self.full_range))
            }
        }
    }

    fn convert(&self, out: &mut Vec<u8>, pixel: impl Fn(u8, u8, u8) -> [u8; 3] + Sync) {
        let width = self.width as usize;
        let start = out.len();
        out.resize(start + width * self.height as usize * 3, 0);
        execution::for_chunks_mut(&mut out[start..], width * 3, |row, rgb| {
            let y_row = &self.y[row * self.y_stride..][..width];
            let uv_row = &self.uv[(row / 2) * self.uv_stride..];
            for (col, (&luma, px)) in y_row.iter().zip(rgb.chunks_exact_mut(3)).enumerate() {
                let c = (col / 2) * 2;
                px.copy_from_slice(&pixel(luma, uv_row[c], uv_row[c + 1]));
            }
        });
    }
}

fn float_pixel(matrix: Matrix, full_range: bool) -> impl Fn(u8, u8, u8) -> [u8; 3] + Sync {
    // (Kr, Kb) per ITU-R BT.601 / BT.709.
    let (kr, kb) = match matrix {
        Matrix::Bt601 => (0.299_f32, 0.114_f32),
        Matrix::Bt709 => (0.2126_f32, 0.0722_f32),
    };
    let kg = 1.0 - kr - kb;
    let (y_scale, y_off, c_scale) = if full_range {
        (1.0_f32, 0.0_f32, 1.0_f32)
    } else {
        (255.0 / 219.0, 16.0, 255.0 / 224.0)
    };
    let clamp = |v: f32| v.round().clamp(0.0, 255.0) as u8;
    move |luma, cb, cr| {
        let y = (f32::from(luma) - y_off) * y_scale;
        let u = (f32::from(cb) - 128.0) * c_scale;
        let v = (f32::from(cr) - 128.0) * c_scale;
        let r = y + 2.0 * (1.0 - kr) * v;
        let b = y + 2.0 * (1.0 - kb) * u;
        let g = y - (2.0 * kb * (1.0 - kb) * u + 2.0 * kr * (1.0 - kr) * v) / kg;
        [clamp(r), clamp(g), clamp(b)]
    }
}

/// `yuv420_rgb24_ssse3` (FFmpeg 6.1 `libswscale/x86/yuv_2_rgb.asm`): each
/// product keeps its high 16 bits (`pmulhw`) before the sums.
fn swscale_pixel(matrix: Matrix, full_range: bool) -> impl Fn(u8, u8, u8) -> [u8; 3] + Sync {
    // FFmpeg 6.1 `ff_yuv2rgb_c_init_tables` at default brightness, contrast
    // and saturation, read from its tables.
    let [yc, yo, vr, ub, vg, ug] = match (matrix, full_range) {
        (Matrix::Bt601, false) => [9539, 128, 13075, 16525, -6660, -3209],
        (Matrix::Bt709, false) => [9539, 128, 14686, 17305, -4366, -1747],
        (Matrix::Bt601, true) => [8192, 0, 11485, 14516, -5850, -2819],
        (Matrix::Bt709, true) => [8192, 0, 12901, 15201, -3835, -1534],
    };
    let clamp = |v: i32| v.clamp(0, 255) as u8;
    move |luma, cb, cr| {
        let y = ((8 * i32::from(luma) - yo) * yc) >> 16;
        let u = 8 * i32::from(cb) - 1024;
        let v = 8 * i32::from(cr) - 1024;
        [
            clamp(y + ((v * vr) >> 16)),
            clamp(y + ((u * ug) >> 16) + ((v * vg) >> 16)),
            clamp(y + ((u * ub) >> 16)),
        ]
    }
}

// ---------------------------------------------------------------------------
// Decoder input
// ---------------------------------------------------------------------------

/// A VP9 packet's superframe index, read as libvpx reads it: `None` without
/// one, else the frames in the sizes it lists (the last may run into the index
/// itself). A last byte that marks an index which is not there, and an index
/// whose frames overrun the packet, are invalid, as libvpx refuses them.
fn vp9_superframe(packet: &[u8]) -> Result<Option<Vec<&[u8]>>> {
    let Some(&marker) = packet.last() else {
        return Ok(None);
    };
    if marker & 0xE0 != 0xC0 {
        return Ok(None);
    }
    let invalid = || MmError::invalid_input("malformed VP9 superframe index");
    let count = usize::from(marker & 0x07) + 1;
    let size_bytes = usize::from((marker >> 3) & 0x03) + 1;
    let index_start = packet
        .len()
        .checked_sub(2 + size_bytes * count)
        .ok_or_else(invalid)?;
    if packet[index_start] != marker {
        return Err(invalid());
    }
    let mut frames = Vec::with_capacity(count);
    let mut offset = 0usize;
    for i in 0..count {
        let field = &packet[index_start + 1 + i * size_bytes..][..size_bytes];
        let size = field
            .iter()
            .rev()
            .fold(0usize, |n, b| (n << 8) | usize::from(*b));
        let end = offset.checked_add(size).ok_or_else(invalid)?;
        frames.push(packet.get(offset..end).ok_or_else(invalid)?);
        offset = end;
    }
    Ok(Some(frames))
}

/// The frames of a VP9 packet: a superframe's frames, or the packet itself.
fn vp9_frames(packet: &[u8]) -> Result<Vec<&[u8]>> {
    Ok(vp9_superframe(packet)?.unwrap_or_else(|| vec![packet]))
}

/// Whether a VP9 packet outputs a frame: one of its frames has `show_frame`
/// set. Unparseable headers count as shown, so the decoder's own checks
/// decide. Refused, because they break the one-output-per-packet mapping: a
/// packet that shows more than one frame, and `show_existing_frame` (NVDEC
/// outputs nothing for a standalone one), and a malformed superframe index.
fn vp9_packet_displays(packet: &[u8]) -> Result<bool> {
    let mut shown = 0;
    for frame in vp9_frames(packet)? {
        let bit = |n: usize| frame.get(n / 8).map(|b| (b >> (7 - n % 8)) & 1);
        // (show_existing_frame, show_frame)
        let header = || -> Option<(bool, bool)> {
            if bit(0)? != 1 || bit(1)? != 0 {
                return None;
            }
            let profile = bit(2)? | (bit(3)? << 1);
            let pos = 4 + usize::from(profile == 3);
            if bit(pos)? == 1 {
                return Some((true, false));
            }
            Some((false, bit(pos + 2)? == 1)) // after frame_type
        };
        match header() {
            Some((true, _)) => {
                return Err(MmError::unsupported(
                    "VP9 show_existing_frame packets are not supported",
                ));
            }
            Some((false, show)) => shown += usize::from(show),
            None => shown += 1,
        }
    }
    if shown > 1 {
        return Err(MmError::unsupported(
            "VP9 packets that show more than one frame are not supported",
        ));
    }
    Ok(shown == 1)
}

/// The one colour a VP9 stream's keyframes declare. The decoder is created
/// with it, so it may not change mid-stream.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum Vp9Colour {
    #[default]
    Undeclared,
    Declared(Matrix, bool),
    /// A colour space this crate does not convert, by its VP9 code.
    Unsupported(u8),
    Changed,
}

impl Vp9Colour {
    /// Take in the colour each keyframe in `packet` declares, a superframe's
    /// later frames included. The first problem found stays. A packet whose
    /// superframe index is malformed is refused when its frames are counted.
    fn note(&mut self, packet: &[u8]) {
        let frames = vp9_frames(packet).unwrap_or_default();
        for found in frames.into_iter().filter_map(vp9_keyframe_colour) {
            *self = match (*self, found) {
                (Self::Unsupported(_) | Self::Changed, _) => return,
                (_, Err(space)) => Self::Unsupported(space),
                (Self::Declared(m, r), Ok(colour)) if (m, r) != colour => Self::Changed,
                (_, Ok((matrix, full_range))) => Self::Declared(matrix, full_range),
            };
        }
    }

    /// (matrix, full range) to decode with, `None` if no keyframe says.
    fn get(self) -> Result<Option<(Matrix, bool)>> {
        match self {
            Self::Undeclared => Ok(None),
            Self::Declared(matrix, full_range) => Ok(Some((matrix, full_range))),
            Self::Unsupported(space) => Err(MmError::unsupported(format!(
                "VP9 colour space {space} is not supported"
            ))),
            Self::Changed => Err(MmError::invalid_input("VP9 colour changed mid-stream")),
        }
    }
}

/// The colour a VP9 keyframe declares: `Some(Ok((matrix, full_range)))` for a
/// keyframe, `None` for any other frame, and `Some(Err(colour_space))` for a
/// colour space this crate does not convert (SMPTE 240M, BT.2020, sRGB).
fn vp9_keyframe_colour(frame: &[u8]) -> Option<std::result::Result<(Matrix, bool), u8>> {
    // VP9 uncompressed header: frame_marker (2), profile low/high bits,
    // reserved bit for profile 3, show_existing_frame, frame_type,
    // show_frame, error_resilient_mode, then for a keyframe the sync code
    // (0x49 0x83 0x42) and the colour config.
    let bit = |n: usize| frame.get(n / 8).map(|b| (b >> (7 - n % 8)) & 1);
    if bit(0)? != 1 || bit(1)? != 0 {
        return None;
    }
    let profile = bit(2)? | (bit(3)? << 1);
    let mut pos = 4 + usize::from(profile == 3);
    if bit(pos)? == 1 {
        return None; // show_existing_frame
    }
    if bit(pos + 1)? != 0 {
        return None; // not a keyframe
    }
    pos += 4;
    let bytes =
        |at: usize| -> Option<u8> { (0..8).try_fold(0u8, |v, i| Some((v << 1) | bit(at + i)?)) };
    if (bytes(pos)?, bytes(pos + 8)?, bytes(pos + 16)?) != (0x49, 0x83, 0x42) {
        return None;
    }
    pos += 24 + usize::from(profile >= 2); // ten_or_twelve_bit
    let color_space = (bit(pos)? << 2) | (bit(pos + 1)? << 1) | bit(pos + 2)?;
    let full_range = color_space != 7 && bit(pos + 3)? == 1;
    Some(match color_space {
        0 | 1 | 3 => Ok((Matrix::Bt601, full_range)),
        2 => Ok((Matrix::Bt709, full_range)),
        other => Err(other),
    })
}

/// The frame size a VP9 frame's uncompressed header gives explicitly (a
/// keyframe, an intra-only frame, or an inter frame that takes no reference's
/// size), or `None` when it gives none (`show_existing_frame`, or an inter
/// frame sized like a reference). A header that ends early or is malformed is
/// refused here rather than left to libvpx, so no size reaches it unchecked.
fn vp9_frame_size(frame: &[u8]) -> Result<Option<(u32, u32)>> {
    vp9_read_frame_size(frame)
        .ok_or_else(|| MmError::invalid_input("truncated or malformed VP9 frame header"))
}

/// [`vp9_frame_size`], with `None` for a header that cannot be read.
fn vp9_read_frame_size(frame: &[u8]) -> Option<Option<(u32, u32)>> {
    let mut pos = 0;
    let mut read = |n: usize| -> Option<u32> {
        (0..n).try_fold(0u32, |v, _| {
            let bit = (frame.get(pos / 8)? >> (7 - pos % 8)) & 1;
            pos += 1;
            Some((v << 1) | u32::from(bit))
        })
    };
    if read(2)? != 2 {
        return None; // frame_marker
    }
    let profile = read(1)? | (read(1)? << 1);
    if profile == 3 {
        read(1)?;
    }
    if read(1)? == 1 {
        return Some(None); // show_existing_frame
    }
    let key = read(1)? == 0;
    let show = read(1)? == 1;
    let error_resilient = read(1)? == 1;
    let intra_only = !key && !show && read(1)? == 1;
    if !key && !error_resilient {
        read(2)?; // reset_frame_context
    }
    if key || intra_only {
        if read(24)? != 0x49_83_42 {
            return None;
        }
        if key || profile > 0 {
            // color_config
            if profile >= 2 {
                read(1)?;
            }
            let rgb = read(3)? == 7;
            let subsampling = profile == 1 || profile == 3;
            read(match (rgb, subsampling) {
                (false, true) => 4,
                (false, false) | (true, true) => 1,
                (true, false) => 0,
            })?;
        }
        if intra_only {
            read(8)?; // refresh_frame_flags
        }
    } else {
        read(8 + 3 * 4)?; // refresh_frame_flags, ref_frame_idx and sign bias
        for _ in 0..3 {
            if read(1)? == 1 {
                return Some(None); // found_ref: the size of a reference
            }
        }
    }
    Some(Some((read(16)? + 1, read(16)? + 1)))
}

/// Whether a VP8 packet's frame header sets `show_frame`. An empty packet
/// counts as shown, so the decoder's own checks decide.
fn vp8_packet_displays(packet: &[u8]) -> bool {
    packet.first().is_none_or(|tag| tag & 0x10 != 0)
}

/// The frame size a VP8 keyframe declares, or `None` for an inter frame.
fn vp8_keyframe_size(packet: &[u8]) -> Option<(u32, u32)> {
    // Frame tag (keyframe when bit 0 is clear), start code, then 14-bit width
    // and height with 2 scaling bits each, little-endian.
    if packet.first()? & 1 != 0 || packet.get(3..6)? != [0x9d, 0x01, 0x2a] {
        return None;
    }
    let dimension = |at: usize| {
        Some(u32::from(
            u16::from_le_bytes([*packet.get(at)?, *packet.get(at + 1)?]) & 0x3FFF,
        ))
    };
    Some((dimension(6)?, dimension(8)?))
}

/// Annex B start code.
const START_CODE: [u8; 4] = [0, 0, 0, 1];

/// Append each parameter set as an Annex B NAL unit, reading `count` sets of
/// (16-bit length, bytes) from `config` at `*pos`.
fn copy_parameter_sets(
    config: &[u8],
    pos: &mut usize,
    count: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    let malformed = || MmError::invalid_input("malformed codec configuration record");
    for _ in 0..count {
        let len = config.get(*pos..*pos + 2).ok_or_else(malformed)?;
        let len = usize::from(u16::from_be_bytes([len[0], len[1]]));
        let nal = config.get(*pos + 2..*pos + 2 + len).ok_or_else(malformed)?;
        out.extend_from_slice(&START_CODE);
        out.extend_from_slice(nal);
        *pos += 2 + len;
    }
    Ok(())
}

/// From an `avcC` record: its NAL length size and SPS/PPS as Annex B.
fn avcc_parameter_sets(avcc: &[u8]) -> Result<(usize, Vec<u8>)> {
    let malformed = || MmError::invalid_input("malformed avcC record");
    if avcc.len() < 7 || avcc[0] != 1 {
        return Err(malformed());
    }
    let length_size = usize::from(avcc[4] & 0x3) + 1;
    let mut out = Vec::new();
    let mut pos = 6;
    copy_parameter_sets(avcc, &mut pos, usize::from(avcc[5] & 0x1F), &mut out)?;
    let pps = *avcc.get(pos).ok_or_else(malformed)?;
    pos += 1;
    copy_parameter_sets(avcc, &mut pos, usize::from(pps), &mut out)?;
    Ok((length_size, out))
}

/// From an `hvcC` record: its NAL length size and VPS/SPS/PPS (and any other
/// arrays) as Annex B.
fn hvcc_parameter_sets(hvcc: &[u8]) -> Result<(usize, Vec<u8>)> {
    let malformed = || MmError::invalid_input("malformed hvcC record");
    if hvcc.len() < 23 {
        return Err(malformed());
    }
    let length_size = usize::from(hvcc[21] & 0x3) + 1;
    let mut out = Vec::new();
    let mut pos = 23;
    for _ in 0..hvcc[22] {
        // One byte of array flags and NAL type, then a 16-bit count.
        let count = hvcc.get(pos + 1..pos + 3).ok_or_else(malformed)?;
        let count = usize::from(u16::from_be_bytes([count[0], count[1]]));
        pos += 3;
        copy_parameter_sets(hvcc, &mut pos, count, &mut out)?;
    }
    Ok((length_size, out))
}

/// What goes in front of the first packet, and the NAL length size when the
/// samples are length-prefixed (H.264 / HEVC) and must become Annex B.
fn bitstream_prefix(track: &Track<'_>) -> Result<(Vec<u8>, Option<usize>)> {
    let config = track.config.as_deref();
    let missing =
        |what: &str| MmError::invalid_input(format!("{what} track has no codec configuration"));
    match track.codec {
        VideoCodec::H264 => {
            let (length_size, sets) = avcc_parameter_sets(config.ok_or_else(|| missing("H.264"))?)?;
            Ok((sets, Some(length_size)))
        }
        VideoCodec::Hevc => {
            let (length_size, sets) = hvcc_parameter_sets(config.ok_or_else(|| missing("HEVC"))?)?;
            Ok((sets, Some(length_size)))
        }
        // `av1C` is a 4-byte header followed by the sequence header OBUs, which
        // the first sample may omit.
        VideoCodec::Av1 => Ok((
            config.and_then(|c| c.get(4..)).unwrap_or_default().to_vec(),
            None,
        )),
        _ => Ok((Vec::new(), None)),
    }
}

/// Rewrite length-prefixed NAL units as Annex B, appending to `out`.
fn length_prefixed_to_annexb(sample: &[u8], length_size: usize, out: &mut Vec<u8>) -> Result<()> {
    let malformed = || MmError::invalid_input("malformed length-prefixed video sample");
    let mut pos = 0;
    while pos < sample.len() {
        let len = sample.get(pos..pos + length_size).ok_or_else(malformed)?;
        let len = len.iter().fold(0usize, |n, b| (n << 8) | usize::from(*b));
        pos += length_size;
        let nal = sample
            .get(pos..pos.checked_add(len).ok_or_else(malformed)?)
            .ok_or_else(malformed)?;
        out.extend_from_slice(&START_CODE);
        out.extend_from_slice(nal);
        pos += len;
    }
    Ok(())
}

/// The bytes to hand the decoder for a packet whose bytes are `data`: the
/// prefix before the first one, length-prefixed NAL units rewritten as Annex B.
/// Borrows `data` when nothing changes, otherwise builds into `buffer`.
fn to_decoder_input<'b>(
    data: &'b [u8],
    prefix: &[u8],
    length_size: Option<usize>,
    first: bool,
    buffer: &'b mut Vec<u8>,
) -> Result<&'b [u8]> {
    if length_size.is_none() && (!first || prefix.is_empty()) {
        return Ok(data);
    }
    buffer.clear();
    if first {
        buffer.extend_from_slice(prefix);
    }
    match length_size {
        Some(size) => length_prefixed_to_annexb(data, size, buffer)?,
        None => buffer.extend_from_slice(data),
    }
    Ok(buffer)
}

#[cfg(test)]
mod tests {
    use super::*;

    // GPU tests are `#[ignore]`d: they need an NVIDIA driver. Run them with
    // `cargo test --features video-decode -- --ignored`.

    fn fixture(name: &str) -> Vec<u8> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/video_decode")
            .join(name);
        std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
    }

    /// The solid colour of frame `i` in the 256x256 fixtures (see generate.py).
    fn color(i: u64) -> [u8; 3] {
        let i = i as u8;
        [40 + 16 * i, 200 - 12 * i, 90 + (i % 3) * 40]
    }

    fn mean(frame: &[u8], c: usize) -> u64 {
        let sum: u64 = frame.iter().skip(c).step_by(3).map(|&v| u64::from(v)).sum();
        sum / (frame.len() as u64 / 3)
    }

    fn assert_frame_color(frames: &VideoFrames, at: usize, expected: [u8; 3]) {
        let frame = frames.frame(at).unwrap();
        for (c, want) in expected.iter().enumerate() {
            let got = mean(frame, c);
            assert!(
                got.abs_diff(u64::from(*want)) <= 4,
                "frame {at} channel {c}: mean {got}, expected {want}"
            );
        }
    }

    /// The bytes of packet `i`, wherever the demuxer keeps them.
    fn packet_data(track: &Track<'_>, i: usize) -> Vec<u8> {
        track
            .packet_bytes(&track.packets[i], &mut Vec::new())
            .unwrap()
            .to_vec()
    }

    fn track_of(name: &str) -> (Vec<u8>, VideoCodec, Option<Vec<u8>>) {
        let bytes = fixture(name);
        let (codec, config) = {
            let track = demux(&bytes).unwrap();
            (track.codec, track.config.clone())
        };
        (bytes, codec, config)
    }

    // -- container side: runs everywhere ----------------------------------

    #[test]
    fn sample_indices_spread_evenly() {
        let sample = |total, n| sample_indices(total, n).unwrap();
        assert_eq!(sample(10, 1), vec![0]);
        assert_eq!(sample(10, 2), vec![0, 9]);
        assert_eq!(sample(10, 4), vec![0, 3, 6, 9]);
        assert_eq!(sample(10, 10), (0..10).collect::<Vec<_>>());
        assert_eq!(sample(5, 3), vec![0, 2, 4]);
        assert_eq!(sample(1, 1), vec![0]);
        // linspace(0, 5, 3) = [0, 2.5, 5]; 2.5 rounds to even.
        assert_eq!(sample(6, 3), vec![0, 2, 5]);
        // numpy's linspace(0, 25, 23)[11] is 12.500000000000002, which rounds to 13.
        assert_eq!(
            sample(26, 23),
            vec![
                0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 22, 23, 24, 25
            ]
        );
        // A count outside 1..=total, or past the frame cap, is refused before
        // anything is allocated.
        for (total, n) in [
            (10, 0),
            (0, 1),
            (10, 11),
            (0, 0),
            (u64::MAX, u64::MAX),
            (u64::MAX, MAX_PACKETS as u64 + 1),
        ] {
            let r = sample_indices(total, n);
            assert!(
                matches!(r, Err(MmError::InvalidInput { .. })),
                "{total} {n}: {r:?}"
            );
        }
        // Past 2^53 the f64 arithmetic rounds; an index still never reaches
        // `total`.
        assert_eq!(sample(u64::MAX, 2), vec![0, u64::MAX - 1]);
        assert_eq!(sample(1 << 54, 2), vec![0, (1 << 54) - 1]);
    }

    #[test]
    fn probes_every_fixture() {
        for (name, codec) in [
            ("vp8.webm", VideoCodec::Vp8),
            ("vp9.webm", VideoCodec::Vp9),
            ("vp9.mp4", VideoCodec::Vp9),
            ("av1.mp4", VideoCodec::Av1),
            ("h264.mp4", VideoCodec::H264),
            ("hevc.mp4", VideoCodec::Hevc),
        ] {
            let info = probe(&fixture(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(info.codec, codec, "{name}");
            assert_eq!((info.width, info.height), (256, 256), "{name}");
            assert_eq!(info.frame_count, 10, "{name}");
            assert!(
                (info.duration - 1.0).abs() < 0.05,
                "{name}: {}",
                info.duration
            );
            assert!((info.fps - 10.0).abs() < 0.5, "{name}: {}", info.fps);
        }
    }

    #[test]
    fn non_square_pixels_report_the_coded_size() {
        // The track header says 512x256 (the display size, 2:1 pixels); the
        // sample entry and the bitstream are 256x256.
        let info = probe(&fixture("vp9_sar.mp4")).unwrap();
        assert_eq!((info.width, info.height), (256, 256));
    }

    #[test]
    fn rejects_garbage_and_truncated_containers() {
        for bytes in [&b""[..], b"not a video at all", &[0u8; 64]] {
            let err = probe(bytes).unwrap_err();
            assert!(matches!(err, MmError::InvalidInput { .. }), "{err:?}");
        }
        for name in ["vp9.mp4", "vp9.webm"] {
            let r = probe(&fixture(name)[..12]);
            assert!(r.is_err(), "{name}: {r:?}");
        }
    }

    /// Patch the 32-bit big-endian field `offset` bytes after the first `fourcc`.
    fn patch_mp4(bytes: &mut [u8], fourcc: &[u8; 4], offset: usize, value: u32) {
        let at = bytes.windows(4).position(|w| w == fourcc).unwrap() + offset;
        bytes[at..at + 4].copy_from_slice(&value.to_be_bytes());
    }

    #[test]
    fn malformed_mp4_sample_tables_are_errors_not_panics() {
        // Tables that name no chunk or no chunk run: an error, never an
        // out-of-range index.
        for (fourcc, offset) in [(b"stco", 8), (b"stsc", 8)] {
            let mut bytes = fixture("vp9.mp4");
            patch_mp4(&mut bytes, fourcc, offset, 0);
            let r = probe(&bytes);
            assert!(
                matches!(r, Err(MmError::InvalidInput { .. })),
                "{fourcc:?}: {r:?}"
            );
        }
        // A track duration that ends before the last sample starts.
        let mut bytes = fixture("vp9.mp4");
        // mdhd version 0: version/flags, creation, modification, timescale, duration.
        patch_mp4(&mut bytes, b"mdhd", 20, 1);
        let r = probe(&bytes);
        assert!(matches!(r, Err(MmError::InvalidInput { .. })), "{r:?}");
    }

    #[test]
    fn sample_counts_the_file_cannot_back_are_refused_up_front() {
        // A small file asking for 2^31 samples is refused at once: by `stsz`
        // before anything is sized by its count, and by `stts` once its runs
        // outlast the samples.
        for (fourcc, offset) in [(b"stsz", 12), (b"stts", 12)] {
            let mut bytes = fixture("vp9.mp4");
            patch_mp4(&mut bytes, fourcc, offset, 0x7FFF_FFFF);
            let started = std::time::Instant::now();
            let r = probe(&bytes);
            assert!(
                matches!(r, Err(MmError::InvalidInput { .. })),
                "{fourcc:?}: {r:?}"
            );
            assert!(started.elapsed() < std::time::Duration::from_secs(1));
        }
    }

    #[test]
    fn edit_lists_set_the_start_and_which_frames_show() {
        // ffprobe on the same files: start 1.5 s, 4 s, 40 frames; and start
        // 0, 10.5 s, 105 of 120 frames.
        let delay = probe(&fixture("delay.mp4")).unwrap();
        assert_eq!(delay.start_time, 1.5);
        assert!((delay.duration - 4.0).abs() < 1e-9, "{}", delay.duration);
        assert_eq!(delay.frame_count, 40);
        let cut = probe(&fixture("cut.mp4")).unwrap();
        assert_eq!(cut.start_time, 0.0);
        assert!((cut.duration - 10.5).abs() < 1e-9, "{}", cut.duration);
        assert_eq!(cut.frame_count, 105);
        let bytes = fixture("cut.mp4");
        let track = demux(&bytes).unwrap();
        assert_eq!(track.packets.len(), 120);
    }

    #[test]
    fn matroska_time_starts_at_the_first_frame() {
        let info = probe(&fixture("vp9_offset.webm")).unwrap();
        assert_eq!(info.start_time, 5.0);
        assert!((info.duration - 1.0).abs() < 0.05, "{}", info.duration);
        assert!((info.fps - 10.0).abs() < 0.5, "{}", info.fps);
    }

    #[test]
    fn frame_times_are_the_times_of_the_frame_indices() {
        let limits = VideoDecodeLimits::default();
        let open = |name: &str| {
            let bytes = fixture(name);
            let video = Video::open(&bytes, &limits).unwrap();
            (video.info(), video.frame_times())
        };
        // Ten frames at 10 fps. H.264 and HEVC decode in another order than
        // they display in; the times are in display order.
        for name in [
            "vp8.webm", "vp9.webm", "vp9.mp4", "av1.mp4", "h264.mp4", "hevc.mp4",
        ] {
            let (info, times) = open(name);
            assert_eq!(times.len() as u64, info.frame_count, "{name}");
            for (i, t) in times.iter().enumerate() {
                assert!((t - i as f64 * 0.1).abs() < 1e-9, "{name}: {times:?}");
            }
        }
        // Player times: the first is the start time, and only shown frames
        // have one (an edit list cuts 15 of cut.mp4's 120). The third block
        // of vp9_invisible.webm, at 0.2 s, is flagged invisible, which hides
        // nothing.
        for (name, start, count) in [
            ("vp9_offset.webm", 5.0, 10),
            ("delay.mp4", 1.5, 40),
            ("cut.mp4", 0.0, 105),
            ("gop_h264.mp4", 0.0, 40),
            ("gop_hevc.mp4", 0.0, 40),
            ("vp9_invisible.webm", 0.0, 10),
        ] {
            let (info, times) = open(name);
            assert_eq!((times[0], info.start_time), (start, start), "{name}");
            assert_eq!((times.len(), info.frame_count), (count, count as u64));
            assert!(times.windows(2).all(|w| w[0] < w[1]), "{name}: {times:?}");
        }
        let (_, times) = open("vp9_invisible.webm");
        assert!((times[2] - 0.2).abs() < 1e-9, "{times:?}");
    }

    /// The decoders count shown frames with `seek::Order`; the times must be
    /// in that order whatever the codec.
    #[cfg(target_os = "linux")]
    #[test]
    fn frame_times_are_in_the_order_the_decoders_count_frames_in() {
        for name in [
            "h264.mp4",
            "hevc.mp4",
            "gop_h264.mp4",
            "gop_h264_open.mp4",
            "gop_hevc.mp4",
            "gop_hev1.mp4",
            "gop_frag.mp4",
            "gop_av1.mp4",
            "gop_vp8.webm",
            "cut.mp4",
            "delay.mp4",
            "vp9_altref.webm",
            "vp9_invisible.webm",
        ] {
            let bytes = fixture(name);
            let track = demux(&bytes).unwrap();
            let order = seek::Order::new(&track);
            let mut want = vec![f64::NAN; track.info().frame_count as usize];
            for (packet, shown) in track.packets.iter().zip(&order.shown) {
                if let Some(index) = shown {
                    want[*index as usize] = packet.pts;
                }
            }
            assert_eq!(track.shown_times(), want, "{name}");
        }
    }

    #[test]
    fn the_container_declares_a_rate_and_the_video_track_has_its_own_duration() {
        // 10 fps: one `stts` run in MP4, `DefaultDuration` in WebM.
        for name in [
            "vp8.webm", "vp9.webm", "vp9.mp4", "av1.mp4", "h264.mp4", "hevc.mp4",
        ] {
            let info = probe(&fixture(name)).unwrap();
            assert_eq!(info.declared_fps, Some(10.0), "{name}");
            assert!((info.video_duration - 1.0).abs() < 1e-9, "{name}");
        }
        // A fragmented MP4 has no `stts` run to declare one.
        assert_eq!(probe(&fixture("gop_frag.mp4")).unwrap().declared_fps, None);
        // An MP4's duration is its video track's, edit list or not; so is a
        // WebM's whose segment duration ends with the video, or is absent.
        for name in [
            "delay.mp4",
            "cut.mp4",
            "gop_frag.mp4",
            "vp9_offset.webm",
            "vp9_duration_after.webm",
            "vp9_duration_switch.webm",
            "vp9_duration_same_time.webm",
        ] {
            let info = probe(&fixture(name)).unwrap();
            assert_eq!(info.video_duration, info.duration, "{name}");
        }
        // Audio that outlasts the video (a fixture of `ai-dynamo/dynamo`):
        // six frames 0.5 s apart from 0 s, in a segment of 5.008 s. The
        // existing fields keep the segment's length; the new one is the
        // video's.
        let info = probe(&fixture("dynamo/webm_audio_outlasts_video_6.webm")).unwrap();
        assert_eq!(info.frame_count, 6);
        assert!((info.duration - 5.008).abs() < 1e-9, "{}", info.duration);
        assert!((info.fps - 6.0 / 5.008).abs() < 1e-9, "{}", info.fps);
        assert_eq!((info.video_duration, info.declared_fps), (3.0, Some(2.0)));
        // A first frame at 5 s (also Dynamo's): the video lasts 3 s from it.
        let info = probe(&fixture("dynamo/webm_nonzero_start_6.webm")).unwrap();
        assert_eq!((info.start_time, info.video_duration), (5.0, 3.0));
        assert_eq!((info.duration, info.declared_fps), (3.0, Some(2.0)));
    }

    /// Ten frames from 0 s to the latest frame end (see generate.py).
    #[test]
    fn matroska_block_durations_count_in_either_order() {
        let cases = [
            ("vp9_duration_after.webm", 1.4),
            ("vp9_duration_switch.webm", 1.4),
            ("vp9_duration_same_time.webm", 1.3),
        ];
        for (name, end) in cases {
            let info = probe(&fixture(name)).unwrap();
            assert_eq!(
                (info.average_fps, info.duration),
                (10.0 / end, end),
                "{name}"
            );
        }
    }

    #[test]
    fn a_truncated_file_is_an_error_not_a_short_result() {
        // Losing media data fails in the container, before any decoder runs.
        let full = fixture("h264.mp4");
        let r = decode_sampled(
            &full[..full.len() * 3 / 4],
            10,
            &VideoDecodeLimits::default(),
        );
        assert!(matches!(r, Err(MmError::InvalidInput { .. })), "{r:?}");
    }

    #[test]
    fn a_fragmented_mp4_cut_short_opens_with_the_fragments_that_arrived() {
        // gop_frag.mp4: `moov`, five fragments (`moof`, `mdat`) of eight
        // frames, then `mfra`.
        let bytes = fixture("gop_frag.mp4");
        let limits = VideoDecodeLimits::default();
        let frames = |cut: usize| {
            let short = &bytes[..cut];
            let r = Video::open(&short, &limits).map(drop);
            assert!(
                matches!(r, Err(MmError::InvalidInput { .. })),
                "{cut}: {r:?}"
            );
            Video::open_lenient(&short, &limits).map(|video| video.info().frame_count)
        };
        let (mfra, _) = mp4_box_range(&bytes, b"mfra");
        let last_mdat = mfra as usize - 8;
        // In `mfra`, which is not read: every frame.
        assert_eq!(frames(last_mdat + 50).unwrap(), 40);
        // In the last `mdat`: the samples that arrived whole.
        let whole = Video::open(&bytes, &limits).unwrap();
        let cut = last_mdat - 700;
        let arrived = (whole.track.packets.iter())
            .take_while(|p| match p.payload {
                Payload::Source { offset, len } => offset + len as u64 <= cut as u64,
                Payload::Owned(_) => unreachable!(),
            })
            .count() as u64;
        assert!((32..40).contains(&arrived), "{arrived}");
        assert_eq!(frames(cut).unwrap(), arrived);
        // In the last `moof`, or in its header: the four fragments before it.
        let last_moof = bytes.windows(4).rposition(|w| w == b"moof").unwrap() - 4;
        for cut in [last_moof + 100, last_moof + 9, last_moof + 3] {
            assert_eq!(frames(cut).unwrap(), 32, "{cut}");
        }
        // The same when the box that is cut has a 64-bit size that did not
        // arrive whole.
        let mut wide = bytes[..last_moof + 12].to_vec();
        wide[last_moof..last_moof + 4].copy_from_slice(&1u32.to_be_bytes());
        let video = Video::open_lenient(&wide, &limits).unwrap();
        assert_eq!(video.info().frame_count, 32);
        assert!(Video::open(&wide, &limits).is_err());
        // In `moov`: no index.
        let r = frames(400);
        assert!(matches!(r, Err(MmError::InvalidInput { .. })), "{r:?}");
        // A truncated WebM is refused either way.
        let webm = fixture("vp9.webm");
        let short = &webm[..webm.len() - 40];
        let r = Video::open_lenient(&short, &limits).map(drop);
        assert!(matches!(r, Err(MmError::InvalidInput { .. })), "{r:?}");
    }

    #[test]
    fn hidden_vp9_frames_do_not_count_as_displayed() {
        // Profile 0 headers: frame marker 10, profile 00, show_existing 0,
        // frame_type, show_frame, error_resilient.
        let shown = [0b1000_0011_u8, 0, 0];
        let hidden = [0b1000_0001_u8, 0, 0];
        let existing = [0b1000_1000_u8];
        assert!(vp9_packet_displays(&shown).unwrap());
        assert!(!vp9_packet_displays(&hidden).unwrap());
        // A superframe of a hidden frame then a shown one displays; one of two
        // hidden frames does not. Index: marker 0b110_00_001 (2 frames, 1-byte
        // sizes), sizes, marker.
        let superframe = |a: &[u8], b: &[u8]| {
            let marker = 0b1100_0001_u8;
            let mut p = [a, b].concat();
            p.extend_from_slice(&[marker, a.len() as u8, b.len() as u8, marker]);
            p
        };
        assert!(vp9_packet_displays(&superframe(&hidden, &shown)).unwrap());
        assert!(!vp9_packet_displays(&superframe(&hidden, &hidden)).unwrap());
        assert_eq!(vp9_frames(&superframe(&hidden, &shown)).unwrap().len(), 2);
        // libvpx lets the last frame run into the index; it refuses an index
        // whose frames overrun the packet, and a marker without its index.
        let mut long = superframe(&hidden, &shown);
        let at = long.len() - 2;
        long[at] += 4;
        assert_eq!(vp9_frames(&long).unwrap()[1].len(), shown.len() + 4);
        long[at] += 1;
        for packet in [long, vec![0x80, 0, 0b1100_0000]] {
            let r = vp9_frames(&packet);
            assert!(matches!(r, Err(MmError::InvalidInput { .. })), "{r:?}");
        }
        // Packets that cannot map to exactly one output are refused.
        for packet in [existing.to_vec(), superframe(&shown, &shown)] {
            let r = vp9_packet_displays(&packet);
            assert!(matches!(r, Err(MmError::Unsupported { .. })), "{r:?}");
        }
        // Real clips: every packet displays, superframes included.
        for name in ["vp9.webm", "vp9_altref.webm"] {
            let bytes = fixture(name);
            let track = demux(&bytes).unwrap();
            assert!(
                track.packets.iter().all(|p| p.displays && p.shown),
                "{name}"
            );
        }
        let bytes = fixture("vp9_altref.webm");
        let track = demux(&bytes).unwrap();
        assert!(
            (0..track.packets.len())
                .any(|i| vp9_frames(&packet_data(&track, i)).unwrap().len() > 1)
        );
    }

    #[test]
    fn matroska_duration_must_end_after_the_last_frame() {
        // Declared or block-derived ends are used when they pass the last
        // frame's start; otherwise the last gap is estimated.
        assert_eq!(matroska_duration(Some(2.0), Some(1.5), 1.0, 11), 2.0);
        assert_eq!(matroska_duration(None, Some(1.1), 1.0, 11), 1.1);
        // Only the first frame had a BlockDuration: its end (0.1 s) is
        // before the last frame (1.0 s), so it is not the clip's duration.
        assert!((matroska_duration(None, Some(0.1), 1.0, 11) - 1.1).abs() < 1e-9);
        assert!((matroska_duration(Some(0.5), None, 1.0, 11) - 1.1).abs() < 1e-9);
    }

    #[test]
    fn zero_frames_is_refused() {
        let r = decode_sampled(&fixture("h264.mp4"), 0, &VideoDecodeLimits::default());
        assert!(matches!(r, Err(MmError::InvalidInput { .. })), "{r:?}");
    }

    #[test]
    fn frame_counts_and_limits_are_checked_before_decoding() {
        // These fail before any driver call, so they hold without a GPU.
        let bytes = fixture("h264.mp4");
        let limits = VideoDecodeLimits::default();
        let r = decode_sampled(&bytes, 11, &limits);
        assert!(matches!(r, Err(MmError::InvalidInput { .. })), "{r:?}");
        let small = VideoDecodeLimits {
            max_width: 128,
            ..limits
        };
        let r = decode_sampled(&bytes, 1, &small);
        assert!(matches!(r, Err(MmError::LimitExceeded { .. })), "{r:?}");
        let tight = VideoDecodeLimits {
            max_output_bytes: 256 * 256 * 3,
            ..limits
        };
        let r = decode_sampled(&bytes, 2, &tight);
        assert!(matches!(r, Err(MmError::LimitExceeded { .. })), "{r:?}");
    }

    /// The codecs `ai-dynamo/dynamo`'s frontend accepts.
    fn vp8_and_vp9() -> VideoDecodeLimits {
        VideoDecodeLimits {
            codecs: VideoCodecs::only(&[VideoCodec::Vp8, VideoCodec::Vp9]),
            ..VideoDecodeLimits::default()
        }
    }

    #[test]
    fn a_codec_the_host_leaves_out_is_refused_when_the_video_is_opened() {
        let limits = vp8_and_vp9();
        for name in ["h264.mp4", "hevc.mp4", "av1.mp4"] {
            let bytes = fixture(name);
            // `probe` still says what the file holds.
            let codec = probe(&bytes).unwrap().codec;
            let err = Video::open(&bytes, &limits).map(drop).unwrap_err();
            assert!(
                matches!(err, MmError::Unsupported { .. }),
                "{name}: {err:?}"
            );
            let text = err.to_string();
            assert!(
                text.contains(codec.name()) && text.contains("VP8, VP9"),
                "{name}: {text}"
            );
        }
        for name in ["vp8.webm", "vp9.webm", "vp9.mp4"] {
            let bytes = fixture(name);
            assert_eq!(Video::open(&bytes, &limits).unwrap().info().frame_count, 10);
        }
        // The default accepts every codec; an empty set none.
        let all = VideoDecodeLimits::default().codecs;
        assert_eq!(all, VideoCodecs::ALL);
        assert!(VideoCodec::EVERY.into_iter().all(|c| all.contains(c)));
        let none = VideoDecodeLimits {
            codecs: VideoCodecs::only(&[]),
            ..limits
        };
        let err = Video::open(&fixture("vp9.webm"), &none)
            .map(drop)
            .unwrap_err();
        assert!(err.to_string().ends_with("accepted are none"), "{err}");
        assert_eq!(format!("{:?}", limits.codecs), "VideoCodecs(VP8, VP9)");
    }

    fn nv12_pixel(y: u8, u: u8, v: u8, matrix: Matrix, full_range: bool) -> Vec<u8> {
        let mut out = Vec::new();
        Nv12 {
            width: 1,
            height: 1,
            y: &[y],
            uv: &[u, v],
            y_stride: 1,
            uv_stride: 2,
            matrix,
            full_range,
        }
        .to_rgb(&mut out, RgbConversion::Float);
        out
    }

    #[test]
    fn nv12_to_rgb_matches_the_reference_matrices() {
        // Mid-grey in limited range stays grey.
        assert_eq!(
            nv12_pixel(126, 128, 128, Matrix::Bt601, false),
            vec![128, 128, 128]
        );
        // Pure red: BT.601 (Y=81, Cb=90, Cr=240); BT.709 (Y=63, Cb=102, Cr=240).
        for (y, u, v, m) in [(81, 90, 240, Matrix::Bt601), (63, 102, 240, Matrix::Bt709)] {
            let red = nv12_pixel(y, u, v, m, false);
            assert!(
                red[0] >= 250 && red[1] <= 4 && red[2] <= 4,
                "{m:?}: {red:?}"
            );
        }
        // Full range: Y is used as is.
        assert_eq!(
            nv12_pixel(200, 128, 128, Matrix::Bt601, true),
            vec![200, 200, 200]
        );
    }

    /// torchcodec's `average_fps` in 1 ms units: a WebM clip of 30 frames at
    /// 24 fps that ends at 1208 + 41 ms, and one 41 ms frame past 2^53 ns,
    /// where only the 1/1000 s time base keeps the seconds exact.
    #[test]
    fn packet_rate_matches_torchcodec() {
        let ms = |count, first, end| packet_rate(count, first, end, 1_000_000);
        assert_eq!(ms(30, 0, 1249), Some((24.019_215_372_297_836, 1.249)));
        let late = 1_700_000_000_001;
        let rate = ms(1, late, late + 41).map(|(rate, _)| rate);
        assert_eq!(rate, Some(24.390_167_881_046_946));
        assert_eq!(ms(20, 0, 0), None);
    }

    /// FFmpeg's `av_reduce`, on the values its demuxers pass it.
    #[test]
    fn rational_reduce_is_av_reduce() {
        let reduce = |num, den, max| {
            let r = Rational::reduce(num, den, max);
            (r.num, r.den)
        };
        // Matroska: 10^9 over DefaultDuration, terms up to 30000.
        assert_eq!(reduce(1_000_000_000, 16_666_666, 30_000), (60, 1));
        assert_eq!(reduce(1_000_000_000, 16_666_667, 30_000), (60, 1));
        assert_eq!(reduce(1_000_000_000, 33_366_667, 30_000), (30_000, 1001));
        assert_eq!(reduce(1_000_000_000, 41_708_333, 30_000), (24_000, 1001));
        assert_eq!(reduce(1_000_000_000, 500_000_000, 30_000), (2, 1));
        assert_eq!(reduce(1_000_000_000, 41_666_666, 30_000), (24, 1));
        // MP4: timescale times samples over the summed durations, to INT_MAX.
        let int_max = i32::MAX as u64;
        assert_eq!(reduce(90_000 * 300, 300 * 3003, int_max), (30_000, 1001));
        assert_eq!(reduce(15_360 * 40, 40 * 1536, int_max), (10, 1));
        assert_eq!(reduce(1000 * 7, 233, int_max), (7000, 233));
        // Time bases: exact.
        assert_eq!(reduce(1_000_000, 1_000_000_000, u64::MAX), (1, 1000));
        assert_eq!(
            Rational {
                num: 30_000,
                den: 1001
            }
            .as_f64(),
            30_000.0 / 1001.0
        );
    }

    #[test]
    fn nv12_reads_interleaved_chroma_per_2x2_block() {
        // 4x2 picture: the left 2x2 block is red, the right one blue; a row
        // stride wider than the picture must be skipped.
        let y = [81, 81, 41, 41, 0, 0, 81, 81, 41, 41, 0, 0];
        let uv = [90, 240, 240, 110, 0, 0];
        let mut out = Vec::new();
        Nv12 {
            width: 4,
            height: 2,
            y: &y,
            uv: &uv,
            y_stride: 6,
            uv_stride: 6,
            matrix: Matrix::Bt601,
            full_range: false,
        }
        .to_rgb(&mut out, RgbConversion::Float);
        for row in 0..2 {
            for col in 0..4 {
                let px = &out[(row * 4 + col) * 3..][..3];
                if col < 2 {
                    assert!(px[0] > 240 && px[2] < 16, "red at {row},{col}: {px:?}");
                } else {
                    assert!(px[2] > 240 && px[0] < 16, "blue at {row},{col}: {px:?}");
                }
            }
        }
    }

    #[test]
    fn a_queued_picture_keeps_only_the_visible_rows() {
        // 5x3 with row strides of 8, each plane ending at its last visible
        // byte as libvpx's do; the padding bytes are 0xFF. The odd column
        // still needs a U/V pair, so a chroma row is 6 bytes.
        let y: Vec<u8> = (0..21)
            .map(|i| if i % 8 < 5 { 16 + i } else { 0xFF })
            .collect();
        let uv: Vec<u8> = (0..14)
            .map(|i| if i % 8 < 6 { 100 + i } else { 0xFF })
            .collect();
        let padded = Nv12 {
            width: 5,
            height: 3,
            y: &y,
            uv: &uv,
            y_stride: 8,
            uv_stride: 8,
            matrix: Matrix::Bt601,
            full_range: false,
        };
        let queued = QueuedPicture::new(&padded);
        assert_eq!(
            queued.y,
            [16, 17, 18, 19, 20, 24, 25, 26, 27, 28, 32, 33, 34, 35, 36]
        );
        assert_eq!(
            queued.uv,
            [100, 101, 102, 103, 104, 105, 108, 109, 110, 111, 112, 113]
        );
        let (mut want, mut got) = (Vec::new(), Vec::new());
        padded.to_rgb(&mut want, RgbConversion::Float);
        queued.view().to_rgb(&mut got, RgbConversion::Float);
        assert_eq!(got, want);
    }

    #[test]
    fn the_pool_batch_fits_the_room_and_is_at_least_one() {
        // A 5x3 frame queues 15 + 12 NV12 bytes and 45 RGB bytes: 72.
        assert_eq!(pool_batch(8, 0, 5, 3), 1);
        assert_eq!(pool_batch(8, 143, 5, 3), 1);
        assert_eq!(pool_batch(8, 144, 5, 3), 2);
        assert_eq!(pool_batch(8, 1 << 20, 5, 3), 8);
        assert_eq!(pool_batch(1, 1 << 20, 5, 3), 1);
    }

    /// A 2x2 full-range grey picture: `level` in every RGB byte.
    fn grey(level: &[u8; 4]) -> Nv12<'_> {
        Nv12 {
            width: 2,
            height: 2,
            y: level,
            uv: &[128, 128],
            y_stride: 2,
            uv_stride: 2,
            matrix: Matrix::Bt601,
            full_range: true,
        }
    }

    fn grey_sampler(targets: &[u64], batch: usize) -> Sampler<'_> {
        Sampler {
            targets,
            next: 0,
            width: 2,
            height: 2,
            limits: VideoDecodeLimits::default(),
            resize: None,
            conversion: RgbConversion::Float,
            rgb: Vec::new(),
            full: Vec::new(),
            timestamps: Vec::new(),
            room: 0,
            batch,
            sent: Vec::new(),
            appended: 0,
            in_flight: 0,
            results: mpsc::channel(),
            lenient: false,
            indices: Vec::new(),
            dropped: 0,
            failure: None,
        }
    }

    #[test]
    fn a_full_batch_waits_for_one_frame_and_a_batch_of_one_sends_none() {
        let targets = [0, 1];
        let mut two = grey_sampler(&targets, 2);
        two.push(&grey(&[10; 4]), 0.0, 0).unwrap();
        assert_eq!(two.in_flight, 1);
        two.push(&grey(&[20; 4]), 0.0, 1).unwrap();
        assert_eq!((two.in_flight, two.appended), (1, 1));
        let mut one = grey_sampler(&targets, 1);
        one.push(&grey(&[10; 4]), 0.0, 0).unwrap();
        assert!(one.sent.is_empty());
    }

    #[test]
    fn pool_conversions_append_in_the_order_sent() {
        let targets = [0, 0, 1, 2];
        // Unarmed, each conversion is back at once. Hand them back last
        // first, as when the first frame converts slowest.
        let mut sampler = grey_sampler(&targets, 4);
        for (index, level) in [(0, 10), (1, 20), (2, 30)] {
            sampler.push(&grey(&[level; 4]), 0.0, index).unwrap();
        }
        let back: Vec<Converted> = (0..3).map(|_| sampler.results.1.recv().unwrap()).collect();
        for converted in back.into_iter().rev() {
            sampler.results.0.send(converted).unwrap();
        }
        sampler.receive().unwrap();
        sampler.receive().unwrap();
        assert!(sampler.rgb.is_empty());
        sampler.receive().unwrap();
        assert_eq!(sampler.rgb, [&[10; 24][..], &[20; 12], &[30; 12]].concat());
    }

    #[test]
    fn a_pool_conversion_panic_reaches_the_caller_before_earlier_frames() {
        let mut sampler = grey_sampler(&[0, 1], 4);
        for index in 0..2 {
            sampler.push(&grey(&[10; 4]), 0.0, index).unwrap();
        }
        for _ in 0..2 {
            let _ = sampler.results.1.recv().unwrap();
        }
        // Frame 0 is still out when the conversion of frame 1 panics.
        sampler
            .results
            .0
            .send((1, Err(Box::new("conversion failed"))))
            .unwrap();
        let panic =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| sampler.flush())).unwrap_err();
        assert_eq!(panic.downcast_ref::<&str>(), Some(&"conversion failed"));
    }

    #[test]
    fn h264_parameter_sets_come_from_the_avcc_record() {
        let (_, codec, config) = track_of("h264.mp4");
        assert_eq!(codec, VideoCodec::H264);
        let (length_size, sets) = avcc_parameter_sets(&config.unwrap()).unwrap();
        assert_eq!(length_size, 4);
        // Annex B: an SPS (NAL type 7) then a PPS (8), each after a start code.
        assert_eq!(&sets[..4], &START_CODE);
        assert_eq!(sets[4] & 0x1F, 7);
        let pps = sets[4..].windows(4).position(|w| w == START_CODE).unwrap() + 8;
        assert_eq!(sets[pps] & 0x1F, 8);
        assert!(avcc_parameter_sets(&[1, 0, 0, 0, 0xFF, 0xE1, 0, 9]).is_err());
    }

    #[test]
    fn hevc_parameter_sets_come_from_the_hvcc_record() {
        let (_, codec, config) = track_of("hevc.mp4");
        assert_eq!(codec, VideoCodec::Hevc);
        let (length_size, sets) = hvcc_parameter_sets(&config.unwrap()).unwrap();
        assert_eq!(length_size, 4);
        // VPS (32), SPS (33) and PPS (34), each after a start code.
        let types: Vec<u8> = sets
            .windows(5)
            .filter(|w| w[..4] == START_CODE)
            .map(|w| (w[4] >> 1) & 0x3F)
            .collect();
        for t in [32, 33, 34] {
            assert!(types.contains(&t), "NAL type {t} missing from {types:?}");
        }
        assert!(hvcc_parameter_sets(&[0; 22]).is_err());
    }

    #[test]
    fn vp9_colour_is_read_from_the_keyframe_header() {
        let first = |name: &str| {
            let bytes = fixture(name);
            let track = demux(&bytes).unwrap();
            vp9_keyframe_colour(&packet_data(&track, 0)).map(|r| r.unwrap())
        };
        assert_eq!(first("vp9_709.webm"), Some((Matrix::Bt709, false)));
        assert_eq!(first("vp9.webm"), Some((Matrix::Bt601, false)));
        // An inter frame carries no colour config.
        let bytes = fixture("vp9.webm");
        let track = demux(&bytes).unwrap();
        assert_eq!(
            vp9_keyframe_colour(&packet_data(&track, 1)).map(|r| r.is_ok()),
            None
        );
        assert!(vp9_keyframe_colour(&[]).is_none());
        // A keyframe behind another frame in a superframe is read too, so a
        // colour change there is not missed.
        let first = |name: &str, i: usize| packet_data(&demux(&fixture(name)).unwrap(), i);
        let (inter, bt709) = (first("vp9.webm", 1), first("vp9_709.webm", 0));
        let mut superframe = [&inter[..], &bt709].concat();
        let marker = 0b1101_1001; // two frames, 4-byte sizes
        superframe.push(marker);
        for frame in [&inter, &bt709] {
            superframe.extend_from_slice(&u32::try_from(frame.len()).unwrap().to_le_bytes());
        }
        superframe.push(marker);
        let mut colour = Vp9Colour::default();
        colour.note(&first("vp9.webm", 0));
        assert_eq!(colour, Vp9Colour::Declared(Matrix::Bt601, false));
        colour.note(&superframe);
        assert_eq!(colour, Vp9Colour::Changed);
    }

    #[test]
    fn length_prefixed_samples_become_annex_b() {
        let sample = [0, 0, 0, 2, 0x65, 0x88, 0, 0, 0, 1, 0x41];
        let mut out = Vec::new();
        length_prefixed_to_annexb(&sample, 4, &mut out).unwrap();
        assert_eq!(out, [0, 0, 0, 1, 0x65, 0x88, 0, 0, 0, 1, 0x41]);
        // A length running past the sample is an error, not a panic.
        assert!(length_prefixed_to_annexb(&[0, 0, 0, 9, 1], 4, &mut Vec::new()).is_err());
        assert!(length_prefixed_to_annexb(&[0, 0], 4, &mut Vec::new()).is_err());
    }

    #[test]
    fn the_first_packet_carries_the_parameter_sets() {
        let bytes = fixture("h264.mp4");
        let track = demux(&bytes).unwrap();
        let (prefix, length_size) = bitstream_prefix(&track).unwrap();
        let mut buffer = Vec::new();
        let first = to_decoder_input(
            &packet_data(&track, 0),
            &prefix,
            length_size,
            true,
            &mut buffer,
        )
        .unwrap()
        .to_vec();
        assert!(first.starts_with(&prefix));
        let second_packet = packet_data(&track, 1);
        let second =
            to_decoder_input(&second_packet, &prefix, length_size, false, &mut buffer).unwrap();
        assert!(second.starts_with(&START_CODE) && !second.starts_with(&prefix));
        // VP9 needs no rewriting: the packet is passed through untouched.
        let bytes = fixture("vp9.webm");
        let track = demux(&bytes).unwrap();
        let (prefix, length_size) = bitstream_prefix(&track).unwrap();
        let packet = packet_data(&track, 1);
        let input = to_decoder_input(&packet, &prefix, length_size, false, &mut buffer).unwrap();
        assert_eq!(input, &packet[..]);
    }

    /// A source that is not a slice and records every read.
    struct Recording<'a> {
        bytes: &'a [u8],
        reads: std::cell::RefCell<Vec<(u64, usize)>>,
    }

    impl<'a> Recording<'a> {
        fn new(bytes: &'a [u8]) -> Self {
            Self {
                bytes,
                reads: Default::default(),
            }
        }
    }

    impl ByteSource for Recording<'_> {
        fn len(&self) -> u64 {
            self.bytes.len() as u64
        }

        fn read_at(&self, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
            self.reads.borrow_mut().push((offset, buf.len()));
            (&self.bytes).read_at(offset, buf)
        }
    }

    /// The byte range of the top-level box `name` in an MP4.
    fn mp4_box_range(bytes: &[u8], name: &[u8; 4]) -> (u64, u64) {
        let mut pos = 0usize;
        while pos + 8 <= bytes.len() {
            // The fixtures use 32-bit box sizes.
            let size = u64::from(u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()));
            let header = 8;
            assert!(size >= header, "box size {size}");
            if &bytes[pos + 4..pos + 8] == name {
                return (pos as u64 + header, pos as u64 + size);
            }
            pos += size as usize;
        }
        panic!("no {} box", String::from_utf8_lossy(name));
    }

    #[test]
    fn an_mp4_is_probed_without_reading_its_media_data() {
        for name in ["h264.mp4", "hevc.mp4", "av1.mp4"] {
            let bytes = fixture(name);
            let source = Recording::new(&bytes);
            assert_eq!(
                probe_from(&source).unwrap(),
                probe(&bytes).unwrap(),
                "{name}"
            );
            let (start, end) = mp4_box_range(&bytes, b"mdat");
            let reads = source.reads.borrow();
            assert!(!reads.is_empty());
            assert!(
                reads
                    .iter()
                    .all(|&(at, len)| at + len as u64 <= start || at >= end),
                "{name}: read inside mdat {start}..{end}: {reads:?}"
            );
        }
    }

    #[test]
    fn every_container_probes_the_same_from_a_source() {
        for name in [
            "h264.mp4",
            "hevc.mp4",
            "av1.mp4",
            "vp9.webm",
            "vp9_altref.webm",
        ] {
            let bytes = fixture(name);
            assert_eq!(
                probe_from(&Recording::new(&bytes)).unwrap(),
                probe(&bytes).unwrap(),
                "{name}"
            );
        }
    }

    #[test]
    fn a_source_that_fails_is_an_internal_error_and_a_short_one_is_invalid() {
        struct Failing(u64);
        impl ByteSource for Failing {
            fn len(&self) -> u64 {
                self.0
            }
            fn read_at(&self, _: u64, _: &mut [u8]) -> std::io::Result<()> {
                Err(std::io::Error::other("disk on fire"))
            }
        }
        let r = probe_from(&Failing(1000));
        assert!(matches!(r, Err(MmError::Internal { .. })), "{r:?}");
        // A source that claims more bytes than it has.
        struct Short(Vec<u8>);
        impl ByteSource for Short {
            fn len(&self) -> u64 {
                self.0.len() as u64 + 100
            }
            fn read_at(&self, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
                (&self.0[..]).read_at(offset, buf)
            }
        }
        let r = probe_from(&Short(fixture("h264.mp4")));
        assert!(matches!(r, Err(MmError::InvalidInput { .. })), "{r:?}");
        // WebM / Matroska keeps the same meaning, mid-stream too: the source
        // serves the headers and fails in the packets.
        struct FailsAfter(Vec<u8>, u64);
        impl ByteSource for FailsAfter {
            fn len(&self) -> u64 {
                self.0.len() as u64
            }
            fn read_at(&self, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
                if offset + buf.len() as u64 > self.1 {
                    return Err(std::io::Error::other("disk on fire"));
                }
                (&self.0[..]).read_at(offset, buf)
            }
        }
        let webm = fixture("vp9.webm");
        let r = probe_from(&FailsAfter(webm.clone(), webm.len() as u64 / 2));
        assert!(matches!(r, Err(MmError::Internal { .. })), "{r:?}");
        let r = probe_from(&Short(webm.clone()));
        assert!(matches!(r, Err(MmError::InvalidInput { .. })), "{r:?}");
        let r = probe(&webm[..webm.len() / 2]);
        assert!(matches!(r, Err(MmError::InvalidInput { .. })), "{r:?}");
    }

    #[test]
    fn a_source_failure_anywhere_in_a_webm_is_internal() {
        // Wherever the failing read lands (the Cues at the end while opening,
        // an element header the demuxer would take for the end of the file,
        // or a packet), the result is the source's failure, never a shorter
        // clip or a "malformed file".
        struct FailsIn(Vec<u8>, std::ops::Range<u64>);
        impl ByteSource for FailsIn {
            fn len(&self) -> u64 {
                self.0.len() as u64
            }
            fn read_at(&self, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
                let end = offset + buf.len() as u64;
                if offset < self.1.end && end > self.1.start {
                    return Err(std::io::Error::other("disk on fire"));
                }
                (&self.0[..]).read_at(offset, buf)
            }
        }
        // Bytes the demuxer never reads (elements it seeks past) cannot fail
        // a read: those positions give the complete clip, nothing else.
        let bytes = fixture("vp9_altref.webm");
        let full = probe(&bytes).unwrap();
        for at in (0..bytes.len() as u64).step_by(5) {
            match probe_from(&FailsIn(bytes.clone(), at..at + 4)) {
                Err(MmError::Internal { .. }) => {}
                Ok(info) if info == full => {}
                r => panic!("at {at}: {r:?}"),
            }
        }
    }

    #[test]
    fn a_truncated_webm_is_never_a_shorter_video() {
        // The demuxer takes an I/O error on an element header for the end of
        // the file, so a cut there could pass as a shorter clip; a finalized
        // file's Segment size catches it first. Every cut of the file must be
        // an error, not a success with fewer frames.
        for name in ["vp9.webm", "vp8.webm", "vp9_altref.webm"] {
            let bytes = fixture(name);
            for cut in (1..bytes.len()).step_by(3) {
                let r = probe(&bytes[..cut]);
                assert!(
                    matches!(r, Err(MmError::InvalidInput { .. })),
                    "{name} cut at {cut}: {r:?}"
                );
            }
        }
    }

    /// `vp9.webm`, whose segment data starts at 48 with its SeekHead. The
    /// SeekHead's first two Seek entries keep a 4-byte SeekID at 59 and 73
    /// and a 1-byte SeekPosition at 66 and 80; a 98-byte Void follows at 111.
    fn vp9_webm_seek_head() -> Vec<u8> {
        let bytes = fixture("vp9.webm");
        assert_eq!(bytes[48..52], SEEK_HEAD_ID);
        assert_eq!(bytes[111], 0xEC);
        bytes
    }

    const SEEK_HEAD_ID: [u8; 4] = [0x11, 0x4D, 0x9B, 0x74];

    /// Point Seek entry `n` (0 or 1) of [`vp9_webm_seek_head`] at a SeekHead
    /// `position` bytes into the segment data.
    fn seek_to_seek_head(bytes: &mut [u8], n: usize, position: u8) {
        let (id, pos) = [(59, 66), (73, 80)][n];
        bytes[id..id + 4].copy_from_slice(&SEEK_HEAD_ID);
        bytes[pos] = position;
    }

    #[test]
    fn a_seek_head_that_loops_or_points_at_two_seek_heads_is_refused() {
        // matroska-demuxer 0.8.1 follows a SeekHead's reference to another
        // SeekHead with no record of those it has read: a SeekHead that
        // points at itself loops forever, and one that points at two
        // SeekHeads panics.
        let mut cycle = vp9_webm_seek_head();
        seek_to_seek_head(&mut cycle, 0, 0);
        let mut twice = cycle.clone();
        seek_to_seek_head(&mut twice, 1, 0);
        for (what, bytes) in [("a loop", cycle), ("two references", twice)] {
            let r = probe(&bytes);
            assert!(
                matches!(r, Err(MmError::InvalidInput { .. })),
                "{what}: {r:?}"
            );
        }
    }

    #[test]
    fn a_segment_that_starts_with_a_crc_32_element_is_refused() {
        // The demuxer skips such an element by reading it again, forever.
        // Here it replaces the SeekHead's header and runs to the Void.
        let mut bytes = vp9_webm_seek_head();
        bytes[48..50].copy_from_slice(&[0xBF, 0x80 | 61]);
        let r = probe(&bytes);
        assert!(matches!(r, Err(MmError::Unsupported { .. })), "{r:?}");
    }

    #[test]
    fn a_block_timestamp_the_demuxer_cannot_take_the_absolute_value_of_is_refused() {
        // The first SimpleBlock's data starts at 449: track 1, then its
        // 16-bit timestamp, -32768 here (the demuxer calls `abs` on it).
        let mut bytes = fixture("vp9.webm");
        assert_eq!(bytes[447..452], [0xA3, 0xC1, 0x81, 0x00, 0x00]);
        bytes[450..452].copy_from_slice(&i16::MIN.to_be_bytes());
        let r = probe(&bytes);
        assert!(matches!(r, Err(MmError::InvalidInput { .. })), "{r:?}");
    }

    #[test]
    fn a_seek_head_that_points_at_a_second_one_still_opens() {
        // Write a second SeekHead into the Void, holding the first entry
        // (Info, at 209, 161 into the segment), and point the first entry at
        // it (63 into the segment): the chain the format allows.
        let original = vp9_webm_seek_head();
        let mut bytes = original.clone();
        let seek = [
            &[0x4D, 0xBB, 0x8B, 0x53, 0xAB, 0x84][..],
            &[0x15, 0x49, 0xA9, 0x66, 0x53, 0xAC, 0x81, 161],
        ]
        .concat();
        let second = [&SEEK_HEAD_ID[..], &[0x80 | 14], &seek].concat();
        let void = [&[0xEC, 0x80 | 77][..], &[0; 77]].concat();
        bytes[111..209].copy_from_slice(&[second, void].concat());
        seek_to_seek_head(&mut bytes, 0, 63);
        assert_eq!(probe(&bytes).unwrap(), probe(&original).unwrap());
    }

    // -- NVDEC: needs a GPU ------------------------------------------------

    #[test]
    #[ignore = "needs an NVIDIA GPU and driver (NVDEC)"]
    fn a_source_decodes_like_a_slice_and_never_reads_the_whole_file() {
        for name in [
            "h264.mp4",
            "hevc.mp4",
            "av1.mp4",
            "vp9.webm",
            "vp9_altref.webm",
        ] {
            let bytes = fixture(name);
            let limits = VideoDecodeLimits::default();
            let want = decode_sampled(&bytes, 4, &limits).unwrap();
            let source = Recording::new(&bytes);
            let got = decode_sampled_from(&source, 4, &limits).unwrap();
            assert_eq!(got.rgb(), want.rgb(), "{name}");
            assert_eq!(got.timestamps(), want.timestamps(), "{name}");
            let biggest = source.reads.borrow().iter().map(|r| r.1).max().unwrap();
            if name.ends_with(".mp4") {
                assert!(biggest < bytes.len(), "{name}: one read of {biggest} bytes");
            }
        }
    }

    /// Decodes fixture `name` to `num_frames` frames with the default limits.
    type Decode = fn(&str, u64) -> Result<VideoFrames>;

    /// As `decode_sampled` picks the decoder.
    fn auto(name: &str, num_frames: u64) -> Result<VideoFrames> {
        decode_sampled(&fixture(name), num_frames, &VideoDecodeLimits::default())
    }

    fn assert_display_order(decode: Decode, names: &[&str]) {
        for name in names {
            let frames = decode(name, 10).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(frames.frame_count(), 10, "{name}");
            for i in 0..10 {
                assert_frame_color(&frames, i, color(i as u64));
            }
            let ts = frames.timestamps();
            assert!((ts[3] - 0.3).abs() < 0.01, "{name}: {ts:?}");
        }
    }

    fn assert_even_samples(decode: Decode, names: &[&str]) {
        for name in names {
            let frames = decode(name, 4).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(frames.frame_count(), 4);
            for (at, index) in [0, 3, 6, 9].into_iter().enumerate() {
                assert_frame_color(&frames, at, color(index));
                assert!((frames.timestamps()[at] - index as f64 * 0.1).abs() < 0.01);
            }
        }
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU and driver (NVDEC)"]
    fn decodes_every_codec_in_display_order() {
        assert_display_order(
            auto,
            &[
                "h264.mp4",
                "hevc.mp4",
                "vp9.webm",
                "vp9.mp4",
                "av1.mp4",
                "vp9_sar.mp4",
            ],
        );
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU and driver (NVDEC)"]
    fn samples_evenly_and_keeps_their_timestamps() {
        assert_even_samples(auto, &["h264.mp4", "vp9.webm"]);
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU and driver (NVDEC)"]
    fn h264_frame_matches_the_reference_conversion() {
        // h264_quad.rgb is a software decoder's planes for the same clip,
        // converted with the same formula; H.264 decoding is exact, so a pitch,
        // chroma-offset or layout mistake shows up directly.
        let frames =
            decode_sampled(&fixture("h264_quad.mp4"), 1, &VideoDecodeLimits::default()).unwrap();
        let expected = fixture("h264_quad.rgb");
        let got = frames.frame(0).unwrap();
        assert_eq!(got.len(), expected.len());
        let worst = got.iter().zip(&expected).map(|(a, b)| a.abs_diff(*b)).max();
        assert!(worst <= Some(1), "max channel difference {worst:?}");
    }

    fn assert_bt709(decode: Decode, names: &[&str]) {
        // Encoded with the BT.709 matrix and tagged so; read as BT.601 the
        // colour would shift by more than 15 (generate.py checks that). VP9
        // reports its own colour codes, H.264 the H.273 ones.
        for name in names {
            let frames = decode(name, 1).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_frame_color(&frames, 0, [220, 40, 200]);
        }
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU and driver (NVDEC)"]
    fn bt709_tagged_streams_convert_with_bt709() {
        assert_bt709(auto, &["vp9_709.webm", "h264_709.mp4"]);
    }

    fn assert_frames_flagged_invisible_are_shown(decode: Decode) {
        // vp9_invisible.webm is vp9_texture.webm with its third block flagged
        // invisible. FFmpeg's Matroska demuxer does not read that flag, so
        // the engines' loaders return the same ten frames for both clips:
        // vLLM v0.35.0's on OpenCV 5.1.0 (`total_num_frames` 10,
        // `frames_indices` 0 to 9) and torchcodec 0.17.0 (`len` 10), with
        // identical frame bytes.
        let full = decode("vp9_texture.webm", 10).unwrap();
        assert_eq!(
            probe(&fixture("vp9_invisible.webm")).unwrap().frame_count,
            10
        );
        let flagged = decode("vp9_invisible.webm", 10).unwrap();
        for index in 0..10 {
            assert!(
                flagged.frame(index) == full.frame(index),
                "frame {index} differs from the frame of the clip without the flag"
            );
        }
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU and driver (NVDEC)"]
    fn frames_flagged_invisible_are_shown() {
        assert_frames_flagged_invisible_are_shown(auto);
    }

    fn assert_refused_before_allocation(decode: Decode, names: &[&str]) {
        for name in names {
            let r = decode(name, 1);
            assert!(
                matches!(r, Err(MmError::LimitExceeded { .. })),
                "{name}: {r:?}"
            );
        }
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU and driver (NVDEC)"]
    fn frames_larger_than_the_container_are_refused_before_allocation() {
        // A VP9 keyframe claiming 16384x16384 in a 256x256 container, and an
        // AV1 stream of 256x256 whose container claims 128x128.
        assert_refused_before_allocation(auto, &["vp9_huge.webm", "av1_small_container.mp4"]);
    }

    fn assert_player_times(decode: Decode) {
        let frames = decode("vp9_offset.webm", 2).unwrap();
        assert_eq!(frames.source_start(), 5.0);
        assert_eq!(frames.timestamps()[0], 5.0);
        assert!(
            (frames.timestamps()[1] - 5.9).abs() < 0.01,
            "{:?}",
            frames.timestamps()
        );
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU and driver (NVDEC)"]
    fn matroska_timestamps_are_player_times() {
        assert_player_times(auto);
    }

    /// The solid grey of frame `i` in delay.mp4 and cut.mp4.
    fn edit_grey(i: u64) -> [u8; 3] {
        let g = 16 + 2 * i as u8;
        [g, g, g]
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU and driver (NVDEC)"]
    fn an_edit_list_delay_moves_the_frames_later() {
        let frames =
            decode_sampled(&fixture("delay.mp4"), 2, &VideoDecodeLimits::default()).unwrap();
        assert_eq!(frames.source_start(), 1.5);
        assert!((frames.source_duration() - 4.0).abs() < 1e-9);
        assert_eq!(frames.timestamps()[0], 1.5);
        assert!(
            (frames.timestamps()[1] - 5.4).abs() < 1e-9,
            "{:?}",
            frames.timestamps()
        );
        assert_frame_color(&frames, 0, edit_grey(0));
        assert_frame_color(&frames, 1, edit_grey(39));
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU and driver (NVDEC)"]
    fn frames_an_edit_list_cuts_are_decoded_but_not_returned() {
        // The first 15 frames are references for the rest, never shown.
        let frames =
            decode_sampled(&fixture("cut.mp4"), 105, &VideoDecodeLimits::default()).unwrap();
        assert_eq!(frames.frame_count(), 105);
        for (at, t) in frames.timestamps().iter().enumerate() {
            assert!((t - at as f64 * 0.1).abs() < 1e-9, "{at}: {t}");
        }
        assert_frame_color(&frames, 0, edit_grey(15));
        assert_frame_color(&frames, 104, edit_grey(119));
    }

    fn assert_odd_size_matches_the_reference(decode: Decode) {
        let frames = decode("vp9_odd.webm", 1).unwrap();
        assert_eq!((frames.width(), frames.height()), (130, 129));
        let expected = fixture("vp9_odd.rgb");
        let got = frames.frame(0).unwrap();
        assert_eq!(got.len(), expected.len());
        let worst = got.iter().zip(&expected).map(|(a, b)| a.abs_diff(*b)).max();
        assert!(worst <= Some(1), "max channel difference {worst:?}");
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU and driver (NVDEC)"]
    fn odd_sized_frames_match_the_reference_conversion() {
        // 130x129: NVDEC needs an even output size, so the frame is decoded
        // one row taller and cropped; the chroma plane starts after that even
        // row count. Compared with a software decoder's planes.
        assert_odd_size_matches_the_reference(auto);
    }

    fn assert_alt_refs_in_step(decode: Decode) {
        // Frame i of vp9_altref.webm has a grey bar of 20 + 10 i (generate.py)
        // and starts at i / 10 s. Superframes carrying a hidden alt-ref make
        // NVDEC's timestamps slip by one, so every frame is checked against
        // its own timestamp.
        let frames = decode("vp9_altref.webm", 20).unwrap();
        for (i, ts) in frames.timestamps().iter().enumerate() {
            assert!(
                (ts - i as f64 * 0.1).abs() < 0.01,
                "{:?}",
                frames.timestamps()
            );
            let rgb = frames.frame(i).unwrap();
            let bar: Vec<u64> = (0..128)
                .flat_map(|y| (0..32).map(move |x| (y * 128 + x) * 3))
                .map(|at| u64::from(rgb[at]))
                .collect();
            let grey = bar.iter().sum::<u64>() / bar.len() as u64;
            assert!(grey.abs_diff(20 + 10 * i as u64) <= 3, "frame {i}: {grey}");
        }
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU and driver (NVDEC)"]
    fn alt_ref_superframes_keep_frames_and_timestamps_together() {
        assert_alt_refs_in_step(auto);
    }

    // -- the move to the CPU: stub backends, no GPU or libvpx needed ---------

    #[cfg(target_os = "linux")]
    mod fallback {
        use super::*;
        use std::cell::Cell;

        thread_local! {
            /// Runs of the stub GPU and CPU backends on this test's thread.
            static RUNS: Cell<(u32, u32)> = const { Cell::new((0, 0)) };
        }

        fn gpu_ran() {
            RUNS.with(|r| r.set((r.get().0 + 1, r.get().1)));
        }
        fn decoded(_: &Track<'_>, _: &mut Sampler<'_>) -> Result<()> {
            gpu_ran();
            Ok(())
        }
        fn no_gpu(_: &Track<'_>, _: &mut Sampler<'_>) -> Result<()> {
            gpu_ran();
            Err(MmError::unsupported("no NVDEC"))
        }
        fn broken(_: &Track<'_>, _: &mut Sampler<'_>) -> Result<()> {
            gpu_ran();
            Err(MmError::invalid_input("broken bitstream"))
        }
        fn failed(_: &Track<'_>, _: &mut Sampler<'_>) -> Result<()> {
            gpu_ran();
            Err(MmError::internal("cuvidCreateDecoder failed"))
        }
        fn too_big(_: &Track<'_>, _: &mut Sampler<'_>) -> Result<()> {
            gpu_ran();
            Err(MmError::limit_exceeded("frame too large"))
        }
        fn cpu(_: &Track<'_>, _: &mut Sampler<'_>) -> Result<()> {
            RUNS.with(|r| r.set((r.get().0, r.get().1 + 1)));
            Err(MmError::internal("the CPU ran"))
        }
        fn on_decoded(t: &Track<'_>, s: &mut Sampler<'_>) -> Result<()> {
            gpu_then_cpu(t, s, decoded, cpu)
        }
        fn on_no_gpu(t: &Track<'_>, s: &mut Sampler<'_>) -> Result<()> {
            gpu_then_cpu(t, s, no_gpu, cpu)
        }
        fn on_broken(t: &Track<'_>, s: &mut Sampler<'_>) -> Result<()> {
            gpu_then_cpu(t, s, broken, cpu)
        }
        fn on_failed(t: &Track<'_>, s: &mut Sampler<'_>) -> Result<()> {
            gpu_then_cpu(t, s, failed, cpu)
        }
        fn on_too_big(t: &Track<'_>, s: &mut Sampler<'_>) -> Result<()> {
            gpu_then_cpu(t, s, too_big, cpu)
        }

        /// Decode frame 0 of `name` through `backend`: the GPU and CPU runs,
        /// and the error's text.
        fn decode(backend: Backend, name: &str) -> (u32, u32, String) {
            RUNS.with(|r| r.set((0, 0)));
            let bytes = fixture(name);
            let limits = VideoDecodeLimits::default();
            let r = decode_frames_with(&bytes.as_slice(), &[0], None, &limits, backend);
            let (gpu, cpu) = RUNS.with(Cell::get);
            (gpu, cpu, r.err().map(|e| e.to_string()).unwrap_or_default())
        }

        #[test]
        fn a_refused_codec_reaches_no_decoder() {
            let limits = vp8_and_vp9();
            for name in ["h264.mp4", "hevc.mp4", "av1.mp4"] {
                RUNS.with(|r| r.set((0, 0)));
                let bytes = fixture(name);
                let r = decode_frames_with(&bytes.as_slice(), &[0], None, &limits, on_no_gpu);
                assert!(
                    matches!(r, Err(MmError::Unsupported { .. })),
                    "{name}: {r:?}"
                );
                assert_eq!(RUNS.with(Cell::get), (0, 0), "{name}");
                // A video opened under wider limits is still refused by a
                // decode under these, before the decoder they name is asked.
                let video = Video::open(&bytes, &VideoDecodeLimits::default()).unwrap();
                let text = video.decode(&[0], None, &limits).unwrap_err().to_string();
                assert!(text.contains("is not accepted"), "{name}: {text}");
            }
            // An accepted codec goes on to the decoder.
            let (gpu, cpu, _) = {
                RUNS.with(|r| r.set((0, 0)));
                let bytes = fixture("vp9.webm");
                let r = decode_frames_with(&bytes.as_slice(), &[0], None, &limits, on_no_gpu);
                let (gpu, cpu) = RUNS.with(Cell::get);
                (gpu, cpu, r)
            };
            assert_eq!((gpu, cpu), (1, 1));
        }

        #[test]
        fn only_unsupported_vp8_and_vp9_move_to_the_cpu() {
            for name in ["vp8.webm", "vp9.webm", "vp9.mp4"] {
                let (gpu, cpu, err) = decode(on_no_gpu, name);
                assert_eq!((gpu, cpu), (1, 1), "{name}");
                assert!(err.contains("the CPU ran"), "{name}: {err}");
                for (backend, text) in [
                    (on_broken as Backend, "broken bitstream"),
                    (on_failed, "cuvidCreateDecoder failed"),
                    (on_too_big, "frame too large"),
                ] {
                    let (gpu, cpu, err) = decode(backend, name);
                    assert_eq!((gpu, cpu), (1, 0), "{name}");
                    assert!(err.contains(text), "{name}: {err}");
                }
            }
            for name in ["vp9.webm", "h264.mp4"] {
                // The stub keeps no frame, so the decode still fails, but
                // never on the CPU.
                let (gpu, cpu, err) = decode(on_decoded, name);
                assert_eq!((gpu, cpu), (1, 0), "{name}: {err}");
            }
            for name in ["h264.mp4", "hevc.mp4", "av1.mp4"] {
                let (gpu, cpu, err) = decode(on_no_gpu, name);
                assert_eq!((gpu, cpu), (1, 0), "{name}");
                assert!(err.contains("no NVDEC"), "{name}: {err}");
            }
        }
    }

    // -- libvpx: needs libvpx installed (libvpx9 or the like) ----------------

    #[cfg(target_os = "linux")]
    mod libvpx {
        use super::*;
        use crate::image::resize::Filter;

        fn on(backend: Backend, name: &str, num_frames: u64) -> Result<VideoFrames> {
            let bytes = fixture(name);
            let limits = VideoDecodeLimits::default();
            decode_sampled_with(&bytes.as_slice(), num_frames, &limits, backend)
        }

        /// On the CPU, as when NVDEC cannot decode the stream.
        fn cpu(name: &str, num_frames: u64) -> Result<VideoFrames> {
            on(vpx::decode, name, num_frames)
        }

        #[test]
        fn vp8_and_vp9_decode_on_the_cpu() {
            let names = ["vp8.webm", "vp9.webm", "vp9.mp4", "vp9_sar.mp4"];
            assert_display_order(cpu, &names);
            assert_even_samples(cpu, &["vp8.webm", "vp9.webm"]);
            assert_bt709(cpu, &["vp9_709.webm"]);
            assert_odd_size_matches_the_reference(cpu);
            assert_player_times(cpu);
        }

        /// Every frame as torchcodec 0.17.0 decodes it on the CPU (FFmpeg
        /// 6.1.1 of Ubuntu 24.04, x86-64), as `content_hash_bytes`.
        #[test]
        fn swscale_conversion_matches_torchcodec() {
            let cases = [
                ("vp9.webm", 7_761_341_221_841_292_035),
                ("vp9_709.webm", 14_041_672_472_163_398_729),
            ];
            let limits = VideoDecodeLimits::default();
            for (name, hash) in cases {
                let bytes = fixture(name);
                let source = bytes.as_slice();
                let track = demux(&source).unwrap();
                let all: Vec<u64> = (0..track.info().frame_count).collect();
                let frames = decode_demuxed(
                    &track,
                    &all,
                    None,
                    &limits,
                    RgbConversion::Swscale,
                    vpx::decode,
                )
                .unwrap();
                assert_eq!(crate::content_hash_bytes(frames.rgb()), hash, "{name}");
            }
            let bytes = fixture("vp9_odd.webm");
            let odd = Video::open(&bytes.as_slice(), &limits)
                .unwrap()
                .decode_with(&[0], None, &limits, RgbConversion::Swscale);
            assert!(
                matches!(odd, Err(MmError::Unsupported { .. })),
                "odd height"
            );
        }

        #[test]
        fn the_cpu_keeps_hidden_frames_out_of_the_output() {
            assert_alt_refs_in_step(cpu);
        }

        /// The ten frames that vLLM v0.35.0's default loader returns for
        /// vp9_invisible.webm on OpenCV 5.1.0 (opencv-python-headless
        /// 5.1.0.95), and torchcodec 0.17.0 on FFmpeg 6.1.1: the same bytes
        /// from both, as `content_hash_bytes`.
        #[test]
        fn the_cpu_shows_a_frame_flagged_invisible_as_the_engines_do() {
            assert_frames_flagged_invisible_are_shown(cpu);
            let bytes = fixture("vp9_invisible.webm");
            let limits = VideoDecodeLimits::default();
            let video = Video::open(&bytes, &limits).unwrap();
            let all: Vec<u64> = (0..video.info().frame_count).collect();
            let frames = decode_demuxed(
                &video.track,
                &all,
                None,
                &limits,
                RgbConversion::Swscale,
                vpx::decode,
            )
            .unwrap();
            assert_eq!(frames.frame_count(), 10);
            assert_eq!(
                crate::content_hash_bytes(frames.rgb()),
                16_927_509_048_803_465_974
            );
        }

        #[test]
        fn the_cpu_refuses_frames_larger_than_the_container_before_decoding() {
            assert_refused_before_allocation(cpu, &["vp9_huge.webm"]);
        }

        #[test]
        fn vp9_decodes_with_or_without_a_gpu() {
            // Through NVDEC on a GPU host; on one without (CI) through the
            // fallback to libvpx. Either way the frames are libvpx's.
            assert_display_order(auto, &["vp9.webm", "vp9.mp4"]);
            assert_alt_refs_in_step(auto);
            let frames = auto("vp9_texture.webm", 10).unwrap();
            assert!(frames.rgb() == cpu("vp9_texture.webm", 10).unwrap().rgb());
        }

        /// `decode_frames` on a fixture, through whichever decoder applies.
        fn frames_at(name: &str, indices: &[u64], fit: Option<&dyn Fit>) -> Result<VideoFrames> {
            decode_frames(&fixture(name), indices, fit, &VideoDecodeLimits::default())
        }

        /// Every frame of `frames` resized with `resize_rgb`, for comparison.
        fn resized_by_hand(
            frames: &VideoFrames,
            width: u32,
            height: u32,
            filter: Resample,
        ) -> Vec<u8> {
            (0..frames.frame_count())
                .flat_map(|i| {
                    crate::image::resize::resize_rgb(
                        frames.frame(i).unwrap(),
                        frames.height(),
                        frames.width(),
                        height as usize,
                        width as usize,
                        filter,
                    )
                })
                .collect()
        }

        #[test]
        fn the_caller_names_the_frames() {
            // Frame i of vp9.webm is color(i) at i / 10 s; an index may repeat.
            let frames = frames_at("vp9.webm", &[2, 5, 5, 9], None).unwrap();
            assert_eq!(frames.frame_count(), 4);
            for (at, index) in [2, 5, 5, 9].into_iter().enumerate() {
                assert_frame_color(&frames, at, color(index));
                assert!((frames.timestamps()[at] - index as f64 * 0.1).abs() < 0.01);
            }
            assert!(frames.frame(1) == frames.frame(2));
            // Evenly spaced sampling is the same call with linspace indices.
            let sampled = auto("vp9.webm", 4).unwrap();
            let named = frames_at("vp9.webm", &sample_indices(10, 4).unwrap(), None).unwrap();
            assert!(sampled.rgb() == named.rgb());
            assert_eq!(sampled.timestamps(), named.timestamps());
        }

        #[test]
        fn an_open_video_is_demuxed_once() {
            let limits = VideoDecodeLimits::default();
            let webm = fixture("vp9.webm");
            let source = Recording::new(&webm);
            let video = Video::open(&source, &limits).unwrap();
            assert_eq!(video.info(), probe(&webm).unwrap());
            // Opening is one probe's worth of reads, and WebM packets are
            // held once opened: decoding reads nothing more.
            let opened = source.reads.borrow().len();
            let probed = Recording::new(&webm);
            probe_from(&probed).unwrap();
            assert_eq!(opened, probed.reads.borrow().len());
            let named = video.decode(&[2, 5, 5, 9], None, &limits).unwrap();
            let sampled = video.decode_sampled(4, &limits).unwrap();
            assert_eq!(source.reads.borrow().len(), opened);
            let one_shot = frames_at("vp9.webm", &[2, 5, 5, 9], None).unwrap();
            assert!(named.rgb() == one_shot.rgb());
            assert_eq!(named.timestamps(), one_shot.timestamps());
            let one_shot = auto("vp9.webm", 4).unwrap();
            assert!(sampled.rgb() == one_shot.rgb());
            assert_eq!(sampled.timestamps(), one_shot.timestamps());
            // An MP4 keeps its packets in the source: opening reads the index
            // only, each decode reads packets, and nothing outside `mdat`.
            let mp4 = fixture("vp9.mp4");
            let source = Recording::new(&mp4);
            let video = Video::open(&source, &limits).unwrap();
            let (start, end) = mp4_box_range(&mp4, b"mdat");
            let opened = source.reads.borrow().len();
            let frames = video.decode(&[0, 9], None, &limits).unwrap();
            assert_eq!(frames.frame_count(), 2);
            let reads = source.reads.borrow();
            assert!(reads.len() > opened);
            assert!(
                reads[opened..]
                    .iter()
                    .all(|&(at, len)| at >= start && at + len as u64 <= end),
                "decode read outside mdat {start}..{end}: {:?}",
                &reads[opened..]
            );
            // The same checks as the free functions, from the same handle.
            let r = video.decode(&[3, 1], None, &limits);
            assert!(matches!(r, Err(MmError::InvalidInput { .. })), "{r:?}");
            let r = video.decode_sampled(0, &limits);
            assert!(matches!(r, Err(MmError::InvalidInput { .. })), "{r:?}");
            // A video in memory opens the same way. The WebM copy of the clip
            // differs from the MP4 only in its clock: milliseconds.
            let in_memory = Video::open(&webm, &limits).unwrap().info();
            assert_eq!(in_memory.time_base, Rational { num: 1, den: 1000 });
            let same_clock = VideoInfo {
                time_base: video.info().time_base,
                duration_ticks: video.info().duration_ticks,
                packet_span: None,
                ..in_memory
            };
            assert_eq!(same_clock, video.info());
        }

        #[test]
        fn decoded_timestamps_are_the_frame_times() {
            let limits = VideoDecodeLimits::default();
            for name in [
                "vp8.webm",
                "vp9.mp4",
                "vp9_offset.webm",
                "vp9_altref.webm",
                "vp9_invisible.webm",
                "gop_vp9.mp4",
            ] {
                let bytes = fixture(name);
                let source = bytes.as_slice();
                let video = Video::open(&source, &limits).unwrap();
                let times = video.frame_times();
                let all: Vec<u64> = (0..times.len() as u64).collect();
                let frames =
                    decode_indices(&video.track, &all, None, &limits, RgbConversion::Float, {
                        vpx::decode
                    })
                    .unwrap();
                assert_eq!(frames.timestamps(), times, "{name}");
            }
        }

        // -- lenient decodes ------------------------------------------------

        /// A lenient decode of `targets` on the CPU.
        fn lenient(track: &Track<'_>, targets: &[u64]) -> Result<LenientFrames> {
            let limits = VideoDecodeLimits::default();
            let float = RgbConversion::Float;
            decode_demuxed_as(track, targets, None, &limits, float, vpx::decode, true)
        }

        /// The same decode, failing on the first frame that does not decode.
        fn strict(track: &Track<'_>, targets: &[u64]) -> Result<VideoFrames> {
            let limits = VideoDecodeLimits::default();
            decode_demuxed(track, targets, None, &limits, RgbConversion::Float, {
                vpx::decode
            })
        }

        /// That `kept` holds exactly frames `indices` of `whole`, a decode of
        /// every frame of the undamaged clip.
        fn assert_kept(kept: &LenientFrames, whole: &VideoFrames, indices: &[u64], why: &str) {
            assert_eq!(kept.indices, indices, "{why}");
            assert_eq!(kept.frames.frame_count(), indices.len(), "{why}");
            for (at, &index) in indices.iter().enumerate() {
                assert!(
                    kept.frames.frame(at) == whole.frame(index as usize),
                    "{why}: kept frame {at} is not frame {index}"
                );
                assert_eq!(
                    kept.frames.timestamps()[at],
                    whole.timestamps()[index as usize],
                    "{why}"
                );
            }
        }

        #[test]
        fn a_lenient_decode_of_a_sound_video_is_the_strict_decode() {
            for name in ["vp8.webm", "gop_vp8.webm", "gop_vp9.webm", "gop_vp9.mp4"] {
                let bytes = fixture(name);
                let track = demux(&bytes).unwrap();
                let n = track.info().frame_count;
                for targets in [(0..n).collect(), vec![2, 5, 5, n - 1], vec![n - 1]] {
                    let want = strict(&track, &targets).unwrap();
                    let got = lenient(&track, &targets).unwrap();
                    assert!(got.frames.rgb() == want.rgb(), "{name} {targets:?}");
                    assert_eq!(got.frames.timestamps(), want.timestamps(), "{name}");
                    assert_eq!(got.indices, targets, "{name}");
                    assert_eq!(got.dropped, 0, "{name}");
                    assert!(got.first_failure.is_none(), "{name}");
                }
            }
        }

        /// Packet `index` of `track`, held in memory, for a test to damage.
        fn owned<'t>(track: &'t mut Track<'_>, index: usize) -> &'t mut Vec<u8> {
            let data = packet_data(track, index);
            track.packets[index].payload = Payload::Owned(data);
            match &mut track.packets[index].payload {
                Payload::Owned(data) => data,
                Payload::Source { .. } => unreachable!(),
            }
        }

        #[test]
        fn a_packet_that_fails_drops_the_frames_up_to_the_next_key_frame() {
            // Forty frames with a key frame every eight. Packet 11 is cut to
            // its first byte, which is refused before libvpx sees it, or to
            // half its bytes, which libvpx refuses.
            for name in ["gop_vp9.webm", "gop_vp9.mp4", "gop_vp8.webm"] {
                let bytes = fixture(name);
                let source = bytes.as_slice();
                let all: Vec<u64> = (0..40).collect();
                let whole = strict(&demux(&source).unwrap(), &all).unwrap();
                for keep in [1, usize::MAX] {
                    let mut track = demux(&source).unwrap();
                    let data = owned(&mut track, 11);
                    data.truncate(keep.min(data.len() / 2));
                    let why = format!("{name} cut to {} bytes", data.len());

                    let r = strict(&track, &all);
                    assert!(
                        matches!(r, Err(MmError::InvalidInput { .. })),
                        "{why}: {r:?}"
                    );

                    // Frames 11 to 15 are gone; 16 is the next key frame.
                    let got = lenient(&track, &all).unwrap();
                    let kept: Vec<u64> = (0..11).chain(16..40).collect();
                    assert_kept(&got, &whole, &kept, &why);
                    assert_eq!(got.dropped, 5, "{why}");
                    let failure = got.first_failure.as_ref().unwrap();
                    assert!(
                        matches!(failure, MmError::InvalidInput { .. }),
                        "{why}: {failure:?}"
                    );

                    // A frame asked for twice is dropped twice; frames before
                    // the failure in its group are kept.
                    let got = lenient(&track, &[3, 9, 12, 12, 20]).unwrap();
                    assert_kept(&got, &whole, &[3, 9, 20], &why);
                    assert_eq!(got.dropped, 2, "{why}");
                    // A decode that needs no packet of the damaged group never
                    // reads it.
                    let got = lenient(&track, &[7, 20, 39]).unwrap();
                    assert_kept(&got, &whole, &[7, 20, 39], &why);
                    assert_eq!((got.dropped, got.first_failure.is_none()), (0, true));
                    // Nothing kept: the failure itself.
                    let r = lenient(&track, &[11, 13]);
                    assert!(
                        matches!(r, Err(MmError::InvalidInput { .. })),
                        "{why}: {r:?}"
                    );
                }
            }
        }

        #[test]
        fn a_zeroed_packet_keeps_the_frames_vllm_keeps() {
            // The damage vLLM v0.35.0's loader was run on (OpenCV 5.1.0):
            // every byte of sample 11 of gop_vp9.mp4 but the first set to
            // zero. Its `frames_indices` were 0 to 10 and 16 to 39.
            let bytes = fixture("gop_vp9.mp4");
            let source = bytes.as_slice();
            let all: Vec<u64> = (0..40).collect();
            let whole = strict(&demux(&source).unwrap(), &all).unwrap();
            let mut track = demux(&source).unwrap();
            owned(&mut track, 11)[1..].fill(0);
            let got = lenient(&track, &all).unwrap();
            let kept: Vec<u64> = (0..11).chain(16..40).collect();
            assert_kept(&got, &whole, &kept, "sample 11 zeroed");
            assert_eq!(got.dropped, 5);
        }

        #[test]
        fn a_packet_that_does_not_parse_opens_leniently_and_drops_its_frames() {
            // The last byte of packet 11 set to 0xdf: a VP9 superframe index
            // that does not fit the packet. vLLM v0.35.0's loader (OpenCV
            // 5.1.0) returned frames 0 to 10 and 16 to 39 of both files.
            let limits = VideoDecodeLimits {
                backend: VideoBackend::Cpu,
                ..VideoDecodeLimits::default()
            };
            let all: Vec<u64> = (0..40).collect();
            let kept: Vec<u64> = (0..11).chain(16..40).collect();
            for name in ["gop_vp9.mp4", "gop_vp9.webm"] {
                let mut bytes = fixture(name);
                let (whole, end) = {
                    let source = bytes.as_slice();
                    let track = demux(&source).unwrap();
                    // Where packet 11 ends in the file.
                    let end = match &track.packets[11].payload {
                        Payload::Source { offset, len } => *offset as usize + len,
                        Payload::Owned(data) => {
                            let at = bytes.windows(data.len()).position(|w| w == data);
                            at.unwrap() + data.len()
                        }
                    };
                    (strict(&track, &all).unwrap(), end)
                };
                bytes[end - 1] = 0xdf;
                let r = Video::open(&bytes, &limits).map(|video| video.info());
                assert!(
                    matches!(r, Err(MmError::InvalidInput { .. })),
                    "{name}: {r:?}"
                );
                let video = Video::open_lenient(&bytes, &limits).unwrap();
                assert_eq!(video.info().frame_count, 40, "{name}");
                let got = video
                    .decode_lenient(&all, None, &limits, RgbConversion::Float)
                    .unwrap();
                assert_kept(&got, &whole, &kept, name);
                assert_eq!(got.dropped, 5, "{name}");
                // A strict decode that reaches the packet fails, and one of
                // another group of pictures does not.
                let r = video.decode(&all, None, &limits);
                assert!(
                    matches!(r, Err(MmError::InvalidInput { .. })),
                    "{name}: {r:?}"
                );
                let later = video.decode(&[16, 39], None, &limits).unwrap();
                assert!(later.frame(1) == whole.frame(39), "{name}");
            }
        }

        #[test]
        fn a_corrupt_partition_drops_frames_and_does_not_fail_the_decode() {
            // Byte 13 of sample 34 of gop_vp9.mp4 set to 0xff. libvpx reports
            // the corrupt partition with the code of a failed allocation
            // ("Failed to allocate bool decoder 1"), which is the video's
            // data and not the host's memory. vLLM v0.35.0's loader (OpenCV
            // 5.1.0) returned 39 frames of this file, all but frame 34:
            // FFmpeg decodes on from the next packet, on the damage. A frame
            // is kept here only when every packet back to its key frame
            // decoded, so frames 34 to 39 are dropped.
            let bytes = fixture("gop_vp9.mp4");
            let source = bytes.as_slice();
            let all: Vec<u64> = (0..40).collect();
            let whole = strict(&demux(&source).unwrap(), &all).unwrap();
            let mut track = demux(&source).unwrap();
            owned(&mut track, 34)[13] = 0xff;
            let r = strict(&track, &all);
            assert!(matches!(r, Err(MmError::InvalidInput { .. })), "{r:?}");
            let got = lenient(&track, &all).unwrap();
            let kept: Vec<u64> = (0..34).collect();
            assert_kept(&got, &whole, &kept, "sample 34 corrupt");
            assert_eq!(got.dropped, 6);
            let failure = format!("{:?}", got.first_failure);
            assert!(failure.contains("bool decoder"), "{failure}");
        }

        #[test]
        fn a_frame_larger_than_the_container_declares_fails_either_decode() {
            // Two 16x16 frames, then two of 32x32 behind a second key frame,
            // in a container that declares 16x16. No engine's loader returns
            // two frames of it: vLLM's OpenCV reader returns four (the larger
            // ones scaled to 16x16) and torchcodec fails. Scaling is not
            // reproduced, so the frames are not dropped as if they were
            // damaged: the decode fails, lenient or not.
            let bytes = fixture("dynamo/dynamic_resolution_4.mp4");
            let track = demux(&bytes).unwrap();
            let r = strict(&track, &[0, 1, 2, 3]);
            assert!(matches!(r, Err(MmError::LimitExceeded { .. })), "{r:?}");
            let r = lenient(&track, &[0, 1, 2, 3]);
            assert!(matches!(r, Err(MmError::LimitExceeded { .. })), "{r:?}");
            // The frames before the change decode in either mode.
            let got = lenient(&track, &[0, 1]).unwrap();
            assert_eq!((got.frames.width(), got.frames.height()), (16, 16));
            assert_eq!((got.indices, got.dropped), (vec![0, 1], 0));
            assert_eq!(got.frames.timestamps(), [0.0, 0.5]);
            // The public call, on the CPU.
            let limits = VideoDecodeLimits {
                backend: VideoBackend::Cpu,
                ..VideoDecodeLimits::default()
            };
            let video = Video::open(&bytes, &limits).unwrap();
            let r = video.decode_lenient(&[0, 1, 2, 3], None, &limits, RgbConversion::Float);
            assert!(matches!(r, Err(MmError::LimitExceeded { .. })), "{r:?}");
            // The checks made before decoding are the strict decode's.
            for indices in [&[][..], &[3, 1], &[4]] {
                let r = video.decode_lenient(indices, None, &limits, RgbConversion::Float);
                assert!(matches!(r, Err(MmError::InvalidInput { .. })), "{r:?}");
            }
            let tight = VideoDecodeLimits {
                max_output_bytes: 16 * 16 * 3,
                ..limits
            };
            let r = video.decode_lenient(&[0, 1], None, &tight, RgbConversion::Float);
            assert!(matches!(r, Err(MmError::LimitExceeded { .. })), "{r:?}");
        }

        #[test]
        fn a_frame_smaller_than_the_container_declares_fails_either_decode() {
            // Two 32x32 frames, two of 16x16 and two of 32x32, each pair
            // behind its own key frame, in a container that declares 32x32.
            // vLLM's OpenCV reader returns six 32x32 frames (the smaller ones
            // scaled up) and torchcodec fails. Scaling is not reproduced, and
            // the smaller frames are not dropped as if they were damaged: a
            // decode that reaches them fails, lenient or not.
            let bytes = fixture("vp9_size_change.webm");
            let track = demux(&bytes).unwrap();
            assert_eq!(track.info().frame_count, 6);
            for targets in [&[0, 1, 2, 3, 4, 5][..], &[2], &[1, 3]] {
                let r = strict(&track, targets);
                assert!(
                    matches!(r, Err(MmError::Unsupported { .. })),
                    "{targets:?}: {r:?}"
                );
                let r = lenient(&track, targets);
                assert!(
                    matches!(r, Err(MmError::Unsupported { .. })),
                    "{targets:?}: {r:?}"
                );
            }
            // The frames of the declared size decode when the decode does not
            // pass a frame of another size: each pair starts at a key frame.
            for targets in [&[0, 1][..], &[4, 5]] {
                let got = lenient(&track, targets).unwrap();
                assert_eq!((got.indices.as_slice(), got.dropped), (targets, 0));
                assert_eq!((got.frames.width(), got.frames.height()), (32, 32));
                let want = strict(&track, targets).unwrap();
                assert!(got.frames.rgb() == want.rgb(), "{targets:?}");
            }
        }

        #[test]
        fn a_source_failure_fails_a_lenient_decode() {
            // Not the video's fault: no frames are returned for it.
            struct FailsWhenArmed<'a>(&'a [u8], std::cell::Cell<bool>);
            impl ByteSource for FailsWhenArmed<'_> {
                fn len(&self) -> u64 {
                    self.0.len() as u64
                }
                fn read_at(&self, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
                    if self.1.get() && offset > 3000 {
                        return Err(std::io::Error::other("disk on fire"));
                    }
                    self.0.read_at(offset, buf)
                }
            }
            let bytes = fixture("gop_vp9.mp4");
            let source = FailsWhenArmed(&bytes, std::cell::Cell::new(false));
            let track = demux(&source).unwrap();
            source.1.set(true);
            let r = lenient(&track, &(0..40).collect::<Vec<_>>());
            assert!(matches!(r, Err(MmError::Internal { .. })), "{r:?}");
        }

        /// `bytes` (`ftyp`, `free`, `mdat`, `moov`) with the `moov` box moved
        /// before the media data, where `-movflags faststart` puts it.
        fn moov_first(bytes: &[u8]) -> Vec<u8> {
            let (mdat, _) = mp4_box_range(bytes, b"mdat");
            let (moov, end) = mp4_box_range(bytes, b"moov");
            let (mdat, moov, end) = (mdat as usize - 8, moov as usize - 8, end as usize);
            assert!(mdat < moov && end == bytes.len());
            let mut out = [&bytes[..mdat], &bytes[moov..], &bytes[mdat..moov]].concat();
            // One chunk: its offset moves by the size of the `moov` box.
            let stco = out.windows(4).position(|w| w == b"stco").unwrap();
            assert_eq!(out[stco + 8..stco + 12], 1u32.to_be_bytes());
            let offset = u32::from_be_bytes(out[stco + 12..stco + 16].try_into().unwrap());
            let moved = offset + (end - moov) as u32;
            out[stco + 12..stco + 16].copy_from_slice(&moved.to_be_bytes());
            out
        }

        #[test]
        fn an_mp4_cut_short_is_the_frames_that_arrived() {
            let limits = VideoDecodeLimits {
                backend: VideoBackend::Cpu,
                ..VideoDecodeLimits::default()
            };
            let float = RgbConversion::Float;
            let all: Vec<u64> = (0..40).collect();
            let full = moov_first(&fixture("gop_vp9.mp4"));
            let whole = Video::open(&full, &limits).unwrap();
            let frames = whole.decode(&all, None, &limits).unwrap();
            assert!(frames.rgb() == cpu("gop_vp9.mp4", 40).unwrap().rgb());
            let (media, _) = mp4_box_range(&full, b"mdat");
            // Whole, it opens the same either way.
            let lenient = Video::open_lenient(&full, &limits).unwrap();
            assert_eq!(lenient.info(), whole.info());
            // The samples of the whole file that end at or before `cut`.
            let arrived_before = |cut: usize| {
                (whole.track.packets.iter())
                    .take_while(|p| match p.payload {
                        Payload::Source { offset, len } => offset + len as u64 <= cut as u64,
                        Payload::Owned(_) => unreachable!(),
                    })
                    .count() as u64
            };

            // Cut in the media data: the index is whole, and the video is the
            // samples that arrived. vLLM v0.35.0's loader, run on these three
            // cuts with OpenCV 5.1.0, returned 40, 37 and 25 frames: for the
            // first and the last it also decoded the sample that is cut, with
            // damaged pixels.
            for (cut, arrived) in [
                (full.len() - 1, 39),
                (full.len() - 100, 37),
                (full.len() - 2000, 24),
            ] {
                assert_eq!(arrived_before(cut), arrived, "{cut}");
                let short = &full[..cut];
                let r = Video::open(&short, &limits).map(drop);
                assert!(
                    matches!(r, Err(MmError::InvalidInput { .. })),
                    "{cut}: {r:?}"
                );
                let video = Video::open_lenient(&short, &limits).unwrap();
                let info = video.info();
                assert_eq!(info.frame_count, arrived, "{cut}");
                // 10 frames a second: it ends with its last frame.
                assert_eq!(info.duration, arrived as f64 / 10.0, "{cut}");
                assert_eq!(info.frame_rate, whole.info().frame_rate, "{cut}");
                let times = whole.frame_times();
                assert_eq!(video.frame_times(), times[..arrived as usize], "{cut}");
                // Every frame of it decodes, in either mode.
                let kept: Vec<u64> = (0..arrived).collect();
                let got = video.decode_lenient(&kept, None, &limits, float).unwrap();
                assert_kept(&got, &frames, &kept, &format!("cut at {cut}"));
                assert_eq!(got.dropped, 0, "{cut}");
                assert!(got.first_failure.is_none(), "{cut}");
                let strict = video.decode(&kept, None, &limits).unwrap();
                assert!(strict.rgb() == got.frames.rgb(), "{cut}");
                // The frames past the cut are not frames of it.
                for decoded in [
                    video.decode(&[arrived], None, &limits).map(drop),
                    (video.decode_lenient(&[arrived], None, &limits, float)).map(drop),
                ] {
                    assert!(
                        matches!(decoded, Err(MmError::InvalidInput { .. })),
                        "{cut}: {decoded:?}"
                    );
                }
            }
            // No sample arrived, the index is cut, or the index follows media
            // data that is cut: there is no video to open.
            let original = fixture("gop_vp9.mp4");
            for short in [
                &full[..media as usize],
                &full[..media as usize - 100],
                &original[..5000],
            ] {
                let r = Video::open_lenient(&short, &limits).map(drop);
                assert!(matches!(r, Err(MmError::InvalidInput { .. })), "{r:?}");
            }
        }

        #[test]
        fn frame_indices_are_checked_before_decoding() {
            let many = vec![0u64; MAX_PACKETS + 1];
            for indices in [&[][..], &[3, 1], &[10], &[0, 10], &many] {
                let r = frames_at("vp9.webm", indices, None);
                assert!(
                    matches!(r, Err(MmError::InvalidInput { .. })),
                    "{} indices: {r:?}",
                    indices.len()
                );
            }
        }

        #[test]
        fn frames_are_resized_as_resize_rgb_would() {
            // The decoder's per-frame resize must give the bytes a caller would
            // get resizing the full frames afterwards, for both kernels, down
            // and up, and from an odd source size.
            let cases = [
                ("vp9.webm", 100, 60, Resample::Pil(Filter::Bicubic)),
                ("vp9.webm", 100, 60, Resample::AtenU8),
                ("vp9.webm", 300, 300, Resample::AtenU8),
                ("vp9_odd.webm", 64, 64, Resample::AtenU8),
                ("vp8.webm", 128, 128, Resample::Pil(Filter::Bicubic)),
            ];
            for (name, width, height, filter) in cases {
                let n = probe(&fixture(name)).unwrap().frame_count;
                let indices: Vec<u64> = (0..n).collect();
                let full = frames_at(name, &indices, None).unwrap();
                let resize = FrameResize {
                    width,
                    height,
                    filter,
                };
                let got = frames_at(name, &indices, Some(&resize)).unwrap();
                assert_eq!(
                    (got.width(), got.height()),
                    (width as usize, height as usize),
                    "{name}"
                );
                assert!(
                    got.rgb() == resized_by_hand(&full, width, height, filter),
                    "{name} {width}x{height} {filter:?}: resized frames differ"
                );
                assert_eq!(got.timestamps(), full.timestamps(), "{name}");
            }
        }

        #[test]
        fn fit_is_asked_once_with_the_clip_and_frame_count() {
            // A caller's own rule: half the source size, told how many frames.
            struct Half(std::cell::Cell<Option<(usize, u32, u32)>>);
            impl Fit for Half {
                fn fit(&self, n: usize, w: u32, h: u32) -> Result<(u32, u32)> {
                    assert!(self.0.get().is_none(), "fit asked twice");
                    self.0.set(Some((n, w, h)));
                    Ok((w / 2, h / 2))
                }
                fn filter(&self) -> Resample {
                    Resample::AtenU8
                }
            }
            let half = Half(std::cell::Cell::new(None));
            let frames = frames_at("vp9.webm", &[0, 4, 9], Some(&half)).unwrap();
            assert_eq!(half.0.get(), Some((3, 256, 256)));
            assert_eq!((frames.width(), frames.height()), (128, 128));
            assert_frame_color(&frames, 1, color(4));
        }

        #[test]
        fn matroska_files_are_bounded_before_they_are_opened_but_mp4_is_not() {
            // 64 bytes: less than the 843-byte fixture.
            let tight = VideoDecodeLimits {
                max_input_bytes: 64,
                ..VideoDecodeLimits::default()
            };
            let webm = fixture("vp9.webm");
            let r = decode_frames_with(&webm.as_slice(), &[0], None, &tight, vpx::decode);
            assert!(matches!(r, Err(MmError::LimitExceeded { .. })), "{r:?}");
            // Refused before the demuxer opens the file, so before it can
            // allocate a block: a source over the default cap is read only
            // for its container header. The fixture's bytes stand in for the
            // start of a long file.
            struct Claims<'a> {
                bytes: &'a [u8],
                len: u64,
                reads: std::cell::RefCell<Vec<(u64, usize)>>,
            }
            impl ByteSource for Claims<'_> {
                fn len(&self) -> u64 {
                    self.len
                }
                fn read_at(&self, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
                    self.reads.borrow_mut().push((offset, buf.len()));
                    self.bytes.read_at(offset, buf)
                }
            }
            let long = Claims {
                bytes: &webm,
                len: VideoDecodeLimits::default().max_input_bytes as u64 + 1,
                reads: Default::default(),
            };
            let r = probe_from(&long);
            assert!(matches!(r, Err(MmError::LimitExceeded { .. })), "{r:?}");
            assert_eq!(*long.reads.borrow(), [(0, 8)]);
            // The cap is inclusive: a file of exactly the cap opens.
            let exact = |max_input_bytes: usize| {
                let limits = VideoDecodeLimits {
                    max_input_bytes,
                    ..VideoDecodeLimits::default()
                };
                Video::open(&webm, &limits).map(|v| v.info().frame_count)
            };
            assert_eq!(exact(webm.len()).unwrap(), 10);
            let r = exact(webm.len() - 1);
            assert!(matches!(r, Err(MmError::LimitExceeded { .. })), "{r:?}");
            // The same limit does not touch an MP4, whose packets stay in the
            // source (it may still fail for want of a GPU, differently).
            let r = decode_frames(&fixture("h264.mp4"), &[0], None, &tight);
            assert!(!matches!(r, Err(MmError::LimitExceeded { .. })), "{r:?}");
            // `probe` applies the default, which this file is far under.
            assert_eq!(probe(&webm).unwrap().frame_count, 10);
        }

        #[test]
        fn resize_targets_and_output_are_bounded() {
            let bicubic = Resample::Pil(Filter::Bicubic);
            let at = |w, h, limits: &VideoDecodeLimits| {
                let resize = FrameResize {
                    width: w,
                    height: h,
                    filter: bicubic,
                };
                decode_frames(&fixture("vp9.webm"), &[0, 9], Some(&resize), limits)
            };
            let limits = VideoDecodeLimits::default();
            let r = at(0, 64, &limits);
            assert!(matches!(r, Err(MmError::InvalidInput { .. })), "{r:?}");
            let r = at(limits.max_width + 1, 64, &limits);
            assert!(matches!(r, Err(MmError::LimitExceeded { .. })), "{r:?}");
            // The output limit applies to the resized frames: two 2x2 frames
            // fit in 24 bytes where two full frames would not.
            let tight = VideoDecodeLimits {
                max_output_bytes: 2 * 2 * 2 * 3,
                ..limits
            };
            assert_eq!(at(2, 2, &tight).unwrap().frame_count(), 2);
            let r = decode_frames(&fixture("vp9.webm"), &[0, 9], None, &tight);
            assert!(matches!(r, Err(MmError::LimitExceeded { .. })), "{r:?}");
        }

        #[test]
        fn qwen3_vl_and_cosmos3_size_frames_as_hf_does() {
            // Cosmos3-Nano's video_preprocessor_config.json (Qwen3VLVideoProcessor,
            // patch 16, merge 2, temporal 2, 4,096..25,165,824 pixels per clip).
            let nano: crate::models::qwen_vl::Qwen3VlVideo = serde_json::from_str(
                r#"{"size": {"longest_edge": 25165824, "shortest_edge": 4096},
                    "patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
                    "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
                    "processor_class": "Qwen3VLProcessor",
                    "video_processor_type": "Qwen3VLVideoProcessor"}"#,
            )
            .unwrap();
            // Ten 256x256 frames under a 163,840-pixel clip budget: HF's
            // smart_resize scales by sqrt(655,360 / 163,840) = 2 and floors to
            // the 32-pixel factor, so 128x128.
            let fit = crate::models::qwen_vl::Qwen3VlVideoFit {
                video: &nano,
                budget: crate::video::VideoPixelBudget {
                    total_pixels: Some(10 * 128 * 128),
                    max_pixels_per_frame: None,
                },
            };
            let indices: Vec<u64> = (0..10).collect();
            let frames = frames_at("vp9.webm", &indices, Some(&fit)).unwrap();
            assert_eq!((frames.width(), frames.height()), (128, 128));
            let full = frames_at("vp9.webm", &indices, None).unwrap();
            assert!(frames.rgb() == resized_by_hand(&full, 128, 128, Resample::AtenU8));
            // An odd count rounds to the temporal patch (9 frames count as 10
            // against the budget) and a repeated index counts as a frame, as
            // HF sees the sampled frames; the scale still comes out at 2.
            let nine = frames_at("vp9.webm", &indices[..9], Some(&fit)).unwrap();
            assert_eq!((nine.width(), nine.height()), (128, 128));
            let repeated =
                frames_at("vp9.webm", &[0, 0, 5, 5, 9, 9, 9, 9, 9, 9], Some(&fit)).unwrap();
            assert_eq!((repeated.width(), repeated.height()), (128, 128));
            assert!(repeated.frame(0) == frames.frame(0) && repeated.frame(9) == frames.frame(9));
            // Without a budget the clip is far under the model's maximum, so
            // 256 (a multiple of 32) stays.
            let fit = crate::models::qwen_vl::Qwen3VlVideoFit {
                video: &nano,
                budget: crate::video::VideoPixelBudget::default(),
            };
            let frames = frames_at("vp9.webm", &indices, Some(&fit)).unwrap();
            assert_eq!((frames.width(), frames.height()), (256, 256));
            assert!(frames.rgb() == full.rgb());
        }

        #[test]
        fn vp8_decodes_where_nvdec_cannot() {
            // NVDEC is not used for VP8, so this falls back with or without a GPU.
            let frames = auto("vp8.webm", 10).unwrap();
            assert!(frames.rgb() == cpu("vp8.webm", 10).unwrap().rgb());
        }

        #[test]
        fn corrupt_vp8_and_vp9_are_errors_not_crashes() {
            // libvpx runs in this process: damaged frames must come back as an
            // error or as frames, never as a crash. The packets are damaged
            // past their first bytes, so most damage lands in frame data.
            for name in ["vp8.webm", "vp9.webm", "vp9_altref.webm", "vp9_odd.webm"] {
                let bytes = fixture(name);
                let info = probe(&bytes).unwrap();
                let targets: Vec<u64> = (0..info.frame_count).collect();
                for seed in 0..64u64 {
                    let mut track = demux(&bytes).unwrap();
                    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
                    for _ in 0..8 {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        let i = (state as usize) % track.packets.len();
                        if let Payload::Owned(data) = &mut track.packets[i].payload
                            && data.len() > 8
                        {
                            let at = 8 + (state >> 16) as usize % (data.len() - 8);
                            data[at] ^= (state >> 40) as u8 | 1;
                        }
                    }
                    let mut sampler = Sampler {
                        targets: &targets,
                        next: 0,
                        width: info.width,
                        height: info.height,
                        limits: VideoDecodeLimits::default(),
                        resize: None,
                        conversion: RgbConversion::Float,
                        rgb: Vec::new(),
                        full: Vec::new(),
                        timestamps: Vec::new(),
                        room: 0,
                        batch: 1,
                        sent: Vec::new(),
                        appended: 0,
                        in_flight: 0,
                        results: std::sync::mpsc::channel(),
                        // Half the decodes go on after a failure.
                        lenient: seed % 2 == 1,
                        indices: Vec::new(),
                        dropped: 0,
                        failure: None,
                    };
                    let _ = vpx::decode(&track, &mut sampler);
                }
            }
        }

        #[test]
        fn the_host_chooses_the_decoder() {
            let on = |backend| VideoDecodeLimits {
                backend,
                ..VideoDecodeLimits::default()
            };
            // CPU only: libvpx's frames for VP8 and VP9, by every entry point.
            let limits = on(VideoBackend::Cpu);
            for name in ["vp8.webm", "vp9.webm", "vp9.mp4"] {
                let bytes = fixture(name);
                let want = cpu(name, 10).unwrap();
                let sampled = decode_sampled(&bytes, 10, &limits).unwrap();
                assert!(sampled.rgb() == want.rgb(), "{name}");
                let all: Vec<u64> = (0..10).collect();
                let named = decode_frames(&bytes, &all, None, &limits).unwrap();
                assert!(named.rgb() == want.rgb(), "{name}");
                let video = Video::open(&bytes, &limits).unwrap();
                let opened = video.decode(&all, None, &limits).unwrap();
                assert!(opened.rgb() == want.rgb(), "{name}");
                let opened = video.decode_sampled(10, &limits).unwrap();
                assert!(opened.rgb() == want.rgb(), "{name}");
            }
            // Nothing else decodes there, with or without a GPU.
            for name in ["h264.mp4", "hevc.mp4", "av1.mp4"] {
                let r = decode_sampled(&fixture(name), 1, &limits);
                assert!(
                    matches!(r, Err(MmError::Unsupported { .. })),
                    "{name}: {r:?}"
                );
                let text = r.unwrap_err().to_string();
                assert!(text.contains("not decoded on the CPU"), "{name}: {text}");
            }
            // Hardware only: VP8, which NVDEC is not used for, is not moved
            // to the CPU.
            let r = decode_sampled(&fixture("vp8.webm"), 1, &on(VideoBackend::Hardware));
            assert!(matches!(r, Err(MmError::Unsupported { .. })), "{r:?}");
            assert!(r.unwrap_err().to_string().contains("NVDEC"));
        }

        #[test]
        #[ignore = "needs an NVIDIA GPU and driver (NVDEC)"]
        fn hardware_only_decodes_on_nvdec() {
            let limits = VideoDecodeLimits {
                backend: VideoBackend::Hardware,
                ..VideoDecodeLimits::default()
            };
            for name in ["h264.mp4", "hevc.mp4", "av1.mp4", "vp9.webm"] {
                let bytes = fixture(name);
                let hardware = decode_sampled(&bytes, 10, &limits).unwrap();
                let nvdec = on(nvdec::decode, name, 10).unwrap();
                assert!(hardware.rgb() == nvdec.rgb(), "{name}");
            }
        }

        #[test]
        fn other_codecs_are_not_decoded_on_the_cpu() {
            let r = cpu("h264.mp4", 1);
            assert!(matches!(r, Err(MmError::Unsupported { .. })), "{r:?}");
        }

        #[test]
        #[ignore = "needs an NVIDIA GPU and driver (NVDEC)"]
        fn nvdec_and_the_cpu_decode_vp9_identically() {
            // VP9 decoding is exact, and both decoders share the YUV-to-RGB step.
            for name in [
                "vp9.webm",
                "vp9_texture.webm",
                "vp9_altref.webm",
                "vp9_odd.webm",
                "vp9_709.webm",
            ] {
                let n = probe(&fixture(name)).unwrap().frame_count;
                let gpu = on(nvdec::decode, name, n).unwrap();
                let cpu = cpu(name, n).unwrap();
                assert!(gpu.rgb() == cpu.rgb(), "{name}: frames differ");
                assert_eq!(gpu.timestamps(), cpu.timestamps(), "{name}");
            }
        }
    }

    #[test]
    fn frame_sizes_are_read_from_vp8_and_vp9_headers() {
        let packet = |name: &str, i: usize| packet_data(&demux(&fixture(name)).unwrap(), i);
        let size = |p: &[u8]| vp9_frame_size(p).unwrap();
        assert_eq!(size(&packet("vp9.webm", 0)), Some((256, 256)));
        assert_eq!(size(&packet("vp9_huge.webm", 0)), Some((16384, 16384)));
        // An inter frame takes a reference's size.
        assert_eq!(size(&packet("vp9.webm", 1)), None);
        assert!(vp9_frame_size(&[]).is_err());
        assert_eq!(vp8_keyframe_size(&packet("vp8.webm", 0)), Some((256, 256)));
        assert_eq!(vp8_keyframe_size(&packet("vp8.webm", 1)), None);
    }

    #[test]
    fn hidden_vp8_frames_do_not_count_as_displayed() {
        let bytes = fixture("vp8.webm");
        let track = demux(&bytes).unwrap();
        assert!(track.packets.iter().all(|p| p.displays));
        let mut hidden = packet_data(&track, 1);
        hidden[0] &= !0x10; // show_frame
        assert!(!vp8_packet_displays(&hidden));
        assert!(vp8_packet_displays(&[]));
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU and driver (NVDEC)"]
    fn odd_sized_av1_is_refused() {
        // NVDEC would scale it to an even size rather than crop it.
        let r = decode_sampled(&fixture("av1_odd.mp4"), 1, &VideoDecodeLimits::default());
        assert!(matches!(r, Err(MmError::Unsupported { .. })), "{r:?}");
    }

    // -- Keyframe seeking: the same frames as decoding everything ------------

    #[cfg(target_os = "linux")]
    mod seeking {
        use super::*;

        /// Every frame on its own, and sets of frames, decode to the same bytes
        /// and times with seeking as in one decode of the whole stream.
        fn assert_seeking_changes_nothing(backend: Backend, name: &str) {
            let bytes = fixture(name);
            let limits = VideoDecodeLimits::default();
            let n = probe(&bytes).unwrap().frame_count;
            let decode = |indices: &[u64], seek: bool| {
                seek::DISABLED.set(!seek);
                let frames = decode_frames_with(&bytes.as_slice(), indices, None, &limits, backend);
                seek::DISABLED.set(false);
                frames.unwrap_or_else(|e| panic!("{name} {indices:?}: {e}"))
            };
            let all: Vec<u64> = (0..n).collect();
            let whole = decode(&all, false);
            // Checked against the source too, not only against the whole
            // decode: frame i of a gop_* clip has grey level `16 + 5 i` in
            // its left 32 columns (see generate.py).
            if name.starts_with("gop_") {
                for i in 0..n {
                    let grey = band_grey(whole.frame(i as usize).unwrap(), whole.width());
                    assert!(
                        grey.abs_diff(16 + 5 * i) <= 6,
                        "{name} frame {i}: grey {grey}"
                    );
                }
            }
            let mut sets: Vec<Vec<u64>> = (0..n).map(|i| vec![i]).collect();
            sets.extend([
                sample_indices(n, 4).unwrap(),
                sample_indices(n, n.min(16)).unwrap(),
                vec![0, n - 1],
                vec![n / 2, n / 2, n - 1],
                all.clone(),
            ]);
            for set in sets {
                let frames = decode(&set, true);
                for (k, &i) in set.iter().enumerate() {
                    assert!(
                        frames.frame(k) == whole.frame(i as usize),
                        "{name}: frame {i} differs when decoding {set:?}"
                    );
                    assert_eq!(
                        frames.timestamps()[k],
                        whole.timestamps()[i as usize],
                        "{name}: frame {i} time, decoding {set:?}"
                    );
                }
            }
        }

        /// The mean of the left 32 columns of an RGB frame `width` wide.
        fn band_grey(frame: &[u8], width: usize) -> u64 {
            let rows = frame.chunks(width * 3);
            let count = rows.len() as u64 * 32 * 3;
            let sum: u64 = rows
                .flat_map(|row| &row[..32 * 3])
                .map(|&v| u64::from(v))
                .sum();
            sum / count
        }

        #[test]
        #[ignore = "needs an NVIDIA GPU and driver (NVDEC)"]
        fn nvdec_frames_are_the_same_with_seeking() {
            let _gop_clips = nvdec::GOP_CLIPS
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for name in [
                "gop_h264.mp4",
                "gop_frag.mp4",
                "gop_h264_open.mp4",
                "gop_hevc.mp4",
                "gop_hev1.mp4",
                "gop_vp9.webm",
                "gop_av1.mp4",
                "h264.mp4",
                "hevc.mp4",
                "av1.mp4",
                "cut.mp4",
                "delay.mp4",
                "vp9_altref.webm",
                "vp9_invisible.webm",
            ] {
                assert_seeking_changes_nothing(nvdec::decode, name);
            }
        }

        #[test]
        #[ignore = "needs an NVIDIA GPU and driver (NVDEC)"]
        fn a_stream_that_starts_at_a_cra_picture_leaves_out_its_rasl_pictures() {
            // gop_hevc.mp4 from its CRA picture at frame 24, as a cut or a
            // segment would start: the two RASL pictures after it reference
            // frames that are gone. Shown, they cannot be decoded; hidden (as
            // an edit list from the CRA picture hides them), every frame is
            // the one a decode of the whole clip gives, with seeking or not.
            let bytes = fixture("gop_hevc.mp4");
            let slice = bytes.as_slice();
            let limits = VideoDecodeLimits::default();
            let full = demux(&slice).unwrap();
            let cra = (0..full.packets.len())
                .filter(|&i| full.packets[i].sync)
                .nth(3)
                .unwrap();
            let decode = |track: &Track<'_>, targets: &[u64]| {
                decode_demuxed(
                    track,
                    targets,
                    None,
                    &limits,
                    RgbConversion::Float,
                    nvdec::decode,
                )
            };
            let all: Vec<u64> = (0..full.info().frame_count).collect();
            let whole = decode(&full, &all).unwrap();
            let originals = seek::Order::new(&full).shown[cra..].to_vec();
            for hidden in [false, true] {
                let mut track = demux(&slice).unwrap();
                track.packets.drain(..cra);
                if hidden {
                    track.packets[1].shown = false;
                    track.packets[2].shown = false;
                }
                let order = seek::Order::new(&track);
                for seek in [false, true] {
                    seek::DISABLED.set(!seek);
                    for k in 0..track.info().frame_count {
                        let packet = (0..track.packets.len())
                            .find(|&i| order.shown[i] == Some(k))
                            .unwrap();
                        let r = decode(&track, &[k]);
                        if packet == 1 || packet == 2 {
                            assert!(r.is_err(), "RASL picture {k} decoded");
                            continue;
                        }
                        let frames = r.unwrap_or_else(|e| panic!("frame {k}: {e}"));
                        let original = originals[packet].unwrap() as usize;
                        assert!(
                            frames.frame(0) == whole.frame(original),
                            "frame {k} (hidden {hidden}, seek {seek}) is not frame {original}"
                        );
                        assert_eq!(frames.timestamps()[0], whole.timestamps()[original]);
                    }
                    seek::DISABLED.set(false);
                }
            }
        }

        /// [`vpx::decode`] split at every key frame, one decoder per part. The
        /// parts run inline: the pool is armed only in `tests/armed_pool.rs`.
        fn vpx_in_parts(track: &Track<'_>, sampler: &mut Sampler<'_>) -> Result<()> {
            let colour = match track.codec {
                VideoCodec::Vp9 => track.vp9_colour.get()?.unwrap_or((Matrix::Bt601, false)),
                _ => (Matrix::Bt601, false),
            };
            let order = seek::Order::new(track);
            let runs = seek::plan(track, &order, sampler.targets)?;
            let parts = seek::split_at_keys(track, &runs);
            vpx::decode_parts(track, sampler, &order, &parts, colour)
        }

        #[test]
        fn cpu_frames_are_the_same_decoded_in_parts() {
            let limits = VideoDecodeLimits::default();
            for name in [
                "gop_vp8.webm",
                "gop_vp9.webm",
                "gop_vp9.mp4",
                "vp9_altref.webm",
                "vp9_invisible.webm",
            ] {
                let bytes = fixture(name);
                let track = demux(&bytes).unwrap();
                let whole = [seek::Run {
                    start: 0,
                    end: track.packets.len(),
                    parameter_sets: Vec::new(),
                }];
                let parts = seek::split_at_keys(&track, &whole);
                assert!(
                    !name.starts_with("gop_") || parts.len() > 1,
                    "{name}: {parts:?}"
                );
                let n = track.info().frame_count;
                for set in [
                    (0..n).collect(),
                    sample_indices(n, 4).unwrap(),
                    vec![0, n - 1],
                    vec![n / 2, n / 2, n - 1],
                ] {
                    let decode = |backend: Backend| {
                        decode_frames_with(&bytes.as_slice(), &set, None, &limits, backend)
                            .unwrap_or_else(|e| panic!("{name} {set:?}: {e}"))
                    };
                    let (serial, in_parts) = (decode(vpx::decode), decode(vpx_in_parts));
                    for k in 0..set.len() {
                        assert!(
                            in_parts.frame(k) == serial.frame(k),
                            "{name}: frame {k} of {set:?} differs"
                        );
                    }
                    assert_eq!(in_parts.timestamps(), serial.timestamps(), "{name} {set:?}");
                }
            }
        }

        /// Parts decode the packets the serial decode does: every packet of a
        /// run up to the last sampled frame, and none after it.
        #[test]
        fn parts_decode_the_packets_the_serial_decode_does() {
            let original = fixture("gop_vp8.webm");
            let track = demux(&original).unwrap();
            let at = |index: usize| {
                let Payload::Owned(data) = &track.packets[index].payload else {
                    unreachable!("Matroska packets are read")
                };
                original
                    .windows(data.len())
                    .position(|w| w == &data[..])
                    .unwrap()
            };
            let last_key = track.packets.iter().rposition(|p| p.sync).unwrap();
            let decode = |bytes: &[u8], indices: &[u64], seek: bool, backend: Backend| {
                seek::DISABLED.set(!seek);
                let frames = decode_frames_with(
                    &bytes,
                    indices,
                    None,
                    &VideoDecodeLimits::default(),
                    backend,
                );
                seek::DISABLED.set(false);
                frames
            };
            // The last key frame declares one more column than the container:
            // past the last sampled frame, so neither decode reads it.
            let mut wide = original.clone();
            wide[at(last_key) + 6] += 1;
            let serial = decode(&wide, &[1], false, vpx::decode).unwrap();
            let in_parts = decode(&wide, &[1], false, vpx_in_parts).unwrap();
            assert!(in_parts.frame(0) == serial.frame(0));
            // Packet 1 claims to be a key frame and has no key frame header:
            // inside the run to frame 8, so both decodes fail on it.
            let mut broken = original.clone();
            broken[at(1)] &= !1;
            let serial = decode(&broken, &[0, 8], true, vpx::decode).map(drop);
            let in_parts = decode(&broken, &[0, 8], true, vpx_in_parts).map(drop);
            assert_eq!(
                in_parts.unwrap_err().to_string(),
                serial.unwrap_err().to_string()
            );
        }

        #[test]
        fn cpu_frames_are_the_same_with_seeking() {
            for name in [
                "gop_vp8.webm",
                "gop_vp9.webm",
                "vp9_altref.webm",
                "vp9_invisible.webm",
            ] {
                assert_seeking_changes_nothing(vpx::decode, name);
            }
        }
    }
}
