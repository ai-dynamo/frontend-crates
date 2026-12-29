// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The host FFmpeg tier: the image's `/usr/bin/ffmpeg` and `/usr/bin/ffprobe`
//! (FFmpeg 6.0 or later), run as child processes through [`host_codec`],
//! never linked or loaded into this process. They decode what NVDEC and
//! libvpx do not decode here, and read the containers and codecs that the
//! crate's own demuxers refuse. [`host_codec`] bounds each run and forces
//! the demuxer that the file's signature names.
//!
//! [`demux`] reads a container with ffprobe and describes its first video
//! stream as torchcodec does: one frame per packet, except the packets the
//! demuxer marks discarded (flag `D`: before an MP4 edit list starts); the
//! stream begins at the earliest packet time (pts, else dts) and ends at the
//! latest packet end (that time plus the packet's duration); `average_fps` is
//! the frame count over that span. Width and height are after the stream's
//! rotation.
//!
//! [`decode`] has ffmpeg decode the frames the sampler wants, turn them as the
//! display matrix says (with the filters of FFmpeg's autorotate, after the
//! frame size check) and convert them to RGB with its default scaler, which
//! on the tested clips equals torchcodec's CPU output: the requested
//! [`RgbConversion`] does not apply. Frames come back one at a time as PPM
//! images, each checked against the expected size. A frame that does not
//! decode fails the run, as on the other tiers.
//!
//! A track that the crate's MP4 reader opened keeps that reader's frames:
//! ffmpeg decodes the same track (by its ID) without the edit list, so it
//! returns every frame that displays, and the crate keeps the ones its edit
//! list shows. ffmpeg keeps each wanted frame by its time (`-copyts`): the
//! frame whose time is nearer to that frame's time than to the times next to
//! it. So a frame that the decoder drops (a stream cut before a keyframe)
//! fails the run, and moves no other frame. The filter graph is not rebuilt
//! when the pixel format changes mid-stream; the scaler converts each frame
//! from its own format. A turned stream that changes its pixel format is
//! turned in its first format, so its colours can differ a little from those
//! of the same stream unturned.
//!
//! Each decode holds one copy of the video in memory and may run for up to
//! [`TIMEOUT`], so the caller must bound how many decodes run at once.
//!
//! [`RgbConversion`]: super::RgbConversion

use std::io::BufRead;
use std::time::Duration;

use super::{
    ByteSource, MAX_PACKETS, Packet, Payload, Sampler, Track, VideoCodec, VideoDecodeLimits,
    read_error,
};
use crate::host_codec::{self, MAX_PIXELS, Options};
use crate::{MmError, Result};

/// Wall-clock limit of one ffmpeg run, which decodes every frame up to the
/// last one sampled.
const TIMEOUT: Duration = Duration::from_secs(60);

/// Cap on ffprobe's output: a packet line takes about 45 bytes.
const MAX_PROBE_BYTES: usize = MAX_PACKETS * 64;

/// Above this many sampled frames, ffmpeg returns every frame up to the last
/// one wanted and the sampler keeps its own, rather than a selection list.
const MAX_SELECT: usize = 1024;

/// What ffprobe reports about the first video stream.
#[derive(Debug, PartialEq)]
struct Probe {
    codec: String,
    width: u32,
    height: u32,
    /// Seconds per time unit, as `(numerator, denominator)`.
    time_base: (u64, u64),
    /// Each packet's time (pts, else dts), in time units, in file order.
    times: Vec<i64>,
    /// Whether a packet had no pts, so that its time is a decode time.
    dts: bool,
    /// The latest packet end, in time units.
    end: i64,
    /// Clockwise quarter turns the display matrix gives.
    turns: u8,
}

/// Read the first video stream of `source` with ffprobe: from the headers,
/// else from a frame within `limits`, since find_stream_info decodes one
/// before the caller's limits apply.
pub(super) fn demux<'a>(
    source: &'a dyn ByteSource,
    limits: &VideoDecodeLimits,
) -> Result<Track<'a>> {
    let format = format(source)?;
    let input = load(source, limits.max_input_bytes)?;
    let pixels = padded(limits.max_width, limits.max_height);
    let run_probe = |max_pixels: u64, find_stream_info: bool| {
        let max_pixels = max_pixels.min(MAX_PIXELS).to_string();
        let mut args = vec![
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,time_base:stream_side_data=displaymatrix:packet=pts,dts,duration,flags",
            "-of",
            "compact",
            "-max_pixels",
            &max_pixels,
        ];
        if !find_stream_info {
            args.push("-nofind_stream_info");
        }
        parse_probe(host_codec::run(true, format, &input, MAX_PROBE_BYTES, &args)?.as_slice())
    };
    let probe = match run_probe(MAX_PIXELS, false) {
        Err(MmError::InvalidInput { .. } | MmError::Unsupported { .. }) => {
            run_probe(pixels, true).map_err(|e| match e {
                MmError::InvalidInput { .. } if pixels < MAX_PIXELS => {
                    MmError::limit_exceeded(format!(
                        "ffprobe finds no frame size in the headers or in frames within the {}x{} decode limit",
                        limits.max_width, limits.max_height
                    ))
                }
                e => e,
            })?
        }
        header => header?,
    };
    let mut track = track(probe, source)?;
    track.probed = Some(input);
    Ok(track)
}

/// The track a probe describes. Its packets carry only their times: only
/// [`decode`] decodes it.
fn track(probe: Probe, source: &dyn ByteSource) -> Result<Track<'_>> {
    let (num, den) = probe.time_base;
    let seconds = |t: i64| t as f64 * num as f64 / den as f64;
    let mut times = probe.times;
    times.sort_unstable();
    let begin = times
        .first()
        .copied()
        .ok_or_else(|| MmError::invalid_input("video track has no frames"))?;
    let duration = seconds(probe.end) - seconds(begin);
    let packets: Vec<Packet> = times
        .iter()
        .map(|&t| Packet::new(Payload::Owned(Vec::new()), seconds(t), true, false, false))
        .collect();
    let codec = match probe.codec.as_str() {
        "h264" => VideoCodec::H264,
        "hevc" => VideoCodec::Hevc,
        "vp8" => VideoCodec::Vp8,
        "vp9" => VideoCodec::Vp9,
        "av1" => VideoCodec::Av1,
        _ => VideoCodec::Other,
    };
    Ok(Track {
        codec,
        width: probe.width,
        height: probe.height,
        start_time: seconds(begin),
        duration,
        config: None,
        inband_parameter_sets: false,
        average_fps: (duration > 0.0).then(|| packets.len() as f64 / duration),
        packets,
        vp9_colour: Default::default(),
        turns: probe.turns,
        track_id: None,
        ffmpeg_shift: 0.0,
        cut_at: None,
        decode_times: probe.dts,
        probed: None,
        source,
    })
}

/// Parse `ffprobe -of compact` output:
/// `packet|pts=..|dts=..|duration=..|flags=..` lines and one `stream|...` line.
fn parse_probe(out: impl BufRead) -> Result<Probe> {
    let bad = |what: &str| MmError::invalid_input(format!("ffprobe reports {what}"));
    let mut probe = Probe {
        codec: String::new(),
        width: 0,
        height: 0,
        time_base: (0, 0),
        times: Vec::new(),
        dts: false,
        end: i64::MIN,
        turns: 0,
    };
    for line in out.lines() {
        let line =
            line.map_err(|e| MmError::internal_with_source("cannot read ffprobe's output", e))?;
        let field = |key: &str| {
            line.split('|')
                .skip(1)
                .find_map(|f| f.split_once('=').filter(|(k, _)| k.ends_with(key)))
                .map(|(_, v)| v)
                .filter(|v| *v != "N/A")
        };
        let int = |key: &str| {
            field(key).map(|v| {
                v.parse::<i64>()
                    .map_err(|_| bad(&format!("a {key} of {v}")))
            })
        };
        match line.split('|').next().unwrap_or_default() {
            "packet" => {
                if field("flags").is_some_and(|flags| flags.contains('D')) {
                    continue;
                }
                if probe.times.len() >= MAX_PACKETS {
                    return Err(MmError::invalid_input(format!(
                        "video has more than {MAX_PACKETS} packets"
                    )));
                }
                let time = match int("pts") {
                    Some(time) => time?,
                    None => {
                        probe.dts = true;
                        int("dts").ok_or_else(|| bad("a packet without a time"))??
                    }
                };
                let duration = int("duration").transpose()?.unwrap_or(0);
                probe.times.push(time);
                probe.end = probe.end.max(time.saturating_add(duration));
            }
            "stream" => {
                probe.codec = field("codec_name").unwrap_or("unknown").to_string();
                let size = |key| {
                    int(key)
                        .transpose()?
                        .and_then(|v| u32::try_from(v).ok())
                        .filter(|&v| v > 0)
                        .ok_or_else(|| bad("a video stream without a size"))
                };
                (probe.width, probe.height) = (size("width")?, size("height")?);
                probe.time_base = field("time_base")
                    .and_then(|v| v.split_once('/'))
                    .and_then(|(n, d)| Some((n.parse().ok()?, d.parse().ok()?)))
                    .filter(|&(n, d): &(u64, u64)| n > 0 && d > 0)
                    .ok_or_else(|| bad("a video stream without a time base"))?;
                if let Some(matrix) = field("displaymatrix") {
                    probe.turns = display_turns(matrix)?;
                }
            }
            _ => {}
        }
    }
    match probe.codec.as_str() {
        "" => return Err(MmError::invalid_input("the file has no video stream")),
        "unknown" => return Err(MmError::unsupported("FFmpeg does not know this codec")),
        _ => {}
    }
    Ok(probe)
}

/// The quarter turns of ffprobe's `displaymatrix`: three rows of three
/// numbers, each row after `\n` and its offset.
fn display_turns(matrix: &str) -> Result<u8> {
    let cells: Option<Vec<i32>> = matrix
        .split("\\n")
        .filter_map(|row| row.split_once(':'))
        .flat_map(|(_, row)| row.split_whitespace().map(|v| v.parse().ok()))
        .collect();
    let Some([a, b, _, c, d, ..]) = cells.as_deref() else {
        return Err(MmError::invalid_input(format!(
            "ffprobe reports a display matrix of {matrix}"
        )));
    };
    super::mp4::quarter_turns([*a, *b, *c, *d]).ok_or_else(|| {
        MmError::unsupported(
            "display matrix flips the video or turns it by other than a quarter turn",
        )
    })
}

fn format(source: &dyn ByteSource) -> Result<&'static str> {
    super::container(source).ok_or_else(|| MmError::invalid_input("unrecognised video container"))
}

/// The whole of `source`, for a child to read.
fn load(source: &dyn ByteSource, max_input_bytes: usize) -> Result<Vec<u8>> {
    let len = source.len();
    if len > max_input_bytes as u64 {
        return Err(MmError::limit_exceeded(format!(
            "{len} byte video exceeds the {max_input_bytes} byte input limit"
        )));
    }
    let mut bytes = vec![0u8; len as usize];
    source
        .read_at(0, &mut bytes)
        .map_err(|e| read_error(e, "the video"))?;
    Ok(bytes)
}

pub(super) fn decode(track: &Track<'_>, sampler: &mut Sampler<'_>) -> Result<()> {
    let format = format(track.source)?;
    let loaded;
    let input = match &track.probed {
        Some(input) => input,
        None => {
            loaded = load(track.source, sampler.limits.max_input_bytes)?;
            &loaded
        }
    };
    // ffmpeg reads a cut file up to its last complete sample, so `-xerror`
    // never meets the partial one.
    let input = &input[..track
        .cut_at
        .map_or(input.len(), |end| (end as usize).min(input.len()))];
    // The frames ffmpeg returns, in display order; shown frame i is
    // `frames[shown[i]]`.
    let mut frames: Vec<&Packet> = track.packets.iter().filter(|p| p.displays).collect();
    frames.sort_by(|a, b| a.pts.total_cmp(&b.pts));
    let shown: Vec<u64> = (0..frames.len() as u64)
        .filter(|&j| frames[j as usize].shown)
        .collect();
    let mut wanted: Vec<u64> = sampler
        .targets
        .iter()
        .filter_map(|&i| shown.get(i as usize).copied())
        .collect();
    wanted.dedup();
    let times: Vec<f64> = frames.iter().map(|p| p.pts + track.ffmpeg_shift).collect();
    // A time that repeats, or a decode time, does not pick one frame: take
    // every frame in output order, and fail on a frame too few or too many.
    let in_order = track.decode_times || times.windows(2).any(|w| w[0] == w[1]);
    let (returned, terms): (Vec<u64>, Vec<String>) = match wanted.last() {
        Some(_) if in_order => ((0..frames.len() as u64).collect(), Vec::new()),
        Some(&last) if wanted.len() > MAX_SELECT => (
            (0..=last).collect(),
            vec![near(&times, last as usize, true)],
        ),
        _ => {
            let terms = wanted.iter().map(|&j| near(&times, j as usize, false));
            (wanted.clone(), terms.collect())
        }
    };
    let stream = match track.track_id {
        Some(id) => format!("0:i:{id}"),
        None => "0:v:0".into(),
    };
    let extra = usize::from(in_order);
    let info = track.info();
    let size = (track.width, track.height);
    let args = frame_args(
        &stream,
        &terms.join("+"),
        returned.len() + extra,
        size,
        track.turns,
    );
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let header = format!("P6\n{} {}\n255\n", info.width, info.height);
    let len = header.len() + info.width as usize * info.height as usize * 3;
    let mut input_options = vec!["-reinit_filter", "0", "-noautorotate"];
    if track.track_id.is_some() {
        input_options.extend(["-ignore_editlist", "1"]);
    }
    let options = Options {
        timeout: TIMEOUT,
        piece: Some(len),
        input: &input_options,
        max_pixels: padded(track.width, track.height).min(MAX_PIXELS),
    };
    let asked = returned.len();
    let max_output = (asked + extra) * len;
    let mut returned = returned.into_iter();
    host_codec::run_with(false, format, input, max_output, &args, &options, |frame| {
        let rgb = pixels(&frame, &header, len)?;
        let at = returned.next().ok_or_else(|| {
            MmError::invalid_input("ffmpeg returned more frames than the file has")
        })?;
        if let Ok(index) = shown.binary_search(&at) {
            sampler.push_turned_rgb(rgb, frames[at as usize].pts, index as u64)?;
        }
        Ok(())
    })?;
    match returned.len() {
        0 => Ok(()),
        missing => Err(MmError::invalid_input(format!(
            "ffmpeg returned {} of the {asked} frames asked",
            asked - missing
        ))),
    }
}

/// The `-max_pixels` a decoder needs for a `width` x `height` frame: it pads
/// the frame to its alignment, and mpegvideo checks a scratch buffer of
/// (stride + 64) x 280 pixels.
fn padded(width: u32, height: u32) -> u64 {
    let width = u64::from(width).next_multiple_of(128) + 128;
    width * u64::from(height).next_multiple_of(64).max(280)
}

/// A `select` term for the frame whose time is nearer to `times[j]` than to
/// the times next to it, or with `up_to` for every frame until that one.
fn near(times: &[f64], j: usize, up_to: bool) -> String {
    let mid = |i: usize| (times[i] + times[i + 1]) / 2.0;
    let from = j.checked_sub(1).filter(|_| !up_to).map(mid);
    let until = (j + 1 < times.len()).then(|| mid(j));
    match (from, until) {
        (Some(from), Some(until)) => format!("between(t\\,{from}\\,{until})"),
        (Some(from), None) => format!("gte(t\\,{from})"),
        (None, Some(until)) => format!("lte(t\\,{until})"),
        (None, None) => "1".into(),
    }
}

/// `ffmpeg` arguments that return `count` frames of `stream` as PPM: the
/// first `count` that the `select` expression keeps, if one is given,
/// turned `turns` clockwise quarter turns with autorotate's filters.
/// FFmpeg scales a frame of another size to the size of the first, so a
/// frame that is not `width` x `height` fails the scale expression. The
/// check comes before `select`, which drops frames unchecked, and before the
/// turn, which reads a frame of another size unchecked; the last scaler
/// converts to RGB after the turn, as after autorotate.
fn frame_args(
    stream: &str,
    select: &str,
    count: usize,
    (width, height): (u32, u32),
    turns: u8,
) -> Vec<String> {
    let mut args = vec!["-copyts".to_string(), "-map".into(), stream.into()];
    let same_size =
        format!("scale=w=if(eq(iw\\,{width})*eq(ih\\,{height})\\,iw\\,0/0):h=ih:eval=frame");
    let turn = match turns % 4 {
        0 => "",
        1 => ",transpose=clock,scale",
        2 => ",hflip,vflip,scale",
        _ => ",transpose=cclock,scale",
    };
    let filters = match select {
        "" => format!("{same_size}{turn}"),
        select => format!("{same_size},select={select}{turn}"),
    };
    args.extend(["-vf".into(), filters]);
    args.extend(["-fps_mode".into(), "passthrough".into()]);
    args.extend(["-frames:v".into(), count.to_string()]);
    let output = ["-pix_fmt", "rgb24", "-c:v", "ppm", "-f", "image2pipe", "-"];
    args.extend(output.map(String::from));
    args
}

/// The pixels of a PPM `frame` of `len` bytes that starts with `header`.
fn pixels<'a>(frame: &'a [u8], header: &str, len: usize) -> Result<&'a [u8]> {
    let Some(rgb) = frame.strip_prefix(header.as_bytes()) else {
        return Err(MmError::invalid_input(format!(
            "ffmpeg returned a frame that is not {}",
            header.trim().replace('\n', " ")
        )));
    };
    if frame.len() < len {
        return Err(MmError::invalid_input("ffmpeg returned a short frame"));
    }
    Ok(rgb)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ffprobe 7.0.2's output for h264.mp4, whose B-frames put pts out of
    /// order.
    const H264: &str = "packet|pts=0|dts=-2048|duration=1024
packet|pts=2048|dts=-1024|duration=1024
packet|pts=1024|dts=0|duration=1024
packet|pts=3072|dts=1024|duration=1024
packet|pts=5120|dts=2048|duration=1024
packet|pts=4096|dts=3072|duration=1024
packet|pts=6144|dts=4096|duration=1024
packet|pts=8192|dts=5120|duration=1024
packet|pts=7168|dts=6144|duration=1024
packet|pts=9216|dts=7168|duration=1024
stream|codec_name=h264|width=256|height=256|time_base=1/10240
";

    #[test]
    fn packets_give_the_frame_count_span_and_rate() {
        let probe = parse_probe(H264.as_bytes()).unwrap();
        assert_eq!(
            probe,
            Probe {
                codec: "h264".into(),
                width: 256,
                height: 256,
                time_base: (1, 10240),
                times: vec![0, 2048, 1024, 3072, 5120, 4096, 6144, 8192, 7168, 9216],
                dts: false,
                end: 10240,
                turns: 0,
            }
        );
        let source: &[u8] = &[];
        let track = track(probe, &source).unwrap();
        let info = track.info();
        assert_eq!(info.codec, VideoCodec::H264);
        assert_eq!((info.width, info.height, info.frame_count), (256, 256, 10));
        assert_eq!((info.start_time, info.duration), (0.0, 1.0));
        assert_eq!((info.fps, info.average_fps), (10.0, 10.0));
        let pts: Vec<f64> = track.packets.iter().map(|p| p.pts).collect();
        let sorted: Vec<f64> = (0..10).map(|i| f64::from(i * 1024) / 10240.0).collect();
        assert_eq!(pts, sorted);
    }

    #[test]
    fn packets_marked_discarded_are_not_frames() {
        // ffprobe 6.1.1's output for mpeg4_cut.mp4, whose edit list starts
        // inside the first packet's frame.
        let text = "packet|pts=-1024|dts=-1024|duration=1024|flags=KD_
packet|pts=0|dts=0|duration=1024|flags=K__
packet|pts=1024|dts=1024|duration=1024|flags=K__
packet|pts=2048|dts=2048|duration=1024|flags=K__
packet|pts=3072|dts=3072|duration=1024|flags=K__
packet|pts=4096|dts=4096|duration=1536|flags=K__
stream|codec_name=mpeg4|width=64|height=48|time_base=1/10240
";
        let probe = parse_probe(text.as_bytes()).unwrap();
        assert_eq!(probe.times, [0, 1024, 2048, 3072, 4096]);
        assert_eq!(probe.end, 5632);
    }

    #[test]
    fn a_display_matrix_turns_the_size_and_a_flip_is_refused() {
        // ffprobe 6.1.1's output for vp9_odd_rot90.mp4.
        let text = r"packet|pts=0|dts=0|duration=1600
stream|codec_name=vp9|width=130|height=129|time_base=1/16000|side_datum/display_matrix:displaymatrix=\n00000000:            0      -65536           0\n00000001:        65536           0           0\n00000002:            0           0  1073741824\n
";
        let probe = parse_probe(text.as_bytes()).unwrap();
        assert_eq!((probe.width, probe.height, probe.turns), (130, 129, 3));
        let source: &[u8] = &[];
        let info = track(probe, &source).unwrap().info();
        assert_eq!((info.width, info.height), (129, 130));
        let matrix = |[a, b, c, d]: [i32; 4]| {
            let rows = format!("{a} {b} 0\\n1: {c} {d}");
            text.replace("0      -65536           0\\n00000001:        65536", &rows)
        };
        for (cells, turns) in [([0, 65536, -65536, 0], 1), ([-65536, 0, 0, -65536], 2)] {
            let probe = parse_probe(matrix(cells).as_bytes()).unwrap();
            assert_eq!(probe.turns, turns, "{cells:?}");
        }
        let e = parse_probe(matrix([-65536, 0, 0, 65536]).as_bytes()).unwrap_err();
        assert!(matches!(e, MmError::Unsupported { .. }), "{e}");
    }

    #[test]
    fn a_span_that_is_not_positive_gives_no_packet_rate() {
        let source: &[u8] = &[];
        for packet in ["packet|pts=7|duration=N/A", "packet|pts=7|duration=-3"] {
            let text = format!("{packet}\nstream|codec_name=h264|width=2|height=2|time_base=1/1\n");
            let probe = parse_probe(text.as_bytes()).unwrap();
            assert_eq!(track(probe, &source).unwrap().average_fps, None, "{packet}");
        }
    }

    #[test]
    fn packets_without_a_pts_use_their_dts_and_bad_reports_are_refused() {
        let text = "packet|pts=N/A|dts=59|duration=1
packet|pts=N/A|dts=60|duration=N/A
stream|codec_name=mpeg4|width=64|height=48|time_base=1/10
";
        let probe = parse_probe(text.as_bytes()).unwrap();
        assert_eq!(
            (probe.times, probe.dts, probe.end),
            (vec![59, 60], true, 60)
        );
        let source: &[u8] = &[];
        let text = text.replace("pts=N/A|", "");
        let info = track(parse_probe(text.as_bytes()).unwrap(), &source)
            .unwrap()
            .info();
        assert_eq!((info.codec, info.start_time), (VideoCodec::Other, 5.9));
        for text in [
            "packet|pts=1|duration=1\n",
            "packet|pts=N/A|dts=N/A\nstream|codec_name=h264|width=2|height=2|time_base=1/1\n",
            "stream|codec_name=h264|width=0|height=2|time_base=1/1\n",
            "stream|codec_name=h264|width=2|height=2|time_base=1/0\n",
        ] {
            let e = parse_probe(text.as_bytes()).unwrap_err();
            assert!(matches!(e, MmError::InvalidInput { .. }), "{text}: {e}");
        }
        let text = "stream|codec_name=unknown|width=2|height=2|time_base=1/1\n";
        let e = parse_probe(text.as_bytes()).unwrap_err();
        assert!(matches!(e, MmError::Unsupported { .. }), "{e}");
        assert_eq!(e.to_string(), "FFmpeg does not know this codec");
    }

    #[test]
    fn frames_are_selected_by_time() {
        let times = [0.0, 0.5, 1.0, 2.0];
        let terms: Vec<String> = (0..4).map(|j| near(&times, j, false)).collect();
        assert_eq!(
            terms,
            [
                "lte(t\\,0.25)",
                "between(t\\,0.25\\,0.75)",
                "between(t\\,0.75\\,1.5)",
                "gte(t\\,1.5)"
            ]
        );
        assert_eq!(near(&times, 2, true), "lte(t\\,1.5)");
        assert_eq!(near(&times, 3, true), "1");
        assert_eq!(near(&[7.0], 0, false), "1");
        assert_eq!(
            frame_args("0:i:2", &terms[..2].join("+"), 2, (64, 48), 0).join(" "),
            "-copyts -map 0:i:2 -vf scale=w=if(eq(iw\\,64)*eq(ih\\,48)\\,iw\\,0/0):h=ih:eval=frame,\
             select=lte(t\\,0.25)+between(t\\,0.25\\,0.75) \
             -fps_mode passthrough -frames:v 2 -pix_fmt rgb24 -c:v ppm -f image2pipe -"
        );
        let args = frame_args("0:v:0", "", 2, (64, 48), 3);
        let vf = args.iter().position(|a| a == "-vf").unwrap();
        assert_eq!(
            args[vf + 1],
            "scale=w=if(eq(iw\\,64)*eq(ih\\,48)\\,iw\\,0/0):h=ih:eval=frame,transpose=cclock,scale"
        );
    }

    #[test]
    fn frames_must_have_the_expected_size() {
        let header = "P6\n2 1\n255\n";
        let frame = b"P6\n2 1\n255\nabcdef";
        assert_eq!(pixels(frame, header, 17).unwrap(), b"abcdef");
        for other in [&b"P6\n1 2\n255\nabcdef"[..], b"P6\n2"] {
            let e = pixels(other, header, 17).unwrap_err();
            assert_eq!(
                e.to_string(),
                "ffmpeg returned a frame that is not P6 2 1 255"
            );
        }
        let e = pixels(b"P6\n2 1\n255\nabc", header, 17).unwrap_err();
        assert_eq!(e.to_string(), "ffmpeg returned a short frame");
    }
}
