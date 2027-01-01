# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regenerate the video decode fixtures.

Most clips are ten 256x256 frames at 10 fps (large enough for NVDEC's minimum
sizes); frame i is one solid colour, `COLORS[i]`, so a decoder can be checked
frame by frame (order, sampling and YUV->RGB conversion). Colour conversion is
FFmpeg's default for untagged video (BT.601, limited range).

Clips:
* h264.mp4, hevc.mp4, vp9.webm, vp9.mp4 and av1.mp4 decode through NVDEC;
  vp8.webm decodes only on the CPU, through libvpx (VP8 is not sent to NVDEC);
* vp9_sar.mp4 is vp9.mp4 with 2:1 pixels: its track header says 512x256 (the
  display size) while the sample entry and bitstream are 256x256;
* vp9_texture.webm is ten frames of a texture that moves one pixel per frame,
  so each frame is predicted from the previous one; vp9_invisible.webm is the
  same clip with its third block flagged invisible (FFmpeg does not read
  the flag, so the frame is shown like any other, as in the engines' loaders);
* vp9_huge.webm is vp9.webm whose first keyframe header claims 16384x16384
  inside a 256x256 container; av1_small_container.mp4 is av1.mp4 whose sample
  entry claims 128x128 (both must be refused before a decoder allocates);
* vp9_offset.webm is vp9.webm with its first frame at 5 s (the decoder
  keeps player times: the clip starts at 5 s and lasts 1 s);
* vp9_duration_after.webm is vp9.webm without its segment duration, its
  last block in a BlockGroup whose BlockDuration (500 ms) comes after the
  Block; vp9_duration_switch.webm has it before the Block, and the block
  before in a group whose BlockDuration (100 ms) comes after. Both clips
  end at 1.4 s. vp9_duration_same_time.webm has its last two blocks at
  0.8 s, in groups whose BlockDurations (500 ms, then 100 ms) come before
  the Block: it ends at 1.3 s;
* delay.mp4 is forty frames behind an edit list that delays them 1.5 s (an
  empty edit, then the media); cut.mp4 is 120 frames cut at 1.5 s without
  re-encoding, so its edit list hides the first 15, which are still decoded
  as references. Frame i is solid grey `edit_grey(i)`. Both come from the
  ffmpeg CLI, whose MP4 muxer writes the edit lists;
* vp9_late_start.webm, vp9_short_duration.webm, vp9_cut_one.mp4,
  vp9_cut_inside.mp4, vp9_uneven_early.webm and vp9_uneven_gap.webm are 32x32
  clips of FFmpeg's `testsrc2` whose container counts other frames than the
  video shows (see `write_container_counts`): vLLM's loader takes the
  container's count unless OpenCV can present fewer frames by two or more;
* vp9_709.webm and h264_709.mp4 are two frames of `COLOR_709` encoded with the
  BT.709 matrix (limited range) and tagged BT.709, which the decoder must
  honour (read as BT.601 the colour shifts visibly);
* vp9_odd.webm is one 130x129 frame of the quadrants (NVDEC must decode an
  odd height one row taller and crop it); vp9_odd.rgb is its exact RGB,
  computed like h264_quad.rgb;
* vp9_size_change.webm is six frames of `testsrc2` whose middle two are
  16x16 in a 32x32 container (see `write_size_change`): no engine's loader
  returns the frames as they are, so a decode that reaches them is refused;
* vp9_odd_width.webm is two 17x16 frames of FFmpeg's `testsrc2` (see
  `write_odd_width`): FFmpeg converts a frame of odd width as one of even
  width, and one of odd height (vp9_odd.webm) with its scaler;
* vp9_altref.webm is twenty 128x128 frames of a moving texture, encoded in
  two passes with alternate reference frames: hidden frames packed into
  superframes with a shown one. Frame i has its left 32 columns at grey level
  `altref_grey(i)`, so each output frame can be matched to its timestamp;
* av1_odd.mp4 is one 130x129 AV1 frame, which NVDEC resamples rather than
  crops (it must be refused);
* gop_*.mp4 / gop_*.webm are forty 160x160 frames with a keyframe every
  eight, for keyframe seeking (see `write_gops`): closed-GOP H.264 with
  B-frames (and gop_frag.mp4, the same remuxed as a fragmented MP4),
  open-GOP H.264 and HEVC, HEVC with in-band parameter sets (gop_hev1.mp4),
  VP8, VP9 (and gop_vp9.mp4, the same remuxed into MP4, whose packets are
  read from the source as they decode) and AV1;
* h264_quad.mp4 is one 96x64 frame of four coloured quadrants (`QUADRANTS`);
  h264_quad.rgb is its exact RGB: a software decoder's YUV planes converted
  with BT.601 limited range and nearest chroma, the conversion the crate
  implements (H.264 decoding is bit-exact, so NVDEC must match it).

Requires PyAV (tested with av 19.0.1, whose wheels bundle the encoders),
numpy, and for vp9_altref.webm, delay.mp4, cut.mp4, the gop_* clips and the
`testsrc2` clips the ffmpeg CLI with libvpx, libx264, libx265 and libsvtav1
(tested with 6.1.1):

    python multimodal/tests/fixtures/video_decode/generate.py
"""

import struct
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

SIZE = 256
FPS = 10
COLORS = [(40 + 16 * i, 200 - 12 * i, 90 + (i % 3) * 40) for i in range(10)]
# Top-left, top-right, bottom-left, bottom-right.
QUADRANTS = [(220, 40, 40), (40, 200, 60), (50, 60, 220), (230, 220, 40)]
QUAD_W, QUAD_H = 96, 64
COLOR_709 = (220, 40, 200)

CLIPS = [
    ("vp8.webm", "webm", "libvpx", {"crf": "4", "b": "1M"}),
    ("vp9.webm", "webm", "libvpx-vp9", {"crf": "4", "b": "0"}),
    ("vp9.mp4", "mp4", "libvpx-vp9", {"crf": "4", "b": "0"}),
    ("av1.mp4", "mp4", "libsvtav1", {"crf": "10"}),
    ("h264.mp4", "mp4", "libx264", {"crf": "10"}),
    ("hevc.mp4", "mp4", "libx265", {"crf": "10", "x265-params": "log-level=error"}),
]


def solid_frames():
    return [np.full((SIZE, SIZE, 3), color, dtype=np.uint8) for color in COLORS]


def texture_frames():
    # A smooth, deterministic texture; frame i is the window shifted by i px.
    y, x = np.mgrid[0 : SIZE + 16, 0 : SIZE + 16]
    base = np.stack(
        [
            128 + 100 * np.sin(x / 3.0) * np.cos(y / 5.0),
            128 + 100 * np.sin((x + y) / 4.0),
            128 + 100 * np.cos(x / 6.0 - y / 2.0),
        ],
        axis=-1,
    ).astype(np.uint8)
    return [base[i : i + SIZE, i : i + SIZE].copy() for i in range(10)]


def quadrant_frame(width=QUAD_W, height=QUAD_H):
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    top, left = slice(0, height // 2), slice(0, width // 2)
    bottom, right = slice(height // 2, height), slice(width // 2, width)
    for (rows, cols), color in zip(
        [(top, left), (top, right), (bottom, left), (bottom, right)], QUADRANTS
    ):
        rgb[rows, cols] = color
    return [rgb]


def write(
    path: Path, fmt: str, codec: str, options: dict, frames=None, sar=None, start=0
) -> None:
    frames = solid_frames() if frames is None else frames
    height, width = frames[0].shape[:2]
    with av.open(str(path), "w", format=fmt) as out:
        stream = out.add_stream(codec, rate=FPS, options=options)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, FPS)
        if sar is not None:
            stream.codec_context.sample_aspect_ratio = sar
        for i, rgb in enumerate(frames):
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts = start + i
            frame.time_base = Fraction(1, FPS)
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


def altref_grey(i: int) -> int:
    return 20 + 10 * i


def write_altref(path: Path, size=128, count=20) -> None:
    # libvpx only places alternate reference frames in two-pass mode, which
    # PyAV does not drive, so this clip comes from the ffmpeg CLI.
    y, x = np.mgrid[0 : size + 2 * count, 0 : size + 3 * count]
    base = np.stack(
        [
            128 + 100 * np.sin(x / 3.0) * np.cos(y / 5.0),
            128 + 100 * np.sin((x + y) / 4.0),
            128 + 100 * np.cos(x / 6.0 - y / 2.0),
        ],
        axis=-1,
    ).astype(np.uint8)
    raw = b""
    for i in range(count):
        rgb = base[2 * i : 2 * i + size, 3 * i : 3 * i + size].copy()
        rgb[:, :32] = altref_grey(i)
        raw += rgb.tobytes()
    with tempfile.TemporaryDirectory() as tmp:
        for npass, target in ((1, "/dev/null"), (2, str(path))):
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", f"{size}x{size}", "-r", str(FPS), "-i", "-",
                 "-c:v", "libvpx-vp9", "-b:v", "30k", "-auto-alt-ref", "1",
                 "-lag-in-frames", "25", "-pass", str(npass),
                 "-passlogfile", str(Path(tmp) / "pass"),
                 "-pix_fmt", "yuv420p", "-f", "webm", target],
                input=raw,
                check=True,
            )
    with av.open(str(path)) as container:
        packets = [bytes(p) for p in container.demux(video=0) if p.size]
    assert any(p[-1] & 0xE0 == 0xC0 for p in packets), "no superframes"


def edit_grey(i: int) -> int:
    return 16 + 2 * i


def write_edit_lists(here: Path) -> None:
    def encode(path: Path, count: int, extra: list) -> None:
        raw = b"".join(bytes([edit_grey(i)]) * (SIZE * SIZE * 3) for i in range(count))
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{SIZE}x{SIZE}", "-r", str(FPS), "-i", "-",
             "-c:v", "libx264", "-crf", "10", "-g", "1000", "-pix_fmt", "yuv420p",
             *extra, str(path)],
            input=raw,
            check=True,
        )

    encode(here / "delay.mp4", 40, ["-output_ts_offset", "1.5"])
    with tempfile.TemporaryDirectory() as tmp:
        # One keyframe, so the cut keeps every frame and hides the first 15.
        full = Path(tmp) / "full.mp4"
        encode(full, 120, [])
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-ss", "1.5", "-i", str(full),
             "-c", "copy", str(here / "cut.mp4")],
            check=True,
        )


def set_segment_duration(src: Path, dst: Path, ms: float) -> None:
    """Rewrite the Segment Duration, a float in milliseconds in these clips."""
    data = bytearray(src.read_bytes())
    [(_, _, segment_data, segment_size)] = [
        e for e in elements(bytes(data), 0, len(data)) if e[0] == 0x18538067
    ]
    top = {e[0]: e for e in elements(bytes(data), segment_data, segment_data + segment_size)}
    _, _, info_data, info_size = top[0x1549A966]
    [(_, _, at, size)] = [
        e for e in elements(bytes(data), info_data, info_data + info_size) if e[0] == 0x4489
    ]
    data[at : at + size] = struct.pack({4: ">f", 8: ">d"}[size], ms)
    dst.write_bytes(bytes(data))


def write_container_counts(here: Path) -> None:
    """Clips whose container counts other frames than the video shows.

    OpenCV reports a frame count from the container (`CAP_PROP_FRAME_COUNT`):
    an MP4's samples, or a WebM's Segment Duration times its frame rate.
    vLLM's loader keeps that count unless it is two or more above the frames
    it can present. Each clip is 32x32 frames of FFmpeg's `testsrc2` at 10 fps
    from the ffmpeg CLI:

    * vp9_late_start.webm: six frames, the first at 0.1 s. The Segment
      Duration counts from 0 (0.7 s), so the count is 7;
    * vp9_short_duration.webm: six frames from 0 s, with the Segment Duration
      rewritten to 0.5 s, so the count is 5;
    * vp9_cut_one.mp4: seven frames behind one key frame, cut at 0.1 s
      without re-encoding. The edit list hides the first sample, and the
      sample tables still list 7;
    * vp9_cut_inside.mp4: twelve frames behind one key frame, cut at 0.35 s
      without re-encoding. The edit list starts inside the fourth frame.
      FFmpeg drops a frame that starts before the edit, so eight frames
      show, and the sample tables still list 12.

    Two clips have forty frames at uneven times, with a key frame every five
    and a declared rate of 10 fps. OpenCV numbers the frames it can present
    by a timestamp, so that number is not the frame count:

    * vp9_uneven_early.webm: frames 0 to 19 are 0.05 s apart, frames 20 to 39
      0.4 s apart from 1 s. The Segment Duration is 8.7 s (count 87), and
      OpenCV's seek to the end stops at 75;
    * vp9_uneven_gap.webm: frames 20 to 39 come 6 s late. The Segment
      Duration is 10 s (count 100), which OpenCV's seek reaches.
    """
    source = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size=32x32:rate={FPS}"]
    vp9 = ["-c:v", "libvpx-vp9", "-lag-in-frames", "0", "-auto-alt-ref", "0",
           "-pix_fmt", "yuv420p", "-an", "-fflags", "+bitexact"]
    gops = ["-g", "3", "-keyint_min", "3"]
    subprocess.run(
        [*source, "-frames:v", "6", *vp9, *gops, "-output_ts_offset", "0.1",
         str(here / "vp9_late_start.webm")],
        check=True,
    )
    with tempfile.TemporaryDirectory() as tmp:
        whole = Path(tmp) / "whole.webm"
        subprocess.run([*source, "-frames:v", "6", *vp9, *gops, str(whole)], check=True)
        set_segment_duration(whole, here / "vp9_short_duration.webm", 500.0)
        full = Path(tmp) / "full.mp4"
        subprocess.run(
            [*source, "-frames:v", "7", *vp9, "-g", "100", "-strict", "-2", str(full)],
            check=True,
        )
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-ss", "0.1", "-i", str(full), "-c", "copy",
             "-fflags", "+bitexact", str(here / "vp9_cut_one.mp4")],
            check=True,
        )
        longer = Path(tmp) / "longer.mp4"
        subprocess.run(
            [*source, "-frames:v", "12", *vp9, "-g", "100", "-strict", "-2", str(longer)],
            check=True,
        )
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-ss", "0.35", "-i", str(longer), "-c", "copy",
             "-fflags", "+bitexact", str(here / "vp9_cut_inside.mp4")],
            check=True,
        )
    uneven = [
        ("vp9_uneven_early.webm", r"setpts=if(lt(N\,20)\,N*0.05/TB\,(1+(N-20)*0.4)/TB)"),
        ("vp9_uneven_gap.webm", r"setpts=if(gte(N\,20)\,PTS+6/TB\,PTS)"),
    ]
    for name, times in uneven:
        subprocess.run(
            [*source, "-frames:v", "40", "-vf", times, "-fps_mode", "passthrough", *vp9,
             "-g", "5", "-keyint_min", "5", str(here / name)],
            check=True,
        )


def write_size_change(here: Path) -> None:
    """vp9_size_change.webm: six frames of FFmpeg's `testsrc2` at 10 fps in
    three parts of two frames (32x32, then 16x16, then 32x32), each part
    behind its own key frame, joined by the ffmpeg CLI without re-encoding.
    The container declares 32x32, the size of the first part."""
    vp9 = ["-c:v", "libvpx-vp9", "-lag-in-frames", "0", "-auto-alt-ref", "0",
           "-pix_fmt", "yuv420p", "-an", "-fflags", "+bitexact"]
    with tempfile.TemporaryDirectory() as tmp:
        parts = []
        for i, size in enumerate([32, 16, 32]):
            part = Path(tmp) / f"part{i}.webm"
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-f", "lavfi",
                 "-i", f"testsrc2=size={size}x{size}:rate={FPS}",
                 "-frames:v", "2", *vp9, "-g", "2", str(part)],
                check=True,
            )
            parts.append(part)
        listing = Path(tmp) / "parts.txt"
        listing.write_text("".join(f"file '{part}'\n" for part in parts))
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing),
             "-c", "copy", "-fflags", "+bitexact", str(here / "vp9_size_change.webm")],
            check=True,
        )


def write_odd_width(here: Path) -> None:
    """vp9_odd_width.webm: two 17x16 frames at 10 fps, FFmpeg's 64x64
    `testsrc2` scaled down by the ffmpeg CLI, each a key frame."""
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size=64x64:rate={FPS}",
         "-vf", "scale=17:16", "-frames:v", "2", "-c:v", "libvpx-vp9", "-g", "1",
         "-pix_fmt", "yuv420p", "-an", "-fflags", "+bitexact", str(here / "vp9_odd_width.webm")],
        check=True,
    )


def gop_grey(i: int) -> int:
    return 16 + 5 * i


# (name, ffmpeg output options): forty frames, a keyframe every eight.
GOP_CLIPS = [
    # Closed GOPs with B-frames: every keyframe is an IDR picture.
    ("gop_h264.mp4", ["-c:v", "libx264", "-crf", "40", "-g", "8", "-keyint_min", "8",
                      "-sc_threshold", "0", "-bf", "2"]),
    # Open GOPs: keyframes after the first are I pictures with a recovery
    # point, not IDR pictures, which the decoder cannot start at.
    ("gop_h264_open.mp4", ["-c:v", "libx264", "-crf", "40", "-bf", "2",
                           "-x264-params", "keyint=8:min-keyint=8:scenecut=0:open-gop=1"]),
    # Open GOPs: CRA keyframes, each followed by RASL pictures that display
    # before it and reference the GOP before.
    ("gop_hevc.mp4", ["-c:v", "libx265", "-crf", "40", "-tag:v", "hvc1", "-x265-params",
                      "keyint=8:min-keyint=8:scenecut=0:open-gop=1:bframes=2:log-level=error"]),
    # hev1: the parameter sets also travel in the samples, repeated at each
    # keyframe.
    ("gop_hev1.mp4", ["-c:v", "libx265", "-crf", "40", "-tag:v", "hev1", "-x265-params",
                      "keyint=8:min-keyint=8:scenecut=0:bframes=2:repeat-headers=1:log-level=error"]),
    ("gop_vp8.webm", ["-c:v", "libvpx", "-crf", "50", "-b:v", "100k", "-g", "8",
                      "-keyint_min", "8"]),
    ("gop_vp9.webm", ["-c:v", "libvpx-vp9", "-crf", "50", "-b:v", "0", "-g", "8",
                      "-keyint_min", "8"]),
    ("gop_av1.mp4", ["-c:v", "libsvtav1", "-crf", "50", "-g", "8", "-preset", "8"]),
]


def write_gops(here: Path, size=160, count=40) -> None:
    """Clips of several GOPs, for keyframe seeking.

    Frame i is the moving texture with its left 32 columns at grey level
    `gop_grey(i)`, so a frame decoded from the wrong references shows. Each
    clip has a keyframe every 8 frames; gop_frag.mp4 is gop_h264.mp4 remuxed
    as a fragmented MP4 (keyframes from `trun` flags rather than `stss`), and
    gop_vp9.mp4 is gop_vp9.webm remuxed into MP4.
    """
    # Smoother than texture_frames(), to keep the clips small; 160 px is above
    # NVDEC's HEVC minimum of 144.
    y, x = np.mgrid[0 : size + count, 0 : size + count]
    base = np.stack(
        [
            128 + 100 * np.sin(x / 9.0) * np.cos(y / 13.0),
            128 + 100 * np.sin((x + y) / 11.0),
            128 + 100 * np.cos(x / 15.0 - y / 7.0),
        ],
        axis=-1,
    ).astype(np.uint8)
    raw = b""
    for i in range(count):
        rgb = base[i : i + size, i : i + size].copy()
        rgb[:, :32] = gop_grey(i)
        raw += rgb.tobytes()
    for name, options in GOP_CLIPS:
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{size}x{size}", "-r", str(FPS), "-i", "-", *options,
             "-pix_fmt", "yuv420p", str(here / name)],
            input=raw,
            check=True,
        )
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(here / "gop_h264.mp4"), "-c", "copy",
         "-movflags", "frag_keyframe+empty_moov+default_base_moof",
         str(here / "gop_frag.mp4")],
        check=True,
    )
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(here / "gop_vp9.webm"), "-c", "copy",
         str(here / "gop_vp9.mp4")],
        check=True,
    )


def read_vint(data: bytes, pos: int, keep_marker: bool) -> tuple[int, int]:
    """An EBML variable-length integer at `pos`: (value, length)."""
    first = data[pos]
    length = 8 - first.bit_length() + 1
    value = first if keep_marker else first & (0xFF >> length)
    for b in data[pos + 1 : pos + length]:
        value = (value << 8) | b
    return value, length


def simple_blocks(data: bytes, start: int, end: int):
    """Offsets of SimpleBlock payloads under Segment > Cluster, in order."""
    pos = start
    while pos < end:
        element, n = read_vint(data, pos, True)
        size, m = read_vint(data, pos + n, False)
        body = pos + n + m
        if element in (0x18538067, 0x1F43B675):  # Segment, Cluster: descend
            yield from simple_blocks(data, body, min(body + size, end))
        elif element == 0xA3:  # SimpleBlock
            yield body
        pos = body + size


def elements(data: bytes, start: int, end: int):
    """(ID, offset, data offset, size) of the elements in [start, end)."""
    pos = start
    while pos < end:
        element, n = read_vint(data, pos, True)
        size, m = read_vint(data, pos + n, False)
        yield element, pos, pos + n + m, size
        pos += n + m + size


def write_size(data: bytearray, offset: int, size: int) -> None:
    """Rewrite the size of the element at `offset` in as many bytes."""
    at = offset + read_vint(data, offset, True)[1]
    length = read_vint(data, at, False)[1]
    data[at : at + length] = ((1 << (7 * length)) | size).to_bytes(length, "big")


def group_blocks(src: Path, dst: Path, groups: list[tuple[bool, int, int | None]]) -> None:
    """Put the last blocks in BlockGroups, one per (BlockDuration first, its
    ms, a new block time in ms or None), and void the segment Duration."""
    data = src.read_bytes()
    [(_, segment, segment_data, segment_size)] = [
        e for e in elements(data, 0, len(data)) if e[0] == 0x18538067
    ]
    top = {e[0]: e for e in elements(data, segment_data, segment_data + segment_size)}
    _, cluster, cluster_data, cluster_size = top[0x1F43B675]
    blocks = list(elements(data, cluster_data, cluster_data + cluster_size))
    blocks = blocks[-len(groups) :]
    out = bytearray(data[: blocks[0][1]])
    for (_, block, block_data, block_size), (first, ms, time) in zip(blocks, groups):
        assert data[block] == 0xA3 and data[block_data + 3] & 0x80 == 0, "a SimpleBlock, not a keyframe"
        # A Block (same size byte and payload; no flag it sets) and its BlockDuration.
        inner = bytearray([0xA1]) + data[block + 1 : block_data + block_size]
        if time is not None:
            # After the track number (one byte), in a cluster at time 0.
            assert data[block_data] == 0x81
            at = block_data - block + 1
            inner[at : at + 2] = time.to_bytes(2, "big")
        duration = bytes([0x9B, 0x82]) + ms.to_bytes(2, "big")
        body = duration + inner if first else inner + duration
        out += bytes([0xA0, 0x80 | len(body)]) + body
    end = blocks[-1][2] + blocks[-1][3]
    grow = len(out) - end
    out += data[end:]
    write_size(out, cluster, cluster_size + grow)
    write_size(out, segment, segment_size + grow)
    # Seeks to the elements after the cluster (the Cues) move with them.
    _, _, head_data, head_size = top[0x114D9B74]
    for _, _, seek_data, seek_size in elements(data, head_data, head_data + head_size):
        for field, _, at, size in elements(data, seek_data, seek_data + seek_size):
            position = int.from_bytes(data[at : at + size], "big")
            if field == 0x53AC and segment_data + position > cluster:
                out[at : at + size] = (position + grow).to_bytes(size, "big")
    # The segment Duration, voided in place.
    _, _, info_data, info_size = top[0x1549A966]
    for field, offset, at, size in elements(data, info_data, info_data + info_size):
        if field == 0x4489:
            void = at + size - offset - 2
            out[offset : at + size] = bytes([0xEC, 0x80 | void]) + bytes(void)
    dst.write_bytes(bytes(out))


def mark_invisible(src: Path, dst: Path, index: int) -> None:
    data = bytearray(src.read_bytes())
    block = list(simple_blocks(bytes(data), 0, len(data)))[index]
    # Payload: track number (1-byte vint for track 1), int16 timecode, flags.
    assert data[block] == 0x81, "expected track 1"
    data[block + 3] |= 0x08  # the invisible flag
    dst.write_bytes(bytes(data))


def patch_tkhd_size(path: Path, width: int, height: int) -> None:
    data = bytearray(path.read_bytes())
    at = data.index(b"tkhd")
    assert data[at + 4] == 0, "expected a version 0 tkhd"
    # After the fourcc: version/flags, creation, modification, track id,
    # reserved, duration, 8 reserved, layer, group, volume, reserved, matrix,
    # then 16.16 fixed-point width and height.
    data[at + 80 : at + 84] = (width << 16).to_bytes(4, "big")
    data[at + 84 : at + 88] = (height << 16).to_bytes(4, "big")
    path.write_bytes(bytes(data))


def patch_av01_size(src: Path, dst: Path, width: int, height: int) -> None:
    data = bytearray(src.read_bytes())
    at = data.index(b"av01", data.index(b"stsd"))
    # VisualSampleEntry after the fourcc: 6 reserved, data reference index,
    # pre_defined, reserved, 12 pre_defined, then 16-bit width and height.
    data[at + 28 : at + 30] = width.to_bytes(2, "big")
    data[at + 30 : at + 32] = height.to_bytes(2, "big")
    dst.write_bytes(bytes(data))


def patch_vp9_keyframe_size(src: Path, dst: Path, width: int, height: int) -> None:
    data = bytearray(src.read_bytes())
    frame = list(simple_blocks(bytes(data), 0, len(data)))[0] + 4
    # VP9 profile 0 keyframe: frame marker, profile, show_existing_frame,
    # frame type, show frame, error resilience (8 bits), then the sync code.
    assert data[frame] & 0xF4 == 0x80 and data[frame] & 0x02, "not a profile 0 keyframe"
    assert data[frame + 1 : frame + 4] == b"\x49\x83\x42", "no VP9 sync code"
    # Then colour space (3 bits) and range (1 bit), then width - 1 and
    # height - 1 as 16-bit fields: bits 36..52 and 52..68 of the frame.
    bits = int.from_bytes(data[frame : frame + 9], "big")
    total = 9 * 8
    for offset, value in ((36, width - 1), (52, height - 1)):
        shift = total - offset - 16
        bits = (bits & ~(0xFFFF << shift)) | (value << shift)
    data[frame : frame + 9] = bits.to_bytes(9, "big")
    dst.write_bytes(bytes(data))


def reference_rgb(path: Path) -> bytes:
    """BT.601 limited-range RGB of the first frame, nearest chroma."""
    with av.open(str(path)) as container:
        frame = next(container.decode(video=0))
    planes = []
    for plane in frame.planes:
        rows = np.frombuffer(bytes(plane), np.uint8).reshape(-1, plane.line_size)
        planes.append(rows[: plane.height, : plane.width].astype(np.float64))
    y, u, v = planes
    h, w = y.shape
    u = u[np.arange(h) // 2][:, np.arange(w) // 2]
    v = v[np.arange(h) // 2][:, np.arange(w) // 2]
    kr, kb = 0.299, 0.114
    kg = 1 - kr - kb
    yy = (y - 16) * 255 / 219
    cb = (u - 128) * 255 / 224
    cr = (v - 128) * 255 / 224
    r = yy + 2 * (1 - kr) * cr
    b = yy + 2 * (1 - kb) * cb
    g = yy - (2 * kb * (1 - kb) * cb + 2 * kr * (1 - kr) * cr) / kg
    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8).tobytes()


def ycbcr(rgb, kr: float, kb: float):
    """Limited-range Y'CbCr of an 8-bit RGB triple for a matrix (Kr, Kb)."""
    r, g, b = (c / 255 for c in rgb)
    y = kr * r + (1 - kr - kb) * g + kb * b
    return (
        16 + 219 * y,
        128 + 224 * (b - y) / (2 * (1 - kb)),
        128 + 224 * (r - y) / (2 * (1 - kr)),
    )


def write_bt709(path: Path, fmt: str, codec: str, options: dict) -> None:
    y, cb, cr = (round(v) for v in ycbcr(COLOR_709, 0.2126, 0.0722))
    # The same samples read with BT.601 must land well away from the colour.
    kr, kb = 0.299, 0.114
    yy, u, v = (y - 16) * 255 / 219, (cb - 128) * 255 / 224, (cr - 128) * 255 / 224
    as_601 = (yy + 2 * (1 - kr) * v, yy - (2 * kb * (1 - kb) * u + 2 * kr * (1 - kr) * v) / (1 - kr - kb), yy + 2 * (1 - kb) * u)
    assert max(abs(a - b) for a, b in zip(as_601, COLOR_709)) > 15, as_601
    with av.open(str(path), "w", format=fmt) as out:
        stream = out.add_stream(codec, rate=FPS, options=options)
        stream.width = stream.height = SIZE
        stream.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, FPS)
        for attr in ("colorspace", "color_primaries", "color_trc"):
            setattr(stream.codec_context, attr, 1)  # BT.709
        stream.codec_context.color_range = 1  # limited ("MPEG")
        for i in range(2):
            frame = av.VideoFrame(SIZE, SIZE, "yuv420p")
            for plane, value in zip(frame.planes, (y, cb, cr)):
                plane.update(bytes([value]) * (plane.line_size * plane.height))
            frame.colorspace, frame.color_range = 1, 1
            frame.pts = i
            frame.time_base = Fraction(1, FPS)
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


def main() -> None:
    here = Path(__file__).parent
    for name, fmt, codec, options in CLIPS:
        write(here / name, fmt, codec, options)
    write(here / "vp9_sar.mp4", "mp4", "libvpx-vp9", CLIPS[2][3], sar=Fraction(2, 1))
    patch_tkhd_size(here / "vp9_sar.mp4", 2 * SIZE, SIZE)
    write(here / "h264_quad.mp4", "mp4", "libx264", CLIPS[4][3], frames=quadrant_frame())
    write(here / "vp9_texture.webm", "webm", "libvpx-vp9", {"crf": "30", "b": "0"}, frames=texture_frames())
    mark_invisible(here / "vp9_texture.webm", here / "vp9_invisible.webm", 2)
    patch_vp9_keyframe_size(here / "vp9.webm", here / "vp9_huge.webm", 16384, 16384)
    group_blocks(here / "vp9.webm", here / "vp9_duration_after.webm", [(False, 500, None)])
    group_blocks(
        here / "vp9.webm", here / "vp9_duration_switch.webm", [(False, 100, None), (True, 500, None)]
    )
    group_blocks(
        here / "vp9.webm", here / "vp9_duration_same_time.webm", [(True, 500, None), (True, 100, 800)]
    )
    patch_av01_size(here / "av1.mp4", here / "av1_small_container.mp4", 128, 128)
    write(here / "vp9_offset.webm", "webm", "libvpx-vp9", CLIPS[1][3], start=5 * FPS)
    write_bt709(here / "vp9_709.webm", "webm", "libvpx-vp9", CLIPS[1][3])
    write_bt709(here / "h264_709.mp4", "mp4", "libx264", CLIPS[4][3])
    (here / "h264_quad.rgb").write_bytes(reference_rgb(here / "h264_quad.mp4"))
    write(here / "vp9_odd.webm", "webm", "libvpx-vp9", CLIPS[1][3], frames=quadrant_frame(130, 129))
    (here / "vp9_odd.rgb").write_bytes(reference_rgb(here / "vp9_odd.webm"))
    write_altref(here / "vp9_altref.webm")
    write(here / "av1_odd.mp4", "mp4", "libsvtav1", CLIPS[3][3], frames=quadrant_frame(130, 129))
    write_edit_lists(here)
    write_container_counts(here)
    write_odd_width(here)
    write_size_change(here)
    write_gops(here)
    for path in sorted(here.glob("*.*")):
        if path.suffix in (".mp4", ".webm"):
            print(f"{path.name}: {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
