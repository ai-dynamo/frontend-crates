// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A decode on [`VideoBackend::Cpu`] must never load the NVIDIA driver: a
//! host that keeps video on the CPU (`ai-dynamo/dynamo`'s frontend) must not
//! get a CUDA context on GPU 0 because a GPU happens to be visible.
//!
//! Guarded from the outside (the libraries mapped into the process) rather
//! than by inspecting the code. Lives in its own test binary so no other
//! test's NVDEC attempt loads the driver into this process first. Needs
//! libvpx, like the crate's other CPU decode tests.

#![cfg(all(target_os = "linux", feature = "video-decode"))]

use dynamo_multimodal::MmError;
use dynamo_multimodal::video_decode::{
    RgbConversion, Video, VideoBackend, VideoCodec, VideoCodecs, VideoDecodeLimits,
    cpu_decoder_unavailable, decode_frames_from, decode_sampled,
};

fn fixture(name: &str) -> Vec<u8> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/video_decode")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// Whether a library whose file name contains `name` is mapped into this
/// process.
fn mapped(name: &str) -> bool {
    std::fs::read_to_string("/proc/self/maps")
        .expect("procfs")
        .lines()
        .any(|line| {
            line.rsplit('/')
                .next()
                .is_some_and(|file| file.contains(name))
        })
}

#[test]
fn a_cpu_only_decode_never_loads_the_nvidia_driver() {
    // The host's own check that the CPU decoder is installed: it loads
    // libvpx, and no driver either.
    assert!(!mapped("libvpx"), "libvpx is mapped before any decode");
    assert_eq!(cpu_decoder_unavailable(), None);
    assert!(mapped("libvpx"), "the check did not load libvpx");
    for driver in ["libcuda", "libnvcuvid"] {
        assert!(!mapped(driver), "the CPU decoder check loaded {driver}");
    }

    let mut limits = VideoDecodeLimits::default();
    limits.backend = VideoBackend::Cpu;
    limits.codecs = VideoCodecs::only(&[VideoCodec::Vp8, VideoCodec::Vp9]);
    for name in ["vp8.webm", "vp9.webm", "vp9.mp4"] {
        let bytes = fixture(name);
        let frames = decode_sampled(&bytes, 10, &limits).unwrap();
        assert_eq!(frames.frame_count(), 10, "{name}");
        let video = Video::open(&bytes, &limits).unwrap();
        let again = video.decode(&[0, 9], None, &limits).unwrap();
        assert!(again.frame(1) == frames.frame(9), "{name}");
        // The other entry points take the decoder from the limits too: one
        // that used `VideoBackend::Auto` would load the driver for VP9 on a
        // host that has it, which the check below catches.
        let from = decode_frames_from(&bytes, &[0, 9], None, &limits).unwrap();
        assert!(from.frame(1) == frames.frame(9), "{name}");
        let sampled = video.decode_sampled(10, &limits).unwrap();
        assert!(sampled.frame(9) == frames.frame(9), "{name}");
        let lenient = video
            .decode_lenient(&[0, 9], None, &limits, RgbConversion::Float)
            .unwrap();
        assert!(lenient.frames.frame(1) == frames.frame(9), "{name}");
        assert_eq!(lenient.dropped, 0, "{name}");
    }
    // Codecs the set leaves out, and codecs libvpx does not decode when the
    // set lets them in: refused, and still without the driver.
    for name in ["h264.mp4", "hevc.mp4", "av1.mp4"] {
        let bytes = fixture(name);
        let r = decode_sampled(&bytes, 1, &limits);
        assert!(
            matches!(r, Err(MmError::Unsupported { .. })),
            "{name}: {r:?}"
        );
        let mut any_codec = limits;
        any_codec.codecs = VideoCodecs::ALL;
        let r = decode_sampled(&bytes, 1, &any_codec);
        assert!(
            matches!(r, Err(MmError::Unsupported { .. })),
            "{name}: {r:?}"
        );
    }
    // The check sees libraries loaded at runtime: libvpx is one.
    assert!(
        mapped("libvpx"),
        "libvpx decoded the frames but is not mapped"
    );
    for driver in ["libcuda", "libnvcuvid"] {
        assert!(!mapped(driver), "a CPU-only decode loaded {driver}");
    }

    // Control, not asserted (it depends on the host): the default backend
    // tries NVDEC first for VP9, which loads the driver where one is installed.
    let auto = decode_sampled(&fixture("vp9.webm"), 10, &VideoDecodeLimits::default());
    eprintln!(
        "after a VideoBackend::Auto decode ({}): libcuda mapped = {}, libnvcuvid mapped = {}",
        auto.map_or_else(|e| format!("failed: {e}"), |_| "decoded".into()),
        mapped("libcuda"),
        mapped("libnvcuvid")
    );
}
