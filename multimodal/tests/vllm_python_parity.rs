// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `vllm-python` wrapper against the installed vLLM's own processor
//! (`vllm_python_reference.py`) on the same prompt and media. Needs vLLM
//! (tested with `TESTED_VLLM_VERSION`) and, for each test, vLLM `EngineArgs`
//! JSON in an environment variable; processor files suffice, not weights:
//!
//! - `DYNAMO_MM_VLLM_VISION_ARGS`: an image and video model, with
//!   `limit_mm_per_prompt` of at least 2 images and 1 video (Qwen3-VL-2B);
//! - `DYNAMO_MM_VLLM_AUDIO_ARGS`: an audio model (Qwen3-ASR-0.6B);
//! - `DYNAMO_MM_VLLM_TEXT_ARGS`: a text-only model (Qwen3-0.6B).
//!
//! Pinned checkpoints: `Qwen/Qwen3-VL-2B-Instruct@89644892`,
//! `Qwen/Qwen3-ASR-0.6B@5eb14417` and `Qwen/Qwen3-0.6B@c1899de2`; download
//! `*.json`, `*.txt`, `*.jinja`, `*.model` and `*.tiktoken`. Install vLLM in a
//! venv (on CPU, with `--extra-index-url https://download.pytorch.org/whl/cpu`),
//! then set `PYO3_PYTHON` to its python, `PYTHONPATH` to its site-packages,
//! `LD_LIBRARY_PATH` to its `LIBDIR`, and put its `bin` first on `PATH`
//! (vLLM runs `sys.executable` subprocesses). Then
//! `cargo test -p dynamo-multimodal --features vllm-python --test vllm_python_parity -- --ignored --test-threads=1`;
//! without an NVIDIA GPU, add `--skip h264_video_matches_vllm_on_nvdec`. Run
//! `concurrent_loads_both_serve` alone first (`-- --ignored --exact
//! concurrent_loads_both_serve`): only in a fresh process do its loads race the
//! wrapper module's first run.

#![cfg(feature = "vllm-python")]

use dynamo_multimodal::MmError;
use dynamo_multimodal::video_decode::{Video, VideoDecodeLimits};
use dynamo_multimodal::vllm_python::{
    AudioWaveformInput, EncodedVideoInput, MediaInput, NativeVideoDecoder, RgbImageInput,
    VllmProcessorRequest, VllmPythonProcessor,
};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyModule};
use std::sync::OnceLock;

/// The crate's frames differ from OpenCV's by at most 2/255 per channel (it
/// converts YUV in f32, not with swscale). Normalized by a std of 0.5 that is
/// 0.016; resampling can add rounding, so allow 0.04.
const VIDEO_ATOL: f64 = 0.04;

struct Harness {
    wrapper: VllmPythonProcessor,
    reference: Py<PyAny>,
}

fn engine_args(var: &str) -> serde_json::Map<String, serde_json::Value> {
    let json = std::env::var(var)
        .unwrap_or_else(|_| panic!("set {var} to vLLM EngineArgs JSON; see this file's header"));
    serde_json::from_str(&json).unwrap_or_else(|e| panic!("{var}: {e}"))
}

impl Harness {
    fn new(var: &str) -> Self {
        let args = engine_args(var);
        let wrapper = VllmPythonProcessor::load(&args).unwrap();
        let reference = Python::with_gil(|py| {
            let module = PyModule::from_code_bound(
                py,
                include_str!("vllm_python_reference.py"),
                "vllm_python_reference.py",
                "vllm_python_reference",
            )
            .unwrap();
            let args = serde_json::Value::Object(args).to_string();
            module
                .getattr("Reference")
                .unwrap()
                .call1((args,))
                .unwrap()
                .unbind()
        });
        Self { wrapper, reference }
    }

    /// One placeholder per item, in request order, then a question.
    fn prompt(&self, media: &[MediaInput<'_>]) -> Vec<u32> {
        let placeholders = &self.wrapper.metadata().placeholders;
        let mut text: String = media
            .iter()
            .map(|item| {
                placeholders[item.modality()]
                    .as_deref()
                    .expect("a placeholder")
            })
            .collect();
        text.push_str("Describe this.");
        Python::with_gil(|py| {
            self.reference
                .call_method1(py, "tokenize", (text,))
                .and_then(|ids| ids.extract(py))
                .unwrap()
        })
    }

    /// Assert the wrapper's output equals vLLM's; return the largest float
    /// difference.
    fn check(&self, media: &[MediaInput<'_>], atol: f64) -> f64 {
        let ids = self.prompt(media);
        let ours = self
            .wrapper
            .prepare(VllmProcessorRequest::new(&ids, media))
            .unwrap();
        Python::with_gil(|py| {
            let reference = self.reference.bind(py);
            let output = reference
                .call_method1("apply", (ids.clone(), to_python(py, media)))
                .unwrap();
            let expected_ids: Vec<u32> = output.get_item(0).unwrap().extract().unwrap();
            assert_eq!(ours.prompt_token_ids, expected_ids, "expanded prompt");
            let expected = output.get_item(1).unwrap();
            assert_eq!(ours.items.len(), expected.len().unwrap(), "item count");
            let mut largest = 0f64;
            for (item, expected) in ours.items.iter().zip(expected.iter().unwrap()) {
                let expected = expected.unwrap();
                let placement: (String, usize, usize, usize, Option<Vec<bool>>) = (
                    expected.get_item(0).unwrap().extract().unwrap(),
                    expected.get_item(1).unwrap().extract().unwrap(),
                    expected.get_item(2).unwrap().extract().unwrap(),
                    expected.get_item(3).unwrap().extract().unwrap(),
                    expected.get_item(4).unwrap().extract().unwrap(),
                );
                assert_eq!(
                    (
                        item.modality.clone(),
                        item.item_index,
                        item.offset,
                        item.length,
                        item.is_embed.clone()
                    ),
                    placement,
                    "placement"
                );
                let (mismatches, diff): (Vec<String>, f64) = reference
                    .call_method1(
                        "compare",
                        (
                            PyBytes::new_bound(py, &item.kwargs_msgpack),
                            expected.get_item(5).unwrap(),
                            atol,
                        ),
                    )
                    .unwrap()
                    .extract()
                    .unwrap();
                assert!(
                    mismatches.is_empty(),
                    "{} item {}: {mismatches:?}",
                    item.modality,
                    item.item_index
                );
                largest = largest.max(diff);
            }
            largest
        })
    }
}

fn to_python<'py>(py: Python<'py>, media: &[MediaInput<'_>]) -> Bound<'py, PyList> {
    let list = PyList::empty_bound(py);
    for input in media {
        let item = PyDict::new_bound(py);
        item.set_item("modality", input.modality()).unwrap();
        match input {
            MediaInput::Image(image) => {
                item.set_item("width", image.width).unwrap();
                item.set_item("height", image.height).unwrap();
                item.set_item("pixels", PyBytes::new_bound(py, image.pixels))
                    .unwrap();
            }
            MediaInput::Video(video) => {
                item.set_item("data", PyBytes::new_bound(py, video.bytes))
                    .unwrap();
                item.set_item("fps", video.fps).unwrap();
            }
            MediaInput::Audio(audio) => {
                let bytes: Vec<u8> = audio.samples.iter().flat_map(|s| s.to_le_bytes()).collect();
                item.set_item("samples", PyBytes::new_bound(py, &bytes))
                    .unwrap();
                item.set_item("sample_rate", audio.sample_rate).unwrap();
            }
            _ => unreachable!("no other input kind"),
        }
        list.append(item).unwrap();
    }
    list
}

fn vision() -> &'static Harness {
    static HARNESS: OnceLock<Harness> = OnceLock::new();
    HARNESS.get_or_init(|| Harness::new("DYNAMO_MM_VLLM_VISION_ARGS"))
}

fn gradient(width: u32, height: u32) -> Vec<u8> {
    (0..height)
        .flat_map(|y| (0..width).flat_map(move |x| [x * 7 + y * 3, x * 2, y * 5 + 40]))
        .map(|v| (v % 256) as u8)
        .collect()
}

fn image(width: u32, height: u32, pixels: &[u8]) -> MediaInput<'_> {
    MediaInput::Image(RgbImageInput {
        width,
        height,
        pixels,
    })
}

fn video(bytes: &[u8], fps: Option<f64>) -> MediaInput<'_> {
    MediaInput::Video(EncodedVideoInput { bytes, fps })
}

fn fixture(name: &str) -> Vec<u8> {
    let path = format!(
        "{}/tests/fixtures/video_decode/{name}",
        env!("CARGO_MANIFEST_DIR")
    );
    std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

#[test]
#[ignore = "needs vLLM and DYNAMO_MM_VLLM_VISION_ARGS"]
fn images_match_vllm() {
    let (small, odd) = (gradient(64, 48), gradient(97, 53));
    vision().check(&[image(64, 48, &small)], 0.);
    vision().check(&[image(64, 48, &small), image(97, 53, &odd)], 0.);
}

#[test]
#[ignore = "needs vLLM and DYNAMO_MM_VLLM_VISION_ARGS"]
fn vp9_video_matches_vllm() {
    let (vp9, pixels) = (fixture("vp9.webm"), gradient(64, 48));
    for media in [
        vec![video(&vp9, None)],
        vec![video(&vp9, Some(2.))],
        vec![image(64, 48, &pixels), video(&vp9, None)],
    ] {
        let diff = vision().check(&media, VIDEO_ATOL);
        eprintln!("vp9: largest |diff| {diff}");
    }
}

#[test]
#[ignore = "needs vLLM, DYNAMO_MM_VLLM_VISION_ARGS and an NVIDIA GPU (NVDEC)"]
fn h264_video_matches_vllm_on_nvdec() {
    // Open-GOP B-frames, and an edit list that starts at 1.5 s.
    for name in ["gop_h264_open.mp4", "delay.mp4"] {
        let diff = vision().check(&[video(&fixture(name), None)], VIDEO_ATOL);
        eprintln!("{name}: largest |diff| {diff}");
    }
}

#[test]
#[ignore = "needs vLLM and DYNAMO_MM_VLLM_VISION_ARGS"]
fn corrupt_video_is_the_request_fault() {
    let ids = vision().prompt(&[video(b"not a video", None)]);
    let error = vision()
        .wrapper
        .prepare(VllmProcessorRequest::new(
            &ids,
            &[video(b"not a video", None)],
        ))
        .unwrap_err();
    assert!(matches!(error, MmError::InvalidInput { .. }), "{error}");
}

#[test]
#[ignore = "needs vLLM and DYNAMO_MM_VLLM_AUDIO_ARGS"]
fn audio_matches_vllm() {
    let audio = Harness::new("DYNAMO_MM_VLLM_AUDIO_ARGS");
    // The model's rate, and one vLLM resamples.
    for sample_rate in [16_000u32, 22_050] {
        let samples: Vec<f32> = (0..sample_rate)
            .map(|i| (i as f32 * 440. * std::f32::consts::TAU / sample_rate as f32).sin() * 0.3)
            .collect();
        let input = MediaInput::Audio(AudioWaveformInput {
            samples: &samples,
            sample_rate,
            channels: 1,
        });
        audio.check(&[input], 0.);
    }
}

/// Run alone (`-- --ignored concurrent_loads`), the two loads also race the
/// wrapper module's first run, which registers the video decoder backend.
#[test]
#[ignore = "needs vLLM, DYNAMO_MM_VLLM_VISION_ARGS and DYNAMO_MM_VLLM_AUDIO_ARGS"]
fn concurrent_loads_both_serve() {
    let [vision, audio] = ["DYNAMO_MM_VLLM_VISION_ARGS", "DYNAMO_MM_VLLM_AUDIO_ARGS"]
        .map(|var| std::thread::spawn(move || Harness::new(var)))
        .map(|load| load.join().unwrap());
    vision.check(&[video(&fixture("vp9.webm"), None)], VIDEO_ATOL);
    let samples: Vec<f32> = (0..16_000).map(|i| (i as f32 * 0.17).sin() * 0.3).collect();
    let input = MediaInput::Audio(AudioWaveformInput {
        samples: &samples,
        sample_rate: 16_000,
        channels: 1,
    });
    audio.check(&[input], 0.);
}

#[test]
#[ignore = "needs vLLM and DYNAMO_MM_VLLM_TEXT_ARGS"]
fn text_only_model_is_unsupported() {
    let vision = vision();
    let error = VllmPythonProcessor::load(&engine_args("DYNAMO_MM_VLLM_TEXT_ARGS"))
        .err()
        .expect("a text-only model has no multimodal processor");
    assert!(matches!(error, MmError::Unsupported { .. }), "{error}");
    // A failed load must leave processors already loaded working.
    vision.check(&[video(&fixture("vp9.webm"), None)], VIDEO_ATOL);
}

/// vLLM's loader picks frames from the source metadata, so the crate's probe
/// must report what vLLM's OpenCV backend reports, for edit lists, offsets and
/// B-frames too.
#[test]
#[ignore = "needs vLLM"]
fn video_probe_matches_vllm_opencv() {
    let names = [
        "vp9.webm",
        "vp9_offset.webm",
        "gop_vp9.webm",
        "h264_quad.mp4",
        "delay.mp4",
        "cut.mp4",
        "gop_h264_open.mp4",
        "av1.mp4",
    ];
    let mut mismatches = Vec::new();
    Python::with_gil(|py| {
        let opencv = py
            .import_bound("vllm.multimodal.video_decoders.opencv")
            .unwrap()
            .getattr("OpenCVVideoBackendMixin")
            .unwrap();
        let decoder = Py::new(py, NativeVideoDecoder::default()).unwrap();
        for name in names {
            let data = fixture(name);
            let (count, fps, _, _): (u64, f64, u32, u32) = decoder
                .call_method1(py, "probe", (PyBytes::new_bound(py, &data),))
                .unwrap()
                .extract(py)
                .unwrap();
            let source = opencv
                .call_method1("get_video_metadata", (PyBytes::new_bound(py, &data),))
                .unwrap();
            let expected: (u64, f64) = (
                source
                    .getattr("total_frames_num")
                    .unwrap()
                    .extract()
                    .unwrap(),
                source.getattr("original_fps").unwrap().extract().unwrap(),
            );
            let slice: &[u8] = &data;
            let info = Video::open(&slice, &VideoDecodeLimits::default())
                .unwrap()
                .info();
            eprintln!(
                "{name}: probe ({count}, {fps}), vLLM OpenCV {expected:?}, crate fps {} \
                 average_fps {} start {} duration {}",
                info.fps, info.average_fps, info.start_time, info.duration
            );
            if count != expected.0 || (fps - expected.1).abs() > 1e-3 * expected.1 {
                mismatches.push(name);
            }
        }
    });
    assert!(
        mismatches.is_empty(),
        "probe differs from vLLM: {mismatches:?}"
    );
}
