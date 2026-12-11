// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

fn wrapper() -> VllmPythonProcessor {
    Python::with_gil(|py| {
        let module = PyModule::from_code_bound(py, r#"
class Fake:
    def __init__(self): self.calls = 0
    def prepare(self, ids, media):
        if ids == [0]: raise ValueError('invalid prompt')
        for item in media:
            assert item == dict(modality='image', width=2, height=1, pixels=bytes([1,2,3,4,5,6]))
        self.calls += 1
        return ids + [self.calls], [('image', i, 1 + 3*i, 3, [True,False,True], b'opaque kwargs') for i in reversed(range(len(media)))]
"#, "fixture.py", "fixture").unwrap();
        VllmPythonProcessor {
            processor: Arc::new(Mutex::new(
                module.getattr("Fake").unwrap().call0().unwrap().unbind(),
            )),
            metadata: VllmProcessorMetadata {
                capabilities: HashMap::from([("image".into(), None)]),
                model_capabilities: HashMap::from([
                    ("image".into(), None),
                    ("video".into(), None),
                    ("audio".into(), None),
                ]),
                placeholders: HashMap::from([("image".into(), Some("<image>".into()))]),
                max_model_len: 100,
                dtype: "torch.bfloat16".into(),
                vllm_version: "test".into(),
            },
        }
    })
}
fn image() -> MediaInput<'static> {
    MediaInput::Image(RgbImageInput {
        width: 2,
        height: 1,
        pixels: &[1, 2, 3, 4, 5, 6],
    })
}

#[test]
fn rejects_truncated_empty_and_overflowing_rgb() {
    for (width, height, pixels) in [
        (2, 1, &[0u8; 5][..]),
        (0, 1, &[][..]),
        (u32::MAX, u32::MAX, &[][..]),
    ] {
        assert!(
            validate_rgb(&RgbImageInput {
                width,
                height,
                pixels
            })
            .is_err()
        );
    }
    assert!(
        validate_rgb(&RgbImageInput {
            width: 2,
            height: 1,
            pixels: &[0; 6]
        })
        .is_ok()
    );
}

#[test]
fn resident_export_preserves_association_masks_bytes_and_recovers_after_error() {
    let wrapper = wrapper();
    let inputs = [image(), image()];
    assert!(
        wrapper
            .prepare(VllmProcessorRequest::new(&[0], &inputs))
            .unwrap_err()
            .to_string()
            .contains("invalid prompt")
    );
    let first = wrapper
        .prepare(VllmProcessorRequest::new(&[9], &inputs))
        .unwrap();
    let second = wrapper
        .clone()
        .prepare(VllmProcessorRequest::new(&[9], &inputs))
        .unwrap();
    assert_eq!(first.prompt_token_ids, [9, 1]);
    assert_eq!(second.prompt_token_ids, [9, 2]);
    assert_eq!(first.items[0].modality, "image");
    assert_eq!(first.items[0].item_index, 1);
    assert_eq!(first.items[0].kwargs_msgpack, b"opaque kwargs");
    assert_eq!(first.items[0].is_embed, Some(vec![true, false, true]));
    assert_eq!((first.items[0].offset, first.items[0].length), (4, 3));
}

#[test]
fn invalid_video_audio_are_rejected_before_python() {
    let wrapper = wrapper();
    let empty = [MediaInput::Video(EncodedVideoInput {
        bytes: &[],
        fps: None,
    })];
    let zero_fps = [MediaInput::Video(EncodedVideoInput {
        bytes: &[0],
        fps: Some(0.),
    })];
    let audio = [MediaInput::Audio(AudioWaveformInput {
        samples: &[f32::NAN],
        sample_rate: 16000,
        channels: 1,
    })];
    for media in [&empty[..], &zero_fps[..], &audio[..]] {
        assert!(matches!(
            wrapper.prepare(VllmProcessorRequest::new(&[9], media)),
            Err(MmError::InvalidInput { .. })
        ));
    }
}

#[test]
fn encoded_video_and_audio_pcm_cross_python() {
    let mut wrapper = wrapper();
    wrapper.metadata.capabilities.insert("video".into(), None);
    wrapper.metadata.capabilities.insert("audio".into(), None);
    wrapper.processor = Python::with_gil(|py| {
        let module = PyModule::from_code_bound(
            py,
            r#"
import struct
class Fake:
    def prepare(self, ids, media):
        v, a = media
        assert v['modality'] == 'video'
        assert v['data'] == b'mp4' and v['fps'] == 2
        assert a['modality'] == 'audio'
        assert a['sample_rate'] == 22050 and struct.unpack('<ff', a['samples']) == (0.25,-0.5)
        return ids, [('audio',0,5,2,None,b'audio'),('video',0,1,4,None,b'video')]
"#,
            "fixture.py",
            "fixture",
        )
        .unwrap();
        Arc::new(Mutex::new(
            module.getattr("Fake").unwrap().call0().unwrap().unbind(),
        ))
    });
    let media = [
        MediaInput::Video(EncodedVideoInput {
            bytes: b"mp4",
            fps: Some(2.),
        }),
        MediaInput::Audio(AudioWaveformInput {
            samples: &[0.25, -0.5],
            sample_rate: 22050,
            channels: 1,
        }),
    ];
    let output = wrapper
        .prepare(VllmProcessorRequest::new(&[9], &media))
        .unwrap();
    assert_eq!(output.items[0].modality, "audio");
    assert_eq!(output.items[1].modality, "video");
}

#[test]
fn export_association_is_modality_local_and_independent_of_output_order() {
    let counts = HashMap::from([
        ("image".into(), 2),
        ("video".into(), 1),
        ("audio".into(), 1),
    ]);
    let values = [("audio", 0), ("image", 1), ("video", 0), ("image", 0)]
        .into_iter()
        .map(|(m, i)| (m.into(), i, 10, 2, None, vec![i as u8]))
        .collect();
    let result = decode_exports(values, &counts).unwrap();
    assert_eq!(
        result
            .iter()
            .map(|i| (i.modality.as_str(), i.item_index))
            .collect::<Vec<_>>(),
        [("audio", 0), ("image", 1), ("video", 0), ("image", 0)]
    );
}

#[test]
fn missing_duplicate_out_of_range_and_unassociated_exports_fail() {
    let counts = HashMap::from([("image".into(), 1)]);
    for values in [
        vec![],
        vec![("image".into(), 1, 0, 1, None, vec![])],
        vec![("audio".into(), 0, 0, 1, None, vec![])],
    ] {
        assert!(decode_exports(values, &counts).is_err());
    }
    let counts = HashMap::from([("image".into(), 2)]);
    assert!(
        decode_exports(
            vec![
                ("image".into(), 0, 0, 1, None, vec![]),
                ("image".into(), 0, 1, 1, None, vec![])
            ],
            &counts
        )
        .is_err()
    );
}

#[test]
fn declared_input_limit_is_checked_before_python() {
    let mut wrapper = wrapper();
    wrapper
        .metadata
        .capabilities
        .insert("image".into(), Some(1));
    assert!(matches!(
        wrapper.prepare(VllmProcessorRequest::new(&[9], &[image(), image()])),
        Err(MmError::LimitExceeded { .. })
    ));
    assert_eq!(
        wrapper
            .prepare(VllmProcessorRequest::new(&[9], &[image()]))
            .unwrap()
            .prompt_token_ids,
        [9, 1]
    );
}

#[test]
fn native_decoder_rejects_garbage_without_panicking() {
    Python::with_gil(|py| {
        let decoder = Py::new(py, NativeVideoDecoder::default()).unwrap();
        let decoder = decoder.bind(py);
        assert!(
            decoder
                .call_method1("probe", (PyBytes::new_bound(py, b"not a video"),))
                .is_err()
        );
        assert!(
            decoder
                .call_method1(
                    "decode",
                    (PyBytes::new_bound(py, b"not a video"), vec![0u64])
                )
                .is_err()
        );
    });
}

/// vLLM's loader samples frames from this `(frame_count, fps)`. Recorded from
/// vLLM 0.35.0 `OpenCVVideoBackendMixin.get_video_metadata`; the ignored
/// `vllm_python_parity::video_probe_matches_vllm_opencv` re-checks it live.
#[test]
fn probe_matches_vllm_opencv() {
    let recorded = [
        ("vp9.webm", 10, 10.0),
        ("vp9_offset.webm", 10, 10.0),
        ("gop_vp9.webm", 40, 10.0),
        ("h264_quad.mp4", 1, 10.0),
        ("delay.mp4", 40, 10.0),
        ("cut.mp4", 105, 10.0),
        ("gop_h264_open.mp4", 40, 10.0),
        ("av1.mp4", 10, 10.0),
    ];
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/video_decode");
    Python::with_gil(|py| {
        let decoder = Py::new(py, NativeVideoDecoder::default()).unwrap();
        for (name, frames, fps) in recorded {
            let data = std::fs::read(dir.join(name)).unwrap();
            let (count, rate, _, _): (u64, f64, u32, u32) = decoder
                .call_method1(py, "probe", (PyBytes::new_bound(py, &data),))
                .and_then(|probe| probe.extract(py))
                .unwrap();
            assert_eq!((count, rate), (frames, fps), "{name}");
        }
    });
}

#[test]
fn decode_order_keeps_the_loaders_order_and_repeats() {
    assert_eq!(decode_order(&[0, 2, 5]), (vec![0, 2, 5], None));
    assert_eq!(
        decode_order(&[5, 0, 5, 2, 0]),
        (vec![0, 2, 5], Some(vec![2, 0, 2, 1, 0]))
    );
    assert_eq!(decode_order(&[]), (vec![], None));
}

/// vLLM's loaders may ask for frames out of order or more than once.
#[test]
fn decoder_returns_frames_in_the_requested_order() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/video_decode/vp9.webm");
    let data = std::fs::read(path).unwrap();
    Python::with_gil(|py| {
        let decoder = Py::new(py, NativeVideoDecoder::default()).unwrap();
        let decode = |indices: Vec<u64>| -> Vec<u8> {
            let (rgb, count, _, _): (Vec<u8>, usize, usize, usize) = decoder
                .call_method1(
                    py,
                    "decode",
                    (PyBytes::new_bound(py, &data), indices.clone()),
                )
                .and_then(|out| out.extract(py))
                .unwrap();
            assert_eq!(count, indices.len());
            rgb
        };
        let requested = [7, 2, 7, 0];
        let one_by_one: Vec<u8> = requested.iter().flat_map(|&i| decode(vec![i])).collect();
        assert_eq!(decode(requested.to_vec()), one_by_one);
    });
}

#[test]
fn python_value_errors_are_request_faults_and_others_are_internal() {
    let wrapper = wrapper();
    // The fixture raises ValueError for prompt [0].
    let error = wrapper
        .prepare(VllmProcessorRequest::new(&[0], &[image()]))
        .unwrap_err();
    assert!(matches!(error, MmError::InvalidInput { .. }), "{error}");
    assert!(matches!(
        from_py(PyRuntimeError::new_err("cuda"), "processing"),
        MmError::Internal { .. }
    ));
    Python::with_gil(|py| {
        assert!(to_py(MmError::internal("nvdec")).is_instance_of::<PyRuntimeError>(py));
        assert!(to_py(MmError::invalid_input("bad")).is_instance_of::<PyValueError>(py));
    });
}

#[test]
fn load_errors_name_their_cause() {
    Python::with_gil(|py| {
        let module = PyModule::from_code_bound(
            py,
            "class UnsupportedModel(Exception): pass",
            "fixture.py",
            "fixture",
        )
        .unwrap();
        let unsupported = module
            .getattr("UnsupportedModel")
            .unwrap()
            .call1(("text-only",))
            .unwrap();
        let classify = |error| load_error(py, Some(&module), error);
        assert!(matches!(
            classify(PyErr::from_value_bound(unsupported)),
            MmError::Unsupported { .. }
        ));
        let incompatible = classify(PyImportError::new_err("no module named vllm"));
        assert!(matches!(incompatible, MmError::Internal { .. }));
        assert!(incompatible.to_string().contains(TESTED_VLLM_VERSION));
        assert!(matches!(
            classify(PyAttributeError::new_err("_BACKEND_OPTION_DEFAULTS")),
            MmError::Internal { .. }
        ));
        assert!(matches!(
            classify(PyValueError::new_err("unknown dtype")),
            MmError::InvalidInput { .. }
        ));
        assert!(matches!(
            classify(PyRuntimeError::new_err("cuda")),
            MmError::Internal { .. }
        ));
    });
}

#[test]
fn load_without_vllm_is_an_internal_error() {
    let installed = Python::with_gil(|py| py.import_bound("vllm").is_ok());
    if installed {
        eprintln!("skipped: vLLM is installed");
        return;
    }
    let args = serde_json::json!({"model": "any"});
    let error = VllmPythonProcessor::load(args.as_object().unwrap())
        .err()
        .expect("load must fail without vLLM");
    assert!(matches!(error, MmError::Internal { .. }), "{error}");
    assert!(error.to_string().contains("not installed"), "{error}");
}

#[test]
fn decoder_error_kinds_survive_python_wrapping() {
    Python::with_gil(|py| {
        let module = PyModule::from_code_bound(
            py,
            r#"
def explicit(error):
    try:
        raise error
    except Exception as inner:
        raise ValueError("could not load the video") from inner

def implicit(error):
    try:
        raise error
    except Exception:
        raise RuntimeError("could not load the video")

def suppressed(error):
    try:
        raise error
    except Exception:
        raise RuntimeError("could not load the video") from None
"#,
            "fixture.py",
            "fixture",
        )
        .unwrap();
        let wrapped = |how: &str, error: MmError| {
            let error = to_py(error).into_value(py);
            let raised = module.getattr(how).unwrap().call1((error,)).unwrap_err();
            from_py(raised, "processing")
        };
        for how in ["explicit", "implicit"] {
            assert!(matches!(
                wrapped(how, MmError::unsupported("no NVDEC")),
                MmError::Unsupported { .. }
            ));
            assert!(matches!(
                wrapped(how, MmError::limit_exceeded("too many frames")),
                MmError::LimitExceeded { .. }
            ));
            assert!(matches!(
                wrapped(how, MmError::invalid_input("corrupt")),
                MmError::InvalidInput { .. }
            ));
        }
        // `from None` hides the decoder's error, so the outer one decides.
        assert!(matches!(
            wrapped("suppressed", MmError::invalid_input("corrupt")),
            MmError::Internal { .. }
        ));
    });
}

#[test]
fn a_panic_in_another_call_does_not_disable_the_processor() {
    let wrapper = wrapper();
    let processor = wrapper.processor.clone();
    let _ = std::thread::spawn(move || {
        let _guard = processor.lock().unwrap();
        panic!("poison the lock");
    })
    .join();
    assert!(wrapper.processor.is_poisoned());
    assert!(
        wrapper
            .prepare(VllmProcessorRequest::new(&[9], &[image()]))
            .is_ok()
    );
}
