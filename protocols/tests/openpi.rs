// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `experimental::openpi` against frames captured from a vLLM-Omni server.
//! See `fixtures/openpi/README.md` for how each frame was produced.
#![cfg(feature = "experimental-openpi")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::borrow::Cow;
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use dynamo_protocols::experimental::openpi::{
    Actions, ByteOrder, DEFAULT_SESSION_ID, DType, DTypeKind, Endpoint, Error, ErrorReply,
    MAX_PAYLOAD_BYTES, NdArray, Observation, PATH, PolicyServerConfig, RequestEnvelope, ResetReply,
    SamplingParams, ScalarValue, ServerMessage, TextError, Value,
};

// --- per-thread allocation counter -----------------------------------------

thread_local! {
    static ALLOCATIONS: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
}

struct CountingAllocator;

// SAFETY: defers to `System`; the counter is a const-initialized thread local
// without a destructor, so touching it never allocates.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|cell| {
            let (count, bytes) = cell.get();
            cell.set((count + 1, bytes + layout.size()));
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATIONS.with(|cell| {
            let (count, bytes) = cell.get();
            cell.set((count + 1, bytes + new_size));
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

/// `(allocation calls, bytes requested)` made by `f` on this thread.
fn allocations<T>(f: impl FnOnce() -> T) -> (T, (usize, usize)) {
    let before = ALLOCATIONS.with(Cell::get);
    let out = f();
    let after = ALLOCATIONS.with(Cell::get);
    (out, (after.0 - before.0, after.1 - before.1))
}

// --- fixtures ---------------------------------------------------------------

macro_rules! fixture {
    ($name:literal) => {
        include_bytes!(concat!("fixtures/openpi/", $name)).as_slice()
    };
}

const HANDSHAKE: &[u8] = fixture!("handshake.msgpack");
const INFER_OPENPI: &[u8] = fixture!("infer_openpi.request.msgpack");
const INFER_OPENPI_REPLY: &[u8] = fixture!("infer_openpi.reply.msgpack");
const INFER_LEGACY: &[u8] = fixture!("infer_legacy.request.msgpack");
const INFER_LEGACY_REPLY: &[u8] = fixture!("infer_legacy.reply.msgpack");
const INFER_NO_ENDPOINT: &[u8] = fixture!("infer_no_endpoint.request.msgpack");
const INFER_UNKNOWN_ENDPOINT: &[u8] = fixture!("infer_unknown_endpoint.request.msgpack");
const INFER_OPENPI_SCALAR_SEED: &[u8] = fixture!("infer_openpi_scalar_seed.request.msgpack");
const INFER_LEGACY_SCALAR_SEED: &[u8] = fixture!("infer_legacy_scalar_seed.request.msgpack");
const RESET: &[u8] = fixture!("reset.request.msgpack");
const RESET_REPLY: &[u8] = fixture!("reset.reply.msgpack");
const ERROR_INVALID_PAYLOAD: &[u8] = fixture!("error_invalid_payload.request.msgpack");
const ERROR_INVALID_PAYLOAD_REPLY: &[u8] = fixture!("error_invalid_payload.reply.msgpack");
const ERROR_INTERNAL: &[u8] = fixture!("error_internal.request.msgpack");
const ERROR_INTERNAL_REPLY: &[u8] = fixture!("error_internal.reply.msgpack");
const ERROR_NUM_SAMPLES: &[u8] = fixture!("error_num_samples.request.msgpack");

/// Requests whose top-level value is a map.
const MAP_REQUESTS: &[(&str, &[u8])] = &[
    ("infer_openpi", INFER_OPENPI),
    ("infer_legacy", INFER_LEGACY),
    ("infer_no_endpoint", INFER_NO_ENDPOINT),
    ("infer_unknown_endpoint", INFER_UNKNOWN_ENDPOINT),
    ("infer_openpi_scalar_seed", INFER_OPENPI_SCALAR_SEED),
    ("infer_legacy_scalar_seed", INFER_LEGACY_SCALAR_SEED),
    ("reset", RESET),
    ("error_internal", ERROR_INTERNAL),
    ("error_num_samples", ERROR_NUM_SAMPLES),
];

const REPLIES: &[(&str, &[u8])] = &[
    ("infer_openpi", INFER_OPENPI_REPLY),
    ("infer_legacy", INFER_LEGACY_REPLY),
    ("reset", RESET_REPLY),
    ("error_invalid_payload", ERROR_INVALID_PAYLOAD_REPLY),
    ("error_internal", ERROR_INTERNAL_REPLY),
];

fn all_frames() -> Vec<(&'static str, &'static [u8])> {
    let mut frames = vec![
        ("handshake", HANDSHAKE),
        ("error_invalid_payload", ERROR_INVALID_PAYLOAD),
    ];
    frames.extend_from_slice(MAP_REQUESTS);
    frames.extend_from_slice(REPLIES);
    frames
}

// --- MessagePack builders for hand-made frames -------------------------------

fn map(len: usize) -> Vec<u8> {
    assert!(len < 16);
    vec![0x80 | len as u8]
}

fn put_str(out: &mut Vec<u8>, text: &str) {
    if text.len() < 32 {
        out.push(0xa0 | text.len() as u8);
    } else {
        out.extend_from_slice(&[0xd9, u8::try_from(text.len()).unwrap()]);
    }
    out.extend_from_slice(text.as_bytes());
}

fn put_bin(out: &mut Vec<u8>, data: &[u8]) {
    out.push(0xc6);
    out.extend_from_slice(&u32::try_from(data.len()).unwrap().to_be_bytes());
    out.extend_from_slice(data);
}

fn put_u32(out: &mut Vec<u8>, value: u32) {
    out.push(0xce);
    out.extend_from_slice(&value.to_be_bytes());
}

fn put_shape(out: &mut Vec<u8>, shape: &[u32]) {
    out.push(0x90 | shape.len() as u8);
    for dim in shape {
        put_u32(out, *dim);
    }
}

fn put_array(out: &mut Vec<u8>, legacy: bool, dtype: &str, shape: &[u32], data: &[u8]) {
    if legacy {
        out.extend(map(5));
        put_bin(out, b"nd");
        out.push(0xc3);
        put_bin(out, b"type");
        put_str(out, dtype);
        put_bin(out, b"kind");
        put_bin(out, &dtype.as_bytes()[1..2]);
        put_bin(out, b"shape");
        put_shape(out, shape);
        put_bin(out, b"data");
        put_bin(out, data);
    } else {
        out.extend(map(4));
        put_bin(out, b"__ndarray__");
        out.push(0xc3);
        put_bin(out, b"data");
        put_bin(out, data);
        put_bin(out, b"dtype");
        put_str(out, dtype);
        put_bin(out, b"shape");
        put_shape(out, shape);
    }
}

/// A full-size DROID request: three 540x640 RGB images plus state, about
/// 3.1 MB, with the routing keys last so a peek has to cross every array.
fn full_size_request(legacy: bool) -> Vec<u8> {
    let mut state = 0x9e37_79b9_u32;
    let image: Vec<u8> = (0..540 * 640 * 3)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        })
        .collect();
    let mut out = map(9);
    put_str(&mut out, "prompt");
    put_str(&mut out, "pick up the banana and place it in the bowl");
    for key in [
        "observation/wrist_image_left",
        "observation/exterior_image_1_left",
        "observation/exterior_image_2_left",
    ] {
        put_str(&mut out, key);
        put_array(&mut out, legacy, "|u1", &[540, 640, 3], &image);
    }
    put_str(&mut out, "observation/joint_position");
    put_array(&mut out, legacy, "<f4", &[7], &[0u8; 28]);
    put_str(&mut out, "observation/gripper_position");
    put_array(&mut out, legacy, "<f4", &[1], &[0u8; 4]);
    put_str(&mut out, "endpoint");
    put_str(&mut out, "infer");
    put_str(&mut out, "session_id");
    put_str(&mut out, "robot-7");
    put_str(&mut out, "seed");
    put_u32(&mut out, 1234);
    out
}

/// A one-entry request map: `{key: <raw value bytes>}`.
fn request_with(key: &str, value: &[u8]) -> Vec<u8> {
    let mut out = map(1);
    put_str(&mut out, key);
    out.extend_from_slice(value);
    out
}

fn text(value: &str) -> Vec<u8> {
    let mut out = Vec::new();
    put_str(&mut out, value);
    out
}

// --- captured frames ----------------------------------------------------------

#[test]
fn path_matches_the_reference_route() {
    assert_eq!(PATH, "/v1/realtime/robot/openpi");
    assert_eq!(MAX_PAYLOAD_BYTES, 64 * 1024 * 1024);
}

#[test]
fn handshake_decodes() {
    let config = PolicyServerConfig::decode(HANDSHAKE).unwrap();
    assert_eq!(config.image_resolution(), Some((540, 640)));
    assert_eq!(config.get("n_external_cameras"), Some(&Value::Int(2)));
    assert_eq!(config.get("needs_wrist_camera"), Some(&Value::Bool(true)));
    assert_eq!(config.get("needs_stereo_camera"), Some(&Value::Bool(false)));
    assert_eq!(config.get("needs_session_id"), Some(&Value::Bool(true)));
    assert_eq!(
        config.get("action_space"),
        Some(&Value::Str("joint_position"))
    );
    assert_eq!(config.entries.len(), 6);
}

#[test]
fn every_captured_request_decodes_and_peek_agrees_with_full_decode() {
    for (name, frame) in MAP_REQUESTS {
        let observation = Observation::decode(frame).unwrap_or_else(|e| panic!("{name}: {e}"));
        let peeked = RequestEnvelope::peek(frame).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(peeked, observation.envelope().unwrap(), "{name}");
    }
    assert_eq!(
        Observation::decode(ERROR_INVALID_PAYLOAD),
        Err(Error::NotAMap)
    );
    assert_eq!(
        RequestEnvelope::peek(ERROR_INVALID_PAYLOAD),
        Err(Error::NotAMap)
    );
    // The frame itself is well-formed MessagePack.
    assert_eq!(
        Value::decode(ERROR_INVALID_PAYLOAD).unwrap(),
        Value::Array(vec![Value::Int(1), Value::Int(2), Value::Int(3)])
    );
}

#[test]
fn peek_reads_both_dialects() {
    let openpi = RequestEnvelope::peek(INFER_OPENPI).unwrap();
    assert_eq!(
        openpi,
        RequestEnvelope {
            endpoint: Endpoint::Infer,
            session_id: Some(Cow::Borrowed("robot-7")),
            seed: Some(1234),
            sampling_params: Some(SamplingParams {
                n: None,
                num_inference_steps: Some(2),
            }),
        }
    );
    let legacy = RequestEnvelope::peek(INFER_LEGACY).unwrap();
    assert_eq!(
        legacy,
        RequestEnvelope {
            endpoint: Endpoint::Infer,
            session_id: Some(Cow::Borrowed("robot-7")),
            seed: Some(1234),
            sampling_params: None,
        }
    );
    for envelope in [&openpi, &legacy] {
        assert!(matches!(envelope.session_id, Some(Cow::Borrowed(_))));
    }
}

#[test]
fn peek_treats_missing_and_unknown_endpoint_as_infer() {
    let missing = RequestEnvelope::peek(INFER_NO_ENDPOINT).unwrap();
    assert_eq!(missing, RequestEnvelope::default());
    assert_eq!(missing.endpoint, Endpoint::Infer);
    assert_eq!(missing.resolve_session_id(None), DEFAULT_SESSION_ID);
    assert_eq!(missing.resolve_session_id(Some("previous")), "previous");

    let unknown = RequestEnvelope::peek(INFER_UNKNOWN_ENDPOINT).unwrap();
    assert_eq!(unknown.endpoint, Endpoint::Infer);
    assert_eq!(unknown.seed, Some(1234));

    assert_eq!(
        RequestEnvelope::peek(RESET).unwrap().endpoint,
        Endpoint::Reset
    );
    assert_eq!(
        RequestEnvelope::peek(ERROR_INTERNAL).unwrap().endpoint,
        Endpoint::Infer
    );
}

#[test]
fn peek_reads_numpy_scalar_seeds_and_sample_count() {
    for frame in [INFER_OPENPI_SCALAR_SEED, INFER_LEGACY_SCALAR_SEED] {
        let envelope = RequestEnvelope::peek(frame).unwrap();
        assert_eq!(envelope.seed, Some(1234));
        assert_eq!(envelope.session_id.as_deref(), Some("s"));
        let observation = Observation::decode(frame).unwrap();
        let Some(Value::Scalar(scalar)) = observation.get("seed") else {
            panic!("seed is not a scalar marker");
        };
        assert_eq!(scalar.dtype.to_string(), "<i8");
        assert_eq!(scalar.value, ScalarValue::Int(1234));
    }
    assert_eq!(
        RequestEnvelope::peek(ERROR_NUM_SAMPLES)
            .unwrap()
            .sampling_params,
        Some(SamplingParams {
            n: Some(2),
            num_inference_steps: None,
        })
    );
}

#[test]
fn both_dialects_decode_to_the_same_observation() {
    let openpi = Observation::decode(INFER_OPENPI).unwrap();
    let legacy = Observation::decode(INFER_LEGACY).unwrap();
    assert_eq!(
        openpi.prompt(),
        Some("pick up the banana and place it in the bowl")
    );
    assert_eq!(openpi.prompt(), legacy.prompt());
    for key in [
        "observation/wrist_image_left",
        "observation/exterior_image_1_left",
        "observation/exterior_image_2_left",
    ] {
        let image = openpi.array(key).unwrap();
        assert_eq!(image.dtype.to_string(), "|u1");
        assert_eq!(image.shape, [8, 8, 3]);
        assert_eq!(image.data.len(), 192);
        assert_eq!(Some(image), legacy.array(key), "{key}");
    }
    let joints = openpi.array("observation/joint_position").unwrap();
    assert_eq!(
        (joints.dtype, joints.shape.as_slice()),
        (DType::F32_LE, &[7][..])
    );
    assert_eq!(Some(joints), legacy.array("observation/joint_position"));
    let gripper = openpi.array("observation/gripper_position").unwrap();
    assert_eq!(gripper.to_f32_vec().unwrap().len(), 1);
    assert_eq!(Some(gripper), legacy.array("observation/gripper_position"));

    // Array data points into the frame instead of being copied.
    let frame = INFER_OPENPI.as_ptr_range();
    assert!(frame.contains(&joints.data.as_ptr()));
}

#[test]
fn action_replies_decode() {
    for frame in [INFER_OPENPI_REPLY, INFER_LEGACY_REPLY] {
        let ServerMessage::Actions(Actions::Array(actions)) = ServerMessage::decode(frame).unwrap()
        else {
            panic!("not an action array");
        };
        assert_eq!(actions.dtype, DType::F32_LE);
        assert_eq!(actions.shape, [32, 8]);
        assert_eq!(actions.len(), 256);
        let values = actions.to_f32_vec().unwrap();
        assert_eq!(values.len(), 256);
        assert!(values.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn reset_and_error_replies_decode() {
    assert_eq!(
        ServerMessage::decode(RESET_REPLY).unwrap(),
        ServerMessage::Reset(ResetReply::SUCCESSFUL)
    );
    assert_eq!(
        ServerMessage::decode(ERROR_INVALID_PAYLOAD_REPLY).unwrap(),
        ServerMessage::Error(ErrorReply::INVALID_REQUEST_PAYLOAD)
    );
    assert_eq!(
        ServerMessage::decode(ERROR_INTERNAL_REPLY).unwrap(),
        ServerMessage::Error(ErrorReply::INTERNAL_INFERENCE_ERROR)
    );
}

#[test]
fn encoded_replies_match_the_reference_bytes() {
    for (name, frame) in REPLIES {
        let message = ServerMessage::decode(frame).unwrap();
        assert_eq!(message.encode().unwrap(), *frame, "{name}");
    }
    assert_eq!(
        ServerMessage::Error(ErrorReply::INVALID_REQUEST_PAYLOAD)
            .encode()
            .unwrap(),
        ERROR_INVALID_PAYLOAD_REPLY
    );
    assert_eq!(
        ServerMessage::Reset(ResetReply::SUCCESSFUL)
            .encode()
            .unwrap(),
        RESET_REPLY
    );
}

#[test]
fn named_actions_round_trip() {
    let data = [0u8; 16];
    let array = NdArray::new(DType::F32_LE, vec![2, 2], &data).unwrap();
    let message = ServerMessage::Actions(Actions::Named(vec![
        ("arm", array.clone()),
        ("gripper", array),
    ]));
    let frame = message.encode().unwrap();
    assert_eq!(ServerMessage::decode(&frame).unwrap(), message);
}

#[test]
fn policy_unavailable_text_frame() {
    let frame = include_str!("fixtures/openpi/policy_unavailable.text.json");
    let parsed: TextError = serde_json::from_str(frame).unwrap();
    assert_eq!(parsed, TextError::policy_unavailable());
    assert_eq!(serde_json::to_string(&parsed).unwrap(), frame);
}

// --- request semantics checked against the reference source -------------------

#[test]
fn endpoint_is_reset_only_for_the_string_reset() {
    let peek = |value: &[u8]| {
        RequestEnvelope::peek(&request_with("endpoint", value))
            .unwrap()
            .endpoint
    };
    assert_eq!(peek(&text("reset")), Endpoint::Reset);
    assert_eq!(peek(&text("infer")), Endpoint::Infer);
    assert_eq!(peek(&text("RESET")), Endpoint::Infer);
    assert_eq!(peek(&[0xc0]), Endpoint::Infer);
    assert_eq!(peek(&[0x01]), Endpoint::Infer);
    // bin "reset" is not the string "reset".
    assert_eq!(
        peek(&[0xc4, 5, b'r', b'e', b's', b'e', b't']),
        Endpoint::Infer
    );

    // A bin key is not the `endpoint` key.
    let mut frame = map(1);
    frame.extend_from_slice(&[0xc4, 8]);
    frame.extend_from_slice(b"endpoint");
    put_str(&mut frame, "reset");
    assert_eq!(
        RequestEnvelope::peek(&frame).unwrap().endpoint,
        Endpoint::Infer
    );

    // The last duplicate wins, as in a Python dict.
    let mut frame = map(2);
    put_str(&mut frame, "endpoint");
    put_str(&mut frame, "reset");
    put_str(&mut frame, "endpoint");
    put_str(&mut frame, "infer");
    assert_eq!(
        RequestEnvelope::peek(&frame).unwrap().endpoint,
        Endpoint::Infer
    );
}

#[test]
fn reset_ignores_the_other_keys() {
    let mut frame = map(3);
    put_str(&mut frame, "endpoint");
    put_str(&mut frame, "reset");
    put_str(&mut frame, "seed");
    put_str(&mut frame, "not a number");
    put_str(&mut frame, "sampling_params");
    frame.push(0x07);
    assert_eq!(
        RequestEnvelope::peek(&frame).unwrap(),
        RequestEnvelope {
            endpoint: Endpoint::Reset,
            ..RequestEnvelope::default()
        }
    );
}

#[test]
fn session_id_follows_python_truthiness() {
    // The resolved session id given a connection whose current session is "current".
    let peek = |value: &[u8]| {
        RequestEnvelope::peek(&request_with("session_id", value)).map(|envelope| {
            let resolved = envelope.resolve_session_id(Some("current")).to_owned();
            (envelope.session_id.is_some(), resolved)
        })
    };
    for falsy in [&[0xc0][..], &[0xa0], &[0x00], &[0xc2], &[0x90], &[0x80]] {
        assert_eq!(peek(falsy), Ok((false, "current".to_owned())));
    }
    assert_eq!(peek(&text("a")), Ok((true, "a".to_owned())));
    assert_eq!(peek(&[0x05]), Ok((true, "5".to_owned())));
    assert_eq!(peek(&[0xff]), Ok((true, "-1".to_owned())));
    assert!(matches!(
        peek(&[0xc3]),
        Err(Error::InvalidField {
            field: "session_id",
            ..
        })
    ));
}

#[test]
fn seed_accepts_what_python_int_accepts_for_numbers() {
    let peek = |value: &[u8]| RequestEnvelope::peek(&request_with("seed", value)).map(|e| e.seed);
    assert_eq!(peek(&[0xc0]), Ok(None));
    assert_eq!(peek(&[0x2a]), Ok(Some(42)));
    assert_eq!(peek(&[0xff]), Ok(Some(-1)));
    assert_eq!(peek(&[0xc3]), Ok(Some(1)));
    let mut float = vec![0xcb];
    float.extend_from_slice(&7.9f64.to_be_bytes());
    assert_eq!(peek(&float), Ok(Some(7)));
    let mut nan = vec![0xcb];
    nan.extend_from_slice(&f64::NAN.to_be_bytes());
    assert!(peek(&nan).is_err());
    let mut huge = vec![0xcf];
    huge.extend_from_slice(&u64::MAX.to_be_bytes());
    assert!(peek(&huge).is_err());
    assert!(peek(&text("12")).is_err());
}

#[test]
fn sampling_params_validation() {
    let peek = |inner: &[u8]| {
        RequestEnvelope::peek(&request_with("sampling_params", inner)).map(|e| e.sampling_params)
    };
    let with_n = |value: &[u8]| {
        let mut inner = map(1);
        put_str(&mut inner, "n");
        inner.extend_from_slice(value);
        inner
    };
    assert_eq!(peek(&[0xc0]), Ok(None));
    assert_eq!(peek(&[0x80]), Ok(None));
    assert_eq!(
        peek(&with_n(&[0x01])),
        Ok(Some(SamplingParams {
            n: Some(1),
            num_inference_steps: None,
        }))
    );
    // The reference rejects zero, negatives, booleans and floats.
    for bad in [&[0x00][..], &[0xff], &[0xc3], &[0xca, 0x3f, 0x80, 0, 0]] {
        assert!(
            matches!(
                peek(&with_n(bad)),
                Err(Error::InvalidField {
                    field: "sampling_params.n",
                    ..
                })
            ),
            "{bad:?}"
        );
    }
    assert!(peek(&[0x07]).is_err());
}

#[test]
fn dtype_parsing() {
    let f4 = DType::parse("<f4").unwrap();
    assert_eq!(f4, DType::F32_LE);
    assert_eq!(f4.to_string(), "<f4");
    assert_eq!(DType::parse("float32").unwrap().item_size, 4);
    assert_eq!(DType::parse(">i8").unwrap().byte_order, ByteOrder::Big);
    assert_eq!(DType::parse(">i8").unwrap().to_string(), ">i8");
    for (text, printed) in [
        ("|u1", "|u1"),
        ("uint8", "|u1"),
        ("|b1", "|b1"),
        ("bool", "|b1"),
    ] {
        assert_eq!(DType::parse(text).unwrap().to_string(), printed);
    }
    assert_eq!(DType::parse("<u2").unwrap().kind, DTypeKind::UInt);
    for unsupported in ["<c8", "|O", "|V8", "<f1", "<i3", "", "<", "<U4", "f"] {
        assert_eq!(
            DType::parse(unsupported),
            Err(Error::UnsupportedDtype(unsupported.to_owned())),
        );
    }
}

#[test]
fn marker_edge_cases() {
    fn decode(frame: &[u8]) -> Result<Option<NdArray<'_>>, Error> {
        Value::decode(frame).map(|value| value.as_ndarray().cloned())
    }

    // `str` marker keys, and `1` for the flag, are accepted like `bin` and `true`.
    let mut frame = map(4);
    put_str(&mut frame, "__ndarray__");
    frame.push(0x01);
    put_str(&mut frame, "data");
    put_bin(&mut frame, &[1, 2, 3, 4]);
    put_str(&mut frame, "dtype");
    put_str(&mut frame, "|u1");
    put_str(&mut frame, "shape");
    put_shape(&mut frame, &[2, 2]);
    let array = decode(&frame).unwrap().unwrap();
    assert_eq!(
        (array.shape.as_slice(), array.data),
        (&[2, 2][..], &[1, 2, 3, 4][..])
    );

    // The data length must match shape and dtype.
    let mut frame = Vec::new();
    put_array(&mut frame, false, "<f4", &[3], &[0u8; 8]);
    assert!(matches!(decode(&frame), Err(Error::InvalidNdArray(_))));

    // Complex arrays are rejected, as by the reference.
    let mut frame = Vec::new();
    put_array(&mut frame, false, "<c8", &[1], &[0u8; 8]);
    assert_eq!(
        decode(&frame),
        Err(Error::UnsupportedDtype("<c8".to_owned()))
    );

    // A flagged openpi marker with a field missing is an error, not a map.
    let mut frame = map(2);
    put_bin(&mut frame, b"__ndarray__");
    frame.push(0xc3);
    put_bin(&mut frame, b"data");
    put_bin(&mut frame, &[0]);
    assert!(matches!(decode(&frame), Err(Error::InvalidNdArray(_))));

    // Legacy markers: an empty kind (msgpack-numpy) is accepted, a wrong one is not,
    // and a map without `kind` is a plain map.
    let legacy = |kind: Option<&[u8]>| {
        let mut frame = map(4 + kind.is_some() as usize);
        put_bin(&mut frame, b"nd");
        frame.push(0xc3);
        put_bin(&mut frame, b"type");
        put_str(&mut frame, "<f4");
        if let Some(kind) = kind {
            put_bin(&mut frame, b"kind");
            put_bin(&mut frame, kind);
        }
        put_bin(&mut frame, b"shape");
        put_shape(&mut frame, &[1]);
        put_bin(&mut frame, b"data");
        put_bin(&mut frame, &[0u8; 4]);
        frame
    };
    assert!(decode(&legacy(Some(b""))).unwrap().is_some());
    assert!(decode(&legacy(Some(b"f"))).unwrap().is_some());
    assert!(matches!(
        decode(&legacy(Some(b"i"))),
        Err(Error::InvalidNdArray(_))
    ));
    assert!(matches!(
        decode(&legacy(Some(b"V"))),
        Err(Error::UnsupportedDtype(_))
    ));
    assert!(matches!(
        Value::decode(&legacy(None)).unwrap(),
        Value::Map(_)
    ));
}

// --- peek cost ----------------------------------------------------------------

#[test]
fn peek_on_a_full_size_observation_does_not_allocate() {
    for legacy in [false, true] {
        let frame = full_size_request(legacy);
        assert!(frame.len() > 3_000_000, "{}", frame.len());

        let (envelope, (calls, bytes)) = allocations(|| RequestEnvelope::peek(&frame).unwrap());
        assert_eq!((calls, bytes), (0, 0), "legacy={legacy}");
        assert_eq!(envelope.endpoint, Endpoint::Infer);
        assert_eq!(envelope.seed, Some(1234));
        let Some(Cow::Borrowed(session_id)) = envelope.session_id else {
            panic!("session id was copied");
        };
        assert_eq!(session_id, "robot-7");
        assert!(frame.as_ptr_range().contains(&session_id.as_ptr()));

        // The full decode borrows the image bytes too: it allocates only the
        // small entry and shape vectors.
        let (observation, (_, bytes)) = allocations(|| Observation::decode(&frame).unwrap());
        assert!(bytes < 16 * 1024, "full decode allocated {bytes} bytes");
        assert_eq!(observation.envelope().unwrap(), envelope);
        let image = observation.array("observation/wrist_image_left").unwrap();
        assert_eq!(image.shape, [540, 640, 3]);
        assert!(frame.as_ptr_range().contains(&image.data.as_ptr()));

        let iterations = 20_000;
        let start = Instant::now();
        for _ in 0..iterations {
            black_box(RequestEnvelope::peek(black_box(&frame)).unwrap());
        }
        let per_peek = start.elapsed() / iterations;
        let start = Instant::now();
        for _ in 0..200 {
            black_box(black_box(&frame).to_vec());
        }
        let per_copy = start.elapsed() / 200;
        println!(
            "peek legacy={legacy}: {} byte frame, {per_peek:?} per peek, 0 allocations \
             (copying the frame once: {per_copy:?})",
            frame.len()
        );
        // A peek that touched the payload would take at least a copy's time.
        assert!(per_peek.as_micros() < 50, "{per_peek:?}");
    }
}

// --- malformed input ------------------------------------------------------------

/// Runs every decoder; none may panic.
fn decode_everything(frame: &[u8]) -> bool {
    let results = [
        RequestEnvelope::peek(frame).is_ok(),
        Observation::decode(frame)
            .and_then(|o| o.envelope())
            .is_ok(),
        PolicyServerConfig::decode(frame).is_ok(),
        ServerMessage::decode(frame).is_ok(),
        Value::decode(frame).is_ok(),
    ];
    results.contains(&true)
}

#[test]
fn truncated_frames_are_errors() {
    for (name, frame) in all_frames() {
        assert!(decode_everything(frame), "{name}");
        for len in 0..frame.len() {
            assert!(!decode_everything(&frame[..len]), "{name} cut at {len}");
        }
        let mut trailing = frame.to_vec();
        trailing.push(0xc0);
        assert!(!decode_everything(&trailing), "{name} with a trailing byte");
    }
    assert_eq!(
        RequestEnvelope::peek(&[]),
        Err(Error::Truncated { offset: 0 })
    );
}

#[test]
fn corrupted_frames_do_not_panic() {
    for (_, frame) in all_frames() {
        let mut corrupted = frame.to_vec();
        for index in 0..frame.len() {
            for replacement in [0x00, 0x7f, 0x80, 0x9f, 0xc1, 0xc6, 0xd9, 0xdd, 0xdf, 0xff] {
                corrupted[index] = replacement;
                decode_everything(&corrupted);
            }
            corrupted[index] = frame[index] ^ 0x01;
            decode_everything(&corrupted);
            corrupted[index] = frame[index];
        }
    }
}

#[test]
fn hostile_frames_are_errors() {
    // The garbage frame the parity harness sends.
    assert!(!decode_everything(b"\xc1\xff\x00garbage"));
    assert_eq!(
        RequestEnvelope::peek(b"\xc1"),
        Err(Error::InvalidMarker { offset: 0 })
    );

    // Length prefixes that promise far more than the frame holds must not
    // drive a matching allocation.
    for header in [
        &[0xdd, 0xff, 0xff, 0xff, 0xff][..],
        &[0xdf, 0xff, 0xff, 0xff, 0xff],
        &[0xc6, 0xff, 0xff, 0xff, 0xff],
        &[0xdb, 0xff, 0xff, 0xff, 0xff],
    ] {
        let (ok, (_, bytes)) = allocations(|| decode_everything(header));
        assert!(!ok);
        assert!(bytes < 4096, "{header:?} allocated {bytes} bytes");
        let (ok, (_, bytes)) = allocations(|| decode_everything(&request_with("seed", header)));
        assert!(!ok);
        assert!(bytes < 4096, "{header:?} allocated {bytes} bytes");
    }

    // Deep nesting: bounded for decoded values, iterative for skipped ones.
    let mut nested = vec![0x91; 200_000];
    nested.push(0xc0);
    assert_eq!(Value::decode(&nested), Err(Error::DepthLimitExceeded));
    assert_eq!(
        RequestEnvelope::peek(&request_with("seed", &nested)),
        Err(Error::DepthLimitExceeded)
    );
    assert_eq!(
        RequestEnvelope::peek(&request_with("observation/x", &nested)),
        Ok(RequestEnvelope::default())
    );

    // Invalid UTF-8 in a decoded string.
    assert_eq!(
        RequestEnvelope::peek(&request_with("session_id", &[0xa1, 0xff])),
        Err(Error::InvalidUtf8 { offset: 12 })
    );

    // Extension values can be skipped but not decoded.
    let ext = [0xd4, 0x01, 0x00];
    assert!(RequestEnvelope::peek(&request_with("observation/x", &ext)).is_ok());
    assert!(matches!(
        Observation::decode(&request_with("observation/x", &ext)),
        Err(Error::UnsupportedExt { .. })
    ));

    // Over the reference's 64 MiB limit.
    let oversize = vec![0u8; MAX_PAYLOAD_BYTES + 1];
    assert_eq!(
        RequestEnvelope::peek(&oversize),
        Err(Error::PayloadTooLarge {
            len: MAX_PAYLOAD_BYTES + 1
        })
    );
}

/// Peeks and decodes every `*.msgpack` file in `$OPENPI_FRAME_DIR`, for
/// checking frames produced by other clients:
/// `OPENPI_FRAME_DIR=<dir> cargo test -p dynamo-protocols --features experimental-openpi --test openpi -- --ignored --nocapture`
#[test]
#[ignore = "needs OPENPI_FRAME_DIR"]
fn external_request_frames() {
    let dir = std::env::var("OPENPI_FRAME_DIR").expect("set OPENPI_FRAME_DIR");
    let mut seen = 0;
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|ext| ext != "msgpack") {
            continue;
        }
        let frame = std::fs::read(&path).unwrap();
        let (envelope, (calls, bytes)) = allocations(|| RequestEnvelope::peek(&frame).unwrap());
        let start = Instant::now();
        for _ in 0..10_000 {
            black_box(RequestEnvelope::peek(black_box(&frame)).unwrap());
        }
        let per_peek = start.elapsed() / 10_000;
        let observation = Observation::decode(&frame).unwrap();
        assert_eq!(observation.envelope().unwrap(), envelope);
        println!(
            "{}: {} bytes, {per_peek:?} per peek, {calls} allocations ({bytes} bytes), {envelope:?}",
            path.display(),
            frame.len()
        );
        seen += 1;
    }
    assert!(seen > 0, "no *.msgpack files found");
}
