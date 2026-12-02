// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Properties of `experimental::openpi` that a differential corpus cannot show: what
//! `peek` costs, that hostile input is bounded and never panics, and the exact bytes of
//! encoded replies. Agreement with vLLM-Omni on what each frame means is checked by
//! `conformance/tests/openpi_reference.rs`.
#![cfg(feature = "experimental-openpi")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use dynamo_protocols::experimental::openpi::{
    Actions, DType, Endpoint, Error, ErrorReply, MAX_NESTING, MAX_PAYLOAD_BYTES, NdArray,
    Observation, PolicyServerConfig, RequestEnvelope, ResetReply, Seed, ServerMessage, SessionId,
    TextError, UNPACK_FRAME_BUDGET, Value,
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

// --- MessagePack builders ------------------------------------------------------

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

fn put_array(out: &mut Vec<u8>, legacy: bool, dtype: &str, shape: &[u32], data: &[u8]) {
    let put_shape = |out: &mut Vec<u8>| {
        out.push(0x90 | shape.len() as u8);
        for dim in shape {
            put_u32(out, *dim);
        }
    };
    if legacy {
        out.extend(map(5));
        put_bin(out, b"nd");
        out.push(0xc3);
        put_bin(out, b"type");
        put_str(out, dtype);
        put_bin(out, b"kind");
        put_bin(out, &dtype.as_bytes()[1..2]);
        put_bin(out, b"shape");
        put_shape(out);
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
        put_shape(out);
    }
}

/// A DROID request with three `height` x `width` RGB images plus state, and the routing
/// keys last so a peek has to cross every array.
fn request(legacy: bool, height: u32, width: u32) -> Vec<u8> {
    let mut state = 0x9e37_79b9_u32;
    let image: Vec<u8> = (0..height * width * 3)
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
        put_array(&mut out, legacy, "|u1", &[height, width, 3], &image);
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

/// `{key: <raw value bytes>}`.
fn request_with(key: &str, value: &[u8]) -> Vec<u8> {
    let mut out = map(1);
    put_str(&mut out, key);
    out.extend_from_slice(value);
    out
}

/// `depth` nested one-element arrays around `nil`.
fn nested(depth: usize) -> Vec<u8> {
    let mut out = vec![0x91; depth];
    out.push(0xc0);
    out
}

// --- peek cost ----------------------------------------------------------------

#[test]
fn peek_on_a_full_size_observation_does_not_allocate() {
    for legacy in [false, true] {
        let frame = request(legacy, 540, 640);
        assert!(frame.len() > 3_000_000, "{}", frame.len());

        let (envelope, (calls, bytes)) = allocations(|| RequestEnvelope::peek(&frame).unwrap());
        assert_eq!((calls, bytes), (0, 0), "legacy={legacy}");
        assert_eq!(envelope.endpoint, Endpoint::Infer);
        assert_eq!(envelope.seed, Some(Seed::Int(1234)));
        assert_eq!(envelope.sampling_params, None);
        let Some(SessionId::Text(std::borrow::Cow::Borrowed(session_id))) = envelope.session_id
        else {
            panic!("session id was copied");
        };
        assert_eq!(session_id, "robot-7");
        assert!(frame.as_ptr_range().contains(&session_id.as_ptr()));

        // The full verdict borrows the image bytes too: it allocates the entry and shape
        // vectors, not the payload.
        let (decoded, (_, bytes)) = allocations(|| RequestEnvelope::decode(&frame).unwrap());
        assert!(bytes < 16 * 1024, "full decode allocated {bytes} bytes");
        assert_eq!(decoded, envelope);
        let observation = Observation::decode(&frame).unwrap();
        let image = observation.array("observation/wrist_image_left").unwrap();
        assert_eq!(image.shape, [540, 640, 3]);
        assert_eq!(image.dtype.to_string(), "|u1");
        assert!(frame.as_ptr_range().contains(&image.data.as_ptr()));

        let time = |iterations: u32, mut f: Box<dyn FnMut()>| {
            let start = Instant::now();
            for _ in 0..iterations {
                f();
            }
            start.elapsed() / iterations
        };
        let per_peek = time(
            20_000,
            Box::new(|| {
                black_box(RequestEnvelope::peek(black_box(&frame)).unwrap());
            }),
        );
        let per_decode = time(
            2_000,
            Box::new(|| {
                black_box(RequestEnvelope::decode(black_box(&frame)).unwrap());
            }),
        );
        let per_copy = time(
            200,
            Box::new(|| {
                black_box(black_box(&frame).to_vec());
            }),
        );
        println!(
            "legacy={legacy}: {} byte frame: peek {per_peek:?} with 0 allocations, full decode \
             {per_decode:?} with {bytes} bytes allocated, copying the frame {per_copy:?}",
            frame.len()
        );
        // A peek that touched the payload would take at least a copy's time.
        assert!(per_peek.as_micros() < 50, "{per_peek:?}");
    }
}

// --- reply encoding -------------------------------------------------------------

#[test]
fn replies_encode_to_the_reference_bytes() {
    // The frames vLLM-Omni sends, as msgspec encodes them.
    let error = |message: &str| {
        let mut out = map(2);
        put_str(&mut out, "type");
        put_str(&mut out, "error");
        put_str(&mut out, "message");
        put_str(&mut out, message);
        out
    };
    assert_eq!(
        ServerMessage::Error(ErrorReply::INVALID_REQUEST_PAYLOAD)
            .encode()
            .unwrap(),
        error("Invalid request payload")
    );
    assert_eq!(
        ServerMessage::Error(ErrorReply::INTERNAL_INFERENCE_ERROR)
            .encode()
            .unwrap(),
        error("Internal inference error")
    );
    assert_eq!(
        ServerMessage::Reset(ResetReply::SUCCESSFUL)
            .encode()
            .unwrap(),
        b"\x81\xa6status\xb0reset successful"
    );

    // An array marker: `bin` keys in the order __ndarray__, data, dtype, shape, with the
    // shortest length prefix for each size class of `data`.
    for (elements, data_header) in [
        (2usize, vec![0xc4, 8]),
        (64, vec![0xc5, 0x01, 0x00]),
        (16_384, vec![0xc6, 0x00, 0x01, 0x00, 0x00]),
    ] {
        let data: Vec<u8> = (0..elements * 4).map(|i| i as u8).collect();
        let array = NdArray::new(DType::F32_LE, vec![elements / 2, 2], &data).unwrap();
        let mut want = b"\x84\xc4\x0b__ndarray__\xc3\xc4\x04data".to_vec();
        want.extend_from_slice(&data_header);
        want.extend_from_slice(&data);
        want.extend_from_slice(b"\xc4\x05dtype\xa3<f4\xc4\x05shape\x92");
        match elements / 2 {
            rows @ 0..=0x7f => want.push(rows as u8),
            rows => {
                want.push(0xcd);
                want.extend_from_slice(&(rows as u16).to_be_bytes());
            }
        }
        want.push(0x02);
        let message = ServerMessage::Actions(Actions::Array(array));
        let encoded = message.encode().unwrap();
        assert_eq!(encoded, want, "{elements} elements");
        assert_eq!(ServerMessage::decode(&encoded).unwrap(), message);
    }

    // The JSON text frame of a server with no robot policy, as Starlette's `send_json`
    // writes the literal in vLLM-Omni's `api_server.py`.
    let unavailable =
        r#"{"type":"error","error":"Robot policy not available","code":"unsupported"}"#;
    assert_eq!(
        serde_json::to_string(&TextError::policy_unavailable()).unwrap(),
        unavailable
    );
    assert_eq!(
        serde_json::from_str::<TextError>(unavailable).unwrap(),
        TextError::policy_unavailable()
    );

    let data = [0u8; 16];
    let array = NdArray::new(DType::F32_LE, vec![2, 2], &data).unwrap();
    let named = ServerMessage::Actions(Actions::Named(vec![
        ("arm", array.clone()),
        ("gripper", array),
    ]));
    assert_eq!(
        ServerMessage::decode(&named.encode().unwrap()).unwrap(),
        named
    );
}

// --- malformed input ------------------------------------------------------------

/// Runs every decoder; none may panic.
fn decode_everything(frame: &[u8]) -> bool {
    let results = [
        RequestEnvelope::peek(frame).is_ok(),
        RequestEnvelope::decode(frame).is_ok(),
        Observation::decode(frame).is_ok(),
        PolicyServerConfig::decode(frame).is_ok(),
        ServerMessage::decode(frame).is_ok(),
        Value::decode(frame).is_ok(),
    ];
    results.contains(&true)
}

#[test]
fn truncated_and_corrupted_frames_do_not_panic() {
    for legacy in [false, true] {
        let frame = request(legacy, 4, 4);
        assert!(decode_everything(&frame));
        for len in 0..frame.len() {
            assert!(!decode_everything(&frame[..len]), "cut at {len}");
        }
        let mut trailing = frame.clone();
        trailing.push(0xc0);
        assert!(!decode_everything(&trailing));

        let mut corrupted = frame.clone();
        for index in 0..frame.len() {
            for replacement in [
                0x00, 0x01, 0x7f, 0x80, 0x81, 0x90, 0x9f, 0xa0, 0xc0, 0xc1, 0xc3, 0xc4, 0xc6, 0xc7,
                0xcb, 0xcf, 0xd3, 0xd4, 0xd6, 0xd9, 0xdb, 0xdc, 0xdd, 0xde, 0xdf, 0xe0, 0xff,
            ] {
                corrupted[index] = replacement;
                decode_everything(&corrupted);
            }
            corrupted[index] = frame[index] ^ 0x01;
            decode_everything(&corrupted);
            corrupted[index] = frame[index];
        }
    }
    assert_eq!(RequestEnvelope::peek(&[]), Err(Error::Empty));
    assert!(!decode_everything(b"\xc1\xff\x00garbage"));
}

#[test]
fn length_prefixes_do_not_drive_allocation() {
    // Headers that promise far more than the frame holds.
    for header in [
        &[0xdd, 0xff, 0xff, 0xff, 0xff][..],
        &[0xdf, 0xff, 0xff, 0xff, 0xff],
        &[0xc6, 0xff, 0xff, 0xff, 0xff],
        &[0xdb, 0xff, 0xff, 0xff, 0xff],
        &[0xc9, 0xff, 0xff, 0xff, 0xff, 0x01],
    ] {
        for frame in [
            header.to_vec(),
            request_with("seed", header),
            request_with("observation/x", header),
        ] {
            // Six decoders, each with a few small bookkeeping vectors.
            let (ok, (_, bytes)) = allocations(|| decode_everything(&frame));
            assert!(!ok);
            assert!(bytes < 64 * 1024, "{header:?} allocated {bytes} bytes");
        }
    }
    // A scalar marker whose list claims a huge length.
    let mut scalar = map(3);
    put_bin(&mut scalar, b"__npgeneric__");
    scalar.push(0xc3);
    put_bin(&mut scalar, b"dtype");
    put_str(&mut scalar, "<i8");
    put_bin(&mut scalar, b"data");
    scalar.extend_from_slice(&[0xdd, 0xff, 0xff, 0xff, 0xff]);
    let (ok, (_, bytes)) = allocations(|| decode_everything(&request_with("seed", &scalar)));
    assert!(!ok);
    assert!(bytes < 64 * 1024, "allocated {bytes} bytes");

    let oversize = vec![0u8; MAX_PAYLOAD_BYTES + 1];
    assert_eq!(
        RequestEnvelope::peek(&oversize),
        Err(Error::PayloadTooLarge {
            len: MAX_PAYLOAD_BYTES + 1
        })
    );
}

#[test]
fn nesting_limits_hold_on_a_small_stack() {
    // The deepest values the decoder follows must fit the 2 MiB stack of a default
    // thread, in a debug build too.
    std::thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(|| {
            // Under the top-level map, a chain of arrays may be this deep.
            let deepest = UNPACK_FRAME_BUDGET - 2;
            let frame = request_with("seed", &nested(deepest));
            assert!(matches!(
                RequestEnvelope::peek(&frame),
                Err(Error::InvalidField { field: "seed", .. })
            ));
            assert!(Observation::decode(&request_with("x", &nested(deepest))).is_ok());
            assert_eq!(
                Observation::decode(&request_with("x", &nested(deepest + 1))),
                Err(Error::RecursionBudgetExceeded)
            );
            // `peek` steps over other keys, so only the MessagePack limit applies there.
            assert!(RequestEnvelope::peek(&request_with("x", &nested(deepest + 1))).is_ok());

            // Stepping over a value is iterative, and its bookkeeping stops growing at the
            // decoder's nesting limit however deep the frame claims to go.
            let within = request_with("x", &nested(MAX_NESTING - 1));
            let (peeked, (_, bytes)) = allocations(|| RequestEnvelope::peek(&within));
            assert_eq!(peeked, Ok(RequestEnvelope::default()));
            assert!(bytes < 1024 * 1024, "{bytes}");
            for depth in [MAX_NESTING, 2_000_000] {
                let frame = request_with("x", &nested(depth));
                let (peeked, (_, bytes)) = allocations(|| RequestEnvelope::peek(&frame));
                assert_eq!(peeked, Err(Error::NestingTooDeep));
                assert!(bytes < 1024 * 1024, "depth {depth} allocated {bytes} bytes");
                let (ok, (_, bytes)) = allocations(|| decode_everything(&frame));
                assert!(!ok);
                assert!(
                    bytes < 16 * 1024 * 1024,
                    "depth {depth} allocated {bytes} bytes"
                );
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
