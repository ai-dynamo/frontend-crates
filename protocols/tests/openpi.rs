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
use std::time::{Duration, Instant};

use dynamo_protocols::experimental::openpi::{
    Actions, DType, Endpoint, Error, ErrorReply, MAX_NESTING, MAX_PAYLOAD_BYTES, NdArray,
    Observation, PolicyServerConfig, RequestEnvelope, ResetReply, Seed, ServerMessage, SessionId,
    TextError, UNPACK_FRAME_BUDGET, Value,
};

// --- per-thread allocation counter -----------------------------------------

/// Allocation on one thread: calls made, bytes requested in total, bytes
/// currently held, and the most ever held at once.
#[derive(Clone, Copy, Default)]
struct Usage {
    calls: usize,
    requested: usize,
    live: usize,
    peak: usize,
}

thread_local! {
    static USAGE: Cell<Usage> = const {
        Cell::new(Usage { calls: 0, requested: 0, live: 0, peak: 0 })
    };
}

fn record(grown: usize, released: usize) {
    USAGE.with(|cell| {
        let mut usage = cell.get();
        if grown > 0 {
            usage.calls += 1;
            usage.requested += grown;
        }
        usage.live = (usage.live + grown).saturating_sub(released);
        usage.peak = usage.peak.max(usage.live);
        cell.set(usage);
    });
}

struct CountingAllocator;

// SAFETY: defers to `System`; the counter is a const-initialized thread local
// without a destructor, so touching it never allocates.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size(), 0);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        record(0, layout.size());
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record(new_size, layout.size());
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

/// What `f` allocated on this thread: `(calls, bytes requested)`.
fn allocations<T>(f: impl FnOnce() -> T) -> (T, (usize, usize)) {
    let (out, usage) = measure(f);
    (out, (usage.calls, usage.requested))
}

/// What `f` allocated on this thread, with `peak` counted from where it began.
fn measure<T>(f: impl FnOnce() -> T) -> (T, Usage) {
    let before = USAGE.with(|cell| {
        let mut usage = cell.get();
        usage.peak = usage.live;
        cell.set(usage);
        usage
    });
    let out = f();
    let after = USAGE.with(Cell::get);
    let usage = Usage {
        calls: after.calls - before.calls,
        requested: after.requested - before.requested,
        live: after.live.saturating_sub(before.live),
        peak: after.peak.saturating_sub(before.live),
    };
    (out, usage)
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
        assert!(bytes < 32 * 1024, "full decode allocated {bytes} bytes");
        assert_eq!(decoded, envelope);
        let observation = Observation::decode(&frame).unwrap();
        let image = observation.array("observation/wrist_image_left").unwrap();
        assert_eq!(image.shape, [540, 640, 3]);
        assert_eq!(image.dtype.to_string(), "|u1");
        assert!(frame.as_ptr_range().contains(&image.data.as_ptr()));
    }
}

// cargo test --release -p dynamo-protocols --features experimental-openpi --test openpi -- --ignored --exact benchmark_peek_latency --nocapture
#[test]
#[ignore = "wall-clock benchmark for an idle machine"]
fn benchmark_peek_latency() {
    fn time(iterations: u32, mut f: impl FnMut()) -> Duration {
        let start = Instant::now();
        for _ in 0..iterations {
            f();
        }
        start.elapsed() / iterations
    }

    for legacy in [false, true] {
        let frame = request(legacy, 540, 640);
        let per_peek = time(20_000, || {
            black_box(RequestEnvelope::peek(black_box(&frame)).unwrap());
        });
        let per_decode = time(2_000, || {
            black_box(RequestEnvelope::decode(black_box(&frame)).unwrap());
        });
        let per_copy = time(200, || {
            black_box(black_box(&frame).to_vec());
        });
        println!(
            "legacy={legacy}: {} byte frame: peek {per_peek:?}, full decode {per_decode:?}, copy {per_copy:?}",
            frame.len()
        );
        assert!(
            per_peek < Duration::from_micros(50),
            "legacy={legacy}: peek took {per_peek:?}"
        );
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
    // Nested headers that each claim more than the frame holds: the claims must not
    // add up, level after level, against the same unread bytes.
    for header in [
        &[0xdd, 0xff, 0xff, 0xff, 0xff][..],
        &[0xdc, 0xff, 0xff],
        &[0xdf, 0xff, 0xff, 0xff, 0xff, 0xc0],
    ] {
        for key in ["seed", "observation/x"] {
            let frame = nested_claims(key, header, 900);
            // Six decoders over a 3 to 5 KB frame.
            let (ok, usage) = measure(|| decode_everything(&frame));
            assert!(!ok);
            assert!(
                usage.requested < 4 * 1024 * 1024,
                "{header:?} under {key} allocated {} bytes",
                usage.requested
            );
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

// --- allocation bound -----------------------------------------------------------

/// Every full decoder may request at most this many bytes per byte of frame,
/// plus [`ALLOCATION_SLACK`], however the frame is nested and wherever it is
/// cut. `peek` is held to the same and, separately, to a constant.
const ALLOCATION_PER_BYTE: usize = 192;
const ALLOCATION_SLACK: usize = 4096;

type Decoder = (&'static str, fn(&[u8]) -> bool);

const DECODERS: [Decoder; 6] = [
    ("peek", |frame| RequestEnvelope::peek(frame).is_ok()),
    ("decode", |frame| RequestEnvelope::decode(frame).is_ok()),
    ("observation", |frame| Observation::decode(frame).is_ok()),
    ("config", |frame| PolicyServerConfig::decode(frame).is_ok()),
    ("reply", |frame| ServerMessage::decode(frame).is_ok()),
    ("value", |frame| Value::decode(frame).is_ok()),
];

/// Asserts the bound for every decoder and returns the largest number of
/// bytes any of them requested.
fn assert_allocation_bounded(frame: &[u8], what: &str) -> usize {
    allocation_bounded(frame, what).0
}

/// Asserts the bound for every decoder and returns the most bytes any of them
/// requested in total and held at once.
fn allocation_bounded(frame: &[u8], what: &str) -> (usize, usize) {
    let limit = ALLOCATION_PER_BYTE * frame.len() + ALLOCATION_SLACK;
    let mut worst = (0, 0);
    for (name, decoder) in DECODERS {
        let (_, usage) = measure(|| decoder(frame));
        assert!(
            usage.requested <= limit && usage.peak <= limit,
            "{what}: {name} requested {} bytes ({} at once) for a {} byte frame; the bound is {limit}",
            usage.requested,
            usage.peak,
            frame.len()
        );
        worst = (worst.0.max(usage.requested), worst.1.max(usage.peak));
    }
    worst
}

/// A frame of nested containers whose length prefixes all claim `claim`
/// elements, cut off after `levels` of them.
fn nested_claims(key: &str, header: &[u8], levels: usize) -> Vec<u8> {
    let mut frame = request_with(key, &[]);
    for _ in 0..levels {
        frame.extend_from_slice(header);
    }
    frame
}

#[test]
fn nested_length_prefixes_do_not_multiply_allocation() {
    // Each level claims four billion elements and supplies one: the next level.
    // Reserving per level against the same unread bytes once cost 160 MB here.
    let mut frame = nested_claims("seed", &[0xdd, 0xff, 0xff, 0xff, 0xff], 947);
    frame.push(0x91);
    assert_eq!(frame.len(), 4742);
    let (peeked, usage) = measure(|| RequestEnvelope::peek(&frame));
    assert_eq!(peeked, Err(Error::Truncated { offset: 4742 }));
    println!(
        "nested truncated frame of {} bytes: peek requested {} bytes, {} at once",
        frame.len(),
        usage.requested,
        usage.peak
    );
    assert_eq!(usage.requested, 0);

    for (name, header) in [
        ("array32", &[0xdd, 0xff, 0xff, 0xff, 0xff][..]),
        ("array16", &[0xdc, 0xff, 0xff]),
        ("fixarray", &[0x9f]),
        (
            "map32 with a nil key",
            &[0xdf, 0xff, 0xff, 0xff, 0xff, 0xc0],
        ),
        ("map16 with a string key", &[0xde, 0xff, 0xff, 0xa1, b'k']),
        ("fixmap with an array key", &[0x8f, 0x91, 0x01]),
    ] {
        for key in ["seed", "session_id", "sampling_params", "endpoint", "x"] {
            for levels in [1, 2, 17, 300, 969, 2000] {
                let frame = nested_claims(key, header, levels);
                assert_allocation_bounded(
                    &frame,
                    &format!("{levels} levels of {name} under {key}"),
                );
            }
        }
    }
}

#[test]
fn allocation_is_bounded_by_frame_length() {
    // Well-formed nesting as deep as the decoder follows, of arrays and of maps.
    let deepest = UNPACK_FRAME_BUDGET - 2;
    let arrays = request_with("x", &nested(deepest));
    assert!(Observation::decode(&arrays).is_ok());
    assert_allocation_bounded(&arrays, "deepest well-formed arrays");
    let mut maps = request_with("x", &[]);
    for _ in 0..deepest - 1 {
        maps.extend_from_slice(&[0x81, 0xa1, b'k']);
    }
    maps.push(0xc0);
    assert!(Observation::decode(&maps).is_ok());
    assert_allocation_bounded(&maps, "deepest well-formed maps");
    // The same with the shortest possible entries, in every pairing of key and value.
    let mut dense = Vec::new();
    for (name, level) in [
        ("maps keyed by an integer", &[0x81, 0x01][..]),
        ("maps keyed by nil", &[0x81, 0xc0]),
        ("arrays holding a map", &[0x91, 0x81, 0x01]),
        ("maps holding two entries", &[0x82, 0x01, 0x01, 0x02]),
        (
            "maps holding three entries",
            &[0x83, 0x01, 0x01, 0x02, 0x02, 0x03],
        ),
        ("maps holding four entries", &[0x84, 1, 1, 2, 2, 3, 3, 4]),
        (
            "maps holding two entries with array keys",
            &[0x82, 0x90, 0x01, 0x91, 0x01],
        ),
        ("arrays of two", &[0x92, 0x01]),
    ] {
        let mut frame = request_with("x", &[]);
        for _ in 0..(deepest - 1) / 2 {
            frame.extend_from_slice(level);
        }
        frame.push(0xc0);
        assert!(Observation::decode(&frame).is_ok(), "{name}");
        dense.push((name, frame));
    }

    // The densest values: one byte per element, where a decoded element is largest
    // relative to its encoding.
    let mut wide = request_with("x", &[0xdd, 0x00, 0x01, 0x00, 0x00]);
    wide.resize(wide.len() + 65_536, 0x01);
    assert!(Observation::decode(&wide).is_ok());
    assert_allocation_bounded(&wide, "wide array of one-byte integers");
    let mut entries = request_with("x", &[0xdf, 0x00, 0x00, 0x40, 0x00]);
    for index in 0..16_384u16 {
        entries.push(0xcd);
        entries.extend_from_slice(&index.to_be_bytes());
        entries.push(0xc0);
    }
    assert!(Observation::decode(&entries).is_ok());
    assert_allocation_bounded(&entries, "wide map of distinct keys");
    let mut duplicates = request_with("x", &[0xdf, 0x00, 0x00, 0x40, 0x00]);
    duplicates.resize(duplicates.len() + 2 * 16_384, 0x01);
    assert!(Observation::decode(&duplicates).is_ok());
    assert_allocation_bounded(&duplicates, "wide map of one repeated key");
    assert_allocation_bounded(&request(false, 16, 16), "observation");
    assert_allocation_bounded(&request(true, 16, 16), "legacy observation");

    // Shapes that cost the most per byte, with what each one costs.
    let mut complex = Vec::new();
    put_array(&mut complex, false, "<c8", &[1], &[0u8; 8]);
    // A marker followed by thousands of entries the reference never looks at.
    let mut extras = request_with("x", &[0xde, 0x40, 0x04]);
    put_bin(&mut extras, b"__ndarray__");
    extras.push(0xc3);
    put_bin(&mut extras, b"data");
    put_bin(&mut extras, &[0u8; 4]);
    put_bin(&mut extras, b"dtype");
    put_str(&mut extras, "<f4");
    put_bin(&mut extras, b"shape");
    extras.extend_from_slice(&[0x91, 0x01]);
    for index in 0..16_384u16 {
        extras.push(0xcd);
        extras.extend_from_slice(&index.to_be_bytes());
        extras.extend_from_slice(&complex);
    }
    assert!(Observation::decode(&extras).is_ok());
    // The same marker under enough maps that it is decoded before it is classified.
    let mut buried = request_with("x", &[]);
    for _ in 0..8 {
        buried.extend_from_slice(&[0x81, 0xa1, b'k']);
    }
    buried.extend_from_slice(&extras[3..]);
    assert!(Observation::decode(&buried).is_ok());
    // Thousands of rejected markers, each under its own key and under one key.
    let mut rejected = request_with("x", &[0xde, 0x40, 0x00]);
    let mut overwritten = request_with("x", &[0xde, 0x40, 0x00]);
    for index in 0..16_384u16 {
        rejected.push(0xcd);
        rejected.extend_from_slice(&index.to_be_bytes());
        rejected.extend_from_slice(&complex);
        overwritten.push(0x01);
        overwritten.extend_from_slice(&complex);
    }
    assert!(Observation::decode(&rejected).is_err());
    // Array keys: distinct, all equal, and equal in two encodings.
    let mut distinct = request_with("x", &[0xdf, 0x00, 0x00, 0x40, 0x00]);
    let mut equal = request_with("x", &[0xdf, 0x00, 0x00, 0x40, 0x00]);
    let mut long_keys = request_with("x", &[0xde, 0x01, 0x00]);
    for index in 0..16_384u16 {
        distinct.extend_from_slice(&[0x91, 0xcd]);
        distinct.extend_from_slice(&index.to_be_bytes());
        distinct.push(0xc0);
        equal.extend_from_slice(if index % 2 == 0 {
            &[0x91, 0x01, 0xc0][..]
        } else {
            &[0xdc, 0x00, 0x01, 0xcc, 0x01, 0xc0]
        });
    }
    for _ in 0..256 {
        long_keys.extend_from_slice(&[0xdc, 0x04, 0x00]);
        long_keys.resize(long_keys.len() + 1024, 0x01);
        long_keys.push(0xc0);
    }
    assert!(Observation::decode(&distinct).is_ok());
    assert!(Observation::decode(&equal).is_ok());
    assert!(Observation::decode(&long_keys).is_ok());
    // Wide arrays of the smallest maps.
    let mut one_entry = request_with("x", &[0xdd, 0x00, 0x00, 0x40, 0x00]);
    let mut two_entries = request_with("x", &[0xdd, 0x00, 0x00, 0x40, 0x00]);
    for _ in 0..16_384 {
        one_entry.extend_from_slice(&[0x81, 0x01, 0x01]);
        two_entries.extend_from_slice(&[0x82, 0x01, 0x01, 0x02, 0x02]);
    }
    assert!(Observation::decode(&two_entries).is_ok());
    for (name, frame) in [
        ("array of one-entry maps", &one_entry),
        ("array of two-entry maps", &two_entries),
        ("array of one-byte integers", &wide),
        ("map of distinct integer keys", &entries),
        ("map of one repeated integer key", &duplicates),
        ("marker with 16,384 extra entries", &extras),
        ("the same marker under eight maps", &buried),
        ("map of 16,384 rejected markers", &rejected),
        ("map of 16,384 rejected markers under one key", &overwritten),
        ("map of distinct array keys", &distinct),
        ("map of equal array keys in two encodings", &equal),
        ("map of 256 equal 1 KiB array keys", &long_keys),
        ("deepest well-formed arrays", &arrays),
        ("deepest well-formed maps", &maps),
        (dense[0].0, &dense[0].1),
        (dense[1].0, &dense[1].1),
        (dense[2].0, &dense[2].1),
        (dense[3].0, &dense[3].1),
        (dense[4].0, &dense[4].1),
        (dense[5].0, &dense[5].1),
        (dense[6].0, &dense[6].1),
        (dense[7].0, &dense[7].1),
    ] {
        let (requested, peak) = allocation_bounded(frame, name);
        println!(
            "decode allocation: {name}: {} byte frame, {:.1} bytes requested per byte, {:.1} held at once",
            frame.len(),
            requested as f64 / frame.len() as f64,
            peak as f64 / frame.len() as f64
        );
    }

    // A sweep of random nestings, each also cut at a random point.
    let mut worst = (0usize, 0usize);
    sweep(|frame, round| {
        let requested = assert_allocation_bounded(frame, &format!("round {round}"));
        if !frame.is_empty() && requested * worst.1.max(1) > worst.0 * frame.len() {
            worst = (requested, frame.len());
        }
    });
    println!(
        "sweep: the most requested per byte was {} bytes for a {} byte frame",
        worst.0, worst.1
    );
}

/// Calls `visit` with 8,000 frames: random nestings of container headers with honest
/// and inflated counts, scalars and marker fields, each whole and cut at a random point.
fn sweep(mut visit: impl FnMut(&[u8], usize)) {
    let pieces: [&[u8]; 28] = [
        &[0x91],
        &[0x92],
        &[0x9f],
        &[0x90],
        &[0xdc, 0x00, 0x02],
        &[0xdc, 0xff, 0xff],
        &[0xdd, 0x00, 0x00, 0x00, 0x03],
        &[0xdd, 0xff, 0xff, 0xff, 0xff],
        &[0x81, 0xa1, b'k'],
        &[0x82, 0x01],
        &[0x8f, 0xc0],
        &[0x80],
        &[0xde, 0xff, 0xff, 0xa1, b'k'],
        &[0xdf, 0xff, 0xff, 0xff, 0xff, 0x91, 0x01],
        &[0xc0],
        &[0x01],
        &[0xc3],
        &[0xa1, b'a'],
        &[0xc4, 0x02, 0x00, 0x00],
        &[0xcb, 0x3f, 0xf0, 0, 0, 0, 0, 0, 0],
        &[0xd6, 0xff, 0x00, 0x00, 0x00, 0x01],
        b"\xc4\x0b__ndarray__\xc3",
        b"\xc4\x0d__npgeneric__\xc3",
        b"\xc4\x05dtype\xa3<i8",
        b"\xc4\x04data",
        b"\xc4\x05shape\x91\x01",
        b"\xa4seed",
        b"\xaasession_id",
    ];
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = move |bound: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % bound as u64) as usize
    };
    for round in 0..4000 {
        let mut frame = match next(4) {
            0 => Vec::new(),
            1 => request_with("seed", &[]),
            2 => request_with("x", &[]),
            _ => request_with("sampling_params", &[]),
        };
        for _ in 0..next(600) {
            let piece = pieces[next(pieces.len())];
            // Runs of one piece build depth quickly.
            for _ in 0..1 + next(8) * next(2) {
                frame.extend_from_slice(piece);
            }
        }
        let cut = next(frame.len() + 1);
        visit(&frame, round);
        visit(&frame[..cut], round);
    }
}

// --- peek allocation ------------------------------------------------------------

/// The most `peek` may request from the allocator for any frame at all.
const PEEK_ALLOCATION: usize = 8 * 1024;

/// Runs `peek` and asserts its constant bound; returns the bytes requested.
fn peek_allocation(frame: &[u8], what: &str) -> usize {
    let (_, usage) = measure(|| RequestEnvelope::peek(frame).is_ok());
    assert!(
        usage.requested <= PEEK_ALLOCATION,
        "{what}: peek requested {} bytes for a {} byte frame; the bound is {PEEK_ALLOCATION}",
        usage.requested,
        frame.len()
    );
    usage.requested
}

/// `{key: [1, 1, 1, ...]}` with `elements` one-byte integers.
fn wide_array(key: &str, elements: u32) -> Vec<u8> {
    let mut frame = request_with(key, &[0xdd]);
    frame.extend_from_slice(&elements.to_be_bytes());
    frame.resize(frame.len() + elements as usize, 0x01);
    frame
}

/// `{key: {0: nil, 1: nil, ...}}` with `entries` entries.
fn wide_map(key: &str, entries: u32) -> Vec<u8> {
    let mut frame = request_with(key, &[0xdf]);
    frame.extend_from_slice(&entries.to_be_bytes());
    for index in 0..entries {
        frame.push(0xce);
        frame.extend_from_slice(&index.to_be_bytes());
        frame.push(0xc0);
    }
    frame
}

#[test]
fn peek_allocation_does_not_depend_on_the_frame() {
    let mut report = Vec::new();
    let mut note = |what: String, frame: &[u8]| {
        let requested = peek_allocation(frame, &what);
        report.push(format!(
            "{what}: {} byte frame, {requested} bytes",
            frame.len()
        ));
    };

    // The nested truncated frame: every level claims four billion elements.
    let mut claims = nested_claims("seed", &[0xdd, 0xff, 0xff, 0xff, 0xff], 947);
    claims.push(0x91);
    assert_eq!(
        RequestEnvelope::peek(&claims),
        Err(Error::Truncated { offset: 4742 })
    );
    note("nested truncated seed".to_owned(), &claims);

    // Routing fields holding megabytes of one-byte elements, whole and cut short.
    for key in ["seed", "session_id", "sampling_params", "endpoint"] {
        let array = wide_array(key, 4 * 1024 * 1024);
        note(format!("{key} = 4 MiB array"), &array);
        note(
            format!("{key} = 4 MiB array, truncated"),
            &array[..array.len() / 2],
        );
        let map = wide_map(key, 700_000);
        note(format!("{key} = 4 MiB map"), &map);
        note(
            format!("{key} = 4 MiB map, truncated"),
            &map[..map.len() / 2],
        );
    }
    // What those mean is unchanged: a list is no seed, a non-empty list is a session.
    assert!(matches!(
        RequestEnvelope::peek(&wide_array("seed", 1 << 20)),
        Err(Error::InvalidField { field: "seed", .. })
    ));
    assert_eq!(
        RequestEnvelope::peek(&wide_array("session_id", 1 << 20))
            .unwrap()
            .session_id,
        Some(SessionId::Unrepresentable)
    );
    assert!(matches!(
        RequestEnvelope::peek(&wide_array("sampling_params", 1 << 20)),
        Err(Error::InvalidField {
            field: "sampling_params",
            ..
        })
    ));
    assert_eq!(
        RequestEnvelope::peek(&wide_map("sampling_params", 1 << 16)).map(|e| e.sampling_params),
        Ok(Some(Default::default()))
    );

    // The largest results `peek` can return: a seed of Python's longest integer, and
    // the longest session ids it renders.
    let mut digits = vec![0xda, 0x10, 0xcd];
    digits.extend_from_slice(&[b'-'; 1]);
    digits.resize(3 + 4301, b'9');
    let long_seed = request_with("seed", &digits);
    let Ok(RequestEnvelope {
        seed: Some(Seed::Big(seed)),
        ..
    }) = RequestEnvelope::peek(&long_seed)
    else {
        panic!("long seed");
    };
    assert_eq!(seed.len(), 4301);
    note("seed of 4300 digits".to_owned(), &long_seed);
    let mut padded = vec![0xdb, 0x00, 0x40, 0x00, 0x00];
    padded.resize(5 + 4 * 1024 * 1024, b' ');
    padded.extend_from_slice(b"7");
    padded[1..5].copy_from_slice(&(4 * 1024 * 1024 + 1u32).to_be_bytes());
    let padded = request_with("seed", &padded);
    assert_eq!(
        RequestEnvelope::peek(&padded).unwrap().seed,
        Some(Seed::Int(7))
    );
    note("seed padded with 4 MiB of spaces".to_owned(), &padded);
    let mut binary = vec![0xc5, 0x01, 0x00];
    binary.resize(3 + 256, 0xff);
    let binary = request_with("session_id", &binary);
    assert!(matches!(
        RequestEnvelope::peek(&binary).unwrap().session_id,
        Some(SessionId::Text(text)) if text.len() == 4 * 256 + 3
    ));
    note("session_id of 256 bytes".to_owned(), &binary);
    let mut long_binary = vec![0xc6, 0x00, 0x40, 0x00, 0x00];
    long_binary.resize(5 + 4 * 1024 * 1024, 0xff);
    let long_binary = request_with("session_id", &long_binary);
    assert_eq!(
        RequestEnvelope::peek(&long_binary).unwrap().session_id,
        Some(SessionId::Unrepresentable)
    );
    note("session_id of 4 MiB of bytes".to_owned(), &long_binary);
    for (name, characters) in [("256", 256usize), ("1 Mi", 1 << 20)] {
        let mut scalar = Vec::new();
        scalar.extend(map(4));
        put_bin(&mut scalar, b"nd");
        scalar.push(0xc2);
        put_bin(&mut scalar, b"type");
        put_str(&mut scalar, &format!("<U{characters}"));
        put_bin(&mut scalar, b"kind");
        put_bin(&mut scalar, b"U");
        put_bin(&mut scalar, b"data");
        put_bin(&mut scalar, &b"7\0\0\0".repeat(characters));
        for key in ["session_id", "seed"] {
            note(
                format!("{key} = string scalar of {name} characters"),
                &request_with(key, &scalar),
            );
        }
    }

    // A routing field holding thousands of NumPy markers: each is checked, none is built.
    let mut array = Vec::new();
    put_array(&mut array, false, "<f4", &[2, 2], &[0u8; 16]);
    let mut legacy = Vec::new();
    put_array(&mut legacy, true, "<f4", &[2, 2], &[0u8; 16]);
    let mut scalar = map(3);
    put_bin(&mut scalar, b"__npgeneric__");
    scalar.push(0xc3);
    put_bin(&mut scalar, b"dtype");
    put_str(&mut scalar, "<U8");
    put_bin(&mut scalar, b"data");
    scalar.extend_from_slice(&[0x93, 0x01, 0x02, 0x03]);
    for key in ["seed", "session_id", "sampling_params"] {
        let mut frame = request_with(key, &[0xdc, 0x75, 0x30]);
        for index in 0..10_000 {
            frame.extend_from_slice([&array, &legacy, &scalar][index % 3]);
        }
        assert!(RequestEnvelope::decode(&frame).is_err() || key == "session_id");
        note(format!("{key} = list of 30,000 markers"), &frame);
        let mut bad = request_with(key, &[0xdc, 0x75, 0x30]);
        let mut complex = Vec::new();
        put_array(&mut complex, false, "<c8", &[1], &[0u8; 8]);
        for _ in 0..30_000 {
            bad.extend_from_slice(&complex);
        }
        note(format!("{key} = list of 30,000 rejected markers"), &bad);
        let mut hidden = request_with(key, &[0xde, 0x75, 0x30]);
        for index in 0..30_000u32 {
            hidden.push(0xce);
            hidden.extend_from_slice(&(index / 2).to_be_bytes());
            hidden.extend_from_slice(if index % 2 == 0 { &complex } else { &array });
        }
        note(
            format!("{key} = map of 15,000 rejected markers behind duplicate keys"),
            &hidden,
        );
    }

    // Every routing field at its most expensive at once.
    let mut everything = map(4);
    put_str(&mut everything, "seed");
    everything.extend_from_slice(&digits);
    put_str(&mut everything, "session_id");
    everything.extend_from_slice(&[0xc5, 0x01, 0x00]);
    everything.resize(everything.len() + 256, 0xff);
    put_str(&mut everything, "sampling_params");
    everything.extend(map(2));
    put_str(&mut everything, "n");
    let mut count = map(3);
    put_bin(&mut count, b"__npgeneric__");
    count.push(0xc3);
    put_bin(&mut count, b"dtype");
    put_str(&mut count, "<i8");
    put_bin(&mut count, b"data");
    count.push(0x03);
    everything.extend_from_slice(&count);
    put_str(&mut everything, "num_inference_steps");
    everything.extend_from_slice(&nested(500));
    put_str(&mut everything, "endpoint");
    let mut dims = map(4);
    put_bin(&mut dims, b"__ndarray__");
    dims.push(0xc3);
    put_bin(&mut dims, b"data");
    put_bin(&mut dims, &[0u8; 4]);
    put_bin(&mut dims, b"dtype");
    put_str(&mut dims, "<f4");
    put_bin(&mut dims, b"shape");
    dims.extend_from_slice(&[0xdc, 0x00, 0x40]);
    dims.resize(dims.len() + 64, 0x01);
    everything.extend_from_slice(&dims);
    let envelope = RequestEnvelope::peek(&everything).unwrap();
    assert!(matches!(envelope.seed, Some(Seed::Big(_))));
    assert!(matches!(envelope.session_id, Some(SessionId::Text(_))));
    assert_eq!(envelope.sampling_params.as_ref().unwrap().n, Some(3));
    assert_eq!(
        envelope.sampling_params.unwrap().num_inference_steps,
        Some(&nested(500)[..])
    );
    note("every routing field at its largest".to_owned(), &everything);

    // Deep nesting inside a routing field, well formed and not.
    for key in ["seed", "session_id", "sampling_params"] {
        note(
            format!("{key} nested as deep as the decoder follows"),
            &request_with(key, &nested(UNPACK_FRAME_BUDGET - 2)),
        );
        let mut maps = request_with(key, &[]);
        for _ in 0..900 {
            maps.extend_from_slice(&[0x81, 0xa1, b'k']);
        }
        maps.push(0xc0);
        note(format!("{key} = 900 nested maps"), &maps);
    }

    // The same random nestings the full decoders are swept with.
    let mut worst = 0;
    sweep(|frame, round| {
        worst = worst.max(peek_allocation(frame, &format!("sweep round {round}")));
    });
    report.push(format!("random nesting sweep: at most {worst} bytes"));

    // An ordinary observation costs nothing.
    let observation = request(false, 540, 640);
    assert_eq!(peek_allocation(&observation, "observation"), 0);
    report.push(format!(
        "ordinary observation: {} byte frame, 0 bytes",
        observation.len()
    ));
    println!("peek allocation\n  {}", report.join("\n  "));
}

#[test]
fn peek_steps_over_what_it_cannot_decide_cheaply() {
    let mut complex = Vec::new();
    put_array(&mut complex, false, "<c8", &[1], &[0u8; 8]);
    let mut array = Vec::new();
    put_array(&mut array, false, "<f4", &[1], &[0u8; 4]);

    // A rejected marker inside a routing field is found, as the reference finds it.
    let mut listed = vec![0x92, 0x01];
    listed.extend_from_slice(&complex);
    let frame = request_with("session_id", &listed);
    assert_eq!(
        RequestEnvelope::peek(&frame),
        Err(Error::UnsupportedDtype("<c8".to_owned()))
    );
    assert_eq!(
        RequestEnvelope::decode(&frame),
        RequestEnvelope::peek(&frame)
    );

    // So is one hidden behind a later duplicate of its key, which a dict drops.
    let mut hidden = map(2);
    hidden.push(0x07);
    hidden.extend_from_slice(&complex);
    hidden.extend_from_slice(&[0xcc, 0x07]);
    hidden.extend_from_slice(&array);
    let frame = request_with("session_id", &hidden);
    let peeked = RequestEnvelope::peek(&frame).unwrap();
    assert_eq!(peeked.session_id, Some(SessionId::Unrepresentable));
    assert_eq!(RequestEnvelope::decode(&frame), Ok(peeked));

    // Nested more than 32 containers deep inside a routing field, a marker is stepped
    // over like one under any other key: `peek` passes it and `decode` does not.
    let mut deep = vec![0x91; 40];
    deep.extend_from_slice(&complex);
    let frame = request_with("session_id", &deep);
    assert_eq!(
        RequestEnvelope::peek(&frame).unwrap().session_id,
        Some(SessionId::Unrepresentable)
    );
    assert_eq!(
        RequestEnvelope::decode(&frame),
        Err(Error::UnsupportedDtype("<c8".to_owned()))
    );

    // More than eight rejected markers each hidden behind a duplicate key: `peek` stops
    // looking ahead and rejects a frame the reference, and `decode`, accept.
    let mut many = map(15);
    for index in 0..5u8 {
        many.push(index);
        many.extend_from_slice(&complex);
    }
    for index in 0..10u8 {
        many.push(index % 5);
        many.extend_from_slice(if index < 5 { &complex } else { &array });
    }
    let frame = request_with("session_id", &many);
    assert!(RequestEnvelope::decode(&frame).is_ok());
    assert_eq!(
        RequestEnvelope::peek(&frame),
        Err(Error::UnsupportedDtype("<c8".to_owned()))
    );

    // Client text in an error is cut short.
    let name = "x".repeat(5000);
    let mut long_dtype = Vec::new();
    long_dtype.extend(map(4));
    put_bin(&mut long_dtype, b"__ndarray__");
    long_dtype.push(0xc3);
    put_bin(&mut long_dtype, b"data");
    put_bin(&mut long_dtype, &[]);
    put_bin(&mut long_dtype, b"dtype");
    long_dtype.extend_from_slice(&[0xda, 0x13, 0x88]);
    long_dtype.extend_from_slice(name.as_bytes());
    put_bin(&mut long_dtype, b"shape");
    long_dtype.push(0x90);
    assert_eq!(
        Observation::decode(&request_with("x", &long_dtype)),
        Err(Error::UnsupportedDtype("x".repeat(32)))
    );
}

// --- dtype text -----------------------------------------------------------------

#[test]
fn datetime_dtypes_round_trip_with_unit_and_multiple() {
    // What NumPy 2.3 prints for `numpy.dtype(text).str`.
    for (text, printed) in [
        ("<M8[ns]", "<M8[ns]"),
        ("<m8[2D]", "<m8[2D]"),
        (">M8[s]", ">M8[s]"),
        ("M8", "<M8"),
        ("m8", "<m8"),
        ("M8[generic]", "<M8"),
        ("datetime64[ms]", "<M8[ms]"),
        ("timedelta64", "<m8"),
        ("M8[10s]", "<M8[10s]"),
        ("M8[1s]", "<M8[s]"),
        ("M8[\u{3bc}s]", "<M8[us]"),
        ("M8[D/3]", "<M8[8h]"),
        ("M8[2s/4]", "<M8[500ms]"),
        ("M8[Y/5]", "<M8[73D]"),
        ("M8[W/2]", "<M8[84h]"),
        ("M8[3s/2]", "<M8[1500ms]"),
        ("M8[fs/1000]", "<M8[as]"),
        ("()M8[s]", "<M8[s]"),
        ("<f4", "<f4"),
        ("|u1", "|u1"),
        ("S16", "|S16"),
        ("<U8", "<U8"),
    ] {
        let dtype = DType::parse(text).unwrap();
        assert_eq!(dtype.to_string(), printed, "{text}");
        // The printed form parses back to the same dtype.
        assert_eq!(DType::parse(printed).unwrap(), dtype, "{text}");
    }

    // Through an encoded array and back, for the two dtypes NumPy must not lose.
    for text in ["<M8[ns]", "<m8[2D]"] {
        let dtype = DType::parse(text).unwrap();
        let data = 1_700_000_000_000_000_000i64.to_le_bytes();
        let array = NdArray::new(dtype, vec![1], &data).unwrap();
        let message = ServerMessage::Actions(Actions::Array(array));
        let encoded = message.encode().unwrap();
        let mut marker = vec![0xc4, 0x05];
        marker.extend_from_slice(b"dtype");
        marker.push(0xa0 | text.len() as u8);
        marker.extend_from_slice(text.as_bytes());
        assert!(
            encoded.windows(marker.len()).any(|window| window == marker),
            "{text} is not in the encoded array"
        );
        let ServerMessage::Actions(Actions::Array(decoded)) =
            ServerMessage::decode(&encoded).unwrap()
        else {
            panic!("not an array");
        };
        assert_eq!(decoded.dtype, dtype);
        assert_eq!(decoded.dtype.to_string(), text);
        assert_eq!(decoded.data, data);
    }
}
