// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A JPEG pixel buffer that the host cannot allocate gives an error, not an
//! abort: `Internal` from `decode_channels`, whose byte caps passed, and
//! `LimitExceeded` from `decode_rgb`. Lives in its own test binary because it
//! replaces the global allocator.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use dynamo_multimodal::MmError;
use dynamo_multimodal::image::decode::{
    DecodeLimits, DecodeOptions, PixelFormat, decode_channels, decode_rgb,
};

/// 800x600 RGB: a 1,440,000-byte buffer.
const JPEG: &[u8] = include_bytes!("fixtures/mm_parity/images/large_800x600.jpg");
/// 90x70 gray: a 6,300-byte buffer, or 18,900 bytes as RGB.
const GRAY_JPEG: &[u8] = include_bytes!("fixtures/mm_parity/images/gray_90x70.jpg");

/// The largest Rust allocation that succeeds. libjpeg-turbo allocates its own
/// memory with `malloc`, which this does not cap.
static LIMIT: AtomicUsize = AtomicUsize::new(usize::MAX);

struct Capped;

unsafe impl GlobalAlloc for Capped {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() > LIMIT.load(Ordering::Relaxed) {
            return std::ptr::null_mut();
        }
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Capped = Capped;

/// The answer of `decode_channels`.
fn is_host_fault<T>(result: Result<T, MmError>) -> bool {
    matches!(
        result,
        Err(MmError::Internal { message, .. }) if message == "jpeg: cannot allocate the pixel buffer"
    )
}

/// The answer of `decode_rgb`.
fn is_over_limit<T>(result: Result<T, MmError>) -> bool {
    matches!(
        result,
        Err(MmError::LimitExceeded { message, .. }) if message == "jpeg: pixel buffer allocation failed"
    )
}

/// One test, so that no other thread of this binary allocates under the cap.
#[test]
fn a_failed_jpeg_allocation_is_an_error() {
    let options = DecodeOptions::default();
    let limits = DecodeLimits::default();

    LIMIT.store(1024 * 1024, Ordering::Relaxed);
    let channels = decode_channels(JPEG, &options);
    let rgb = decode_rgb(JPEG, &limits);
    LIMIT.store(usize::MAX, Ordering::Relaxed);
    assert!(is_host_fault(channels));
    assert!(is_over_limit(rgb));

    // The gray buffer fits under a cap that the RGB buffer of the same file
    // does not.
    LIMIT.store(8 * 1024, Ordering::Relaxed);
    let channels = decode_channels(GRAY_JPEG, &options);
    let rgb = decode_rgb(GRAY_JPEG, &limits);
    LIMIT.store(usize::MAX, Ordering::Relaxed);
    let channels = channels.unwrap();
    assert_eq!(channels.pixel_format, PixelFormat::L8);
    assert_eq!(channels.pixels.len(), 70 * 90);
    assert!(is_over_limit(rgb));

    assert_eq!(
        decode_channels(JPEG, &options).unwrap().pixels.len(),
        600 * 800 * 3
    );
    assert_eq!(decode_rgb(JPEG, &limits).unwrap().0.len(), 600 * 800 * 3);
}
