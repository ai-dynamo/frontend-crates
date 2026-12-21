// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A pixel allocation that fails below the pool's size cutoff gives an error,
//! not an abort. Lives in its own test binary because it replaces the global
//! allocator.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use dynamo_multimodal::MmError;
use dynamo_multimodal::image::decode::{DecodeLimits, decode_rgb};

/// The size of the next allocation to refuse, once; 0 refuses none.
static REFUSE: AtomicUsize = AtomicUsize::new(0);

struct OneShot;

unsafe impl GlobalAlloc for OneShot {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let size = layout.size();
        if REFUSE
            .compare_exchange(size, 0, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            return std::ptr::null_mut();
        }
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: OneShot = OneShot;

#[test]
fn a_failed_small_webp_pixel_allocation_is_an_error_and_a_retry_succeeds() {
    let data = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/mm_parity/images/lossy_90x70.webp"
    ))
    .unwrap();
    let limits = DecodeLimits::default();
    let expected = decode_rgb(&data, &limits).unwrap();
    REFUSE.store(90 * 70 * 3, Ordering::Relaxed);
    let refused = decode_rgb(&data, &limits);
    let armed = REFUSE.swap(0, Ordering::Relaxed);
    assert_eq!(armed, 0, "the decode never asked for the pixel buffer");
    let error = refused.unwrap_err();
    assert!(matches!(error, MmError::Internal { .. }), "{error:?}");
    assert_eq!(error.to_string(), "webp: cannot allocate the pixel buffer");
    assert_eq!(decode_rgb(&data, &limits).unwrap(), expected);
}
