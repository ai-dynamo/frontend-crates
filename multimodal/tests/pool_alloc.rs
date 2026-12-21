// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A pixel allocation that fails below the pool's size cutoff gives an error,
//! not an abort. Lives in its own test binary because it replaces the global
//! allocator.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use dynamo_multimodal::MmError;
use dynamo_multimodal::image::decode::{DecodeLimits, decode_rgb};

const WEBP: &[u8] = include_bytes!("fixtures/mm_parity/images/lossy_90x70.webp");

/// The size of the allocations to refuse; 0 refuses none.
static REFUSE: AtomicUsize = AtomicUsize::new(0);
static REFUSED: AtomicUsize = AtomicUsize::new(0);

struct Refuse;

unsafe impl GlobalAlloc for Refuse {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() == REFUSE.load(Ordering::Relaxed) {
            REFUSED.fetch_add(1, Ordering::Relaxed);
            return std::ptr::null_mut();
        }
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Refuse = Refuse;

#[test]
fn a_refused_small_webp_pixel_allocation_is_retried_once_then_an_error() {
    let limits = DecodeLimits::default();
    let expected = decode_rgb(WEBP, &limits).unwrap();
    REFUSE.store(90 * 70 * 3, Ordering::Relaxed);
    let refused = decode_rgb(WEBP, &limits);
    REFUSE.store(0, Ordering::Relaxed);
    assert_eq!(REFUSED.load(Ordering::Relaxed), 2);
    let error = refused.unwrap_err();
    assert!(matches!(error, MmError::Internal { .. }), "{error:?}");
    assert_eq!(error.to_string(), "webp: cannot allocate the pixel buffer");
    assert_eq!(decode_rgb(WEBP, &limits).unwrap(), expected);
}
