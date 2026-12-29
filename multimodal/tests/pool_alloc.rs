// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The pool's own allocations. A pixel allocation that fails below its size
//! cutoff gives an error, not an abort, and an empty pool leaves nothing on the
//! heap. Lives in its own test binary because it replaces the global allocator.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use dynamo_multimodal::image::decode::{DecodeLimits, decode_rgb};
use dynamo_multimodal::processor::DecodedMedia;
use dynamo_multimodal::{MmError, buffers, registry};

const WEBP: &[u8] = include_bytes!("fixtures/mm_parity/images/lossy_90x70.webp");

/// The size of the allocations to refuse; 0 refuses none.
static REFUSE: AtomicUsize = AtomicUsize::new(0);
static REFUSED: AtomicUsize = AtomicUsize::new(0);
/// A refused allocation empties the pool that both tests share.
static POOL: Mutex<()> = Mutex::new(());
thread_local! {
    /// The live heap bytes of this thread.
    static LIVE: Cell<usize> = const { Cell::new(0) };
}

struct Refuse;

unsafe impl GlobalAlloc for Refuse {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() == REFUSE.load(Ordering::Relaxed) {
            REFUSED.fetch_add(1, Ordering::Relaxed);
            return std::ptr::null_mut();
        }
        LIVE.set(LIVE.get().wrapping_add(layout.size()));
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        LIVE.set(LIVE.get().wrapping_sub(layout.size()));
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Refuse = Refuse;

#[test]
fn a_refused_small_webp_pixel_allocation_is_retried_once_then_an_error() {
    let _pool = POOL.lock().unwrap();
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

#[test]
fn an_empty_pool_leaves_nothing_on_the_heap() {
    let _pool = POOL.lock().unwrap();
    let llava = registry::processor_from_spec(
        r#"{"family": "llava", "image_token_id": 32000, "patch_size": 14,
            "num_additional_image_tokens": 1, "vision_feature_select_strategy": "default",
            "shortest_edge": 336, "crop_size": [336, 336],
            "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
            "resample": "aten_u8"}"#,
    )
    .unwrap();
    let image = DecodedMedia::Image {
        rgb: vec![0; 336 * 336 * 3],
        height: 336,
        width: 336,
    };
    let item = || llava.process_item(&image).unwrap();
    buffers::set_idle_limit(1 << 20);
    let live = LIVE.get();
    drop(item());
    assert_eq!(LIVE.get(), live);

    // The pool cannot keep a tensor of 1,354,752 bytes under a limit of 1 MiB.
    buffers::recycle_processed_items([item()]);
    assert_eq!(LIVE.get(), live);

    buffers::set_idle_limit(2 << 20);
    buffers::recycle_processed_items([item()]);
    assert_eq!(LIVE.get(), live + 336 * 336 * 3 * 4);
    drop(item());
    assert_eq!(LIVE.get(), live);
}
