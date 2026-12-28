// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! An allocation that fails in the Inkling resize gives `LimitExceeded`, not an
//! abort. Lives in its own test binary because it replaces the global allocator.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use dynamo_multimodal::MmError;
use dynamo_multimodal::models::inkling::{InklingProcessor, InklingSpec};
use dynamo_multimodal::processor::{DecodedMedia, MmFamilyProcessor};

/// The largest allocation that succeeds.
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

#[test]
fn a_failed_resize_allocation_gives_limit_exceeded() {
    let family = InklingProcessor::new(InklingSpec {
        image_token_id: -101,
        patch_size: 1,
        rescale_image_frac: Some(2.0),
        rescale_image_max_upscaled_long_edge: None,
        image_mean: [0.5; 3],
        image_std: [0.5; 3],
        exif_transpose: false,
    })
    .unwrap();
    let media = DecodedMedia::Image {
        rgb: vec![0; 1024 * 3],
        height: 1,
        width: 1024,
    };
    // The 2x upscale to 2048x2 takes 49,176 bytes for the feature and 114,688
    // for the horizontal Lanczos coefficient table.
    LIMIT.store(64 * 1024, Ordering::Relaxed);
    let result = family.process_item(&media);
    LIMIT.store(usize::MAX, Ordering::Relaxed);
    assert!(matches!(
        result,
        Err(MmError::LimitExceeded { message, .. }) if message == "resize: buffer allocation failed"
    ));
}
