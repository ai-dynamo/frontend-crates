// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! An allocation that fails in an image resize gives `LimitExceeded`, not an
//! abort. Lives in its own test binary because it replaces the global allocator.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use dynamo_multimodal::processor::DecodedMedia;
use dynamo_multimodal::{MmError, registry};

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
    // Each cap admits the features and refuses the image between the two
    // resize passes of a picture 100 wide and 20,000 tall.
    let cases = [
        // 1,935,360 feature bytes, and 2,880,000 between the passes.
        (
            r#"{"family": "gemma4", "image_token_id": 258880, "boi_token_id": 255999,
                "eoi_token_id": 258882, "patch_size": 16, "pooling_kernel_size": 3,
                "max_soft_tokens": 70}"#,
            2 << 20,
        ),
        // 517,440 feature bytes, and 1,680,000 between the passes.
        (
            r#"{"family": "pixtral", "image_token_id": 10, "image_break_token_id": 12,
                "image_end_token_id": 13, "patch_size": 14, "spatial_merge_size": 2,
                "longest_edge": 1540, "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5]}"#,
            1 << 20,
        ),
    ];
    let media = DecodedMedia::Image {
        rgb: vec![0; 20_000 * 100 * 3],
        height: 20_000,
        width: 100,
    };
    for (spec, cap) in cases {
        let family = registry::processor_from_spec(spec).unwrap();
        assert!(family.process_item(&media).is_ok(), "{spec}");
        LIMIT.store(cap, Ordering::Relaxed);
        let result = family.process_item(&media);
        LIMIT.store(usize::MAX, Ordering::Relaxed);
        assert!(
            matches!(
                result,
                Err(MmError::LimitExceeded { message, .. })
                    if message == "resize: buffer allocation failed"
            ),
            "{spec}"
        );
    }
}
