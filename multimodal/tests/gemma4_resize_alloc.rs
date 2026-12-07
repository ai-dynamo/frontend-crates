// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! An allocation that fails in the Gemma 4 resize gives `LimitExceeded`, not an
//! abort. Lives in its own test binary because it replaces the global allocator.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use dynamo_multimodal::MmError;
use dynamo_multimodal::models::gemma4::{Gemma4Processor, Gemma4Spec};
use dynamo_multimodal::models::qwen_vl::Resampler;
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
    let family = Gemma4Processor::new(Gemma4Spec {
        image_token_id: 258880,
        boi_token_id: 255999,
        eoi_token_id: 258882,
        patch_size: 16,
        pooling_kernel_size: 3,
        max_soft_tokens: 70,
        merge_patches: false,
        resample: Resampler::AtenU8,
    })
    .unwrap();
    let media = DecodedMedia::Image {
        rgb: vec![0; 3000 * 3000 * 3],
        height: 3000,
        width: 3000,
    };
    assert!(family.process_item(&media).is_ok());
    // The resize to 384x384 takes 3,456,000 bytes for the image between its two
    // passes, and the features of the 70-token budget take 1,935,360.
    LIMIT.store(2 << 20, Ordering::Relaxed);
    let result = family.process_item(&media);
    LIMIT.store(usize::MAX, Ordering::Relaxed);
    assert!(matches!(
        result,
        Err(MmError::LimitExceeded { message, .. }) if message == "resize: buffer allocation failed"
    ));
}
