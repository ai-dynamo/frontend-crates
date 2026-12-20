// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! An allocation that fails in an image resize gives `LimitExceeded`, not an
//! abort. Lives in its own test binary because it replaces the global allocator.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use dynamo_multimodal::processor::DecodedMedia;
use dynamo_multimodal::{MmError, buffers, registry};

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
    let rgb = |height: usize, width: usize| DecodedMedia::Image {
        rgb: vec![0; height * width * 3],
        height,
        width,
    };
    // Each cap admits the features and refuses a buffer of the resize.
    let cases = [
        // 1,935,360 feature bytes, and 2,880,000 between the passes.
        (
            r#"{"family": "gemma4", "image_token_id": 258880, "boi_token_id": 255999,
                "eoi_token_id": 258882, "patch_size": 16, "pooling_kernel_size": 3,
                "max_soft_tokens": 70}"#,
            rgb(20_000, 100),
            2 << 20,
        ),
        // 517,440 feature bytes, and 1,680,000 between the passes.
        (
            r#"{"family": "pixtral", "image_token_id": 10, "image_break_token_id": 12,
                "image_end_token_id": 13, "patch_size": 14, "spatial_merge_size": 2,
                "longest_edge": 1540, "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5]}"#,
            rgb(20_000, 100),
            1 << 20,
        ),
        // 5,419,008 feature bytes, and 20,160,000 between the passes of the base tile.
        (
            r#"{"family": "llava_next", "image_token_id": 32000, "patch_size": 14,
                "num_additional_image_tokens": 1, "vision_feature_select_strategy": "default",
                "shortest_edge": 336, "crop_size": [336, 336],
                "image_grid_pinpoints": [[336, 672], [672, 336], [672, 672], [1008, 336],
                    [336, 1008]],
                "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
                "resample": "aten_u8"}"#,
            // Past the 2.5M pixels that llava_next resizes on its caller.
            rgb(20_000, 126),
            8 << 20,
        ),
        // 2,408,448 feature bytes, and 3,376,128 between the passes.
        (
            r#"{"family": "kimi_k25", "image_token_id": 163605, "patch_size": 14,
                "merge_kernel_size": 2, "in_patch_limit": 16384, "patch_limit_on_one_side": 512,
                "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}"#,
            rgb(40_000, 157),
            3 << 20,
        ),
        // 2,408,448 feature bytes, and 25,120,000 in the copy of the RGBA source.
        (
            r#"{"family": "kimi_k3", "image_token_id": 163605, "patch_size": 14,
                "merge_kernel_size": 2, "in_patch_limit": 65536, "patch_limit_on_one_side": 512,
                "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
                "transparent_bg_config": {"pattern": "chessboard", "chessboard_square_size": 8,
                    "chessboard_square_on_top_left": true, "chessboard_white_value": 255,
                    "chessboard_gray_value": 180},
                "transparent_bg_fill_stage": "after_resize"}"#,
            DecodedMedia::ImageRgba {
                rgba: vec![0; 40_000 * 157 * 4],
                height: 40_000,
                width: 157,
            },
            16 << 20,
        ),
    ];
    // A one-thread resize takes the banded kernels where the CPU has them,
    // and they hold no whole image between the passes.
    #[cfg(feature = "parallel")]
    dynamo_multimodal::execution::init_pool(2).unwrap();
    for (spec, media, cap) in cases {
        let family = registry::processor_from_spec(spec).unwrap();
        assert!(family.process_item(&media).is_ok(), "{spec}");
        // The pool would serve the resize buffers of the call above.
        buffers::release();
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
