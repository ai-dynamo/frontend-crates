// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! An allocation that fails while an image is processed gives `LimitExceeded`,
//! not an abort, also when the heap has no byte left for the error. So does an
//! invalid image give its own error. Lives in its own test binary because it
//! replaces the global allocator.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use dynamo_multimodal::processor::DecodedMedia;
use dynamo_multimodal::{MmError, registry};

/// The size of the one allocation that fails; 0 refuses none.
static REFUSED: AtomicUsize = AtomicUsize::new(0);
/// Whether that failure also refuses every later allocation.
static EXHAUST: AtomicBool = AtomicBool::new(false);
/// The allocations that succeed before every later one fails.
static LEFT: AtomicUsize = AtomicUsize::new(usize::MAX);

fn take_one(left: usize) -> Option<usize> {
    if left == usize::MAX {
        Some(left)
    } else {
        left.checked_sub(1)
    }
}

struct Capped;

unsafe impl GlobalAlloc for Capped {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() == REFUSED.load(Ordering::Relaxed) {
            if EXHAUST.load(Ordering::Relaxed) {
                LEFT.store(0, Ordering::Relaxed);
            }
            return std::ptr::null_mut();
        }
        let left = LEFT.fetch_update(Ordering::Relaxed, Ordering::Relaxed, take_one);
        if left.is_err() {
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
fn a_failed_allocation_gives_limit_exceeded() {
    let rgb = |height: usize, width: usize| DecodedMedia::Image {
        rgb: vec![0; height * width * 3],
        height,
        width,
    };
    // Each case but the last refuses the resized image, which every resize path allocates.
    let cases = [
        // 483,840 bytes of resized RGB.
        (
            r#"{"family": "gemma4", "image_token_id": 258880, "boi_token_id": 255999,
                "eoi_token_id": 258882, "patch_size": 16, "pooling_kernel_size": 3,
                "max_soft_tokens": 70}"#,
            rgb(20_000, 100),
            483_840,
        ),
        // 129,360 bytes of resized RGB.
        (
            r#"{"family": "pixtral", "image_token_id": 10, "image_break_token_id": 12,
                "image_end_token_id": 13, "patch_size": 14, "spatial_merge_size": 2,
                "longest_edge": 1540, "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5]}"#,
            rgb(20_000, 100),
            129_360,
        ),
        // 338,688 bytes of resized RGB in the base tile.
        (
            r#"{"family": "llava_next", "image_token_id": 32000, "patch_size": 14,
                "num_additional_image_tokens": 1, "vision_feature_select_strategy": "default",
                "shortest_edge": 336, "crop_size": [336, 336],
                "image_grid_pinpoints": [[336, 672], [672, 336], [672, 672], [1008, 336],
                    [336, 1008]],
                "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
                "resample": "aten_u8"}"#,
            rgb(20_000, 100),
            338_688,
        ),
        // 602,112 bytes of resized RGB.
        (
            r#"{"family": "kimi_k25", "image_token_id": 163605, "patch_size": 14,
                "merge_kernel_size": 2, "in_patch_limit": 16384, "patch_limit_on_one_side": 512,
                "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}"#,
            rgb(40_000, 157),
            602_112,
        ),
        // 25,120,000 bytes in the copy of the RGBA source.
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
            25_120_000,
        ),
        // 260,820 bytes in the width pass's coefficient table.
        (
            r#"{"family": "llava", "image_token_id": 32000, "patch_size": 14,
                "num_additional_image_tokens": 1, "vision_feature_select_strategy": "default",
                "shortest_edge": 336, "crop_size": [336, 336],
                "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
                "resample": "aten_u8"}"#,
            rgb(16, 621),
            260_820,
        ),
    ];
    let [gemma4, pixtral, llava_next, kimi_k25, _, llava] = cases.each_ref().map(|case| case.0);
    // At 0 the pool serves no resize buffer of a previous call. The setter would
    // hide a first read of the variable with no heap left.
    // SAFETY: no other thread of this binary uses the environment.
    unsafe { std::env::set_var("DYN_MM_BUFFER_POOL_MB", "0") };

    // Refuse each allocation of an item in turn, with every later one. These
    // images need no resize, so the item's metadata allocates last.
    let step3_vl = r#"{"family": "step3_vl", "image_token_id": 128001,
        "image_start_token_id": 128000, "image_end_token_id": 128002,
        "patch_start_token_id": 128003, "patch_end_token_id": 128005,
        "patch_newline_token_id": 128004}"#;
    let qwen_vl = r#"{"family": "qwen_vl", "image_token_id": 151655, "patch_size": 14, "merge_size": 2,
        "temporal_patch_size": 2, "min_pixels": 3136, "max_pixels": 12845056,
        "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}"#;
    let nemotron_vl = r#"{"family": "nemotron_vl", "tile_rule": "native_round",
        "request_budget": "text_aware", "max_model_len": 16384, "image_token_id": 18,
        "image_start_token_id": 19, "image_end_token_id": 20, "patch_size": 16,
        "downsample_factor": 2, "min_num_patches": 1024, "max_num_patches": 13312,
        "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
        "video": {"temporal_patch_size": 2, "target_num_patches": 0,
            "maintain_aspect_ratio": true, "image_size": 224, "pruning_rate": 0.0,
            "missing_fps": "zero"}}"#;
    let frame = DecodedMedia::Video {
        rgb: vec![0; 224 * 224 * 3],
        height: 224,
        width: 224,
        frame_indices: vec![0],
        fps: 24.0,
    };
    for (spec, media) in [
        (step3_vl, rgb(728, 728)),
        (step3_vl, rgb(504, 1008)),
        (llava, rgb(336, 336)),
        (llava_next, rgb(336, 336)),
        (gemma4, rgb(384, 384)),
        (pixtral, rgb(336, 336)),
        (kimi_k25, rgb(336, 336)),
        (qwen_vl, rgb(336, 336)),
        (nemotron_vl, frame),
    ] {
        let family = registry::processor_from_spec(spec).unwrap();
        for allowed in 0.. {
            LEFT.store(allowed, Ordering::Relaxed);
            // 18 is Nemotron VL's placeholder; the other families do not read the prompt.
            let item = family.process_items(&[18], std::slice::from_ref(&media));
            LEFT.store(usize::MAX, Ordering::Relaxed);
            match item {
                Ok(_) => break,
                Err(error) => assert!(
                    matches!(error, MmError::LimitExceeded { .. }),
                    "{spec}, {allowed} allocations: {error:?}"
                ),
            }
        }
    }

    // A rejected image after a valid one: its error text finds a heap that the
    // first image's output fills.
    let thin = || rgb(13_378, 1);
    let short = || DecodedMedia::Image {
        rgb: vec![0; 100],
        height: 64,
        width: 64,
    };
    let rgba = || DecodedMedia::ImageRgba {
        rgba: vec![0; 64 * 64 * 4],
        height: 64,
        width: 64,
    };
    for (spec, side, rejected) in [
        (step3_vl, 728, thin()),
        (step3_vl, 728, short()),
        (step3_vl, 728, rgba()),
        (llava, 336, thin()),
        (llava, 336, short()),
        (llava, 336, rgba()),
        (llava_next, 336, short()),
        (llava_next, 336, rgba()),
        (qwen_vl, 336, thin()),
    ] {
        let family = registry::processor_from_spec(spec).unwrap();
        let media = [rgb(side, side), rejected];
        // 151655 is Qwen-VL's placeholder; the other families do not read the prompt.
        let prompt = [151_655; 2];
        let expected = family.process_items(&prompt, &media).err().unwrap();
        for allowed in 0.. {
            LEFT.store(allowed, Ordering::Relaxed);
            let error = family.process_items(&prompt, &media).err();
            LEFT.store(usize::MAX, Ordering::Relaxed);
            let error = error.unwrap();
            let same_kind = std::mem::discriminant(&error) == std::mem::discriminant(&expected);
            if same_kind && error.to_string() == expected.to_string() {
                break;
            }
            assert!(
                matches!(error, MmError::LimitExceeded { .. })
                    || same_kind && error.to_string().is_empty(),
                "{spec}, {allowed} allocations: {error:?}"
            );
        }
    }

    for (spec, media, refused) in cases {
        let family = registry::processor_from_spec(spec).unwrap();
        assert!(family.process_item(&media).is_ok(), "{spec}");
        for (exhaust, expected) in [(false, "resize: buffer allocation failed"), (true, "")] {
            EXHAUST.store(exhaust, Ordering::Relaxed);
            REFUSED.store(refused, Ordering::Relaxed);
            let error = family.process_item(&media).err();
            REFUSED.store(0, Ordering::Relaxed);
            LEFT.store(usize::MAX, Ordering::Relaxed);
            assert!(
                matches!(&error, Some(MmError::LimitExceeded { message, .. }) if message == expected),
                "{spec}, exhaust {exhaust}: {error:?}"
            );
        }
    }
}
