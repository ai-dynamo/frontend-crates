// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! LLaVA-NeXT normalizes each tile into the final tensor. Lives in its own test
//! binary because it replaces the global allocator.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use dynamo_multimodal::models::llava::FeatureSelect;
use dynamo_multimodal::models::llava_next::{LlavaNextProcessor, LlavaNextSpec};
use dynamo_multimodal::models::qwen_vl::Resampler;
use dynamo_multimodal::processor::{DecodedMedia, MmFamilyProcessor};

/// The features of one 336 x 336 tile: three f32 planes.
const TILE_BYTES: usize = 3 * 336 * 336 * 4;

static COUNTING: AtomicBool = AtomicBool::new(false);
/// The count and bytes of the allocations of at least `TILE_BYTES` while counting.
static LARGE: AtomicUsize = AtomicUsize::new(0);
static LARGE_BYTES: AtomicUsize = AtomicUsize::new(0);

struct Recording;

unsafe impl GlobalAlloc for Recording {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() >= TILE_BYTES && COUNTING.load(Ordering::Relaxed) {
            LARGE.fetch_add(1, Ordering::Relaxed);
            LARGE_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Recording = Recording;

#[test]
fn each_tile_normalizes_into_the_final_tensor() {
    // llava-hf/llava-v1.6-mistral-7b-hf.
    let family = LlavaNextProcessor::new(LlavaNextSpec {
        image_token_id: 32000,
        patch_size: 14,
        num_additional_image_tokens: 1,
        vision_feature_select_strategy: FeatureSelect::Default,
        shortest_edge: 336,
        crop_size: [336, 336],
        image_grid_pinpoints: vec![[336, 672], [672, 336], [672, 672], [1008, 336], [336, 1008]],
        image_mean: [0.481_454_66, 0.457_827_5, 0.408_210_73],
        image_std: [0.268_629_54, 0.261_302_6, 0.275_777_1],
        resample: Resampler::AtenU8,
    })
    .unwrap();
    // 672 x 336 fills the [336, 672] pinpoint: the base tile and two grid tiles.
    let media = DecodedMedia::Image {
        rgb: (0..336 * 672 * 3).map(|i| (i % 251) as u8).collect(),
        height: 336,
        width: 672,
    };
    COUNTING.store(true, Ordering::Relaxed);
    let item = family.process_item(&media).unwrap();
    COUNTING.store(false, Ordering::Relaxed);
    assert_eq!(item.feature.shape, [3, 3, 336, 336]);
    let large = (
        LARGE.load(Ordering::Relaxed),
        LARGE_BYTES.load(Ordering::Relaxed),
    );
    assert_eq!(large, (1, 3 * TILE_BYTES));
}
