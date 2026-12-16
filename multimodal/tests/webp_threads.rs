// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The first WebP decodes of a process run libwebp's one-time DSP setup. This
//! binary decodes nothing before 8 threads start their first decode at once.

use dynamo_multimodal::image::decode::{DecodeLimits, decode_rgb};
use sha2::{Digest, Sha256};
use std::sync::Barrier;

const WEBP: &[u8] = include_bytes!("fixtures/mm_parity/images/lossy_90x70.webp");
/// `decode.json`: `Image.open(f).convert("RGB")` of this file, Pillow 12.3.0.
const PILLOW_RGB_SHA256: &str = "cf4804bcbc5dbdfa1f4e10651a0e8a49f399eb899a0ff579b55afa74a783ee0b";

#[test]
fn eight_threads_decode_their_first_webp_at_once() {
    let barrier = Barrier::new(8);
    let digests: Vec<String> = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..8)
            .map(|_| {
                scope.spawn(|| {
                    barrier.wait();
                    let (rgb, h, w) = decode_rgb(WEBP, &DecodeLimits::default()).unwrap();
                    assert_eq!((h, w), (70, 90));
                    Sha256::digest(rgb)
                        .iter()
                        .map(|byte| format!("{byte:02x}"))
                        .collect()
                })
            })
            .collect();
        threads
            .into_iter()
            .map(|thread| thread.join().unwrap())
            .collect()
    });
    assert_eq!(digests, vec![PILLOW_RGB_SHA256; 8]);
}
