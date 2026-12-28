// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A buffer that the pool lends must not hold memory that the next allocation
//! of the same request needs. Lives in its own test binary because it replaces
//! the global allocator.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

use dynamo_multimodal::processor::{DecodedMedia, ProcessedItem};
use dynamo_multimodal::{MmError, buffers, registry};

static LIVE: AtomicUsize = AtomicUsize::new(0);
/// The tests share the heap counters, so they run one at a time.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
/// The most live heap bytes; an allocation past it fails.
static CAP: AtomicUsize = AtomicUsize::new(usize::MAX);
/// The most live heap bytes since the last reset.
static PEAK: AtomicUsize = AtomicUsize::new(0);
/// On a thread that sets `COUNTED`, the allocations from this index on fail.
static FAIL_FROM: AtomicUsize = AtomicUsize::new(usize::MAX);
/// On that thread, an allocation of this size or more fails, and all after it.
static FAIL_SIZE: AtomicUsize = AtomicUsize::new(usize::MAX);
static COUNT: AtomicUsize = AtomicUsize::new(0);
thread_local! {
    static COUNTED: Cell<bool> = const { Cell::new(false) };
    /// The live heap bytes of this thread, and the most since the last reset.
    static OWN: Cell<(isize, isize)> = const { Cell::new((0, 0)) };
}

fn own(change: isize) {
    OWN.with(|own| {
        let (live, peak) = own.get();
        own.set((live + change, peak.max(live + change)));
    });
}

fn over_cap(size: usize, live: usize) -> bool {
    let counted = COUNTED.with(Cell::get) && {
        if size >= FAIL_SIZE.load(Ordering::Relaxed) {
            FAIL_FROM.store(0, Ordering::Relaxed);
        }
        COUNT.fetch_add(1, Ordering::Relaxed) >= FAIL_FROM.load(Ordering::Relaxed)
    };
    counted || live > CAP.load(Ordering::Relaxed)
}

struct Capped;

unsafe impl GlobalAlloc for Capped {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let live = LIVE.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
        if over_cap(layout.size(), live) {
            LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
            return std::ptr::null_mut();
        }
        PEAK.fetch_max(live, Ordering::Relaxed);
        own(layout.size() as isize);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
        own(-(layout.size() as isize));
        unsafe { System.dealloc(pointer, layout) }
    }
    /// Counts only the growth, as an in-place or remapped reallocation does.
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let grow = size.saturating_sub(layout.size());
        let live = LIVE.fetch_add(grow, Ordering::Relaxed) + grow;
        if over_cap(size, live) {
            LIVE.fetch_sub(grow, Ordering::Relaxed);
            return std::ptr::null_mut();
        }
        PEAK.fetch_max(live, Ordering::Relaxed);
        let moved = unsafe { System.realloc(pointer, layout, size) };
        match moved.is_null() {
            true => LIVE.fetch_sub(grow, Ordering::Relaxed),
            false => {
                own(size as isize - layout.size() as isize);
                LIVE.fetch_sub(layout.size().saturating_sub(size), Ordering::Relaxed)
            }
        };
        moved
    }
}

#[global_allocator]
static ALLOCATOR: Capped = Capped;

const QWEN2_VL: &str = r#"{"family": "qwen_vl", "image_token_id": 151655, "patch_size": 14,
    "merge_size": 2, "temporal_patch_size": 2, "min_pixels": 3136, "max_pixels": 4000000,
    "image_mean": [0.48145466, 0.4578275, 0.40821073],
    "image_std": [0.26862954, 0.26130258, 0.27577711]}"#;
const KIMI_K25: &str = r#"{"family": "kimi_k25", "image_token_id": 163605, "patch_size": 14,
    "merge_kernel_size": 2, "in_patch_limit": 16384, "patch_limit_on_one_side": 512,
    "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}"#;
const KIMI_K3: &str = r#"{"family": "kimi_k3", "image_token_id": 163605, "patch_size": 14,
    "merge_kernel_size": 2, "in_patch_limit": 65536, "patch_limit_on_one_side": 512,
    "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
    "transparent_bg_config": {"pattern": "chessboard", "chessboard_square_size": 8,
        "chessboard_square_on_top_left": true, "chessboard_white_value": 255,
        "chessboard_gray_value": 180},
    "transparent_bg_fill_stage": "after_resize"}"#;
const LLAVA: &str = r#"{"family": "llava", "image_token_id": 32000, "patch_size": 14,
    "num_additional_image_tokens": 1, "vision_feature_select_strategy": "default",
    "shortest_edge": 336, "crop_size": [336, 336],
    "image_mean": [0.48145466, 0.4578275, 0.40821073],
    "image_std": [0.26862954, 0.26130258, 0.27577711], "resample": "aten_u8"}"#;

fn rgb(height: usize, width: usize) -> DecodedMedia {
    DecodedMedia::Image {
        rgb: vec![77; height * width * 3],
        height,
        width,
    }
}

fn rgba(side: usize) -> DecodedMedia {
    DecodedMedia::ImageRgba {
        rgba: vec![128; side * side * 4],
        height: side,
        width: side,
    }
}

/// Runs `warm` then `run` from an empty pool, under `cap` more live heap bytes.
fn under_cap(
    cap: usize,
    warm: impl FnOnce(),
    run: impl FnOnce() -> Result<Vec<ProcessedItem>, MmError>,
) -> Result<Vec<ProcessedItem>, MmError> {
    buffers::set_idle_limit(0);
    buffers::set_idle_limit(640 << 20);
    CAP.store(LIVE.load(Ordering::Relaxed) + cap, Ordering::Relaxed);
    warm();
    let result = run();
    CAP.store(usize::MAX, Ordering::Relaxed);
    result
}

#[test]
fn a_lent_buffer_leaves_room_for_the_next_allocation() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let [qwen, kimi_k25, kimi_k3, llava] = [QWEN2_VL, KIMI_K25, KIMI_K3, LLAVA]
        .map(|spec| registry::processor_from_spec(spec).unwrap());
    let (large, pair) = (rgb(1400, 1400), [rgb(1008, 1008), rgb(1008, 1008)]);
    let (small, odd) = (rgb(56, 56), [rgb(1344, 1343), rgb(1008, 1007)]);
    let (rgba_pair, kimi_448, llava_pair) = (
        [rgba(1344), rgba(1008)],
        rgb(448, 448),
        [rgb(336, 336), rgb(336, 336)],
    );
    let recycle = |family: &dyn dynamo_multimodal::processor::MmFamilyProcessor,
                   media: &DecodedMedia| {
        buffers::recycle_processed_items([family.process_item(media).unwrap()])
    };
    let cases = [
        // A recycled 1400x1400 tensor, then two 1008x1008 tensors.
        (
            "qwen2_vl tensor",
            under_cap(
                55_000_000,
                || recycle(&*qwen, &large),
                || qwen.process_items(&[], &pair),
            ),
        ),
        (
            "kimi_k25 tensor",
            under_cap(
                27_500_000,
                || recycle(&*kimi_k25, &large),
                || kimi_k25.process_items(&[], &pair),
            ),
        ),
        // The 1344x1344 composite buffer, lent to the 1008x1008 composite.
        (
            "kimi_k3 composite",
            under_cap(
                38_000_000,
                || recycle(&*kimi_k3, &small),
                || kimi_k3.process_items(&[163605, 163605], &rgba_pair),
            ),
        ),
        // The one-axis resize scratch of 1344x1343, lent to 1008x1007.
        (
            "qwen2_vl resize",
            under_cap(
                72_000_000,
                || recycle(&*qwen, &small),
                || qwen.process_items(&[], &odd),
            ),
        ),
        // A recycled 448x448 Kimi tensor, lent to a 336x336 CLIP tensor.
        (
            "llava clip",
            under_cap(
                3_000_000,
                || recycle(&*kimi_k25, &kimi_448),
                || llava.process_items(&[], &llava_pair),
            ),
        ),
    ];
    let failed: Vec<_> = (cases.iter())
        .filter_map(|(name, result)| {
            result
                .as_ref()
                .err()
                .map(|error| format!("{name}: {error:?}"))
        })
        .collect();
    assert!(failed.is_empty(), "{failed:#?}");
}

fn glm5_next_video() -> Box<dyn dynamo_multimodal::processor::MmFamilyProcessor> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/glm5_next_video/odd_fill/case.json"
    );
    let case: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    registry::processor_from_spec(&case["spec"].to_string()).unwrap()
}

/// Six frames at 10 fps after two recycled GLM images leave their buffers idle.
fn glm5_next_video_after_recycled_images(
    height: usize,
    width: usize,
) -> Result<Vec<ProcessedItem>, MmError> {
    let glm = glm5_next_video();
    let (small, large) = (rgb(112, 112), rgb(1008, 1232));
    let video = DecodedMedia::Video {
        rgb: vec![77; 6 * height * width * 3],
        height,
        width,
        frame_indices: vec![0, 3, 7, 11, 15, 15],
        fps: 10.0,
    };
    under_cap(
        32 << 20,
        || {
            buffers::recycle_processed_items([glm.process_item(&small).unwrap()]);
            buffers::recycle_processed_items([glm.process_item(&large).unwrap()]);
        },
        || glm.process_items(&[], std::slice::from_ref(&video)),
    )
}

#[test]
fn glm5_next_video_360x640_after_recycled_images() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let result = glm5_next_video_after_recycled_images(360, 640);
    assert!(result.is_ok(), "{:?}", result.err());
}

#[test]
fn glm5_next_video_256x1024_after_recycled_images() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let result = glm5_next_video_after_recycled_images(256, 1024);
    assert!(result.is_ok(), "{:?}", result.err());
}

/// The resize coefficients are the first allocation, and they sit outside the pool.
#[test]
fn a_resize_after_a_recycled_tensor_reclaims_the_idle_buffer() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let qwen = registry::processor_from_spec(QWEN2_VL).unwrap();
    let (large, odd) = (rgb(1400, 1400), rgb(1000, 1000));
    buffers::set_idle_limit(0);
    buffers::set_idle_limit(640 << 20);
    buffers::recycle_processed_items([qwen.process_item(&large).unwrap()]);
    // Room for the 1008x1008 request only once the idle 1400x1400 tensor is freed.
    CAP.store(LIVE.load(Ordering::Relaxed) + 4096, Ordering::Relaxed);
    let result = qwen.process_items(&[], std::slice::from_ref(&odd));
    CAP.store(usize::MAX, Ordering::Relaxed);
    assert!(result.is_ok(), "{:?}", result.err());
}

/// A WAV file of `samples` mono PCM16 samples at `rate`; a streamed one
/// declares no length, as a WAV written to a pipe.
#[cfg(feature = "audio-decode")]
fn wav(samples: usize, rate: u32, streamed: bool) -> Vec<u8> {
    let data = if streamed {
        u32::MAX
    } else {
        (samples * 2) as u32
    };
    let mut out = b"RIFF".to_vec();
    out.extend(data.saturating_add(36).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    out.extend(1u16.to_le_bytes());
    out.extend(1u16.to_le_bytes());
    out.extend(rate.to_le_bytes());
    out.extend((rate * 2).to_le_bytes());
    out.extend(2u16.to_le_bytes());
    out.extend(16u16.to_le_bytes());
    out.extend(b"data");
    out.extend(data.to_le_bytes());
    out.extend((0..samples).flat_map(|i| ((i % 64) as i16 * 400).to_le_bytes()));
    out
}

/// The resampler output is the first fallible allocation, and it sits outside the pool.
#[cfg(feature = "audio-decode")]
#[test]
fn a_resample_after_recycled_pcm_reclaims_the_idle_buffer() {
    use dynamo_multimodal::audio::{decode, waveform};
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mono = vec![0.25f32; 1 << 20];
    let config = waveform::WaveformConfig {
        sample_rate: 16000,
        resample: waveform::ResamplePolicy::RubatoFft,
        max_samples: None,
        pad_to_samples: None,
    };
    buffers::set_idle_limit(0);
    buffers::set_idle_limit(640 << 20);
    let pcm = decode::decode(
        &wav(4 << 20, 16000, false),
        &decode::DecodeLimits::default(),
    )
    .unwrap();
    buffers::recycle_decoded_media([pcm]);
    // The 4 MiB copy of `mono` and the resampler fit; its 8 MiB output fits only
    // once the idle 16 MiB PCM is freed.
    CAP.store(LIVE.load(Ordering::Relaxed) + (6 << 20), Ordering::Relaxed);
    let result = waveform::prepare(
        &mono,
        8000,
        1,
        &config,
        &waveform::WaveformLimits::default(),
    );
    CAP.store(usize::MAX, Ordering::Relaxed);
    assert!(result.is_ok(), "{:?}", result.err());
}

/// The resampler returns its own buffer, so no copy of the output is live at the end.
#[cfg(feature = "audio-decode")]
#[test]
fn a_resample_returns_its_buffer_without_a_copy() {
    use dynamo_multimodal::audio::{decode, waveform};
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mono = vec![0.25f32; 1 << 20];
    let config = waveform::WaveformConfig {
        sample_rate: 16000,
        resample: waveform::ResamplePolicy::RubatoFft,
        max_samples: None,
        pad_to_samples: None,
    };
    buffers::set_idle_limit(0);
    buffers::set_idle_limit(640 << 20);
    let pcm = decode::decode(
        &wav(4 << 20, 16000, false),
        &decode::DecodeLimits::default(),
    )
    .unwrap();
    buffers::recycle_decoded_media([pcm]);
    // The 4 MiB copy of `mono` and the 8 MiB output fit next to the idle 16 MiB
    // PCM; a second 8 MiB copy of the output does not.
    CAP.store(LIVE.load(Ordering::Relaxed) + (16 << 20), Ordering::Relaxed);
    let result = waveform::prepare(
        &mono,
        8000,
        1,
        &config,
        &waveform::WaveformLimits::default(),
    );
    CAP.store(usize::MAX, Ordering::Relaxed);
    assert!(result.is_ok(), "{:?}", result.err());
}

/// A streamed WAV grows its PCM in place: the old and the new buffer are never both live.
#[cfg(feature = "audio-decode")]
#[test]
fn a_streamed_wav_grows_its_pcm_in_place() {
    use dynamo_multimodal::audio::decode;
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (finalized, streamed) = (wav(480_000, 16000, false), wav(480_000, 16000, true));
    buffers::set_idle_limit(0);
    drop(decode::decode(&finalized, &decode::DecodeLimits::default()));
    let base = LIVE.load(Ordering::Relaxed);
    PEAK.store(base, Ordering::Relaxed);
    let result = decode::decode(&streamed, &decode::DecodeLimits::default());
    let peak = PEAK.load(Ordering::Relaxed) - base;
    buffers::set_idle_limit(640 << 20);
    assert!(result.is_ok(), "{:?}", result.err());
    // A copy to a doubled buffer holds 1.5 times the PCM while both are live.
    assert!(peak < 480_000 * 4 * 3 / 2, "{peak}");
}

#[cfg(feature = "audio")]
fn log_mel(n_fft: usize, n_mels: usize) -> dynamo_multimodal::audio::features::LogMelExtractor {
    use dynamo_multimodal::audio::features::*;
    LogMelExtractor::new(LogMelConfig {
        sample_rate: 16000,
        n_fft,
        hop_length: 160,
        n_mels,
        min_frequency: 0.0,
        max_frequency: 8000.0,
        mel_scale: MelScale::Slaney,
        slaney_normalize: true,
        window: WindowFunction::HannPeriodic,
        center: CenterPadding::Reflect,
        fft_output: FftOutputPrecision::F32,
        drop_last_frame: true,
        log_floor: 1e-10,
        dynamic_range: Some(8.0),
        output_offset: 4.0,
        output_scale: 0.25,
    })
    .unwrap()
}

/// A log-mel scratch allocation that fails returns `LimitExceeded` and does not abort.
#[cfg(feature = "audio")]
#[test]
fn a_log_mel_scratch_failure_returns_an_error() {
    use dynamo_multimodal::audio::features::FeatureLimits;
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let extractor = log_mel(8192, 128);
    let mono = vec![0.25f32; 16000];
    buffers::set_idle_limit(0);
    // Room for the 64 KiB frame buffer, not for the 512 KiB 16-frame power array.
    CAP.store(LIVE.load(Ordering::Relaxed) + 400_000, Ordering::Relaxed);
    let result = extractor.extract(&mono, 16000, mono.len(), &FeatureLimits::default());
    CAP.store(usize::MAX, Ordering::Relaxed);
    buffers::set_idle_limit(640 << 20);
    assert!(
        matches!(result, Err(MmError::LimitExceeded { .. })),
        "{:?}",
        result.map(|features| features.data.len())
    );
}

/// The audio error paths allocate nothing. When every allocation from the n-th on
/// fails, `extract` and the Qwen3-ASR processor return features or `LimitExceeded`
/// and do not abort. So does `decode` when its PCM buffer cannot grow or its
/// samples fill the heap.
#[cfg(feature = "audio")]
#[test]
fn audio_errors_need_no_allocation() {
    // The cases run alone in a child process, and fail only their own thread's allocations.
    if std::env::var_os("POOL_EXACT_OUTPUT_CHILD").is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "audio_errors_need_no_allocation",
                "--test-threads",
                "1",
            ])
            .env("POOL_EXACT_OUTPUT_CHILD", "1")
            // `set_idle_limit` would hide a first read of the variable during a call.
            .env("DYN_MM_BUFFER_POOL_MB", "0")
            .output()
            .unwrap();
        let (out, err) = (
            String::from_utf8_lossy(&status.stdout),
            String::from_utf8_lossy(&status.stderr),
        );
        assert!(status.status.success(), "{out}{err}");
        return;
    }
    use dynamo_multimodal::audio::features::FeatureLimits;
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let sweep = |run: &dyn Fn() -> Result<(), MmError>| {
        COUNTED.with(|counted| counted.set(true));
        let need = (0..1000).find(|&first| {
            COUNT.store(0, Ordering::Relaxed);
            FAIL_FROM.store(first, Ordering::Relaxed);
            let result = run();
            FAIL_FROM.store(usize::MAX, Ordering::Relaxed);
            match result {
                Ok(()) => true,
                Err(MmError::LimitExceeded { .. }) => false,
                Err(error) => panic!("{first}: {error:?}"),
            }
        });
        COUNTED.with(|counted| counted.set(false));
        assert!(need.is_some());
    };
    let mono = vec![0.25f32; 81_920];
    let extractor = log_mel(400, 128);
    let limits = FeatureLimits::default();
    sweep(&|| {
        extractor
            .extract(&mono, 16000, mono.len(), &limits)
            .map(drop)
    });
    let qwen3_asr = registry::processor_from_spec(
        r#"{"family": "qwen3_asr", "audio_token_id": 2, "audio_start_id": 1, "audio_end_id": 3}"#,
    )
    .unwrap();
    let media = DecodedMedia::Audio {
        samples: mono,
        sample_rate: 16000,
        channels: 1,
    };
    sweep(&|| qwen3_asr.process_item(&media).map(drop));
    #[cfg(feature = "audio-decode")]
    {
        use dynamo_multimodal::audio::decode;
        let piped = wav(480_000, 16000, true);
        let limits = decode::DecodeLimits::default();
        COUNTED.with(|counted| counted.set(true));
        FAIL_SIZE.store(1 << 20, Ordering::Relaxed);
        let result = decode::decode(&piped, &limits);
        FAIL_SIZE.store(usize::MAX, Ordering::Relaxed);
        FAIL_FROM.store(usize::MAX, Ordering::Relaxed);
        COUNTED.with(|counted| counted.set(false));
        assert!(matches!(result, Err(MmError::LimitExceeded { .. })));
        assert!(decode::decode(&piped, &limits).is_ok());

        // The frame limit error needs no more heap than the longest clip it allows.
        let limits = decode::DecodeLimits {
            max_frames: 240_000,
            ..limits
        };
        let longest = wav(240_000, 16000, true);
        PEAK.store(LIVE.load(Ordering::Relaxed), Ordering::Relaxed);
        drop(decode::decode(&longest, &limits).unwrap());
        CAP.store(PEAK.load(Ordering::Relaxed), Ordering::Relaxed);
        let error = decode::decode(&piped, &limits).err();
        CAP.store(usize::MAX, Ordering::Relaxed);
        let message = "audio: decoded frame limit exceeded";
        assert_eq!(error.map(|e| e.to_string()).as_deref(), Some(message));
    }
}

/// The resampler reserves the padded length, so the padding needs no second allocation.
#[cfg(feature = "audio-decode")]
#[test]
fn a_padded_resample_reserves_its_padding() {
    use dynamo_multimodal::audio::{decode, waveform};
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mono = vec![0.25f32; 1 << 20];
    let config = waveform::WaveformConfig {
        sample_rate: 16000,
        resample: waveform::ResamplePolicy::RubatoFft,
        max_samples: None,
        pad_to_samples: Some(2_304_000),
    };
    buffers::set_idle_limit(0);
    buffers::set_idle_limit(640 << 20);
    let pcm = decode::decode(
        &wav(4 << 20, 16000, false),
        &decode::DecodeLimits::default(),
    )
    .unwrap();
    buffers::recycle_decoded_media([pcm]);
    // The 4 MiB copy of `mono` and the 8.4 MB resampler output fit next to the
    // idle 16 MiB PCM; the 9.2 MB padded output fits only once that PCM is freed.
    CAP.store(LIVE.load(Ordering::Relaxed) + 12_900_000, Ordering::Relaxed);
    let result = waveform::prepare(
        &mono,
        8000,
        1,
        &config,
        &waveform::WaveformLimits::default(),
    );
    CAP.store(usize::MAX, Ordering::Relaxed);
    assert!(result.is_ok(), "{:?}", result.err());
}

/// The padded length can fit only after the resampler frees its scratch buffers.
#[cfg(feature = "audio-decode")]
#[test]
fn a_short_clip_is_padded_after_the_resampler_scratch_is_free() {
    use dynamo_multimodal::audio::waveform;
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mono = [0.25f32; 160];
    let config = waveform::WaveformConfig {
        sample_rate: 16000,
        resample: waveform::ResamplePolicy::RubatoFft,
        max_samples: None,
        pad_to_samples: Some(480_000),
    };
    let limits = waveform::WaveformLimits::default();
    buffers::set_idle_limit(0);
    // The padded output takes 1,920,000 bytes, and the scratch more than 100,000.
    CAP.store(LIVE.load(Ordering::Relaxed) + 1_937_024, Ordering::Relaxed);
    let result = waveform::prepare(&mono, 8000, 1, &config, &limits);
    CAP.store(usize::MAX, Ordering::Relaxed);
    assert_eq!(result.unwrap().samples.len(), 480_000);
}

/// A rejected output frees its buffers before the error is built, so it needs
/// no more heap than an accepted one.
#[cfg(feature = "audio")]
#[test]
fn a_non_finite_output_needs_no_more_heap_than_a_finite_one() {
    use dynamo_multimodal::audio::{features::FeatureLimits, waveform};
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    fn peak<T>(run: impl FnOnce() -> Result<T, MmError>) -> (Result<(), MmError>, isize) {
        let base = OWN.with(|own| {
            let (live, _) = own.get();
            own.set((live, live));
            live
        });
        let result = run().map(drop);
        (result, OWN.with(|own| own.get().1) - base)
    }
    let config = waveform::WaveformConfig {
        sample_rate: 16000,
        resample: waveform::ResamplePolicy::RubatoFft,
        max_samples: None,
        pad_to_samples: Some(128_000),
    };
    let extract = |n_mels: usize, samples: usize, level: f32| {
        let extractor = log_mel(400, n_mels);
        let mono = vec![level; samples];
        peak(|| extractor.extract(&mono, 16000, mono.len(), &FeatureLimits::default()))
    };
    let resample = |level: f32| {
        let mono: Vec<f32> = [level, -level].repeat(8000);
        peak(|| {
            waveform::prepare(
                &mono,
                8000,
                1,
                &config,
                &waveform::WaveformLimits::default(),
            )
        })
    };
    buffers::set_idle_limit(0);
    let cases = [
        (
            "log-mel",
            extract(128, 16000, 0.25),
            extract(128, 16000, f32::MAX),
        ),
        // The features are 4 bytes, less than the error message.
        (
            "one log-mel value",
            extract(1, 160, 0.25),
            extract(1, 160, f32::MAX),
        ),
        ("resample", resample(0.25), resample(4e35)),
    ];
    buffers::set_idle_limit(640 << 20);
    for (name, (accepted, accepted_peak), (rejected, rejected_peak)) in cases {
        assert!(accepted.is_ok(), "{name}: {accepted:?}");
        assert!(
            matches!(rejected, Err(MmError::InvalidInput { .. })),
            "{name}: {rejected:?}"
        );
        assert_eq!(rejected_peak, accepted_peak, "{name}");
    }
}
