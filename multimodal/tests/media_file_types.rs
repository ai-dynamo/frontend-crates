// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_multimodal::MmError;
use dynamo_multimodal::image::decode::{DecodeLimits, decode_rgb};
use dynamo_multimodal::processor::{DecodedMedia, Geometry};
use dynamo_multimodal::{registry::processor_from_spec, token_layout::apply_layout};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::Path;

fn hf() -> Value {
    serde_json::from_str(include_str!("fixtures/file_types/hf.json")).unwrap()
}

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/file_types")
            .join(name),
    )
    .unwrap()
}

#[cfg(feature = "audio-decode")]
fn host_available() -> bool {
    let present = Path::new("/usr/bin/ffmpeg").is_file();
    assert!(
        present || std::env::var_os("DMM_REQUIRE_HOST_CODECS").is_none(),
        "this test run requires the upstream container's FFmpeg codec tools"
    );
    present
}

#[test]
fn qwen_vl_corpus_matches_hf_geometry_and_tokens() {
    let table = hf();
    let spec = &table["image_spec"];
    let family = processor_from_spec(&spec.to_string()).unwrap();
    let placeholder = spec["image_token_id"].as_i64().unwrap() as i32;
    for case in table["images"].as_array().unwrap() {
        let files = case["files"].as_array().unwrap();
        let mut items = Vec::new();
        for (i, name) in files.iter().enumerate() {
            let name = name.as_str().unwrap();
            let decoded = family
                .decode_image(&fixture(name), &DecodeLimits::default())
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let DecodedMedia::Image { width, height, .. } = decoded else {
                panic!()
            };
            assert_eq!(
                serde_json::json!([width, height]),
                case["sizes"][i],
                "{name}"
            );
            let item = family.process_item(&decoded).unwrap();
            let Some(Geometry::Grid(grid)) = item.geometry else {
                panic!()
            };
            assert_eq!(serde_json::json!(grid), case["grids"][i], "{name}");
            items.push(item);
        }
        let ids = vec![placeholder; files.len()];
        let counts = items
            .iter()
            .map(|item| item.feature_token_count)
            .collect::<Vec<_>>();
        let layout = family.layout(&ids, &items).unwrap();
        let expanded = apply_layout(&ids, &layout, &counts, usize::MAX).unwrap();
        assert_eq!(
            expanded.input_ids.len(),
            case["num_input_ids"].as_u64().unwrap() as usize
        );
        let mut hasher = Sha256::new();
        for id in expanded.input_ids {
            hasher.update(id.to_le_bytes());
        }
        assert_eq!(
            format!("{:x}", hasher.finalize()),
            case["input_ids_sha256"].as_str().unwrap()
        );
    }
}

#[test]
fn tiff_decode_is_bounded_and_avif_is_refused() {
    let tight = DecodeLimits {
        max_width: Some(16),
        ..DecodeLimits::default()
    };
    let tiff = fixture("tiff_lzw_32x32.tif");
    assert!(matches!(
        decode_rgb(&tiff, &tight),
        Err(MmError::LimitExceeded { .. })
    ));
    let refused = decode_rgb(&fixture("avif_32x32.avif"), &DecodeLimits::default());
    assert!(
        matches!(refused, Err(MmError::InvalidInput { .. })),
        "{refused:?}"
    );
}

#[test]
#[cfg(feature = "audio-decode")]
fn upstream_audio_codecs_match_hf_tokens_and_bounds() {
    use dynamo_multimodal::audio::decode::{DecodeLimits, decode};

    if !host_available() {
        let refused = decode(&fixture("m4a_aac.m4a"), &DecodeLimits::default());
        assert!(matches!(refused, Err(MmError::Unsupported { .. })));
        return;
    }
    let family = processor_from_spec(
        r#"{"family":"qwen3_asr","audio_token_id":2,"audio_start_id":1,"audio_end_id":3}"#,
    )
    .unwrap();
    for case in hf()["audio"].as_array().unwrap() {
        let name = case["file"].as_str().unwrap();
        let bytes = fixture(name);
        if name.ends_with(".m4a") {
            let pos = |tag| bytes.windows(4).position(|w| w == tag).unwrap();
            assert!(pos(b"mdat") < pos(b"moov"));
        }
        let limits = DecodeLimits::default();
        let pcm = decode(&bytes, &limits).unwrap_or_else(|e| panic!("{name}: {e}"));
        let DecodedMedia::Audio {
            ref samples,
            channels,
            sample_rate,
        } = pcm
        else {
            panic!()
        };
        let frames = samples.len() / usize::from(channels);
        if name.ends_with(".m4a") {
            assert_eq!(sample_rate, 16000, "{name}");
            assert_eq!(
                frames,
                case["frames_16khz"].as_u64().unwrap() as usize,
                "{name}"
            );
        }
        if name.ends_with(".m4a") {
            // A `free` box before `ftyp` must still reach the edit-aware host path.
            // A `wide` box there too: the probe, not the magic, finds MP4.
            for padding in [b"free", b"wide"] {
                let reordered = [&bytes[28..32], padding, &bytes[..28], &bytes[36..]].concat();
                let DecodedMedia::Audio {
                    samples: reordered, ..
                } = decode(&reordered, &limits).unwrap()
                else {
                    panic!()
                };
                assert_eq!(&reordered, samples, "{name}");
            }
        }
        let item = family.process_item(&pcm).unwrap();
        assert_eq!(
            item.feature_token_count,
            case["tokens"].as_u64().unwrap() as usize,
            "{name}"
        );
        let tight = DecodeLimits {
            max_frames: frames / 2,
            ..limits
        };
        assert!(
            matches!(decode(&bytes, &tight), Err(MmError::LimitExceeded { .. })),
            "{name}"
        );
    }
}

/// Each fixture is two sine tracks, 1 s at 321 Hz then 2 s at 777 Hz, from
/// FFmpeg 6.1.1: `ffmpeg -f lavfi -i sine=f=321:d=1:r=16000 -f lavfi -i
/// sine=f=777:d=2:r=16000 -map 0 -map 1 -c:a aac -b:a 16k two_tracks.m4a`;
/// the WebM uses r=48000 and `-c:a libopus -b:a 8k`, the Ogg `-c:a libvorbis -q:a 0`.
#[test]
#[cfg(feature = "audio-decode")]
fn a_second_audio_track_is_refused() {
    use dynamo_multimodal::audio::decode::{DecodeLimits, decode};

    for name in ["two_tracks.m4a", "two_tracks.webm", "two_tracks.ogg"] {
        let refused = decode(&fixture(name), &DecodeLimits::default());
        assert!(
            matches!(refused, Err(MmError::Unsupported { .. })),
            "{name}"
        );
    }
}

/// `ffmpeg -f lavfi -i sine=f=445:d=1:r=16000 -c:a aac -b:a 16k adts_lc.aac`
/// (FFmpeg 6.1.1). ADTS goes to FFmpeg, which applies HE-AAC SBR.
#[test]
#[cfg(feature = "audio-decode")]
fn adts_decodes_through_the_host_codec_only() {
    use dynamo_multimodal::audio::decode::{DecodeLimits, decode};

    let adts = fixture("adts_lc.aac");
    // An empty ID3v2 tag hides the ADTS sync word from the magic check.
    let tagged = [b"ID3\x04\0\0\0\0\0\0".as_slice(), &adts].concat();
    let host = host_available();
    for data in [adts, tagged] {
        let decoded = decode(&data, &DecodeLimits::default());
        if !host {
            assert!(matches!(decoded, Err(MmError::Unsupported { .. })));
            continue;
        }
        let DecodedMedia::Audio {
            samples,
            sample_rate,
            channels,
        } = decoded.unwrap()
        else {
            panic!()
        };
        assert_eq!((sample_rate, channels, samples.len()), (16000, 1, 17408));
    }
}
