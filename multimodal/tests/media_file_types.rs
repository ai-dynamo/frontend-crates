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

fn host_available() -> bool {
    let present = ["/usr/bin/ffmpeg", "/usr/bin/ffprobe"]
        .iter()
        .all(|p| Path::new(p).is_file());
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

#[test]
fn a9_corpus_matches_hf_sizes_and_tokens() {
    use dynamo_multimodal::image::decode::dimensions_exif_transposed;
    use dynamo_multimodal::processor::MediaMetadata;

    let table: Value =
        serde_json::from_str(include_str!("fixtures/file_types/hf-a9.json")).unwrap();
    let hf = hf();
    let spec = &hf["image_spec"];
    let family = processor_from_spec(&spec.to_string()).unwrap();
    let placeholder = spec["image_token_id"].as_i64().unwrap() as i32;
    let host = host_available();
    let mut items = Vec::new();
    let mut counts = Vec::new();
    for case in table["cases"].as_array().unwrap() {
        let name = case["file"].as_str().unwrap();
        if !host && name != "tga.tga" {
            continue;
        }
        let bytes = fixture(name);
        assert_eq!(
            format!("{:x}", Sha256::digest(&bytes)),
            case["sha256"].as_str().unwrap(),
            "{name}"
        );
        let width = case["width"].as_u64().unwrap() as usize;
        let height = case["height"].as_u64().unwrap() as usize;
        let tokens = case["tokens"].as_u64().unwrap() as usize;
        let limits = DecodeLimits::default();

        assert_eq!(dimensions_exif_transposed(&bytes).unwrap(), (height, width));
        let image = family
            .decode_image(&bytes, &limits)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let DecodedMedia::Image {
            width: w,
            height: h,
            ..
        } = image
        else {
            panic!()
        };
        assert_eq!((w, h), (width, height), "{name}");
        let metadata = MediaMetadata::Image {
            width: w as u32,
            height: h as u32,
        };
        assert_eq!(
            family.num_media_tokens(&metadata).unwrap(),
            tokens,
            "{name}"
        );

        let item = family.process_item(&image).unwrap();
        assert_eq!(item.feature_token_count, tokens, "{name}");
        items.push(item);
        counts.push(tokens);
        assert!(
            matches!(
                family.decode_image(
                    &bytes,
                    &DecodeLimits {
                        max_width: Some(width - 1),
                        ..limits
                    }
                ),
                Err(MmError::LimitExceeded { .. })
            ),
            "{name}"
        );
    }
    let ids = vec![placeholder; items.len()];
    let layout = family.layout(&ids, &items).unwrap();
    let expanded = apply_layout(&ids, &layout, &counts, usize::MAX).unwrap();
    assert_eq!(expanded.input_ids.len(), counts.iter().sum::<usize>());
    assert_eq!(
        expanded
            .feature_ranges
            .iter()
            .map(|spans| spans[0].len())
            .collect::<Vec<_>>(),
        counts
    );
}

#[test]
fn a9_sizes_come_from_the_header_without_a_decoder() {
    use dynamo_multimodal::image::decode::dimensions;

    let table: Value =
        serde_json::from_str(include_str!("fixtures/file_types/hf-a9.json")).unwrap();
    for case in table["cases"].as_array().unwrap() {
        let name = case["file"].as_str().unwrap();
        let size = (
            case["height"].as_u64().unwrap() as usize,
            case["width"].as_u64().unwrap() as usize,
        );
        assert_eq!(dimensions(&fixture(name)).unwrap(), size, "{name}");
    }

    let jp2_box =
        |kind: &[u8], body: &[u8]| [&(8 + body.len() as u32).to_be_bytes(), kind, body].concat();
    let ihdr = jp2_box(b"ihdr", &[0, 0, 0, 32, 0, 0, 0, 64, 0, 4, 7, 7, 0, 0]);
    let jp2 = |colour_space: u8| {
        let colr = jp2_box(b"colr", &[1, 0, 0, 0, 0, 0, colour_space]);
        let header = jp2_box(b"jp2h", &[ihdr.as_slice(), &colr].concat());
        // SOC, SIZ: Lsiz, Rsiz, Xsiz 64, Ysiz 32, XOsiz 0, YOsiz 0.
        let siz = [
            0xff, 0x4f, 0xff, 0x51, 0, 41, 0, 0, 0, 0, 0, 64, 0, 0, 0, 32, 0, 0, 0, 0, 0, 0, 0, 0,
        ];
        let codestream = jp2_box(b"jp2c", &siz);
        [b"\0\0\0\x0cjP  \r\n\x87\n".as_slice(), &header, &codestream].concat()
    };
    let mut pcx = fixture("pcx.pcx");
    pcx[1] = 4;
    let e = dimensions(&pcx).unwrap_err();
    assert!(matches!(e, MmError::InvalidInput { .. }), "{e}");

    assert_eq!(dimensions(&jp2(16)).unwrap(), (32, 64));
    let cmyk = dimensions(&jp2(12)).unwrap_err();
    assert!(matches!(cmyk, MmError::Unsupported { .. }), "{cmyk}");
    let cmyk = decode_rgb(&jp2(12), &DecodeLimits::default()).unwrap_err();
    assert_eq!(cmyk.to_string(), "Jpeg2000: CMYK images are not supported");

    // FFmpeg decodes the codestream's size: a header that differs from it
    // on either axis is refused.
    let mut swapped = fixture("jp2.jp2");
    let at = swapped.windows(4).position(|w| w == b"ihdr").unwrap() + 4;
    let (height, width) = dimensions(&swapped).unwrap();
    for (h, w) in [(1, 1), (width as u32, height as u32)] {
        swapped[at..at + 8].copy_from_slice(&[h.to_be_bytes(), w.to_be_bytes()].concat());
        let e = dimensions(&swapped).unwrap_err();
        assert_eq!(
            e.to_string(),
            "Jpeg2000: the header and codestream sizes differ"
        );
    }
    // An empty jp2c box hides the codestream's size.
    let mut empty = fixture("jp2.jp2");
    let at = empty.windows(4).position(|w| w == b"jp2c").unwrap() - 4;
    empty[at..at + 4].copy_from_slice(&8u32.to_be_bytes());
    let e = dimensions(&empty).unwrap_err();
    assert_eq!(
        e.to_string(),
        "Jpeg2000: the header and codestream sizes differ"
    );
}

#[test]
fn a9_footerless_tga_matches_the_same_pixel_data_and_rejects_truncation() {
    let tga = fixture("tga.tga");
    let footerless = &tga[..tga.len() - 26];
    assert_eq!(
        decode_rgb(footerless, &DecodeLimits::default()).unwrap(),
        decode_rgb(&tga, &DecodeLimits::default()).unwrap()
    );
    assert!(
        decode_rgb(
            &footerless[..footerless.len() - 1],
            &DecodeLimits::default()
        )
        .is_err()
    );
    if host_available() {
        let jp2 = fixture("jp2.jp2");
        assert!(decode_rgb(&jp2[..12], &DecodeLimits::default()).is_err());
        assert!(decode_rgb(&fixture("pcx.pcx")[..128], &DecodeLimits::default()).is_err());
        let at = jp2.windows(4).position(|w| w == b"jp2c").unwrap();
        let stream = &jp2[at + 4..];
        assert_eq!(
            decode_rgb(stream, &DecodeLimits::default()).unwrap(),
            decode_rgb(&jp2, &DecodeLimits::default()).unwrap()
        );
    }
}
