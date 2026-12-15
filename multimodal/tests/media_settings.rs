// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The spec of each modality under what an engine runs beyond the checkpoint.

use std::path::{Path, PathBuf};

use dynamo_multimodal::Result;
use dynamo_multimodal::processor::MediaMetadata;
use dynamo_multimodal::registry::{MediaSettings, ModalitySpec, build_processor};
use dynamo_multimodal::video::sample::{
    CountRule, FrameRule, GlmWalk, Rounding, SparseClip, UniformFrames, plan_frames,
};
use serde_json::{Value, json};

fn qwen() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3_vl_video/models/qwen3_5")
}

fn settings(value: Value) -> MediaSettings {
    serde_json::from_value(value).unwrap()
}

fn image_tokens(served: Result<ModalitySpec>) -> std::result::Result<usize, String> {
    let image = MediaMetadata::Image {
        width: 4000,
        height: 3000,
    };
    served
        .and_then(|served| build_processor(served.spec)?.num_media_tokens(&image))
        .map_err(|error| error.to_string())
}

#[test]
fn an_image_patch_reaches_the_layout() {
    let patched = |patch: Value| {
        settings(json!({"image": {"config_patches": {"preprocessor_config.json": patch}}}))
            .specs(&qwen())
            .image
    };
    assert_eq!(
        image_tokens(MediaSettings::default().specs(&qwen()).image),
        Ok(11_750)
    );
    assert_eq!(
        image_tokens(patched(json!({"max_pixels": 1_003_520}))),
        Ok(972)
    );
    assert_eq!(
        image_tokens(patched(json!({"size": {"longest_edge": 1_003_520}}))),
        Ok(972)
    );
    assert_eq!(image_tokens(patched(json!({"max_pixels": 65_536}))), Ok(54));
    assert_eq!(
        image_tokens(patched(json!({"max_pixels": 65_535}))),
        Err("qwen_vl spec: min_pixels must be positive and no greater than max_pixels".to_owned())
    );
}

#[test]
fn a_patch_that_the_crate_cannot_honor_routes_that_modality_by_text() {
    for (patches, error) in [
        (
            json!({"generation_config.json": {"temperature": 0.5}}),
            "the engine patches generation_config.json, which the resolver does not read",
        ),
        (
            json!({"processor_config.json": {"video_processor": {"fps": 1}}}),
            "the engine patches processor_config.json, which the model directory lacks",
        ),
        (
            json!({"video_preprocessor_config.json": {"num_frames": 8}}),
            "the spec takes no video",
        ),
    ] {
        let specs = settings(json!({"video": {"config_patches": patches}})).specs(&qwen());
        assert_eq!(specs.video.unwrap_err().to_string(), error);
        assert!(specs.image.is_ok());
    }
    let specs = settings(json!({"image": {"config_patches": {
        "preprocessor_config.json": {"unknown_knob": 1}
    }}}))
    .specs(&qwen());
    assert_eq!(
        specs.image.unwrap_err().to_string(),
        "unrecognized preprocessor knob unknown_knob"
    );
    assert!(specs.video.is_ok());
    assert_eq!(
        specs.audio.unwrap_err().to_string(),
        "the spec takes no audio"
    );
}

#[test]
fn a_select_stage_hands_the_frames_to_the_host() {
    let select = |rule: &str, params: Value| {
        let stage = json!({"kind": "select", "rule": rule, "params": params});
        let served = settings(json!({"video": {"stages": [stage]}}))
            .specs(&qwen())
            .video
            .unwrap();
        assert_eq!(served.spec.frame_rule().unwrap(), None);
        served.frames.unwrap()
    };
    let up_to = select("up_to", json!({"max_frames": 8}));
    assert_eq!(
        (plan_frames(&up_to, 100, 30.0, None).unwrap()),
        [0, 14, 28, 42, 56, 70, 84, 99]
    );
    assert_eq!(plan_frames(&up_to, 5, 30.0, None).unwrap(), [0, 1, 2, 3, 4]);
    assert_eq!(
        select(
            "uniform",
            json!({"fps": 2.0, "min_frames": 4, "max_frames": 768,
                   "count": {"floor_to_factor": 2}, "rounding": "round_f64"})
        ),
        FrameRule::Uniform(UniformFrames {
            fps: 2.0,
            min_frames: 4,
            max_frames: 768,
            num_frames: None,
            count: CountRule::FloorToFactor(2),
            rounding: Rounding::RoundF64,
        })
    );
    assert_eq!(
        select(
            "rate_walk",
            json!({"fps": 2.0, "max_frames": 300, "step_divisor": 2, "sparse_clip": "keep_all"})
        ),
        FrameRule::GlmWalk(GlmWalk {
            fps: 2.0,
            max_frames: 300,
            step_divisor: 2,
            sparse_clip: SparseClip::KeepAll,
        })
    );
}

#[test]
fn a_stage_that_the_crate_does_not_run_routes_that_modality_by_text() {
    let up_to = json!({"kind": "select", "rule": "up_to", "params": {"max_frames": 8}});
    let pruning = json!({"kind": "reduce", "rule": "token_pruning", "params": {"rate": 0.0}});
    for (video, error) in [
        (
            json!({"inexact": true}),
            "the engine's video token count depends on a setting that it does not state",
        ),
        (
            json!({"stages": [{"kind": "fit", "rule": "long_side_cap", "params": {"max_long_side": 1024}}]}),
            "the crate runs no video Fit stage named long_side_cap",
        ),
        (
            json!({"stages": [{"kind": "select", "rule": "up_to", "params": {"max_frames": 8, "fps": 2}}]}),
            "invalid params of the up_to stage",
        ),
        (
            json!({"stages": [{"kind": "select", "rule": "uniform", "params": {
                "fps": 0.0, "min_frames": 4, "max_frames": 768,
                "count": "trunc", "rounding": "round_f64"
            }}]}),
            "invalid frame rule Uniform(UniformFrames { fps: 0.0, min_frames: 4, max_frames: 768, \
             num_frames: None, count: Trunc, rounding: RoundF64 })",
        ),
        (
            json!({"stages": [{"kind": "crop", "rule": "center", "params": {}}]}),
            "the crate runs no video Unknown stage named center",
        ),
        (
            json!({"stages": [up_to, up_to]}),
            "the crate plans one video select stage",
        ),
        (
            json!({"stages": [pruning, pruning]}),
            "the crate plans one video token_pruning stage",
        ),
        (
            json!({"stages": [{"kind": "reduce", "rule": "token_pruning", "params": {"rate": 0.5}}]}),
            "the spec plans no video pruning",
        ),
    ] {
        let specs = settings(json!({"video": video})).specs(&qwen());
        assert_eq!(specs.video.unwrap_err().to_string(), error);
        assert!(specs.image.is_ok());
    }
    let image = settings(json!({"image": {"stages": [up_to]}})).specs(&qwen());
    assert_eq!(
        image.image.unwrap_err().to_string(),
        "the crate runs no image Select stage named up_to"
    );
}
