// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Nemotron 3 Nano Omni video as vLLM 0.34.0 writes its prompt.
//! `tests/fixtures/nemotron_vl_video/vllm_nano_omni.json` holds the tokens that
//! Dynamo's copy of vLLM's video expansion (`mm_routing/nemotron.rs` at
//! ai-dynamo/dynamo@f65c3df) put in place of each `<video>\n`, with a byte
//! tokenizer: each text part is one id per byte, `1000 + byte`.
//! `vllm_nano_omni_prompts.json` holds vLLM's own ids for chat prompts with the
//! checkpoint's tokenizer, from `generate_vllm.py` there.

mod common;

use std::collections::HashMap;
use std::path::Path;

use dynamo_multimodal::models::nemotron_vl::{
    NemotronVlBudget, NemotronVlMissingFps, NemotronVlProcessor, NemotronVlPrunedTokens,
    NemotronVlSpec, NemotronVlTileRule, NemotronVlVideo, NemotronVlVideoPrompt,
    NemotronVlVideoSpec, VIDEO_SLOT_MARKER,
};
use dynamo_multimodal::processor::{MmFamilyProcessor, Modality, TextEncoder};
use dynamo_multimodal::registry::ProcessorSpec;
use dynamo_multimodal::token_layout::apply_layout;
use dynamo_multimodal::{MmError, Result};
use serde_json::json;

const IMAGE: i32 = 18;
const MARKER: i32 = VIDEO_SLOT_MARKER;

/// A byte tokenizer with the checkpoint's `<image>`, `<img>` and `</img>`.
struct Bytes;

const SPECIAL: [(&str, i32); 3] = [("<image>", IMAGE), ("<img>", 19), ("</img>", 20)];

impl TextEncoder for Bytes {
    fn encode(&self, text: &str) -> Result<Vec<i32>> {
        let mut ids = Vec::new();
        let mut rest = text.as_bytes();
        while let Some(&byte) = rest.first() {
            match SPECIAL
                .iter()
                .find(|(token, _)| rest.starts_with(token.as_bytes()))
            {
                Some(&(token, id)) => {
                    ids.push(id);
                    rest = &rest[token.len()..];
                }
                None => {
                    ids.push(1000 + i32::from(byte));
                    rest = &rest[1..];
                }
            }
        }
        Ok(ids)
    }

    fn decode(&self, ids: &[i32]) -> Result<String> {
        let mut bytes = Vec::new();
        for &id in ids {
            match SPECIAL.iter().find(|&&(_, special)| special == id) {
                Some((token, _)) => bytes.extend_from_slice(token.as_bytes()),
                None => bytes.push((id - 1000) as u8),
            }
        }
        Ok(String::from_utf8(bytes).unwrap())
    }
}

/// The tokenizer's ids for each text the crate encodes, and the text of the
/// prompt and of each replacement, as `generate_vllm.py` recorded them.
struct Recorded<'a> {
    prompt: (&'a [i32], &'a str),
    decoded: &'a [(Vec<i32>, String)],
    texts: &'a HashMap<String, Vec<i32>>,
}

impl TextEncoder for Recorded<'_> {
    fn encode(&self, text: &str) -> Result<Vec<i32>> {
        let ids = self.texts.get(text);
        Ok(ids
            .unwrap_or_else(|| panic!("no recorded ids for {text:?}"))
            .clone())
    }

    fn decode(&self, ids: &[i32]) -> Result<String> {
        if ids == self.prompt.0 {
            return Ok(self.prompt.1.to_owned());
        }
        let (_, text) = (self.decoded.iter())
            .find(|(recorded, _)| recorded == ids)
            .unwrap_or_else(|| panic!("no recorded text for {ids:?}"));
        Ok(text.clone())
    }
}

fn ids(text: &str) -> Vec<i32> {
    Bytes.encode(text).unwrap()
}

#[derive(serde::Deserialize)]
struct Case {
    name: String,
    width: u32,
    height: u32,
    fps: f64,
    frame_indices: Vec<u64>,
    target_num_patches: u32,
    maintain_aspect_ratio: bool,
    temporal_patch_size: u32,
    pruning_rate: f64,
    target: String,
    replacement: Vec<Part>,
}

#[derive(serde::Deserialize)]
#[serde(untagged)]
enum Part {
    Text { text: String },
    Ids { id: i32, n: usize },
}

/// The image settings that `spec_from_model_dir` resolves for the BF16 checkpoint.
fn spec(video: NemotronVlVideoSpec) -> NemotronVlSpec {
    let json = json!({
        "family": "nemotron_vl", "tile_rule": "closest_patch", "request_budget": "strict",
        "max_model_len": 262144,
        "image_token_id": IMAGE, "image_start_token_id": 19, "image_end_token_id": 20,
        "patch_size": 16, "downsample_factor": 2,
        "min_num_patches": 1024, "max_num_patches": 13312,
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711]
    });
    match serde_json::from_value(json).unwrap() {
        ProcessorSpec::NemotronVl(spec) => NemotronVlSpec {
            video: Some(video),
            ..spec
        },
        other => panic!("{other:?}"),
    }
}

fn video(temporal_patch_size: u32, maintain_aspect_ratio: bool, rate: f64) -> NemotronVlVideoSpec {
    NemotronVlVideoSpec {
        temporal_patch_size,
        target_num_patches: 1024,
        maintain_aspect_ratio,
        image_size: 0,
        pruning_rate: rate,
        pruned_tokens: NemotronVlPrunedTokens::FirstGroup,
        missing_fps: NemotronVlMissingFps::Refuse,
        placeholder: "<video>".into(),
        prompt: NemotronVlVideoPrompt::InlineReplacement,
    }
}

fn inline_processor(video: NemotronVlVideoSpec) -> NemotronVlProcessor {
    NemotronVlProcessor::new(spec(video)).unwrap()
}

fn expand(
    processor: &NemotronVlProcessor,
    prompt: &[i32],
    videos: &[NemotronVlVideo<'_>],
    text: &dyn TextEncoder,
) -> Result<Vec<i32>> {
    let ids = processor.rewrite_video_prompt(prompt, videos, text)?;
    let layout = processor.video_layout(&ids, videos, text)?;
    let counts: Vec<usize> = (common::layout_counts(&layout).iter())
        .map(|&(features, _)| features)
        .collect();
    Ok(apply_layout(&ids, &layout, &counts, usize::MAX)?.input_ids)
}

#[test]
fn video_tokens_match_the_vllm_routing_copy() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/nemotron_vl_video/vllm_nano_omni.json");
    let cases: Vec<Case> =
        serde_json::from_value(common::read_json(&path)["cases"].clone()).unwrap();
    assert_eq!(cases.len(), 9);
    for case in cases {
        let processor = inline_processor(NemotronVlVideoSpec {
            target_num_patches: case.target_num_patches,
            ..video(
                case.temporal_patch_size,
                case.maintain_aspect_ratio,
                case.pruning_rate,
            )
        });
        let prompt = [ids("User: "), ids(&case.target), ids("Describe it.")].concat();
        let mut expected = ids("User: ");
        for part in &case.replacement {
            match part {
                Part::Text { text } => expected.extend(ids(text)),
                Part::Ids { id, n } => expected.extend(std::iter::repeat_n(*id, *n)),
            }
        }
        expected.extend(ids("Describe it."));
        let video = NemotronVlVideo {
            width: case.width,
            height: case.height,
            frame_indices: &case.frame_indices,
            fps: case.fps,
        };
        assert_eq!(
            expand(&processor, &prompt, &[video], &Bytes).unwrap(),
            expected,
            "{}",
            case.name
        );
    }
}

/// 8 frames make 4 groups of 256 `<image>`. At rate 0.75 EVS keeps 256:
/// `first_group` puts them all in the first group, and `spread` spreads them over the groups.
#[test]
fn first_group_and_spread_place_the_kept_tokens() {
    let plan = |processor: &NemotronVlProcessor| processor.plan_video(512, 512, 8).unwrap();
    assert_eq!(
        plan(&inline_processor(video(2, true, 0.75))).group_tokens,
        [256, 0, 0, 0]
    );
    let spread = NemotronVlProcessor::new(NemotronVlSpec {
        tile_rule: NemotronVlTileRule::NativeRound,
        request_budget: NemotronVlBudget::TextAware,
        ..spec(NemotronVlVideoSpec {
            pruned_tokens: NemotronVlPrunedTokens::Spread,
            missing_fps: NemotronVlMissingFps::Zero,
            prompt: NemotronVlVideoPrompt::SplitSpans,
            ..video(2, true, 0.75)
        })
    })
    .unwrap();
    assert_eq!(plan(&spread).group_tokens, [64, 64, 64, 64]);
    // EVS keeps at least one whole group.
    assert_eq!(
        plan(&inline_processor(video(2, true, 0.9))).group_tokens,
        [256, 0, 0, 0]
    );
    assert_eq!(
        plan(&inline_processor(video(2, true, 0.0))).group_tokens,
        [256; 4]
    );
}

#[derive(serde::Deserialize)]
struct PromptCase {
    name: String,
    pruning_rate: f64,
    videos: Vec<RecordedVideo>,
    prompt_ids: Vec<i32>,
    prompt_text: String,
    decoded: Vec<(Vec<i32>, String)>,
    texts: HashMap<String, Vec<i32>>,
    vllm_ids: Option<Vec<(i32, usize)>>,
}

#[derive(serde::Deserialize)]
struct RecordedVideo {
    width: u32,
    height: u32,
    frame_indices: Vec<u64>,
    fps: f64,
}

/// vLLM matches the ids of `<video>` (`video_only`) and, when a video has no
/// match, replaces the text: the tokenizer merges `>` with the newlines after it.
/// It fails when the text before a video merges with the video's first label.
/// A literal `<image>` in the text stays text (`literal_image`), and so does a copy
/// of a replacement with one `<image>` (`replacement_copy`). A token added to
/// the tokenizer can split the text from the label (`added_frame_token`,
/// `timestamp_token`) or join the two (`crossing_token`, which fails). vLLM
/// builds the replacement from each label encoded alone, so it also fails when a
/// token joins the text after a video with its `</img>` (`closing_token`) or
/// crosses `</img>` or `<img>` in the replacement (`inner_token`,
/// `image_start_token`, `empty_group_token`). It writes the decoded replacement
/// into the prompt: decoding drops the space before a token added with `lstrip`
/// (`lstrip_token`), and vLLM fails when the decoded label then encodes to other
/// ids (`lstrip_word_token`).
#[test]
fn chat_prompts_match_vllm() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/nemotron_vl_video/vllm_nano_omni_prompts.json");
    let fixture = common::read_json(&path);
    let knob = |key: &str| &fixture["video"][key];
    let settings = NemotronVlVideoSpec {
        target_num_patches: knob("video_target_num_patches").as_u64().unwrap() as u32,
        ..video(
            knob("video_temporal_patch_size").as_u64().unwrap() as u32,
            knob("video_maintain_aspect_ratio").as_bool().unwrap(),
            0.0,
        )
    };
    let cases: Vec<PromptCase> = serde_json::from_value(fixture["cases"].clone()).unwrap();
    assert_eq!(cases.len(), 18);
    for case in &cases {
        let processor = inline_processor(NemotronVlVideoSpec {
            pruning_rate: case.pruning_rate,
            ..settings.clone()
        });
        let text = Recorded {
            prompt: (&case.prompt_ids, &case.prompt_text),
            decoded: &case.decoded,
            texts: &case.texts,
        };
        let videos: Vec<_> = (case.videos.iter())
            .map(|video| NemotronVlVideo {
                width: video.width,
                height: video.height,
                frame_indices: &video.frame_indices,
                fps: video.fps,
            })
            .collect();
        let expanded = expand(&processor, &case.prompt_ids, &videos, &text);
        let Some(runs) = &case.vllm_ids else {
            assert!(
                matches!(&expanded, Err(MmError::InvalidInput { message, .. })
                    if message.contains("does not hold a video's replacement")),
                "{}: {expanded:?}",
                case.name
            );
            continue;
        };
        let expected: Vec<i32> = (runs.iter())
            .flat_map(|&(id, n)| std::iter::repeat_n(id, n))
            .collect();
        assert_eq!(expanded.unwrap(), expected, "{}", case.name);
    }
}

#[test]
fn rewrite_takes_the_first_placeholder_ids_of_each_video() {
    let processor = inline_processor(video(2, true, 0.0));
    let square = NemotronVlVideo {
        width: 512,
        height: 512,
        frame_indices: &[0, 1],
        fps: 30.0,
    };
    let rewrite = |prompt: &str, videos: &[NemotronVlVideo<'_>]| {
        (processor.rewrite_video_prompt(&ids(prompt), videos, &Bytes)).unwrap()
    };
    let two = "a<video>\nb<video>\n";
    assert_eq!(
        rewrite(two, &[square, square]),
        [ids("a"), vec![MARKER], ids("\nb"), vec![MARKER], ids("\n")].concat()
    );
    assert_eq!(
        rewrite(two, &[square]),
        [ids("a"), vec![MARKER], ids("\nb<video>\n")].concat()
    );
    assert_eq!(rewrite(two, &[]), ids(two));
    assert_eq!(rewrite("a\n", &[square]), ids("a\n"));
    assert!(matches!(
        processor.rewrite_prompt(&ids(two), &[Modality::Video], &Bytes),
        Err(MmError::Unsupported { .. })
    ));
    assert_eq!(
        (processor.rewrite_prompt(&ids(two), &[Modality::Image], &Bytes)).unwrap(),
        None
    );
    // Without a video spec there is no video prompt rule, so the prompt stays.
    let no_video = NemotronVlProcessor::new(NemotronVlSpec {
        video: None,
        ..spec(video(2, true, 0.0))
    })
    .unwrap();
    assert_eq!(
        (no_video.rewrite_prompt(&ids(two), &[Modality::Video], &Bytes)).unwrap(),
        None
    );
    let marked = rewrite("a<video>\n", &[square]);
    assert!(matches!(
        processor.video_layout(&marked, &[], &Bytes),
        Err(MmError::InvalidInput { .. })
    ));
    assert!(matches!(
        processor.layout(&marked, &[]),
        Err(MmError::InvalidInput { .. })
    ));
    let unnamed = inline_processor(NemotronVlVideoSpec {
        placeholder: String::new(),
        ..video(2, true, 0.0)
    });
    assert!(matches!(
        unnamed.rewrite_video_prompt(&ids("a\n"), &[square], &Bytes),
        Err(MmError::InvalidInput { .. })
    ));
    assert!(matches!(
        expand(&processor, &ids("a"), &[square], &Bytes),
        Err(MmError::InvalidInput { .. })
    ));
}

#[test]
fn each_video_plans_alone_and_needs_its_fps() {
    let processor = inline_processor(video(2, true, 0.0));
    let frames = [0, 15, 30, 45];
    let wide = NemotronVlVideo {
        width: 640,
        height: 360,
        frame_indices: &frames,
        fps: 30.0,
    };
    let square = NemotronVlVideo {
        width: 512,
        height: 512,
        ..wide
    };
    // On a cold cache vLLM 0.34.0 fails here: it concatenates the frames of both.
    let expanded = expand(
        &processor,
        &ids("<video>\n<video>\n"),
        &[wide, square],
        &Bytes,
    )
    .unwrap();
    let images = expanded.iter().filter(|&&id| id == IMAGE).count();
    assert_eq!(images, 2 * 252 + 2 * 256);
    let no_fps = NemotronVlVideo { fps: 0.0, ..square };
    assert!(matches!(
        expand(&processor, &ids("<video>\n"), &[no_fps], &Bytes),
        Err(MmError::InvalidInput { .. })
    ));
}

#[test]
fn strict_budget_refuses_video_without_a_frame_target() {
    let refused = NemotronVlVideoSpec {
        target_num_patches: 0,
        ..video(2, true, 0.0)
    };
    assert!(matches!(
        NemotronVlProcessor::new(spec(refused)),
        Err(MmError::Unsupported { .. })
    ));
}
