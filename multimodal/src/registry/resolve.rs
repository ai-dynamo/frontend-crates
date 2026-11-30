// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One way in: a host passes a model directory and gets the processor spec
//! with the facts it reads around the processor, so it keeps no table per
//! family.

use std::path::Path;

use serde_json::Value;

use super::{
    ProcessorSpec, glm5_next_pixel_spec, read_optional_json, read_processor_config,
    spec_from_hf_configs, spec_from_model_dir,
};
use crate::Result;
use crate::models::glm5_next::Glm5NextImageSpec;

/// The result of [`resolve_model_dir`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ResolvedModel {
    /// The spec for [`super::build_processor`].
    pub spec: ProcessorSpec,
    pub host: HostFacts,
}

/// What a host reads around the processor.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct HostFacts {
    pub positions: PositionKind,
    pub token_ids: MediaTokenIds,
    pub resize: ResizeOwner,
    /// The `config.json` keys that the spec and these facts come from. A host
    /// that changes one of them after it loads the model cannot use the spec.
    pub config_keys: &'static [&'static str],
}

/// The position scheme that the family's processor returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PositionKind {
    /// [`crate::processor::PositionOutput::Rope1D`].
    Rope1D,
    /// [`crate::processor::PositionOutput::MRope`].
    MRope,
}

/// Token ids in the expanded prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct MediaTokenIds {
    /// The id at each image feature position.
    pub image: i32,
    /// The id at each video feature position, when the model declares one.
    /// A family that expands a video into image tokens gives `image`.
    pub video: Option<i32>,
    /// The ids that open and close each image span, when the family has them.
    pub image_start: Option<i32>,
    pub image_end: Option<i32>,
}

/// The code that selects the resize kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ResizeOwner {
    /// The HF image processor class. The spec has the kernel that the
    /// resolver picks from the checkpoint files; a host that loads another
    /// class of the family sets that class's kernel.
    ImageProcessor,
    /// The family's own code, whatever image processor class the host loads.
    Family,
}

/// Model types whose processor is code, not a processor file. A directory of
/// one of them that holds no processor file resolves from `config.json` alone.
const CONFIG_ONLY_MODEL_TYPES: &[&str] = &["deepseek_v4", "deepseek_v41"];

/// The spec of [`spec_from_model_dir`] and the [`HostFacts`] of its family,
/// from one call. Two families differ from that function: a `glm5_next`
/// directory gives the pixel spec of [`glm5_next_pixel_spec`], which an engine
/// needs, and a DeepSeek-V4 or V4.1 directory without a processor file
/// resolves from `config.json`.
pub fn resolve_model_dir(dir: &Path) -> Result<ResolvedModel> {
    let config = read_optional_json(dir, "config.json")?.unwrap_or(Value::Null);
    let config_only = (config["model_type"].as_str())
        .is_some_and(|model_type| CONFIG_ONLY_MODEL_TYPES.contains(&model_type))
        && !dir.join("preprocessor_config.json").exists()
        && !dir.join("processor_config.json").exists();
    let spec = if config_only {
        spec_from_hf_configs(&config.to_string(), "{}")?
    } else {
        spec_from_model_dir(dir)?
    };
    let spec = match spec {
        ProcessorSpec::Glm5Next(_) => ProcessorSpec::Glm5NextImage(glm5_next_pixel_spec(
            &config.to_string(),
            &read_processor_config(dir)?,
        )?),
        spec => spec,
    };
    let host = host_facts(&spec, &config)?;
    Ok(ResolvedModel { spec, host })
}

/// One arm per family. A new [`ProcessorSpec`] variant does not compile until
/// it declares its facts here.
fn host_facts(spec: &ProcessorSpec, config: &Value) -> Result<HostFacts> {
    use PositionKind::{MRope, Rope1D};
    use ResizeOwner::{Family, ImageProcessor};
    let id = |key: &str| (config[key].as_i64()).and_then(|id| i32::try_from(id).ok());
    let ids = |image: i32| MediaTokenIds {
        image,
        video: None,
        image_start: None,
        image_end: None,
    };
    let (positions, resize, config_keys, token_ids) = match spec {
        ProcessorSpec::QwenVl(spec) => (
            MRope,
            ImageProcessor,
            QWEN_VL_KEYS,
            MediaTokenIds {
                video: id("video_token_id"),
                image_start: id("vision_start_token_id"),
                image_end: id("vision_end_token_id"),
                ..ids(spec.image_token_id)
            },
        ),
        ProcessorSpec::Glm5Next(planner)
        | ProcessorSpec::Glm5NextImage(Glm5NextImageSpec { planner, .. }) => (
            MRope,
            ImageProcessor,
            GLM5_NEXT_KEYS,
            MediaTokenIds {
                video: Some(planner.image_token_id),
                image_start: id("image_start_token_id"),
                image_end: id("image_end_token_id"),
                ..ids(planner.image_token_id)
            },
        ),
        ProcessorSpec::KimiK3(spec) => (Rope1D, Family, KIMI_K3_KEYS, ids(spec.image_token_id)),
        ProcessorSpec::NemotronVl(spec) => (
            Rope1D,
            Family,
            NEMOTRON_VL_KEYS,
            MediaTokenIds {
                video: Some(spec.image_token_id),
                image_start: Some(spec.image_start_token_id),
                image_end: Some(spec.image_end_token_id),
                ..ids(spec.image_token_id)
            },
        ),
        ProcessorSpec::Pixtral(spec) => (
            Rope1D,
            ImageProcessor,
            PIXTRAL_KEYS,
            ids(spec.image_token_id),
        ),
        ProcessorSpec::DeepseekV41(spec) => {
            (Rope1D, Family, DEEPSEEK_V41_KEYS, ids(spec.image_token_id))
        }
        ProcessorSpec::MuseSpark(spec) => (
            Rope1D,
            Family,
            MUSE_SPARK_KEYS,
            MediaTokenIds {
                image_start: Some(spec.image_start_token_id),
                image_end: Some(spec.image_end_token_id),
                ..ids(spec.image_token_id)
            },
        ),
        #[cfg(feature = "audio")]
        ProcessorSpec::Qwen3Asr(_) => {
            return Err(crate::MmError::unsupported(
                "qwen3_asr does not resolve from a model directory",
            ));
        }
    };
    Ok(HostFacts {
        positions,
        token_ids,
        resize,
        config_keys,
    })
}

const QWEN_VL_KEYS: &[&str] = &[
    "model_type",
    "image_token_id",
    "video_token_id",
    "vision_start_token_id",
    "vision_end_token_id",
    "vision_config",
];

const GLM5_NEXT_KEYS: &[&str] = &[
    "model_type",
    "image_token_id",
    "video_token_id",
    "image_start_token_id",
    "image_end_token_id",
    "vision_config",
];

const KIMI_K3_KEYS: &[&str] = &["model_type", "media_placeholder_token_id"];

const NEMOTRON_VL_KEYS: &[&str] = &[
    "model_type",
    "vision_config",
    "downsample_ratio",
    "norm_mean",
    "norm_std",
    "img_context_token",
    "img_context_token_id",
    "img_start_token",
    "img_end_token",
    "force_image_size",
    "video_pruning_rate",
    "video_context_token",
];

/// `params.json` holds the other settings.
const PIXTRAL_KEYS: &[&str] = &["model_type", "image_token_index"];

/// A flat config holds the vision keys at the top level, under either name.
const DEEPSEEK_V41_KEYS: &[&str] = &[
    "model_type",
    "image_token_id",
    "vision_config",
    "vision_patch_size",
    "vision_downsample_ratio",
    "vision_min_pixels",
    "vision_max_n_token",
    "vision_max_wh_ratio",
    "patch_size",
    "downsample_ratio",
    "min_pixels",
    "max_image_tokens",
    "max_wh_ratio",
];

/// `tokenizer.json` holds the token ids.
const MUSE_SPARK_KEYS: &[&str] = &["model_type", "vision_config"];
