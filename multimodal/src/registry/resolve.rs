// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One way in: a host passes a model directory and gets the processor spec
//! with the facts it reads around the processor, so it keeps no table per
//! family.

use std::path::Path;

use serde_json::Value;

use super::{
    ProcessorSpec, glm5_next_pixel_spec, optional_token_id, read_optional_json,
    read_processor_config, spec_from_hf_configs, spec_from_model_dir,
};
use crate::models::glm5_next::Glm5NextImageSpec;
use crate::models::qwen_vl::Resampler;
use crate::{MmError, Result};

#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ResolvedModel {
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
    /// The id at each video feature position, when the processor takes video.
    /// A family that expands a video into image tokens gives `image`.
    pub video: Option<i32>,
    /// The id right before each image's feature tokens, when the checkpoint
    /// files name one.
    pub image_start: Option<i32>,
    /// The id right after them, under the same condition.
    pub image_end: Option<i32>,
}

/// The code that selects the resize kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ResizeOwner {
    /// The HF image processor class. The spec has the kernel that the
    /// resolver picks from the checkpoint files; a host that loads another
    /// class calls [`ResolvedModel::set_resampler`].
    ImageProcessor,
    /// The family's own code, whatever class the host loads. A spec without
    /// pixels has no kernel.
    Family,
}

impl ResolvedModel {
    /// Sets the kernel of the image processor class that the host loaded.
    /// `Err` when the resize belongs to [`ResizeOwner::Family`].
    pub fn set_resampler(&mut self, resample: Resampler) -> Result<()> {
        let kernel = resampler(&mut self.spec).ok_or_else(|| {
            MmError::unsupported("the spec has no resize kernel for the host to set")
        })?;
        *kernel = resample;
        Ok(())
    }
}

/// Model types whose processor is code, not a processor file. A directory of
/// one of them that holds no processor file resolves from `config.json` alone.
const CONFIG_ONLY_MODEL_TYPES: &[&str] = &["deepseek_v4", "deepseek_v41"];

/// The spec of [`spec_from_model_dir`] and the [`HostFacts`] of its family,
/// from one call. It succeeds wherever that function does, unless `config.json`
/// holds a malformed media token id, and differs from it in two places. A
/// `glm5_next` directory gives the pixel spec of [`glm5_next_pixel_spec`] when
/// its files allow one. A DeepSeek-V4 or V4.1 directory without a processor
/// file resolves from `config.json`.
/// The result depends only on the directory, so an engine and a router that
/// resolve the same directory get the same spec.
/// A Kimi-K3 spec still needs `size_tokens` from the host's tokenizer. A
/// Nemotron spec has HF sizing, so its processor only counts tokens.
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
    let mut spec = match spec {
        ProcessorSpec::Glm5Next(planner) => {
            glm5_next_pixel_spec(&config.to_string(), &read_processor_config(dir)?).map_or(
                ProcessorSpec::Glm5Next(planner),
                ProcessorSpec::Glm5NextImage,
            )
        }
        spec => spec,
    };
    let resize = match resampler(&mut spec) {
        Some(_) => ResizeOwner::ImageProcessor,
        None => ResizeOwner::Family,
    };
    let host = host_facts(&spec, &config, resize)?;
    Ok(ResolvedModel { spec, host })
}

/// The kernel of a spec whose HF image processor class selects it.
fn resampler(spec: &mut ProcessorSpec) -> Option<&mut Resampler> {
    match spec {
        ProcessorSpec::QwenVl(spec) => Some(&mut spec.resample),
        ProcessorSpec::Glm5NextImage(spec) => Some(&mut spec.resample),
        ProcessorSpec::Pixtral(spec) => Some(&mut spec.resample),
        ProcessorSpec::Llava(spec) => Some(&mut spec.resample),
        ProcessorSpec::Glm5Next(_)
        | ProcessorSpec::KimiK3(_)
        | ProcessorSpec::KimiK25(_)
        | ProcessorSpec::Llama4(_)
        | ProcessorSpec::NemotronVl(_)
        | ProcessorSpec::DeepseekV41(_)
        | ProcessorSpec::MuseSpark(_)
        | ProcessorSpec::Inkling(_) => None,
        #[cfg(feature = "audio")]
        ProcessorSpec::Qwen3Asr(_) => None,
    }
}

/// One arm per family. A new [`ProcessorSpec`] variant does not compile until
/// it declares its facts here and in [`resampler`].
fn host_facts(spec: &ProcessorSpec, config: &Value, resize: ResizeOwner) -> Result<HostFacts> {
    use PositionKind::{MRope, Rope1D};
    let id = |key: &str| optional_token_id(config, key);
    let ids = |image: i32| MediaTokenIds {
        image,
        video: None,
        image_start: None,
        image_end: None,
    };
    let (positions, config_keys, token_ids) = match spec {
        ProcessorSpec::QwenVl(spec) => {
            // Qwen3-Omni nests its Qwen-VL config under `thinker_config`.
            let (qwen, keys) = match config["model_type"].as_str() {
                Some("qwen3_omni_moe") => (&config["thinker_config"], QWEN3_OMNI_KEYS),
                _ => (config, QWEN_VL_KEYS),
            };
            (
                MRope,
                keys,
                MediaTokenIds {
                    video: spec.video.as_ref().map(|video| video.video_token_id),
                    image_start: optional_token_id(qwen, "vision_start_token_id")?,
                    image_end: optional_token_id(qwen, "vision_end_token_id")?,
                    ..ids(spec.image_token_id)
                },
            )
        }
        ProcessorSpec::Glm5Next(planner) => (
            Rope1D,
            GLM5_NEXT_KEYS,
            MediaTokenIds {
                image_start: id("image_start_token_id")?,
                image_end: id("image_end_token_id")?,
                ..ids(planner.image_token_id)
            },
        ),
        ProcessorSpec::Glm5NextImage(Glm5NextImageSpec { planner, .. }) => (
            MRope,
            GLM5_NEXT_KEYS,
            MediaTokenIds {
                video: planner.video.as_ref().map(|_| planner.image_token_id),
                image_start: id("image_start_token_id")?,
                image_end: id("image_end_token_id")?,
                ..ids(planner.image_token_id)
            },
        ),
        ProcessorSpec::KimiK3(spec) => (Rope1D, KIMI_KEYS, ids(spec.image_token_id)),
        ProcessorSpec::KimiK25(spec) => (Rope1D, KIMI_KEYS, ids(spec.image_token_id)),
        ProcessorSpec::NemotronVl(spec) => (
            Rope1D,
            NEMOTRON_VL_KEYS,
            MediaTokenIds {
                video: spec.video.as_ref().map(|_| spec.image_token_id),
                image_start: Some(spec.image_start_token_id),
                image_end: Some(spec.image_end_token_id),
                ..ids(spec.image_token_id)
            },
        ),
        ProcessorSpec::Pixtral(spec) => (
            Rope1D,
            PIXTRAL_KEYS,
            MediaTokenIds {
                image_end: Some(spec.image_end_token_id),
                ..ids(spec.image_token_id)
            },
        ),
        ProcessorSpec::DeepseekV41(spec) => (Rope1D, DEEPSEEK_V41_KEYS, ids(spec.image_token_id)),
        ProcessorSpec::MuseSpark(spec) => (
            Rope1D,
            MUSE_SPARK_KEYS,
            MediaTokenIds {
                image_start: Some(spec.image_start_token_id),
                image_end: Some(spec.image_end_token_id),
                ..ids(spec.image_token_id)
            },
        ),
        ProcessorSpec::Inkling(spec) => (Rope1D, INKLING_KEYS, ids(spec.image_token_id)),
        ProcessorSpec::Llava(spec) => (Rope1D, LLAVA_KEYS, ids(spec.image_token_id)),
        ProcessorSpec::Llama4(spec) => (
            Rope1D,
            LLAMA4_KEYS,
            MediaTokenIds {
                image_start: Some(spec.image_start_id),
                image_end: Some(spec.image_end_id),
                ..ids(spec.patch_id)
            },
        ),
        #[cfg(feature = "audio")]
        ProcessorSpec::Qwen3Asr(_) => {
            return Err(MmError::unsupported(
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

const QWEN3_OMNI_KEYS: &[&str] = &["model_type", "thinker_config"];

const KIMI_KEYS: &[&str] = &["model_type", "media_placeholder_token_id"];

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

const INKLING_KEYS: &[&str] = &["model_type", "image_token_id", "vision_config"];

const LLAVA_KEYS: &[&str] = &[
    "model_type",
    "image_token_index",
    "image_token_id",
    "vision_config",
    "vision_feature_select_strategy",
];

/// `tokenizer.json` holds the token ids; `image_token_index` must match `<|patch|>`.
const LLAMA4_KEYS: &[&str] = &["model_type", "image_token_index", "vision_config"];
