// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Model-family registry: each family implements
//! [`crate::processor::MmFamilyProcessor`] in `src/models/<model>.rs`; a
//! consumer selects one by its typed [`ProcessorSpec`] or by serializing a
//! spec (`{"family": ..., resolved processor params}`).

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use crate::models::deepseek_v41::{DeepseekV41GeometrySpec, DeepseekV41Processor, DeepseekV41Spec};
use crate::models::gemma4::{Gemma4Processor, Gemma4Spec, Gemma4VideoSpec};
use crate::models::glm5_next::{
    Glm5NextGeometrySpec, Glm5NextImageProcessor, Glm5NextImageSpec, Glm5NextProcessor,
    Glm5NextSpec, Glm5NextVideoFit, Glm5NextVideoSpec,
};
use crate::models::hy_v4_vl::{HyV4VlProcessor, HyV4VlSpec};
use crate::models::inkling::{InklingProcessor, InklingSpec};
use crate::models::inkling2::{Inkling2Processor, Inkling2Spec};
use crate::models::kimi_k3::{KimiK3Processor, KimiK3Spec};
use crate::models::kimi_k25::{KimiK25Processor, KimiK25Spec};
use crate::models::llama4::{Llama4Processor, Llama4Spec};
use crate::models::llava::{LlavaProcessor, LlavaSpec};
use crate::models::llava_next::{LlavaNextProcessor, LlavaNextSpec};
use crate::models::minimax_m3::{MiniMaxM3Processor, MiniMaxM3Spec};
use crate::models::muse_spark::{
    MuseSparkAudioSpec, MuseSparkOmniSpec, MuseSparkProcessor, MuseSparkSpec, MuseSparkVideoSpec,
};
use crate::models::nemotron_vl::{
    NemotronVlBudget, NemotronVlMissingFps, NemotronVlProcessor, NemotronVlPrunedTokens,
    NemotronVlSpec, NemotronVlTileRule, NemotronVlVideoPrompt, NemotronVlVideoSpec,
    default_video_placeholder,
};
use crate::models::phi3v::{Phi3VProcessor, Phi3VSpec};
use crate::models::pixtral::{PixtralProcessor, PixtralSpec};
use crate::models::qwen_vl::{QWEN3_VL_FRAMES, QwenVlSpec, QwenVlVideoSpec, Resampler};
#[cfg(feature = "audio")]
use crate::models::qwen3_asr::{Qwen3AsrProcessor, Qwen3AsrSpec};
use crate::models::step3_vl::{Step3VlProcessor, Step3VlSizing, Step3VlSpec};
use crate::{MmError, Result};
use serde_json::{Map, Value, json};

mod entry;
mod facts;
mod media_settings;
pub use entry::{Marker, ModalityEntry};
pub use facts::{MediaTokenIds, ModelFacts, PositionKind, ResizeOwner};
pub use media_settings::{
    MediaSettings, MediaSpecs, MediaStage, MediaStageKind, ModalitySettings, ModalitySpec,
};

/// Resolved parameters of one family processor, one variant per family.
/// Built directly or deserialized via [`processor_from_spec`], where the
/// `family` key selects the variant. [`ProcessorSpec::model_facts`] and
/// [`ProcessorSpec::frame_rule`] give what a host reads around the processor.
#[derive(Clone, Debug, serde::Deserialize, serde::Serialize)]
#[serde(try_from = "Value", tag = "family", rename_all = "snake_case")]
#[non_exhaustive]
pub enum ProcessorSpec {
    QwenVl(QwenVlSpec),
    #[cfg(feature = "audio")]
    Qwen3Asr(Qwen3AsrSpec),
    /// DeepSeek-V4.1 images: metadata-only accounting and layout, and the
    /// pixel path of the checkpoint's `inference/image_processor.py`.
    DeepseekV41(DeepseekV41Spec),
    /// Metadata-only GLM-5.3-Flash image accounting and layout; pixel
    /// processing and video layout are unsupported.
    Glm5Next(Glm5NextSpec),
    /// Full GLM image and video pipeline, selected by `glm5_next` specs with
    /// pixel knobs; [`glm5_next_pixel_spec`] resolves it from a checkpoint.
    #[serde(rename = "glm5_next")]
    Glm5NextImage(Glm5NextImageSpec),
    /// Inkling and Inkling-Small images: a Lanczos rescale of the long edge, no
    /// EXIF transpose, and bfloat16 patches. Parity reference: SGLang a8f2d96a8f.
    Inkling(InklingSpec),
    /// Inkling 2 images as vLLM's `Inkling2ImageProcessor` gives them: no EXIF
    /// orientation, transparency over a checkerboard, no resize, and raw patches.
    Inkling2(Inkling2Spec),
    /// Kimi-K3 and K3.1 images. The prompt expansion prints each image's size,
    /// which `layout_with_text` and `layout_from_metadata_with_text` encode
    /// with the host's tokenizer.
    KimiK3(KimiK3Spec),
    /// Kimi-K2.5 and K2.6 images: the pad run alone, no size header.
    KimiK25(KimiK25Spec),
    /// Nemotron 3.5 Super VL and Nemotron 3 Nano Omni images and videos; the
    /// rule fields of the spec select the profile.
    NemotronVl(NemotronVlSpec),
    /// HF `PixtralProcessor` image pipeline (Mistral Large 4).
    Pixtral(PixtralSpec),
    /// Muse Spark Omni images: one token per pixel cell, Pillow's Lanczos resize
    /// and planar f32 pixels. Parity reference: SGLang `muse_spark_omni.py` blob
    /// `bef644bb`.
    MuseSpark(MuseSparkSpec),
    /// Muse Spark Omni images with video or audio, selected by `muse_spark`
    /// specs with a `video` or `audio` key.
    #[serde(rename = "muse_spark")]
    MuseSparkOmni(MuseSparkOmniSpec),
    /// LLaVA-1.5 images: HF `LlavaProcessor` with a CLIP image processor.
    Llava(LlavaSpec),
    /// Llama 4 images: HF `Llama4Processor` (torchvision backend).
    Llama4(Llama4Spec),
    /// Phi-3-Vision and Phi-3.5-Vision images: the remote-code `Phi3VProcessor`.
    Phi3V(Phi3VSpec),
    /// Gemma 4 images: HF `Gemma4Processor` and `Gemma4UnifiedProcessor`.
    Gemma4(Gemma4Spec),
    /// LLaVA-NeXT images: HF `LlavaNextProcessor`, CLIP tiles on a pinpoint grid.
    LlavaNext(LlavaNextSpec),
    /// HY4-VL images: HF `HYV4VLProcessor`.
    HyV4Vl(HyV4VlSpec),
    /// Step3-VL, Step3-VL-10B, Step-3.7-Flash and Step-5 images: the remote-code
    /// `Step3VLProcessor`.
    Step3Vl(Step3VlSpec),
    /// MiniMax-M3 image counts as the checkpoint's remote-code `MiniMaxVLProcessor`
    /// gives them; pixel processing is unsupported.
    #[serde(rename = "minimax_m3")]
    MiniMaxM3(MiniMaxM3Spec),
}

// serde's internally tagged enum buffer treats arbitrary-precision decimals
// as maps before typed f32 fields can see them. Dispatch from Value instead,
// preserving numbers until each family's own deserializer consumes them.
impl TryFrom<Value> for ProcessorSpec {
    type Error = serde_json::Error;

    fn try_from(mut value: Value) -> std::result::Result<Self, Self::Error> {
        match value.get("family").and_then(Value::as_str) {
            Some("qwen_vl") => serde_json::from_value(value).map(Self::QwenVl),
            #[cfg(feature = "audio")]
            Some("qwen3_asr") => {
                if let Some(spec) = value.as_object_mut() {
                    spec.remove("family");
                }
                serde_json::from_value(value).map(Self::Qwen3Asr)
            }
            Some("deepseek_v41") => serde_json::from_value(value).map(Self::DeepseekV41),
            Some("glm5_next")
                if ["image_mean", "image_std", "resample"]
                    .iter()
                    .any(|key| value.get(key).is_some()) =>
            {
                serde_json::from_value(value).map(Self::Glm5NextImage)
            }
            Some("glm5_next") => serde_json::from_value(value).map(Self::Glm5Next),
            Some("inkling") => {
                // `InklingSpec` refuses unknown keys, the tag included.
                if let Some(spec) = value.as_object_mut() {
                    spec.remove("family");
                }
                serde_json::from_value(value).map(Self::Inkling)
            }
            Some("inkling2") => {
                // `Inkling2Spec` refuses unknown keys, the tag included.
                if let Some(spec) = value.as_object_mut() {
                    spec.remove("family");
                }
                serde_json::from_value(value).map(Self::Inkling2)
            }
            Some("kimi_k3") => {
                // `KimiK3Spec` refuses unknown keys, the tag included.
                if let Some(spec) = value.as_object_mut() {
                    spec.remove("family");
                }
                serde_json::from_value(value).map(Self::KimiK3)
            }
            Some("kimi_k25") => {
                if let Some(spec) = value.as_object_mut() {
                    spec.remove("family");
                }
                serde_json::from_value(value).map(Self::KimiK25)
            }
            Some("nemotron_vl") => {
                // `NemotronVlSpec` refuses unknown keys, the tag included.
                if let Some(spec) = value.as_object_mut() {
                    spec.remove("family");
                }
                serde_json::from_value(value).map(Self::NemotronVl)
            }
            Some("pixtral") => serde_json::from_value(value).map(Self::Pixtral),
            Some("muse_spark")
                if ["video", "audio"]
                    .iter()
                    .any(|key| value.get(key).is_some()) =>
            {
                serde_json::from_value(value).map(Self::MuseSparkOmni)
            }
            Some("muse_spark") => serde_json::from_value(value).map(Self::MuseSpark),
            Some("llava") => serde_json::from_value(value).map(Self::Llava),
            Some("llama4") => serde_json::from_value(value).map(Self::Llama4),
            Some("phi3_v") => serde_json::from_value(value).map(Self::Phi3V),
            Some("gemma4") => serde_json::from_value(value).map(Self::Gemma4),
            Some("hy_v4_vl") => serde_json::from_value(value).map(Self::HyV4Vl),
            Some("llava_next") => serde_json::from_value(value).map(Self::LlavaNext),
            Some("step3_vl") => serde_json::from_value(value).map(Self::Step3Vl),
            Some("minimax_m3") => {
                // `MiniMaxM3Spec` refuses unknown keys, the tag included.
                if let Some(spec) = value.as_object_mut() {
                    spec.remove("family");
                }
                serde_json::from_value(value).map(Self::MiniMaxM3)
            }
            _ => Err(serde::de::Error::custom(
                "unknown or missing processor family",
            )),
        }
    }
}

/// Build a family processor from a typed spec. `Err` when the family
/// rejects its parameters (e.g. a zero patch size).
pub fn build_processor(
    spec: ProcessorSpec,
) -> Result<Box<dyn crate::processor::MmFamilyProcessor>> {
    crate::buffers::limit();
    match spec {
        #[cfg(feature = "audio")]
        ProcessorSpec::Qwen3Asr(spec) => Ok(Box::new(Qwen3AsrProcessor::new(spec)?)),
        ProcessorSpec::QwenVl(spec) => Ok(Box::new(crate::models::qwen_vl::QwenVlProcessor::new(
            spec,
        )?)),
        ProcessorSpec::DeepseekV41(spec) => Ok(Box::new(DeepseekV41Processor::new(spec)?)),
        ProcessorSpec::Glm5Next(spec) => Ok(Box::new(Glm5NextProcessor::new(spec)?)),
        ProcessorSpec::Glm5NextImage(spec) => Ok(Box::new(Glm5NextImageProcessor::new(spec)?)),
        ProcessorSpec::Inkling(spec) => Ok(Box::new(InklingProcessor::new(spec)?)),
        ProcessorSpec::Inkling2(spec) => Ok(Box::new(Inkling2Processor::new(spec)?)),
        ProcessorSpec::KimiK3(spec) => Ok(Box::new(KimiK3Processor::new(spec)?)),
        ProcessorSpec::KimiK25(spec) => Ok(Box::new(KimiK25Processor::new(spec)?)),
        ProcessorSpec::NemotronVl(spec) => Ok(Box::new(NemotronVlProcessor::new(spec)?)),
        ProcessorSpec::Pixtral(spec) => Ok(Box::new(PixtralProcessor::new(spec)?)),
        ProcessorSpec::MuseSpark(spec) => Ok(Box::new(MuseSparkProcessor::new(spec)?)),
        ProcessorSpec::MuseSparkOmni(spec) => Ok(Box::new(MuseSparkProcessor::omni(spec)?)),
        ProcessorSpec::Llava(spec) => Ok(Box::new(LlavaProcessor::new(spec)?)),
        ProcessorSpec::Llama4(spec) => Ok(Box::new(Llama4Processor::new(spec)?)),
        ProcessorSpec::Phi3V(spec) => Ok(Box::new(Phi3VProcessor::new(spec)?)),
        ProcessorSpec::Gemma4(spec) => Ok(Box::new(Gemma4Processor::new(spec)?)),
        ProcessorSpec::HyV4Vl(spec) => Ok(Box::new(HyV4VlProcessor::new(spec)?)),
        ProcessorSpec::LlavaNext(spec) => Ok(Box::new(LlavaNextProcessor::new(spec)?)),
        ProcessorSpec::Step3Vl(spec) => Ok(Box::new(Step3VlProcessor::new(spec)?)),
        ProcessorSpec::MiniMaxM3(spec) => Ok(Box::new(MiniMaxM3Processor::new(spec)?)),
    }
}

/// Build a family processor from the consumer-side spec JSON
/// (`{"family": ..., resolved processor params}`). `Err` on an unknown family
/// or malformed spec — the caller treats that as "no native processor".
pub fn processor_from_spec(json: &str) -> Result<Box<dyn crate::processor::MmFamilyProcessor>> {
    let spec: ProcessorSpec = serde_json::from_str(json)
        .map_err(|error| MmError::invalid_input_with_source("invalid mm spec", error))?;
    build_processor(spec)
}

/// The resize kernel of HF image processor class `name`, the class that a
/// host loaded (in Python, `type(image_processor).__name__`), or `None` for a
/// class that this crate does not map to a [`Resampler`]. Names follow
/// Transformers 5.4 and later. Before 5.4, an unsuffixed name such as `Qwen2VLImageProcessor` is
/// the Pillow class, so this gives the wrong kernel for it.
pub fn image_processor_resampler(name: &str) -> Option<Resampler> {
    match name {
        "CLIPImageProcessor" => Some(Resampler::AtenU8),
        "CLIPImageProcessorFast" => Some(Resampler::AtenU8),
        "CLIPImageProcessorPil" => Some(Resampler::Pil),
        "Gemma4ImageProcessor" => Some(Resampler::AtenU8),
        "Gemma4ImageProcessorPil" => Some(Resampler::Pil),
        "Gemma4UnifiedImageProcessor" => Some(Resampler::AtenU8),
        "Glm5NextImageProcessor" => Some(Resampler::AtenU8),
        "Glm5NextImageProcessorPil" => Some(Resampler::Pil),
        "HYV4VLImageProcessor" => Some(Resampler::AtenU8),
        "HYV4VLImageProcessorPil" => Some(Resampler::Pil),
        "KimiK3VisionProcessor" => Some(Resampler::Pil),
        "LlavaNextImageProcessor" => Some(Resampler::AtenU8),
        "LlavaNextImageProcessorFast" => Some(Resampler::AtenU8),
        "LlavaNextImageProcessorPil" => Some(Resampler::Pil),
        "PixtralImageProcessor" => Some(Resampler::AtenU8),
        "PixtralImageProcessorFast" => Some(Resampler::AtenU8),
        "PixtralImageProcessorPil" => Some(Resampler::Pil),
        "Qwen2VLImageProcessor" => Some(Resampler::AtenU8),
        "Qwen2VLImageProcessorFast" => Some(Resampler::AtenU8),
        "Qwen2VLImageProcessorPil" => Some(Resampler::Pil),
        _ => None,
    }
}

/// The kernel of the class that a default host loads for the declared
/// `image_processor_type`. With torchvision installed, Transformers 5 loads the
/// torchvision class for each declared variant; only `backend` loads another.
fn default_resampler(knobs: &Map<String, Value>) -> Resampler {
    let declared = (knobs.get("image_processor_type"))
        .and_then(Value::as_str)
        .unwrap_or_default();
    let loaded = (declared.strip_suffix("Pil"))
        .or_else(|| declared.strip_suffix("Fast"))
        .unwrap_or(declared);
    image_processor_resampler(loaded).unwrap_or_default()
}

/// Resolve a [`ProcessorSpec`] from the HF config files — the
/// `AutoProcessor.from_pretrained` equivalent, resolved once per model at
/// boot. `config.json` selects the family (`model_type`) and carries the
/// token ids. The second argument is one processor file: the nested
/// transformers v5 `processor_config.json` when it holds a processor entry
/// such as `image_processor`, else the flat `preprocessor_config.json`. One
/// file cannot pair the two layouts; for a directory, use
/// [`spec_from_model_dir`].
///
/// Deliberately conservative: an unknown `model_type`, an unrecognized knob,
/// or one the Rust pipeline cannot honor bit-exactly (e.g. `do_normalize:
/// false`) is an `Err` — "no native processor" — never a silent
/// approximation.
pub fn spec_from_hf_configs(
    config_json: &str,
    preprocessor_config_json: &str,
) -> Result<ProcessorSpec> {
    let config: Value = serde_json::from_str(config_json)
        .map_err(|error| MmError::invalid_input_with_source("invalid config.json", error))?;
    let pre: Value = serde_json::from_str(preprocessor_config_json).map_err(|error| {
        MmError::invalid_input_with_source("invalid preprocessor_config.json", error)
    })?;
    let sources = ProcessorSources::from_document(pre);
    // AutoProcessor reads an image class only from preprocessor_config.json: a flat document.
    let image = (sources.image.as_ref()).filter(|_| sources.processor.is_empty());
    check_processor_class(
        &config,
        [Some(&sources.processor), image.and_then(Value::as_object)],
    )?;
    spec_from_sources(&config, &sources)
}

fn spec_from_sources(config: &Value, sources: &ProcessorSources) -> Result<ProcessorSpec> {
    let spec = match config["model_type"].as_str() {
        Some(model_type)
            if matches!(model_type, "qwen2_vl" | "qwen2_5_vl")
                || QWEN3_VIDEO_MODEL_TYPES.contains(&model_type) =>
        {
            let mut spec = resolve_qwen_vl(config, sources.image_knobs()?)?;
            if QWEN3_VIDEO_MODEL_TYPES.contains(&model_type)
                && let Some(video) = &sources.video
            {
                // A video config the crate cannot honor leaves video off; it must not
                // fail the image spec.
                spec.video = resolve_qwen_video(config, video).ok();
                if crate::models::qwen_vl::QwenVlProcessor::new(spec.clone()).is_err() {
                    spec.video = None;
                }
            }
            Ok(ProcessorSpec::QwenVl(spec))
        }
        Some("qwen3_omni_moe") => Ok(ProcessorSpec::QwenVl(resolve_qwen3_omni(
            config,
            sources.image_knobs()?,
        )?)),
        Some("deepseek_v4" | "deepseek_v41") => Ok(ProcessorSpec::DeepseekV41(
            resolve_deepseek_v41(config, sources.image.as_ref().unwrap_or(&json!({})))?,
        )),
        Some("glm5_next" | "glm_loop") => {
            Ok(ProcessorSpec::Glm5Next(resolve_glm5_next(config, sources)?))
        }
        Some("inkling_mm_model") => Ok(ProcessorSpec::Inkling(resolve_inkling(config)?)),
        Some("kimi_k3" | "kimi_k31") => {
            Ok(ProcessorSpec::KimiK3(resolve_kimi_k3(config, sources)?))
        }
        Some("kimi_k25") => Ok(ProcessorSpec::KimiK25(resolve_kimi_k25(config, sources)?)),
        Some("llava") => Ok(ProcessorSpec::Llava(resolve_llava(
            config,
            sources,
            !sources.processor.is_empty(),
        )?)),
        Some(_) if hy_v4_vl_model(config) => {
            Ok(ProcessorSpec::HyV4Vl(resolve_hy_v4_vl(config, sources)?))
        }
        Some("gemma4" | "gemma4_unified") => {
            // The one processor file: processor_config.json, else the flat image file.
            let file = if sources.processor.is_empty() {
                sources.image.as_ref().and_then(Value::as_object)
            } else {
                Some(&sources.processor)
            };
            Ok(ProcessorSpec::Gemma4(resolve_gemma4(
                config,
                sources,
                &[file],
            )?))
        }
        Some("phi3_v") => Err(MmError::unsupported(
            "phi3_v keeps its <|image|> id in tokenizer.json; use spec_from_model_dir",
        )),
        Some("llava_next") => Ok(ProcessorSpec::LlavaNext(resolve_llava_next(
            config,
            sources,
            !sources.processor.is_empty(),
        )?)),
        Some(model_type @ ("nemotron_h_omni" | NANO_OMNI)) => Err(MmError::unsupported(format!(
            "{model_type} keeps its <img> and </img> ids in tokenizer.json; use spec_from_model_dir"
        ))),
        Some("muse_spark") => Err(MmError::unsupported(
            "muse_spark keeps its <|image_start|> and <|image_end|> ids in tokenizer.json; use \
             spec_from_model_dir",
        )),
        Some("llama4") => Err(MmError::unsupported(
            "llama4 keeps its image token ids in tokenizer.json; use spec_from_model_dir",
        )),
        Some(model_type @ ("inkling2" | "inkling2_loop")) => Err(MmError::unsupported(format!(
            "{model_type} keeps its image token id in the tokenizer files; use spec_from_model_dir"
        ))),
        Some(model_type) if STEP3_VL.contains(&model_type) => Err(MmError::unsupported(format!(
            "{model_type} keeps its image token ids in tokenizer.json; use spec_from_model_dir"
        ))),
        Some("minimax_m3_vl") => Err(MmError::unsupported(
            "minimax_m3_vl keeps its start and end of image ids in tokenizer.json; use \
             spec_from_model_dir",
        )),
        Some("mistral_large4") => Err(MmError::unsupported(
            "mistral_large4: the [IMG_BREAK] and [IMG_END] ids are only in params.json; \
             use spec_from_model_dir on a directory that holds it",
        )),
        Some(other) => Err(MmError::unsupported(format!(
            "no native processor for model_type {other:?}"
        ))),
        None => Err(MmError::invalid_input("config.json is missing model_type")),
    }?;
    // AutoProcessor takes the class from processor_config.json first.
    if matches!(spec, ProcessorSpec::QwenVl(_))
        && let Some(class) = (sources.processor.get("auto_map"))
            .and_then(|auto_map| auto_map.get("AutoProcessor"))
            .filter(|class| !class.is_null())
        && !qwen4_remote_code(config, &json!({"AutoProcessor": class}))
    {
        return Err(MmError::unsupported(format!(
            "processor_config.json AutoProcessor {class} cannot be honored"
        )));
    }
    if matches!(spec, ProcessorSpec::QwenVl(_))
        && let Some(class) =
            (sources.processor.get("processor_class")).filter(|class| !class.is_null())
        && !QWEN_PROCESSORS.iter().any(|name| class == name)
    {
        return Err(MmError::unsupported(format!(
            "processor_config.json processor_class {class} cannot be honored"
        )));
    }
    Ok(spec)
}

fn resolve_deepseek_v41(config: &Value, pre: &Value) -> Result<DeepseekV41Spec> {
    let knobs = pre
        .as_object()
        .ok_or_else(|| MmError::invalid_input("preprocessor_config.json is not an object"))?;
    // The family reads its geometry only from config.json, so it refuses every
    // set knob but `processor_class` instead of applying unrelated resize or crop
    // arithmetic.
    for (name, value) in knobs {
        if name != "processor_class" && !value.is_null() {
            return Err(MmError::unsupported(format!(
                "deepseek_v41 cannot honor preprocessor knob {name}"
            )));
        }
    }
    // Match the checkpoint adapter's flat-vs-nested discriminator. Optional
    // root-level fields alone must not mask a complete nested vision config.
    let vision = if config.get("vision_patch_size").is_some() {
        config
    } else {
        config.get("vision_config").unwrap_or(config)
    };
    if !vision.is_object() {
        return Err(MmError::invalid_input(
            "deepseek_v41 vision_config must be an object",
        ));
    }
    let geometry: DeepseekV41GeometrySpec =
        serde_json::from_value(vision.clone()).map_err(|error| {
            MmError::invalid_input_with_source("invalid deepseek_v41 vision config", error)
        })?;
    geometry.validate()?;
    let image_token_id = config["image_token_id"]
        .as_i64()
        .and_then(|id| i32::try_from(id).ok())
        .filter(|id| *id >= 0)
        .ok_or_else(|| {
            MmError::invalid_input("config.json needs a nonnegative i32 image_token_id")
        })?;
    Ok(DeepseekV41Spec {
        image_token_id,
        geometry,
        exif_transpose: false,
    })
}

/// Geometry knobs [`resolve_glm5_next`] consumes (`Glm5NextImageProcessorKwargs`).
const GLM5_NEXT_GEOMETRY: &[&str] = &[
    "patch_size",
    "merge_size",
    "temporal_patch_size",
    "patch_expand_factor",
    "min_image_tokens",
    "max_image_tokens",
];

/// Knobs whose value must hold for the planned canvas to match HF's: resizing
/// stays on, the crop/pad stages this processor never runs stay off, and the
/// processor is one of the two GLM-5.3-Flash image processors, which share
/// `smart_resize`.
const GLM5_NEXT_PINNED: &[(&str, Predicate)] = &[
    ("do_resize", |v| v.as_bool() == Some(true)),
    ("do_center_crop", |v| {
        v.is_null() || v.as_bool() == Some(false)
    }),
    ("do_pad", |v| v.is_null() || v.as_bool() == Some(false)),
    ("image_processor_type", glm5_next_image_class),
];

fn glm5_next_image_class(class: &Value) -> bool {
    matches!(
        class.as_str(),
        Some("Glm5NextImageProcessor" | "Glm5NextImageProcessorPil")
    )
}

fn glm5_next_video_class(class: &Value) -> bool {
    class == "Glm5NextVideoProcessor"
}

/// Knobs that only shape pixel values or output packaging, never the canvas,
/// so a metadata-only planner can ignore them. `size` is declared by the HF
/// class but ignored by its `_preprocess`; the token bounds replace it.
const GLM5_NEXT_INERT: &[&str] = &[
    "do_rescale",
    "rescale_factor",
    "do_normalize",
    "image_mean",
    "image_std",
    "do_convert_rgb",
    "resample",
    "size",
    "default_to_square",
    "data_format",
    "input_data_format",
    "device",
    "disable_grouping",
    "return_tensors",
    "crop_size",
    "processor_class",
];

/// Knobs that shape pixel values: the pixel pipeline honors only these values.
/// HF reads a null stage flag as off and refuses a null factor or resample;
/// only `do_convert_rgb` may be null, a no-op on the host's RGB frames.
const GLM5_NEXT_PIXEL_PINNED: &[(&str, Predicate)] = &[
    ("do_rescale", |v| v.as_bool() == Some(true)),
    ("rescale_factor", |v| v.as_f64() == Some(1.0 / 255.0)),
    ("do_normalize", |v| v.as_bool() == Some(true)),
    ("do_convert_rgb", |v| {
        v.is_null() || v.as_bool() == Some(true)
    }),
    // PIL's BICUBIC, the class default.
    ("resample", |v| v.as_u64() == Some(3)),
];

/// `Glm5NextVideoProcessor` knobs with one honored value. The host samples
/// the frames, so HF's `max_duration` cap must stay off.
const GLM5_NEXT_VIDEO_PINNED: &[(&str, Predicate)] = &[
    ("video_processor_type", glm5_next_video_class),
    ("max_duration", |v| v.is_null() || v.as_f64() == Some(0.0)),
];

/// Video knobs that the video path never reads: the host samples the frames,
/// and `max_image_size` is a sentinel.
const GLM5_NEXT_VIDEO_INERT: &[&str] = &["num_frames", "max_image_size", "return_metadata"];

/// The `tokenizer_config.json` settings that leave the tokens of an expanded video to
/// `tokenizer.json`. Transformers passes most others to the call or to the tokenizer.
const GLM5_NEXT_TOKENIZER_KEYS: &[&str] = &[
    "backend",
    "bos_token",
    "chat_template",
    "clean_up_tokenization_spaces",
    "do_lower_case",
    "eos_token",
    "extra_special_tokens",
    "is_local",
    "local_files_only",
    "max_length",
    "model_max_length",
    "model_specific_special_tokens",
    "pad_token",
    "padding_side",
    "processor_class",
    "remove_space",
    "response_template",
    "split_special_tokens",
    "tokenizer_class",
    "unk_token",
];

/// The special tokens that both checkpoints name in `tokenizer_config.json`.
const GLM5_NEXT_SPECIAL_TOKENS: &[&str] = &[
    "<|endoftext|>",
    "[MASK]",
    "[gMASK]",
    "[sMASK]",
    "<sop>",
    "<eop>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|observation|>",
    "<|begin_of_image|>",
    "<|end_of_image|>",
    "<|begin_of_video|>",
    "<|end_of_video|>",
    "<|begin_of_audio|>",
    "<|end_of_audio|>",
    "<|begin_of_transcription|>",
    "<|end_of_transcription|>",
];

/// blake3 of the `tokenizer.json` of both checkpoints. An engine decodes a video prompt and
/// tokenizes it again, and versions of `tokenizers` decode a changed vocabulary differently.
const GLM5_NEXT_TOKENIZER: &str =
    "95875d64ad7f0287b7c4c3ac262475aff876301b4d71c31a939496f92d0a4836";

/// The tokens that the layout writes for the parts of a video.
const GLM5_NEXT_VIDEO_TOKENS: &[&str] = &[
    "<|begin_of_video|>",
    "<|begin_of_image|>",
    "<|image|>",
    "<|end_of_image|>",
    "<|end_of_video|>",
];

/// Whether transformers samples a video as the `video_processor` settings say and gives the
/// ids of the layout. Refuses a tokenizer setting that `ProcessorMixin` applies to images.
fn glm5_next_tokenizer_allows_video(
    dir: &ModelDir,
    config: &Value,
    tokenizer: Option<&Value>,
) -> Result<bool> {
    let settings = read_optional_json(dir, "tokenizer_config.json")?.unwrap_or_default();
    // Transformers merges this file into the settings that have no `added_tokens_decoder`.
    let legacy_settings = match settings.get("added_tokens_decoder") {
        None => read_optional_json(dir, "special_tokens_map.json")?.unwrap_or_default(),
        Some(_) => Value::Null,
    };
    let fields = || {
        [&settings, &legacy_settings]
            .into_iter()
            .filter_map(Value::as_object)
            .flatten()
    };
    for (key, value) in fields() {
        let name = key.as_str();
        let image = GLM5_NEXT_GEOMETRY.contains(&name)
            || GLM5_NEXT_PINNED.iter().any(|(knob, _)| *knob == name)
            || (GLM5_NEXT_INERT.contains(&name) && name != "processor_class");
        if image || (name == "split_special_tokens" && *value != false) {
            return Err(MmError::unsupported(format!(
                "glm5_next: tokenizer setting {name} = {value} cannot be honored"
            )));
        }
    }
    let image_token = ([&settings, &legacy_settings].into_iter())
        .flat_map(|names| {
            let keys = ["extra_special_tokens", "model_specific_special_tokens"];
            std::iter::once(names).chain(keys.map(|key| &names[key]))
        })
        .find_map(|names| (names.get("image_token")).filter(|token| **token != "<|image|>"));
    if let Some(token) = image_token {
        return Err(MmError::unsupported(format!(
            "glm5_next: tokenizer image_token {token} cannot be honored"
        )));
    }
    let class = (settings.get("tokenizer_class")).or_else(|| config.get("tokenizer_class"));
    let own_class = class.is_some_and(|class| {
        !matches!(
            class.as_str(),
            Some("TokenizersBackend" | "PreTrainedTokenizerFast")
        )
    });
    // Transformers picks a versioned file by its own version. Another class adds the tokens of
    // all the tokenizer files in the order of their declared ids.
    let reordered = (tokenizer.and_then(|json| json["added_tokens"].as_array()))
        .is_some_and(|added| !added.is_sorted_by(|a, b| a["id"].as_u64() < b["id"].as_u64()));
    let versioned = &settings["fast_tokenizer_files"];
    let remote = &settings["auto_map"];
    if !(versioned.is_null() || *versioned == json!([]))
        || remote.is_array()
        || !remote["AutoTokenizer"].is_null()
        || (own_class
            && (reordered
                || settings.get("added_tokens_decoder").is_some()
                || dir.join("added_tokens.json").is_file()))
    {
        return Err(MmError::unsupported(
            "glm5_next: a tokenizer other than tokenizer.json cannot be honored",
        ));
    }
    // An object names tokenizer attributes, which can replace the processor's video token.
    let names_attributes = ["extra_special_tokens", "model_specific_special_tokens"]
        .iter()
        .any(|key| (settings[key].as_object()).is_some_and(|tokens| !tokens.is_empty()));
    let legacy_file = ["special_tokens_map.json", "added_tokens.json"]
        .iter()
        .any(|file| dir.join(file).is_file());
    if own_class
        || names_attributes
        || legacy_file
        || fields().any(|(key, _)| !GLM5_NEXT_TOKENIZER_KEYS.contains(&key.as_str()))
    {
        return Ok(false);
    }
    // Transformers adds a special token that tokenizer.json does not hold.
    let mut special = (settings["extra_special_tokens"].as_array())
        .into_iter()
        .flatten()
        .chain((fields().filter(|(key, _)| key.ends_with("_token"))).map(|(_, token)| token));
    let shipped = |token: &Value| {
        (token.as_str()).map_or(token.is_null(), |t| GLM5_NEXT_SPECIAL_TOKENS.contains(&t))
    };
    let video_patch = dir.spec_patch.and_then(|patch| patch.get("video"));
    if video_patch.is_some_and(|video| video["prompt"] == "splice") {
        let added: Vec<&Value> = (tokenizer.and_then(|json| json["added_tokens"].as_array()))
            .into_iter()
            .flatten()
            .map(|token| &token["content"])
            .collect();
        // The layout encodes a video apart from the prompt, so it cannot see such a token.
        let joins_video_token = |token: &&Value| {
            (token.as_str()).is_some_and(|text| {
                (GLM5_NEXT_VIDEO_TOKENS.iter()).any(|part| text != *part && text.contains(part))
            })
        };
        return Ok(
            special.all(|token| shipped(token) || added.contains(&token))
                && !added.iter().any(joins_video_token),
        );
    }
    let file = read_optional(dir, "tokenizer.json")?;
    Ok(special.all(shipped)
        && !dir.patches.contains_key("tokenizer.json")
        && file.is_none_or(|json| blake3::hash(&json).to_hex().as_str() == GLM5_NEXT_TOKENIZER))
}

/// The processor takes the ids of its media tokens from the loaded tokenizer, and the model finds
/// image slots by the `image_token_id` of `config.json`. Another id of a video part there turns
/// video off.
fn check_glm5_next_token_ids(tokenizer: Value, planner: &mut Glm5NextSpec) -> Result<()> {
    let tokenizer: NemotronTokenizer<ModelVocab> = serde_json::from_value(tokenizer)
        .map_err(|error| MmError::invalid_input_with_source("invalid tokenizer.json", error))?;
    let loaded = tokenizer.loaded_ids();
    // `None` for an id that another token also has: text could then take the media id.
    let own_id = |token: &str| {
        let id = *loaded.get(token)?;
        let vocab = tokenizer.model.vocab.as_object().into_iter().flatten();
        let shared = (vocab.map(|(piece, id)| (piece.as_str(), id.as_u64())))
            .chain((loaded.iter()).map(|(content, id)| (*content, Some(u64::from(*id)))))
            .any(|(other, at)| at == Some(u64::from(id)) && other != token);
        i32::try_from(id).ok().filter(|_| !shared)
    };
    if own_id("<|image|>") != Some(planner.image_token_id) {
        return Err(MmError::invalid_input(format!(
            "glm5_next: tokenizer.json does not give the config.json image_token_id {} to <|image|> alone",
            planner.image_token_id
        )));
    }
    let video_token_id = own_id("<|video|>");
    planner.video = planner.video.take().filter(|video| {
        planner.video_token_id == video_token_id
            && own_id("<|begin_of_image|>") == Some(video.image_start_token_id)
            && own_id("<|end_of_image|>") == Some(video.image_end_token_id)
    });
    planner.video_token_id = video_token_id;
    Ok(())
}

fn glm5_next_mean_std(knobs: &serde_json::Map<String, Value>) -> Result<([f32; 3], [f32; 3])> {
    let read = |name: &str| {
        serde_json::from_value::<[f32; 3]>(knobs.get(name).cloned().unwrap_or(Value::Null)).map_err(
            |error| {
                MmError::invalid_input_with_source(
                    format!("glm5_next needs a 3-value {name}"),
                    error,
                )
            },
        )
    };
    Ok((read("image_mean")?, read("image_std")?))
}

fn optional_token_id(config: &Value, key: &str) -> Result<Option<i32>> {
    match config.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_i64()
            .and_then(|id| i32::try_from(id).ok())
            .filter(|id| *id >= 0)
            .map(Some)
            .ok_or_else(|| {
                MmError::invalid_input(format!("config.json {key} must be a nonnegative i32"))
            }),
    }
}

/// transformers loads the versioned config that `configuration_files` names for its own
/// version, which the resolver cannot know.
fn refuse_versioned_config(config: &Value, family: &str) -> Result<()> {
    if (config.get("configuration_files")).is_some_and(|files| {
        files
            .as_array()
            .is_none_or(|files| files.iter().any(|file| *file != "config.json"))
    }) {
        return Err(MmError::unsupported(format!(
            "{family}: configuration_files cannot be honored"
        )));
    }
    Ok(())
}

fn resolve_glm5_next(config: &Value, sources: &ProcessorSources) -> Result<Glm5NextSpec> {
    refuse_versioned_config(config, "glm5_next")?;
    if let Some((name, _)) = sources.processor.iter().find(|(name, value)| {
        !matches!(
            name.as_str(),
            "image_processor" | "video_processor" | "processor_class"
        ) && !value.is_null()
    }) {
        return Err(MmError::unsupported(format!(
            "unrecognized processor_config key {name}"
        )));
    }
    let knobs = sources.image_knobs()?;
    for (knob, value) in knobs {
        let knob = knob.as_str();
        if GLM5_NEXT_GEOMETRY.contains(&knob) || GLM5_NEXT_INERT.contains(&knob) {
            continue;
        }
        match GLM5_NEXT_PINNED.iter().find(|(name, _)| *name == knob) {
            Some((_, honored)) if honored(value) => {}
            Some(_) => {
                return Err(MmError::unsupported(format!(
                    "glm5_next preprocessor knob {knob} = {value} cannot be honored"
                )));
            }
            None if value.is_null() => {}
            None => {
                return Err(MmError::unsupported(format!(
                    "unrecognized glm5_next preprocessor knob {knob}"
                )));
            }
        }
    }
    if !knobs.contains_key("image_processor_type") {
        let model = auto_config("glm5_next", config)?;
        check_model_class("glm5_next", model, IMAGE_CLASS, glm5_next_image_class)?;
    }
    // Every geometry knob must be present and non-null: no serving defaults.
    let geometry: Glm5NextGeometrySpec = serde_json::from_value(Value::Object(knobs.clone()))
        .map_err(|error| {
            MmError::invalid_input_with_source("invalid glm5_next image processor geometry", error)
        })?;
    geometry.validate()?;
    check_glm5_next_vision(config, "image", &geometry)?;
    let image_token_id = optional_token_id(config, "image_token_id")?
        .ok_or_else(|| MmError::invalid_input("config.json is missing image_token_id"))?;
    let mut spec = Glm5NextSpec {
        image_token_id,
        video_token_id: optional_token_id(config, "video_token_id")?,
        image_start_token_id: optional_token_id(config, "image_start_token_id")?,
        image_end_token_id: optional_token_id(config, "image_end_token_id")?,
        geometry,
        video: None,
    };
    // A video setting never fails a resolve: an unhonored block leaves video off.
    spec.video = (sources.video.as_ref())
        .and_then(|video| resolve_glm5_next_video(&spec, video, config).ok());
    Ok(spec)
}

/// Refuses a processor that disagrees with the vision tower. A field that `vision_config`
/// omits has the default of transformers' config class.
fn check_glm5_next_vision(
    config: &Value,
    modality: &str,
    geometry: &Glm5NextGeometrySpec,
) -> Result<()> {
    for (knob, field, default, value) in [
        ("patch_size", "patch_size", 14, geometry.patch_size),
        ("merge_size", "spatial_merge_size", 2, geometry.merge_size),
        (
            "temporal_patch_size",
            "temporal_patch_size",
            2,
            geometry.temporal_patch_size,
        ),
        ("RGB channels", "in_channels", 3, 3),
    ] {
        let tower = (config["vision_config"].get(field).cloned()).unwrap_or(json!(default));
        if tower != value {
            return Err(MmError::invalid_input(format!(
                "glm5_next: {modality} {knob} = {value} disagrees with vision_config.{field} = {tower}"
            )));
        }
    }
    Ok(())
}

/// The `video_processor` block of `processor_config.json` as `planner`'s video
/// part, checked as the processor built from both would check it.
fn resolve_glm5_next_video(
    planner: &Glm5NextSpec,
    video: &Value,
    config: &Value,
) -> Result<Glm5NextVideoSpec> {
    let knobs = video.as_object().ok_or_else(|| {
        MmError::invalid_input("processor_config video_processor is not an object")
    })?;
    for (knob, value) in knobs {
        let knob = knob.as_str();
        if GLM5_NEXT_GEOMETRY.contains(&knob)
            || [
                "image_mean",
                "image_std",
                "fps",
                "max_frames",
                "do_sample_frames",
            ]
            .contains(&knob)
        {
            continue;
        }
        let pinned = (GLM5_NEXT_VIDEO_PINNED.iter())
            .chain(GLM5_NEXT_PIXEL_PINNED)
            .chain(GLM5_NEXT_PINNED)
            .find(|(name, _)| *name == knob);
        match pinned {
            Some((_, honored)) if honored(value) => {}
            Some(_) => {
                return Err(MmError::unsupported(format!(
                    "glm5_next video knob {knob} = {value} cannot be honored"
                )));
            }
            None if value.is_null()
                || GLM5_NEXT_INERT.contains(&knob)
                || GLM5_NEXT_VIDEO_INERT.contains(&knob) => {}
            None => {
                return Err(MmError::unsupported(format!(
                    "unrecognized glm5_next video knob {knob}"
                )));
            }
        }
    }
    // AutoVideoProcessor infers the video class from this image class before it reads
    // config.json. No video class has the `Pil` suffix.
    if !knobs.contains_key("video_processor_type")
        && (knobs.get("image_processor_type")).is_none_or(|class| class != "Glm5NextImageProcessor")
    {
        let model = auto_config("glm5_next", config)?;
        check_model_class("glm5_next", model, VIDEO_CLASS, glm5_next_video_class)?;
    }
    let geometry: Glm5NextGeometrySpec =
        serde_json::from_value(video.clone()).map_err(|error| {
            MmError::invalid_input_with_source("invalid glm5_next video processor geometry", error)
        })?;
    let (image_mean, image_std) = glm5_next_mean_std(knobs)?;
    let token_id = |field: &str| {
        (config.get(field).and_then(Value::as_i64))
            .and_then(|id| i32::try_from(id).ok())
            .ok_or_else(|| MmError::invalid_input(format!("config.json needs an i32 {field}")))
    };
    // GLM-5.3-Flash's block omits `max_frames`, so the class default applies.
    let max_frames = match knobs.get("max_frames") {
        None | Some(Value::Null) => 2048,
        Some(value) => (value.as_u64())
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| MmError::invalid_input("glm5_next video max_frames must be a u32"))?,
    };
    // HF tests the flag for truth, so `null` keeps every frame, as `false` does.
    let pre_sampled = match knobs.get("do_sample_frames") {
        None => false,
        Some(Value::Null) => true,
        Some(Value::Bool(sample)) => !sample,
        Some(value) => {
            return Err(MmError::invalid_input(format!(
                "glm5_next video do_sample_frames = {value} is not a boolean"
            )));
        }
    };
    let spec = Glm5NextVideoSpec {
        image_start_token_id: token_id("image_start_token_id")?,
        image_end_token_id: token_id("image_end_token_id")?,
        fps: (knobs.get("fps").and_then(Value::as_f64))
            .ok_or_else(|| MmError::invalid_input("glm5_next video processor needs an fps"))?,
        max_frames,
        pre_sampled,
        geometry,
        image_mean,
        image_std,
        // The engine release that adds glm_loop pads where older ones stretch.
        fit: if config["model_type"] == "glm_loop" {
            Glm5NextVideoFit::PadFloat
        } else {
            Default::default()
        },
        budget: Default::default(),
        prompt: Default::default(),
    };
    check_glm5_next_vision(config, "video", &spec.geometry)?;
    Glm5NextImageProcessor::new(Glm5NextImageSpec {
        planner: Glm5NextSpec {
            video: Some(spec.clone()),
            ..planner.clone()
        },
        image_mean,
        image_std,
        resample: Resampler::AtenU8,
    })?;
    Ok(spec)
}

/// The pixel spec, images and video, of a `glm5_next` checkpoint: the planner
/// [`spec_from_hf_configs`] resolves from the same files, plus the image
/// processor's normalization and resampler. Stricter than the planner: knobs
/// that shape pixel values must keep the values the pipeline mirrors,
/// `image_mean` and `image_std` are required, and a `video_processor` block
/// the pipeline cannot honor is an `Err` rather than video left off. The caller must know
/// that the tokenizer has the media token ids of `config.json` and that its files change
/// neither the processor settings nor the expanded prompt. [`spec_from_model_dir`] checks this.
pub fn glm5_next_pixel_spec(
    config_json: &str,
    processor_config_json: &str,
) -> Result<Glm5NextImageSpec> {
    let ProcessorSpec::Glm5Next(planner) =
        spec_from_hf_configs(config_json, processor_config_json)?
    else {
        return Err(MmError::unsupported(
            "glm5_next_pixel_spec needs a glm5_next checkpoint",
        ));
    };
    let parse = |json: &str| {
        serde_json::from_str::<Value>(json)
            .map_err(|error| MmError::invalid_input_with_source("invalid config JSON", error))
    };
    let config = parse(config_json)?;
    let sources = ProcessorSources::from_document(parse(processor_config_json)?);
    glm5_next_pixels(planner, &config, &sources)
}

fn glm5_next_pixels(
    planner: Glm5NextSpec,
    config: &Value,
    sources: &ProcessorSources,
) -> Result<Glm5NextImageSpec> {
    let knobs = sources.image_knobs()?;
    for (knob, honored) in GLM5_NEXT_PIXEL_PINNED {
        if let Some(value) = knobs.get(*knob)
            && !honored(value)
        {
            return Err(MmError::unsupported(format!(
                "glm5_next pixel knob {knob} = {value} cannot be honored"
            )));
        }
    }
    if let Some(video) = &sources.video
        && planner.video.is_none()
    {
        resolve_glm5_next_video(&planner, video, config)?;
    }
    let (image_mean, image_std) = glm5_next_mean_std(knobs)?;
    let spec = Glm5NextImageSpec {
        planner,
        image_mean,
        image_std,
        resample: default_resampler(knobs),
    };
    Glm5NextImageProcessor::new(spec.clone())?;
    Ok(spec)
}

/// Reads only `config.json`; the other values are fixed defaults, so the
/// checkpoint's processor file plays no part. Parity reference: SGLang
/// a8f2d96a8f, `InklingMultimodalProcessor` and `InklingImageProcessor`.
fn resolve_inkling(config: &Value) -> Result<InklingSpec> {
    let vision = &config["vision_config"];
    if vision["decoder_dmodel"].is_null() {
        return Err(MmError::unsupported(
            "inkling_mm_model: vision_config.decoder_dmodel is unset, so the checkpoint takes no images",
        ));
    }
    // `InklingVisionConfig`'s default when config.json has no patch size.
    let patch_size = match vision.get("patch_size") {
        None => 16,
        Some(value) => (value.as_u64())
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| {
                MmError::invalid_input("inkling_mm_model: vision_config.patch_size is not a u32")
            })?,
    };
    // The renderer's placeholder, a negative id that no tokenizer gives.
    // Parity reference: SGLang's `IMAGE_TOKEN_ID`.
    let image_token_id = match &config["image_token_id"] {
        Value::Null => -101,
        value => (value.as_i64())
            .and_then(|n| i32::try_from(n).ok())
            .ok_or_else(|| {
                MmError::invalid_input("inkling_mm_model: image_token_id is not an i32")
            })?,
    };
    let spec = InklingSpec {
        image_token_id,
        patch_size,
        rescale_image_frac: Some(2.0),
        rescale_image_max_upscaled_long_edge: Some(2048),
        // OpenAI CLIP's, which SGLang names `IMAGE_MEAN` and `IMAGE_STD`.
        image_mean: [0.481_454_66, 0.457_827_5, 0.408_210_73],
        image_std: [0.268_629_54, 0.261_302_6, 0.275_777_1],
        exif_transpose: false,
    };
    InklingProcessor::new(spec.clone())?;
    Ok(spec)
}

/// The keys of each Inkling 2 file that resolution models: those of both
/// checkpoints and those that transformers reads for the image path.
const INKLING2_TOKENIZER_KEYS: &[&str] = &[
    "added_tokens_decoder",
    "clean_up_tokenization_spaces",
    "eos_token",
    "extra_special_tokens",
    "fix_mistral_regex",
    "model_max_length",
    "pad_token",
    "response_template",
    "tokenizer_class",
    "additional_special_tokens",
    "auto_map",
    "do_resize",
    "image_token",
    "max_length",
    "model_specific_special_tokens",
    "padding",
    "processor_class",
    "size",
    "split_special_tokens",
    "truncation",
];
const INKLING2_LEGACY_KEYS: &[&str] = &[
    "additional_special_tokens",
    "eos_token",
    "pad_token",
    "do_resize",
    "extra_special_tokens",
    "image_token",
    "size",
    "split_special_tokens",
];
/// The `tokenizer.json` keys and components of both checkpoints.
const INKLING2_TOKENIZER_JSON_KEYS: &[&str] = &[
    "added_tokens",
    "decoder",
    "model",
    "normalizer",
    "padding",
    "post_processor",
    "pre_tokenizer",
    "truncation",
    "version",
];
const INKLING2_PRE_TOKENIZER: &str = r#"{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]}"#;
const INKLING2_DECODER: &str =
    r#"{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true}"#;
const INKLING2_POST_PROCESSOR: &str =
    r#"{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true}"#;
const INKLING2_PROCESSOR_KEYS: &[&str] = &[
    "image_processor",
    "image_token",
    "processor_class",
    "auto_map",
];
const INKLING2_IMAGE_KEYS: &[&str] = &[
    "do_convert_rgb",
    "do_normalize",
    "do_rescale",
    "image_mean",
    "image_processor_type",
    "image_std",
    "rescale_factor",
    "size",
    "auto_map",
    "do_resize",
    "image_token",
    "processor_class",
];

/// What transformers' `Inkling2Processor` runs with: the grid of the image
/// processor's `size`, and the `tokenizer.json` id of the image token. The
/// tokenizer's own `image_token` names that token, else `processor_config.json`
/// does, else it is `<|unused_200054|>`. `config.json` gives only `model_type`.
/// The id of `<|content_image|>` is the one that vLLM's renderer writes.
fn resolve_inkling2(
    dir: &ModelDir,
    config: &Value,
    sources: &ProcessorSources,
    tokenizer: &str,
) -> Result<Inkling2Spec> {
    let image = sources.image_knobs()?;
    let tokenizer_config = read_optional_json(dir, "tokenizer_config.json")?;
    // Without `added_tokens_decoder`, `from_pretrained` also merges special_tokens_map.json,
    // whose keys win over tokenizer_config.json.
    let legacy = match (tokenizer_config.as_ref()).and_then(|doc| doc.get("added_tokens_decoder")) {
        None => read_optional_json(dir, "special_tokens_map.json")?,
        Some(_) => None,
    };
    // On that path transformers also reads added_tokens.json, which neither checkpoint has.
    if (tokenizer_config.as_ref())
        .and_then(|doc| doc.get("added_tokens_decoder"))
        .is_none()
        && dir.join("added_tokens.json").is_file()
    {
        return Err(MmError::unsupported(
            "inkling2: added_tokens.json cannot be honored",
        ));
    }
    refuse_versioned_config(config, "inkling2")?;
    // transformers reads each tokenizer file that it loads as an object.
    for (file, doc) in [
        ("tokenizer_config.json", &tokenizer_config),
        ("special_tokens_map.json", &legacy),
    ] {
        if doc.as_ref().is_some_and(|doc| !doc.is_object()) {
            return Err(MmError::invalid_input(format!(
                "inkling2: {file} is not an object"
            )));
        }
    }
    let (tokenizer_config, legacy) = (
        tokenizer_config.unwrap_or_default(),
        legacy.unwrap_or_default(),
    );
    // transformers reads a present `added_tokens_decoder` as an object and fails on another type.
    if (tokenizer_config.get("added_tokens_decoder")).is_some_and(|decoder| !decoder.is_object()) {
        return Err(MmError::invalid_input(
            "inkling2: added_tokens_decoder is not an object",
        ));
    }
    let tokenizer_key = |key: &str| legacy.get(key).or_else(|| tokenizer_config.get(key));
    // `from_pretrained` builds an AddedToken from a string or from an object with a string
    // content and boolean flags; tokenizer_config.json must also tag the object.
    let added_token = |value: &Value, tagged: bool| {
        value.is_string()
            || (value["content"].is_string()
                && (!tagged || value["__type"] == "AddedToken")
                && ["special", "single_word", "lstrip", "rstrip", "normalized"]
                    .iter()
                    .all(|flag| value.get(flag).is_none_or(Value::is_boolean)))
    };
    let additional = tokenizer_config.get("additional_special_tokens").is_some();
    let loads = |key: &str, value: &Value, tagged: bool| match key {
        "added_tokens_decoder" => (value.as_object().into_iter().flatten())
            .all(|(_, token)| token.is_object() && added_token(token, false)),
        "eos_token" | "pad_token" => value.is_null() || added_token(value, tagged),
        // tokenizer_config.json passes another `image_token` on as a plain argument.
        "image_token" => {
            !value.is_object()
                || (tagged && value["__type"] != "AddedToken")
                || added_token(value, tagged)
        }
        "additional_special_tokens" | "extra_special_tokens" => match value {
            Value::Null => true,
            // The merge builds only the objects of an `extra_special_tokens` list.
            Value::Array(tokens) => (tokens.iter())
                .all(|token| added_token(token, tagged || key == "additional_special_tokens")),
            Value::Object(tokens) => {
                (tagged || key == "extra_special_tokens")
                    && tokens.values().all(|token| added_token(token, true))
            }
            // An empty `extra_special_tokens` gives way to `additional_special_tokens` of its file.
            value => {
                tagged
                    && key == "extra_special_tokens"
                    && additional
                    && (*value == false || *value == "" || value.as_f64() == Some(0.0))
            }
        },
        "model_max_length" => value.is_null() || value.is_number(),
        _ => true,
    };
    // transformers takes the deprecated `additional_special_tokens` when `extra_special_tokens`
    // is empty.
    let empty = match &tokenizer_config["extra_special_tokens"] {
        Value::Null | Value::Bool(false) => true,
        Value::Number(number) => number.as_f64() == Some(0.0),
        Value::String(text) => text.is_empty(),
        Value::Array(list) => list.is_empty(),
        Value::Object(map) => map.is_empty(),
        Value::Bool(true) => false,
    };
    // `from_pretrained` moves the deprecated list of tokenizer_config.json to
    // `extra_special_tokens` when that is empty. After the merge, `__init__` moves the
    // remaining list only when no `extra_special_tokens` remains; a dict does not remain.
    let early = empty && additional;
    let remains = match legacy.get("extra_special_tokens") {
        Some(extra) => !extra.is_object(),
        None => (tokenizer_config.get(match early {
            true => "additional_special_tokens",
            false => "extra_special_tokens",
        }))
        .is_some_and(|extra| !extra.is_object()),
    };
    // `convert_added_tokens` builds each tagged object that stays in the kwargs, and the
    // merge builds each object value of special_tokens_map.json but `extra_special_tokens`.
    let builds = |value: &Value| {
        let mut stack = vec![value];
        while let Some(value) = stack.pop() {
            match value {
                Value::Object(_) if value["__type"] == "AddedToken" => {
                    if !added_token(value, true) {
                        return false;
                    }
                }
                Value::Object(map) => stack.extend(map.values()),
                Value::Array(items) => stack.extend(items),
                _ => {}
            }
        }
        true
    };
    let stays = (tokenizer_config.as_object().into_iter().flatten())
        .filter(|(key, _)| legacy.get(key.as_str()).is_none())
        .map(|(key, value)| ("tokenizer_config.json", key, value, builds(value)))
        .chain(
            (legacy.as_object().into_iter().flatten()).map(|(key, value)| {
                let built = match value.is_object() && key != "extra_special_tokens" {
                    true => added_token(value, false),
                    false => builds(value),
                };
                ("special_tokens_map.json", key, value, built)
            }),
        );
    for (file, key, _, built) in stays {
        if !built {
            return Err(MmError::invalid_input(format!(
                "inkling2: {key} in {file} is not a type that transformers loads"
            )));
        }
    }
    // A key of special_tokens_map.json replaces the one of tokenizer_config.json. The merge
    // appends to a truthy `extra_special_tokens` with `list()`.
    let winners = (tokenizer_config.as_object().into_iter().flatten())
        .filter(|(key, _)| match key.as_str() {
            "additional_special_tokens" => match early {
                true => (legacy.get("extra_special_tokens")).is_none_or(Value::is_array),
                false => !remains && legacy.get(key.as_str()).is_none(),
            },
            "extra_special_tokens" => {
                (legacy.get(key.as_str())).is_none_or(|extra| extra.is_array() && !empty)
            }
            key => legacy.get(key).is_none(),
        })
        .map(|(key, value)| ("tokenizer_config.json", key, value, true))
        .chain(
            (legacy.as_object().into_iter().flatten())
                .filter(|(key, _)| *key != "additional_special_tokens" || !remains)
                .map(|(key, value)| ("special_tokens_map.json", key, value, false)),
        );
    for (file, key, value, tagged) in winners {
        if !loads(key, value, tagged) {
            return Err(MmError::invalid_input(format!(
                "inkling2: {key} in {file} is not a type that transformers loads"
            )));
        }
    }
    let processor = Value::Object(sources.processor.clone());
    // A key that resolution does not model can change the prompt tokens.
    for (file, keys, known) in [
        (
            "tokenizer_config.json",
            tokenizer_config.as_object(),
            INKLING2_TOKENIZER_KEYS,
        ),
        (
            "special_tokens_map.json",
            legacy.as_object(),
            INKLING2_LEGACY_KEYS,
        ),
        (
            "processor_config.json",
            processor.as_object(),
            INKLING2_PROCESSOR_KEYS,
        ),
        ("the image settings", Some(image), INKLING2_IMAGE_KEYS),
    ] {
        if let Some(key) =
            (keys.into_iter().flat_map(Map::keys)).find(|key| !known.contains(&key.as_str()))
        {
            return Err(MmError::unsupported(format!(
                "inkling2: {key} in {file} cannot be honored"
            )));
        }
    }
    // `ProcessorMixin` passes these defaults to the call after the expansion; a `max_length`
    // alone turns truncation on, and a `null` padding fails.
    for key in ["truncation", "padding", "max_length"] {
        let inert = match (key, tokenizer_key(key)) {
            (_, None) => true,
            ("truncation", Some(value)) => {
                value.is_null() || *value == false || *value == "do_not_truncate"
            }
            ("padding", Some(value)) => *value == false || *value == "do_not_pad",
            (_, Some(value)) => value.is_null(),
        };
        if !inert {
            return Err(MmError::unsupported(format!(
                "inkling2: tokenizer {key} cannot be honored"
            )));
        }
    }
    // A tokenizer class can install its own post-processor and special tokens. AutoTokenizer
    // reads the class of config.json only when tokenizer_config.json has none.
    let class = (tokenizer_config.get("tokenizer_class")).or_else(|| config.get("tokenizer_class"));
    if let Some(class) = class.filter(|class| {
        !matches!(
            class.as_str(),
            Some("PreTrainedTokenizerFast" | "TokenizersBackend")
        )
    }) {
        return Err(MmError::unsupported(format!(
            "inkling2: tokenizer_class {class} cannot be honored"
        )));
    }
    let extra = match empty {
        true => &tokenizer_config["additional_special_tokens"],
        false => &tokenizer_config["extra_special_tokens"],
    };
    let replaced = extra.as_object().is_some_and(|extra| !extra.is_empty())
        || (tokenizer_config.as_object().into_iter().flatten()).any(|(key, value)| {
            key.ends_with("_token")
                && value.is_string()
                && ![
                    "bos_token",
                    "eos_token",
                    "unk_token",
                    "sep_token",
                    "pad_token",
                    "cls_token",
                    "mask_token",
                ]
                .contains(&key.as_str())
        });
    let specific = &tokenizer_config["model_specific_special_tokens"];
    if !replaced
        && !specific.is_null()
        && !(specific.as_object())
            .is_some_and(|tokens| tokens.values().all(|token| added_token(token, true)))
    {
        return Err(MmError::invalid_input(
            "inkling2: model_specific_special_tokens is not a type that transformers loads",
        ));
    }
    // A named token becomes a tokenizer attribute. `ProcessorMixin` takes it over an init
    // key of that name, and ignores it without one.
    let kwargs = ["truncation", "padding", "max_length", "size", "do_resize"];
    if [
        extra,
        if replaced {
            &Value::Null
        } else {
            &tokenizer_config["model_specific_special_tokens"]
        },
        &legacy["extra_special_tokens"],
    ]
    .iter()
    .any(|map| (kwargs.iter()).any(|key| map.get(key).is_some() && tokenizer_key(key).is_some()))
    {
        return Err(MmError::unsupported(
            "inkling2: a special token named like a processor argument cannot be honored",
        ));
    }
    // `from_pretrained` turns an object of that file into an AddedToken.
    if legacy.get("size").is_some_and(Value::is_object) {
        return Err(MmError::invalid_input(
            "inkling2: size in special_tokens_map.json is an AddedToken",
        ));
    }
    let image_settings = sources.image.as_ref().unwrap_or(&Value::Null);
    let video_settings = sources.video.as_ref().unwrap_or(&Value::Null);
    // AutoProcessor reads the image settings only from preprocessor_config.json, the video
    // settings only without it, and each later file only while no earlier one names a class.
    let image_file = dir.join("preprocessor_config.json").is_file();
    let video_file = !image_file && dir.join("video_preprocessor_config.json").is_file();
    let settings = match (image_file, video_file) {
        (true, _) => image_settings,
        (_, true) => video_settings,
        _ => &Value::Null,
    };
    let unnamed = |docs: &[&Value]| docs.iter().all(|doc| doc["processor_class"].is_null());
    let consulted = |earlier: &[&Value]| unnamed(earlier).then_some("AutoProcessor");
    if video_file
        && unnamed(&[&processor])
        && !read_optional_json(dir, "video_preprocessor_config.json")?
            .is_some_and(|doc| doc.is_object())
    {
        return Err(MmError::invalid_input(
            "inkling2: video_preprocessor_config.json is not an object",
        ));
    }
    // The class keys that each loader reads from each file. Inkling2Processor loads no video
    // processor, and the model factory of the worker reads `AutoModelForImageTextToText`.
    let docs: [(&Value, Vec<&str>); 5] = [
        (&processor, vec!["AutoProcessor"]),
        (
            image_settings,
            (["AutoImageProcessor"].into_iter())
                .chain(consulted(&[&processor]).filter(|_| image_file))
                .collect(),
        ),
        (
            video_settings,
            (consulted(&[&processor]).filter(|_| video_file).into_iter()).collect(),
        ),
        (
            &tokenizer_config,
            (["AutoTokenizer"].into_iter())
                .chain(consulted(&[&processor, settings]))
                .collect(),
        ),
        (
            config,
            (["AutoConfig", "AutoModelForImageTextToText"].into_iter())
                .chain(consulted(&[&processor, settings, &tokenizer_config]))
                .collect(),
        ),
    ];
    // A caller that trusts remote code runs the `auto_map` classes instead. The loaders test
    // whether a list or a string holds their class key, and fail when it does. AutoTokenizer
    // fails on a list without a first class, and AutoConfig on a null class. The last file
    // that AutoProcessor reads with the key gives its class.
    let mut processor_class = &Value::Null;
    let mut refused = false;
    for (doc, keys) in &docs {
        let tokenizer = std::ptr::eq(*doc, &tokenizer_config);
        refused |= match doc.get("auto_map") {
            None => false,
            Some(Value::Object(map)) => {
                if let Some(class) =
                    (map.get("AutoProcessor")).filter(|_| keys.contains(&"AutoProcessor"))
                {
                    processor_class = class;
                }
                // AutoConfig and the model factory also fail on a null class.
                (map.iter()).any(|(key, class)| {
                    key != "AutoProcessor"
                        && keys.contains(&key.as_str())
                        && (!class.is_null()
                            || key == "AutoConfig"
                            || key == "AutoModelForImageTextToText")
                })
            }
            Some(Value::Array(names)) => {
                tokenizer || keys.iter().any(|key| names.iter().any(|name| name == key))
            }
            Some(Value::String(names)) => tokenizer || keys.iter().any(|key| names.contains(key)),
            Some(_) => !keys.is_empty(),
        };
    }
    if refused || !processor_class.is_null() {
        return Err(MmError::unsupported(
            "inkling2: an auto_map class cannot be honored",
        ));
    }
    // Without a class, `AutoImageProcessor` takes one from `feature_extractor_type`,
    // `auto_map` or `config.json`.
    let class = image.get("image_processor_type").unwrap_or(&Value::Null);
    if !matches!(
        class.as_str(),
        Some("Inkling2ImageProcessor" | "Inkling2ImageProcessorFast")
    ) {
        return Err(MmError::unsupported(format!(
            "inkling2: image_processor_type {class} cannot be honored"
        )));
    }
    // AutoProcessor takes the first `processor_class`.
    if let Some(class) = ([&processor, settings, &tokenizer_config, config].iter())
        .map(|doc| &doc["processor_class"])
        .find(|class| !class.is_null())
        .filter(|class| **class != "Inkling2Processor")
    {
        return Err(MmError::unsupported(format!(
            "inkling2: processor_class {class} cannot be honored"
        )));
    }
    // `ProcessorMixin` passes a tokenizer key over the image processor key of that name.
    let image_kwarg = |key: &str| tokenizer_key(key).or_else(|| image.get(key));
    // The crate mirrors no resize; transformers refuses one without `resample`.
    if !matches!(
        image_kwarg("do_resize"),
        None | Some(Value::Null | Value::Bool(false))
    ) {
        return Err(MmError::unsupported(
            "inkling2: do_resize cannot be honored",
        ));
    }
    let positive = |value: &Value, name: &str| {
        (value.as_u64())
            .and_then(|n| u32::try_from(n).ok())
            .filter(|n| *n > 0)
            .ok_or_else(|| {
                MmError::invalid_input(format!("inkling2: {name} is not a positive u32"))
            })
    };
    let (patch_height, patch_width) = match image_kwarg("size") {
        // `Inkling2ImageProcessor.size`.
        None => (40, 40),
        Some(Value::Object(size)) if size.keys().all(|key| key == "height" || key == "width") => {
            let side = |key: &str| {
                positive(
                    size.get(key).unwrap_or(&Value::Null),
                    &format!("size.{key}"),
                )
            };
            (side("height")?, side("width")?)
        }
        Some(size) => {
            return Err(MmError::unsupported(format!(
                "inkling2: size {size} cannot be honored"
            )));
        }
    };
    // `Inkling2Config` builds each sub-config from an object or from null.
    if let Some(key) = ["text_config", "vision_config"]
        .into_iter()
        .find(|key| !(config[*key].is_object() || config[*key].is_null()))
    {
        return Err(MmError::invalid_input(format!(
            "inkling2: {key} is not an object or null"
        )));
    }
    // Weight loading picks the weight-name conversion of each sub-model by its `model_type`, and
    // hashes it. The other Inkling 2 text type converts the MXFP8 expert scales differently, and
    // the crate cannot see the weight format, so it takes only the text model's own type.
    let looped = config["model_type"] == "inkling2_loop";
    let text_type = match looped {
        true => "inkling2_loop_text",
        false => "inkling2_text",
    };
    if (config["text_config"].get("model_type")).is_some_and(|kind| kind != text_type) {
        return Err(MmError::unsupported(
            "inkling2: text_config.model_type cannot be honored",
        ));
    }
    if (config["vision_config"].get("model_type"))
        .is_some_and(|kind| kind.is_array() || kind.is_object())
    {
        return Err(MmError::unsupported(
            "inkling2: vision_config.model_type cannot be honored",
        ));
    }
    // Inkling 2 Loop builds its vision tower with `AutoModel.from_config`, which takes the class
    // that `vision_config.model_type` names and reads the `AutoModel` key of its `auto_map`
    // without remote code. `inkling2` always builds `Inkling2VisionModel`.
    let tower = &config["vision_config"];
    if looped
        && !((tower.get("model_type")).is_none_or(|kind| kind == "inkling2_vision")
            && (tower.get("auto_map")).is_none_or(|map| match map {
                Value::Object(map) => map.get("AutoModel").is_none_or(Value::is_string),
                Value::Array(names) => !names.iter().any(|name| name == "AutoModel"),
                Value::String(names) => !names.contains("AutoModel"),
                _ => false,
            }))
    {
        return Err(MmError::unsupported(
            "inkling2: the vision tower cannot be honored",
        ));
    }
    // `validate_architecture` requires the projection width to equal the text width. An absent
    // block takes the model default, and an `Inkling2VisionConfig` object defaults to 4608.
    let base = Value::from(match looped {
        true => 2304,
        false => 4608,
    });
    let text = (config["text_config"].get("hidden_size")).unwrap_or(&base);
    let fallback = match tower.is_object() {
        true => Value::from(4608),
        false => base.clone(),
    };
    let projection = tower.get("text_hidden_size").unwrap_or(&fallback);
    if positive(projection, "vision_config.text_hidden_size")?
        != positive(text, "text_config.hidden_size")?
    {
        return Err(MmError::invalid_input(format!(
            "inkling2: vision_config.text_hidden_size {projection} is not text_config.hidden_size {text}"
        )));
    }
    // `Inkling2VisionConfig` maps `native_patch_size` and `adapter_merge_size` onto
    // `patch_size` and `spatial_merge_size`, and the alias wins.
    let vision = &config["vision_config"];
    let knob = |alias: &str, name: &str, default: u32| {
        (vision.get(alias).or_else(|| vision.get(name))).map_or(Ok(default), |value| {
            positive(value, &format!("vision_config.{name}"))
        })
    };
    let cell = u64::from(knob("native_patch_size", "patch_size", 20)?)
        * u64::from(knob("adapter_merge_size", "spatial_merge_size", 2)?);
    // The vision tower packs only square cells of this side.
    if (u64::from(patch_height), u64::from(patch_width)) != (cell, cell) {
        return Err(MmError::invalid_input(format!(
            "inkling2: size {patch_height}x{patch_width} is not the {cell}x{cell} vision cell"
        )));
    }
    // `Inkling2VisionConfig.num_channels`; the image processor emits RGB.
    if vision
        .get("num_channels")
        .is_some_and(|channels| channels != 3)
    {
        return Err(MmError::invalid_input(
            "inkling2: vision_config.num_channels is not 3",
        ));
    }
    // The image processor reads these flags by Python truth, and an absent flag is on. It
    // caches the rescale and normalize arguments, so a list or an object there fails.
    let flag = |key: &str| match image_kwarg(key) {
        None => Some(true),
        Some(Value::Null) => Some(false),
        Some(Value::Bool(on)) => Some(*on),
        Some(Value::Number(number)) => Some(number.as_f64() != Some(0.0)),
        Some(Value::String(text)) => Some(!text.is_empty()),
        Some(_) => None,
    };
    // Without the conversion, an image with alpha keeps four channels.
    let [Some(rescale), Some(normalize), Some(true)] =
        ["do_rescale", "do_normalize", "do_convert_rgb"].map(flag)
    else {
        return Err(MmError::invalid_input(
            "inkling2: do_rescale, do_normalize or do_convert_rgb cannot be applied",
        ));
    };
    let zero = |value: &Value| *value == false || value.as_f64() == Some(0.0);
    let scalar = |value: &Value| !value.is_array() && !value.is_object();
    // A rescale multiplies by the factor, and with normalization it divides by it.
    let factor = match image_kwarg("rescale_factor") {
        None => true,
        Some(value @ (Value::Bool(_) | Value::Number(_))) => !(rescale && normalize && zero(value)),
        Some(Value::Null | Value::String(_)) => !rescale,
        Some(_) => false,
    };
    // Normalization takes one statistic or one per channel, and a zero deviation fails.
    let statistic = |key: &str, value: &Value| match normalize {
        true => {
            (value.is_number()
                || (value.as_array()).is_some_and(|list| {
                    [1, 3].contains(&list.len()) && list.iter().all(Value::is_number)
                }))
                && !(key == "image_std"
                    && (std::iter::once(value).chain(value.as_array().into_iter().flatten()))
                        .any(zero))
        }
        false => scalar(value) || (value.as_array()).is_some_and(|list| list.iter().all(scalar)),
    };
    if !factor
        || ["image_mean", "image_std"]
            .iter()
            .any(|key| image_kwarg(key).is_some_and(|value| !statistic(key, value)))
    {
        return Err(MmError::invalid_input(
            "inkling2: rescale_factor, image_mean or image_std cannot be applied",
        ));
    }
    // `Inkling2Processor` fails on a null marker.
    let null_marker = |doc: &Value| {
        doc.get("image_token").is_some_and(Value::is_null)
            || [
                "extra_special_tokens",
                "additional_special_tokens",
                "model_specific_special_tokens",
            ]
            .iter()
            .any(|map| doc[*map].get("image_token").is_some_and(Value::is_null))
    };
    if [&tokenizer_config, &legacy, &processor]
        .into_iter()
        .any(null_marker)
    {
        return Err(MmError::invalid_input("inkling2: image_token is null"));
    }
    // As `from_pretrained`: the `extra_special_tokens` object and the other string `*_token`
    // keys replace `model_specific_special_tokens`, which wins over AddedToken keys.
    let top = &tokenizer_config["image_token"];
    let named = [
        &legacy["extra_special_tokens"]["image_token"],
        &extra["image_token"],
        if top.is_string() { top } else { &Value::Null },
        if replaced {
            &Value::Null
        } else {
            &tokenizer_config["model_specific_special_tokens"]["image_token"]
        },
        // A legacy `image_token` replaces a tagged one before transformers converts it.
        if legacy.get("image_token").is_none() {
            top
        } else {
            &Value::Null
        },
    ]
    .into_iter()
    .find_map(|value| {
        (value.as_str())
            .or_else(|| (value["content"].as_str()).filter(|_| value["__type"] == "AddedToken"))
    })
    .or_else(|| {
        (legacy["image_token"].as_str()).or_else(|| legacy["image_token"]["content"].as_str())
    });
    let token = match (named, sources.processor.get("image_token")) {
        (Some(token), _) => token,
        (None, None) => "<|unused_200054|>",
        (None, Some(value)) => value
            .as_str()
            .ok_or_else(|| MmError::invalid_input("inkling2: image_token is not a string"))?,
    };
    // Another named token that is the marker puts image ids outside the images.
    let is_marker =
        |value: &Value| value.as_str().or_else(|| value["content"].as_str()) == Some(token);
    if ([&tokenizer_config, &legacy].into_iter())
        .flat_map(|doc| doc.as_object().into_iter().flatten())
        .any(|(key, value)| match value {
            Value::Object(map) if key.ends_with("special_tokens") => map
                .iter()
                .any(|(name, value)| name != "image_token" && is_marker(value)),
            value => key.ends_with("_token") && key != "image_token" && is_marker(value),
        })
    {
        return Err(MmError::unsupported(format!(
            "inkling2: a special token other than image_token is {token}"
        )));
    }
    let added: Inkling2Tokenizer = serde_json::from_str(tokenizer)
        .map_err(|error| MmError::invalid_input_with_source("invalid tokenizer.json", error))?;
    let image_token_id = (added.added_tokens.iter())
        .find(|row| row.content == token)
        .map(|row| row.id)
        .ok_or_else(|| {
            MmError::invalid_input(format!("tokenizer.json has no added token {token}"))
        })?;
    if added.truncation.is_some() || added.padding.is_some() {
        return Err(MmError::unsupported(
            "inkling2: truncation or padding in tokenizer.json cannot be honored",
        ));
    }
    // tokenizers fails on another component form, and a template post-processor adds tokens
    // to the prompt. Both checkpoints hold exactly these forms.
    let bpe = &added.model;
    let held = |value: &Option<Value>, json: &str| {
        value.as_ref().is_none_or(|value| {
            serde_json::from_str::<Value>(json).is_ok_and(|form| *value == form)
        })
    };
    if bpe.kind != Some(Value::from("BPE"))
        || [
            &bpe.dropout,
            &bpe.continuing_subword_prefix,
            &bpe.end_of_word_suffix,
        ]
        .iter()
        .any(|value| value.as_ref().is_some_and(|value| !value.is_null()))
        || bpe.fuse_unk.as_ref().is_some_and(|value| *value != false)
        || bpe
            .ignore_merges
            .as_ref()
            .is_some_and(|value| !value.is_boolean())
        || !held(&added.pre_tokenizer, INKLING2_PRE_TOKENIZER)
        || !held(&added.decoder, INKLING2_DECODER)
        || !held(&added.post_processor, INKLING2_POST_PROCESSOR)
        || added
            .version
            .as_ref()
            .is_some_and(|version| *version != "1.0")
        || !serde_json::from_str::<std::collections::BTreeMap<String, serde::de::IgnoredAny>>(
            tokenizer,
        )
        .is_ok_and(|doc| {
            doc.keys()
                .all(|key| INKLING2_TOKENIZER_JSON_KEYS.contains(&key.as_str()))
        })
    {
        return Err(MmError::unsupported(
            "inkling2: a tokenizer.json component cannot be honored",
        ));
    }
    // tokenizers fails on a row flag that is absent or not a boolean, and on a merge whose pieces or result
    // are outside the vocabulary.
    let merged = |merge: &Merge| {
        let (left, right) = match merge {
            Merge::Pair(left, right) => (left.as_str(), right.as_str()),
            Merge::Text(text) => match text.split_once(' ') {
                Some((left, right)) if !right.contains(' ') => (left, right),
                _ => return false,
            },
        };
        [left, right, format!("{left}{right}").as_str()]
            .iter()
            .all(|piece| bpe.vocab.contains_key(*piece))
    };
    if (added.added_tokens.iter()).any(|row| {
        [row.single_word, row.lstrip, row.rstrip].contains(&None)
            || [&row.special, &row.normalized]
                .iter()
                .any(|flag| !flag.as_ref().is_some_and(Value::is_boolean))
    }) || !bpe.merges.iter().all(merged)
    {
        return Err(MmError::invalid_input(
            "inkling2: tokenizer.json has a flag or a merge that tokenizers refuses",
        ));
    }
    let vocab = &added.model.vocab;
    let loaded = loaded_ids(
        vocab.len(),
        |content| vocab.get(content).copied(),
        added.added_tokens.iter().map(|row| row.content.as_str()),
    );
    let decoder = (tokenizer_config["added_tokens_decoder"]
        .as_object()
        .into_iter()
        .flatten())
    .map(|(id, token)| {
        (
            token["content"].as_str().unwrap_or_default(),
            id.parse::<i64>().ok(),
        )
    });
    if let Some((content, _)) = (added.added_tokens.iter())
        .map(|row| (row.content.as_str(), Some(i64::from(row.id))))
        .chain(decoder)
        .find(|(content, id)| id.is_none() || loaded.get(content).map(|id| i64::from(*id)) != *id)
    {
        return Err(MmError::invalid_input(format!(
            "inkling2: a declared id of {content} is not the id the tokenizer loads"
        )));
    }
    // A vocabulary piece or another added token with the marker's id, or an unknown character
    // that falls back to the marker, puts image ids outside the images.
    let model = &added.model;
    if (model.vocab.iter().map(|(piece, id)| (piece.as_str(), *id)))
        .chain(loaded.iter().map(|(content, id)| (*content, *id)))
        .any(|(piece, id)| i64::from(id) == i64::from(image_token_id) && piece != token)
        || model.unk_token.as_deref() == Some(token)
        || (model.byte_fallback && model.vocab.contains_key(token))
    {
        return Err(MmError::invalid_input(format!(
            "inkling2: text other than the marker can take the image token id {image_token_id}"
        )));
    }
    // transformers also adds each token that the tokenizer config names.
    let named_tokens = [&tokenizer_config, &legacy]
        .into_iter()
        .flat_map(|doc| doc.as_object().into_iter().flatten())
        .filter(|(key, _)| {
            key.ends_with("_token") || key.ends_with("_tokens") || *key == "added_tokens_decoder"
        })
        .flat_map(|(key, value)| match value {
            Value::Array(items) => items.iter().collect::<Vec<_>>(),
            Value::Object(map) if !key.ends_with("_token") => map.values().collect(),
            value => vec![value],
        })
        .filter_map(|value| {
            let content = value.as_str().or_else(|| value["content"].as_str())?;
            Some((
                content,
                ["single_word", "lstrip", "rstrip"]
                    .iter()
                    .any(|flag| value[*flag] == true),
            ))
        });
    let mut tokens = (added.added_tokens.iter())
        .map(|other| {
            (
                other.content.as_str(),
                [other.single_word, other.lstrip, other.rstrip].contains(&Some(true)),
            )
        })
        .chain(named_tokens);
    // transformers refuses a value other than a boolean, and `true` splits the marker copies.
    if !matches!(
        tokenizer_key("split_special_tokens"),
        None | Some(Value::Bool(false))
    ) {
        return Err(MmError::invalid_input(
            "inkling2: split_special_tokens is not false",
        ));
    }
    // The processor repeats the marker as text. A vocabulary entry, a word boundary or strip
    // flag, a normalizer, another token that holds it or `split_special_tokens` can merge
    // the copies.
    if added.normalizer.is_some()
        || tokens.any(|(content, flagged)| match content == token {
            true => flagged,
            false => content.contains(token),
        })
    {
        return Err(MmError::invalid_input(format!(
            "inkling2: the copies of {token} can merge into other tokens"
        )));
    }
    // The model finds the image positions by its own id.
    let model_id = match config.get("image_token_id") {
        // `Inkling2Config.image_token_id`.
        None => 200054,
        Some(id) => (id.as_i64())
            .and_then(|id| i32::try_from(id).ok())
            .ok_or_else(|| MmError::invalid_input("inkling2: image_token_id is not an i32"))?,
    };
    if image_token_id != model_id {
        return Err(MmError::invalid_input(format!(
            "inkling2: image token id {image_token_id} is not the image_token_id {model_id} of config.json"
        )));
    }
    // `text_config.vocab_size` sizes the input embeddings.
    let rows = (config["text_config"].get("vocab_size"))
        .map_or(Ok(201024), |rows| positive(rows, "text_config.vocab_size"))?;
    if u32::try_from(image_token_id)
        .ok()
        .is_none_or(|id| id >= rows)
    {
        return Err(MmError::invalid_input(format!(
            "inkling2: image token id {image_token_id} is not below text_config.vocab_size {rows}"
        )));
    }
    // vLLM's renderer takes the id from `get_vocab`, where an added token wins over the vocabulary.
    let content_image_id = (loaded.get("<|content_image|>"))
        .or_else(|| added.model.vocab.get("<|content_image|>"))
        .map(|id| {
            i32::try_from(*id)
                .map_err(|_| MmError::invalid_input("inkling2: <|content_image|> is not an i32 id"))
        })
        .transpose()?;
    Ok(Inkling2Spec {
        image_token_id,
        content_image_id,
        patch_height,
        patch_width,
        image_mean: None,
        image_std: None,
        bfloat16: false,
        temporal_patch_size: 1,
    })
}

/// `media_proc_cfg` knobs both Kimi image specs read. Each spec refuses
/// the values its pipeline does not mirror.
const KIMI_CONSUMED: &[&str] = &[
    "patch_size",
    "merge_kernel_size",
    "in_patch_limit",
    "patch_limit_on_one_side",
    "image_mean",
    "image_std",
    "fixed_output_tokens",
];

/// Knobs whose other values the checkpoint runs and the pipeline does not
/// mirror: a fixed token count, another config class.
const KIMI_PINNED: &[(&str, Predicate)] = &[
    ("fixed_output_tokens", Value::is_null),
    ("config_type", |v| {
        v.is_null()
            || v.as_str() == Some("media_proc.processors.moonvit.MoonViTMediaProcessorConfig")
    }),
];

/// The Kimi-K3 composite knobs [`KimiK3Spec`] also reads.
const KIMI_K3_BACKGROUND: &[&str] = &["transparent_bg_config", "transparent_bg_fill_stage"];

/// Kimi-K3 composite values the pipeline does not mirror: the composite
/// before the resize (also when the stage is absent), a plain background or
/// none, a chessboard field left to the checkpoint's default.
const KIMI_K3_PINNED: &[(&str, Predicate)] = &[
    ("transparent_bg_fill_stage", |v| {
        v.as_str() == Some("after_resize")
    }),
    ("transparent_bg_config", |v| {
        v["pattern"].as_str() == Some("chessboard")
            && [
                "square_size",
                "square_on_top_left",
                "white_value",
                "gray_value",
            ]
            .iter()
            .all(|field| !v[format!("chessboard_{field}")].is_null())
    }),
];

/// Video knobs the image processor never reads.
const KIMI_VIDEO: &[&str] = &[
    "in_patch_limit_each_frame",
    "in_patch_limit_video",
    "sample_fps",
    "max_num_frames_each_video",
    "temporal_merge_kernel_size",
    "timestamp_mode",
];

/// The spec JSON of a Kimi checkpoint whose processor files name
/// `{class}VisionProcessor` and `{class}Processor` in module `{family}_*`:
/// the consumed `media_proc_cfg` knobs plus the pad token id.
fn resolve_kimi(
    config: &Value,
    sources: &ProcessorSources,
    family: &str,
    class: &str,
    consumed: &[&str],
    pinned: &[(&str, Predicate)],
) -> Result<Value> {
    let (image_class, processor_class) = (
        format!("{class}VisionProcessor"),
        format!("{class}Processor"),
    );
    // Beside `body`, only the keys `save_pretrained` writes, with this
    // checkpoint's values; K2.5 recomputes its video-only num_frames_per_chunk.
    let only = |keys: &serde_json::Map<String, Value>, body: &str| {
        let other = keys.iter().find(|(name, value)| {
            !value.is_null()
                && match name.as_str() {
                    "auto_map" => false,
                    "num_frames_per_chunk" => family != "kimi_k25",
                    "image_processor_type" => value.as_str() != Some(&image_class),
                    "processor_class" => value.as_str() != Some(&processor_class),
                    name => name != body,
                }
        });
        other.map_or(Ok(()), |(name, _)| {
            Err(MmError::unsupported(format!(
                "{family} processor config key {name} cannot be honored"
            )))
        })
    };
    only(&sources.processor, "image_processor")?;
    let top = sources.image_knobs()?;
    only(top, "media_proc_cfg")?;
    let image_processor = &top.get("auto_map").unwrap_or(&Value::Null)["AutoImageProcessor"];
    if !image_processor.is_null()
        && image_processor.as_str() != Some(&format!("{family}_vision_processing.{image_class}"))
    {
        return Err(MmError::unsupported(format!(
            "{family} image processor {image_processor} cannot be honored"
        )));
    }
    let knobs = top
        .get("media_proc_cfg")
        .and_then(Value::as_object)
        .ok_or_else(|| {
            MmError::invalid_input(format!("{family} media_proc_cfg must be an object"))
        })?;
    for (name, honored) in KIMI_PINNED.iter().chain(pinned) {
        let value = knobs.get(*name).unwrap_or(&Value::Null);
        if !honored(value) {
            return Err(MmError::unsupported(format!(
                "{family} preprocessor knob {name} = {value} cannot be honored"
            )));
        }
    }
    // The checkpoint reads this key with no default.
    if !knobs.contains_key("fixed_output_tokens") {
        return Err(MmError::invalid_input(format!(
            "{family} media_proc_cfg is missing fixed_output_tokens"
        )));
    }
    let mut spec = serde_json::Map::new();
    for (name, value) in knobs {
        let name = name.as_str();
        if KIMI_CONSUMED.contains(&name) || consumed.contains(&name) {
            spec.insert(name.to_string(), value.clone());
        } else if !(KIMI_VIDEO.contains(&name) || value.is_null() || name == "config_type") {
            return Err(MmError::unsupported(format!(
                "unrecognized {family} preprocessor knob {name}"
            )));
        }
    }
    spec.insert(
        "image_token_id".to_string(),
        config["media_placeholder_token_id"].clone(),
    );
    Ok(Value::Object(spec))
}

fn resolve_kimi_k3(config: &Value, sources: &ProcessorSources) -> Result<KimiK3Spec> {
    let spec = resolve_kimi(
        config,
        sources,
        "kimi_k3",
        "KimiK3",
        KIMI_K3_BACKGROUND,
        KIMI_K3_PINNED,
    )?;
    let spec: KimiK3Spec = serde_json::from_value(spec).map_err(|error| {
        MmError::invalid_input_with_source("invalid kimi_k3 media_proc_cfg", error)
    })?;
    spec.validate()?;
    Ok(spec)
}

fn resolve_kimi_k25(config: &Value, sources: &ProcessorSources) -> Result<KimiK25Spec> {
    let spec = resolve_kimi(config, sources, "kimi_k25", "KimiK25", &[], &[])?;
    let spec: KimiK25Spec = serde_json::from_value(spec).map_err(|error| {
        MmError::invalid_input_with_source("invalid kimi_k25 media_proc_cfg", error)
    })?;
    spec.validate()?;
    Ok(spec)
}

/// The processor settings of a model directory. Each kind comes whole from
/// the first file that holds it, in the order transformers v5 loads them.
/// vLLM and SGLang load processors through transformers, so they read the
/// same files. Keys never merge across files, and a null entry counts as
/// missing.
#[derive(Debug, Clone, PartialEq)]
pub struct ProcessorSources {
    /// `processor_config.json` `image_processor`, else `preprocessor_config.json`.
    pub image: Option<Value>,
    /// `processor_config.json` `video_processor`, else
    /// `video_preprocessor_config.json`, else `preprocessor_config.json`.
    pub video: Option<Value>,
    /// `processor_config.json` as written: its top-level keys are the
    /// processor's own settings. Empty without the file, as transformers then
    /// passes none.
    pub processor: Map<String, Value>,
}

impl ProcessorSources {
    fn layered(
        processor: Map<String, Value>,
        video_file: Result<Option<Value>>,
        flat: Option<Value>,
    ) -> Self {
        let entry = |name: &str| processor.get(name).filter(|v| !v.is_null()).cloned();
        Self {
            image: entry("image_processor").or_else(|| flat.clone()),
            video: match (entry("video_processor"), video_file) {
                (Some(video), _) | (None, Ok(Some(video))) => Some(video),
                (None, Ok(None)) => flat,
                // An unreadable video file leaves video off; it must not fail images.
                (None, Err(_)) => None,
            },
            processor,
        }
    }

    fn image_knobs(&self) -> Result<&Map<String, Value>> {
        (self.image.as_ref().and_then(Value::as_object)).ok_or_else(|| {
            MmError::invalid_input(
                "no image processor object in preprocessor_config.json or processor_config.json",
            )
        })
    }

    /// One processor file, as [`spec_from_hf_configs`] takes it. A flat file
    /// gives the image settings only: alone, it cannot show whether a video
    /// file exists.
    fn from_document(document: Value) -> Self {
        let nested = |processor: &Map<String, Value>| {
            ["image_processor", "video_processor"]
                .iter()
                .any(|name| processor.get(*name).is_some_and(|v| !v.is_null()))
        };
        match document {
            Value::Object(processor) if nested(&processor) => {
                Self::layered(processor, Ok(None), None)
            }
            flat => Self {
                image: Some(flat),
                video: None,
                processor: Map::new(),
            },
        }
    }
}

pub fn processor_sources(dir: &std::path::Path) -> Result<ProcessorSources> {
    processor_sources_in(&ModelDir::new(dir, &BTreeMap::new()))
}

fn processor_sources_in(dir: &ModelDir) -> Result<ProcessorSources> {
    let processor = match read_optional_json(dir, "processor_config.json")? {
        None => Map::new(),
        Some(Value::Object(processor)) => processor,
        Some(_) => {
            return Err(MmError::invalid_input(
                "processor_config.json is not an object",
            ));
        }
    };
    let nested = |name: &str| processor.get(name).is_some_and(|value| !value.is_null());
    let video_file = if nested("video_processor") {
        Ok(None)
    } else {
        read_optional_json(dir, "video_preprocessor_config.json")
    };
    // transformers reads the flat file only for a modality with no nested entry or file of its own.
    let flat = if !nested("image_processor") {
        read_optional_json(dir, "preprocessor_config.json")?
    } else if !nested("video_processor") && matches!(video_file, Ok(None)) {
        read_optional_json(dir, "preprocessor_config.json").unwrap_or_default()
    } else {
        None
    };
    Ok(ProcessorSources::layered(processor, video_file, flat))
}

/// [`spec_from_hf_configs`] over a local model directory: `config.json` and
/// the [`processor_sources`] of `dir`. A Qwen3-VL, Qwen3.5, `qwen4_exp` or
/// `qwen4_moe` directory also resolves [`QwenVlSpec::video`]; a video config
/// the crate cannot honor leaves it `None`. `nemotron_h_omni`, `llama4`, `phi3_v`
/// and the Step3-VL family (`step3_vl`, `step3p7`, `step5_vl` and `step_robotics`)
/// also need `tokenizer.json`. `NemotronH_Nano_Omni_Reasoning_V3` also needs
/// `tokenizer.json`, and resolves to the strict request budget, the only profile that the
/// crate implements for it, with no video pruning. It reads only the image settings it
/// checks: the nested entry when `processor_config.json` parses and holds one, else
/// `preprocessor_config.json`, which may be absent. A `gemma4` or `gemma4_unified`
/// directory also reads `tokenizer_config.json`, where `AutoProcessor` looks
/// for the processor class after the processor files, and takes the image, start
/// and end ids from the tokenizer, as `Gemma4Processor` does. From one processor file,
/// [`spec_from_hf_configs`] checks the class in that file and `config.json`.
/// `muse_spark` reads `config.json`,
/// `tokenizer.json` and, for video, the `video_processor` entry of
/// `processor_config.json`, as SGLang's Muse processor does. An `inkling_mm_model`
/// directory needs only `config.json`, and so does a DeepSeek-V4 or V4.1
/// directory without a processor file. An `inkling2` or `inkling2_loop`
/// directory reads the processor files, `tokenizer_config.json` for the name of
/// the image token and `tokenizer.json` for its id. A `glm5_next` or `glm_loop` directory
/// gives the pixel spec of [`glm5_next_pixel_spec`] when its files allow one, else the
/// count-only planner. It has no video when `tokenizer_config.json` or `tokenizer.json`
/// can change the expanded prompt, for example with truncation or an added first token; the
/// loaders without a directory cannot check this. With
/// `Glm5NextVideoPrompt::Splice` in a [`MediaSettings`] spec patch, `tokenizer.json` can hold
/// other tokens, but none that joins a video token to other text. A `llava` or `llava_next` directory takes the
/// placeholder count from `config.json` and refuses a `processor_config.json`
/// field that disagrees. It also refuses the processor class that `AutoProcessor`
/// selects when that class belongs to another family, and so does a `glm5_next`,
/// `glm_loop` or `hy_v4_vl` directory. A `glm_loop` directory must name the class.
/// An HY4-VL directory (`hy_v4_vl`, `hy_v4_flash_vl`, or `hy_v4_flash` with a
/// `vision_config`) also needs `tokenizer.json`: the image token that
/// `HYV4VLProcessor` takes from the tokenizer must have the `config.json` id, which
/// [`spec_from_hf_configs`] takes as it is.
/// A directory without `config.json`, or with one that says `mistral_large4`,
/// resolves from `params.json` (`vision_encoder`) when it holds one. That spec
/// mirrors the HF `PixtralProcessor`, not an engine that runs mistral-common
/// (vLLM). Downloading from a hub stays the consumer's concern — hand this the
/// resolved local dir.
pub fn spec_from_model_dir(dir: &std::path::Path) -> Result<ProcessorSpec> {
    spec_from_files(&ModelDir::new(dir, &BTreeMap::new()))
}

fn spec_from_files(dir: &ModelDir) -> Result<ProcessorSpec> {
    let parsed = read_optional_json(dir, "config.json")?;
    if (parsed.as_ref()).is_none_or(|config| config["model_type"] == "mistral_large4")
        && let Some(params) = read_optional_json(dir, "params.json")?
        && params["vision_encoder"].is_object()
    {
        return resolve_pixtral(&params, parsed.as_ref(), &processor_sources_in(dir)?)
            .map(ProcessorSpec::Pixtral);
    }
    let config = parsed.ok_or_else(|| MmError::invalid_input("cannot read config.json"))?;
    let tokenizer = || {
        std::fs::read_to_string(dir.join("tokenizer.json")).map_err(|error| {
            MmError::invalid_input_with_source("cannot read tokenizer.json", error)
        })
    };
    match config["model_type"].as_str() {
        Some("muse_spark") => {
            let processor = read_optional_json(dir, "processor_config.json");
            resolve_muse_spark(&config, &processor, &tokenizer()?)
        }
        Some("inkling_mm_model") => resolve_inkling(&config).map(ProcessorSpec::Inkling),
        Some("inkling2" | "inkling2_loop") => {
            resolve_inkling2(dir, &config, &processor_sources_in(dir)?, &tokenizer()?)
                .map(ProcessorSpec::Inkling2)
        }
        Some("glm5_next" | "glm_loop") => {
            let sources = processor_sources_in(dir)?;
            check_auto_processor_class(dir, &config, &sources)?;
            let mut planner = resolve_glm5_next(&config, &sources)?;
            let tokenizer = read_optional_json(dir, "tokenizer.json")?;
            if !glm5_next_tokenizer_allows_video(dir, &config, tokenizer.as_ref())? {
                planner.video = None;
            }
            if let Some(tokenizer) = tokenizer {
                check_glm5_next_token_ids(tokenizer, &mut planner)?;
            }
            Ok(glm5_next_pixels(planner.clone(), &config, &sources).map_or(
                ProcessorSpec::Glm5Next(planner),
                ProcessorSpec::Glm5NextImage,
            ))
        }
        Some(NANO_OMNI) => {
            // The profile reads its geometry from config.json alone, so a processor
            // file that is not selected must not refuse the checkpoint.
            let nested = (read_optional_json(dir, "processor_config.json")
                .ok()
                .flatten())
            .and_then(|mut processor| processor.get_mut("image_processor").map(Value::take))
            .filter(|image| !image.is_null());
            let image = match nested {
                Some(image) => image,
                None => read_optional_json(dir, "preprocessor_config.json")?
                    .unwrap_or_else(|| json!({})),
            };
            let knobs = image.as_object().ok_or_else(|| {
                MmError::invalid_input(
                    "no image processor object in preprocessor_config.json or processor_config.json",
                )
            })?;
            resolve_nemotron_nano_omni(&config, knobs, &tokenizer()?).map(ProcessorSpec::NemotronVl)
        }
        Some("nemotron_h_omni") => {
            resolve_nemotron_vl(&config, &processor_sources_in(dir)?, &tokenizer()?)
                .map(ProcessorSpec::NemotronVl)
        }
        Some("llama4") => {
            let tokenizer: Value = serde_json::from_str(&tokenizer()?).map_err(|error| {
                MmError::invalid_input_with_source("invalid tokenizer.json", error)
            })?;
            resolve_llama4(&config, &processor_sources_in(dir)?, &tokenizer)
                .map(ProcessorSpec::Llama4)
        }
        Some("minimax_m3_vl") => {
            let tokenizer_config =
                read_optional_json(dir, "tokenizer_config.json")?.unwrap_or_default();
            // Without `added_tokens_decoder`, `from_pretrained` also reads special_tokens_map.json.
            let legacy = match tokenizer_config.get("added_tokens_decoder") {
                None => read_optional_json(dir, "special_tokens_map.json")?.unwrap_or_default(),
                Some(_) => Value::Null,
            };
            // Its keys other than the named special tokens, such as add_bos_token, can add, cut
            // or move tokens.
            if let Some(key) = (legacy.as_object().into_iter())
                .flat_map(|keys| keys.keys())
                .find(|key| !MINIMAX_M3_LEGACY_KEYS.contains(&key.as_str()))
            {
                return Err(MmError::unsupported(format!(
                    "minimax_m3_vl: special_tokens_map.json {key} cannot be honored"
                )));
            }
            let sources = processor_sources_in(dir)?;
            // Without a remote reference, transformers loads its own MiniMaxM3VLProcessor.
            let files = auto_processor_files(dir, &sources, Some(&tokenizer_config));
            let selectors = files.into_iter().chain([config.as_object()]);
            let (class, remote) = processor_class(selectors.map(Ok))?;
            let reference = remote.and_then(Value::as_str).unwrap_or_default();
            if !MINIMAX_M3_CODE.contains(&("AutoProcessor", reference)) {
                let selected = (remote.or(class))
                    .map_or_else(|| "of transformers".to_string(), Value::to_string);
                return Err(MmError::unsupported(format!(
                    "minimax_m3_vl: AutoProcessor {selected} cannot be honored"
                )));
            }
            resolve_minimax_m3(
                &config,
                &sources,
                &[tokenizer_config, legacy],
                &tokenizer()?,
            )
            .map(ProcessorSpec::MiniMaxM3)
        }
        Some("phi3_v") => {
            let tokenizer: Value = serde_json::from_str(&tokenizer()?).map_err(|error| {
                MmError::invalid_input_with_source("invalid tokenizer.json", error)
            })?;
            resolve_phi3_v(&processor_sources_in(dir)?, &tokenizer).map(ProcessorSpec::Phi3V)
        }
        Some(model_type) if STEP3_VL.contains(&model_type) => {
            let sources = match processor_sources_in(dir) {
                Ok(sources) => sources,
                // AutoProcessor reads no other file once processor_config.json names a class.
                Err(error) => match read_optional_json(dir, "processor_config.json")? {
                    Some(Value::Object(processor))
                        if processor_selector(&processor).0.is_some() =>
                    {
                        ProcessorSources {
                            processor,
                            image: None,
                            video: None,
                        }
                    }
                    _ => return Err(error),
                },
            };
            // Until a file names a class, AutoProcessor reads the image settings when
            // preprocessor_config.json exists, and the video settings when it does not.
            let settings = if processor_selector(&sources.processor).0.is_some() {
                None
            } else if dir.join("preprocessor_config.json").is_file() {
                sources.image.as_ref()
            } else if dir.join("video_preprocessor_config.json").is_file() {
                // AutoProcessor fails on the unreadable file that `sources` skips.
                if sources.video.is_none() {
                    read_optional_json(dir, "video_preprocessor_config.json")?;
                }
                sources.video.as_ref()
            } else {
                None
            };
            // AutoProcessor fails on a file it reads that is not a JSON object.
            fn object(value: &Value) -> Result<&Map<String, Value>> {
                value.as_object().ok_or_else(|| {
                    MmError::invalid_input("step3_vl: a processor file is not a JSON object")
                })
            }
            let settings = settings.map(object).transpose()?;
            let tokenizer_config = read_optional_json(dir, "tokenizer_config.json")?;
            let selectors = [
                Some(&sources.processor),
                settings,
                tokenizer_config.as_ref().map(object).transpose()?,
                config.as_object(),
            ];
            let mut added = NemotronTokenizer::<Value>::parse(&tokenizer()?)?;
            // transformers adds added_tokens_decoder, and its version may load a
            // fast_tokenizer_files entry in place of tokenizer.json, which the crate reads.
            if let Some(tokenizer_config) = &tokenizer_config {
                let companions = &tokenizer_config["fast_tokenizer_files"];
                if !companions.is_null()
                    && companions.as_array().is_none_or(|files| !files.is_empty())
                {
                    return Err(MmError::unsupported(format!(
                        "{model_type}: fast_tokenizer_files cannot be honored"
                    )));
                }
                let decoder = tokenizer_config["added_tokens_decoder"].as_object();
                added
                    .added_tokens
                    .extend(decoder.into_iter().flatten().filter_map(|(id, token)| {
                        let content = token["content"].as_str()?.to_owned();
                        Some(AddedToken {
                            id: id.parse().ok()?,
                            content,
                            single_word: token["single_word"].clone(),
                        })
                    }));
            }
            resolve_step3_vl(&config, selectors, added).map(ProcessorSpec::Step3Vl)
        }
        Some(model_type @ ("llava" | "llava_next")) => {
            let sources = processor_sources_in(dir)?;
            check_auto_processor_class(dir, &config, &sources)?;
            let processor_file = dir.join("processor_config.json").is_file();
            if model_type == "llava" {
                resolve_llava(&config, &sources, processor_file).map(ProcessorSpec::Llava)
            } else {
                resolve_llava_next(&config, &sources, processor_file).map(ProcessorSpec::LlavaNext)
            }
        }
        Some(_) if hy_v4_vl_model(&config) => {
            let sources = processor_sources_in(dir)?;
            check_auto_processor_class(dir, &config, &sources)?;
            let spec = resolve_hy_v4_vl(&config, &sources)?;
            let tokenizer_config =
                read_optional_json(dir, "tokenizer_config.json")?.unwrap_or_default();
            // transformers loads the versioned tokenizer that `fast_tokenizer_files` names.
            let versioned = &tokenizer_config["fast_tokenizer_files"];
            if !versioned.is_null() {
                return Err(MmError::unsupported(format!(
                    "hy_v4_vl: tokenizer_config.json fast_tokenizer_files {versioned} cannot be honored"
                )));
            }
            // transformers reads special_tokens_map.json only without an added_tokens_decoder.
            let (legacy, decoder) = match tokenizer_config.get("added_tokens_decoder") {
                None => (read_optional_json(dir, "special_tokens_map.json")?, None),
                Some(Value::Object(decoder)) => (None, Some(decoder)),
                Some(decoder) => {
                    return Err(MmError::unsupported(format!(
                        "hy_v4_vl: tokenizer_config.json added_tokens_decoder {decoder} cannot be honored"
                    )));
                }
            };
            // transformers reads a map of `additional_special_tokens` as named tokens.
            if let Some(tokens) = [Some(&tokenizer_config), legacy.as_ref()]
                .into_iter()
                .flatten()
                .map(|file| &file["additional_special_tokens"])
                .find(|tokens| tokens.is_object())
            {
                return Err(MmError::unsupported(format!(
                    "hy_v4_vl: additional_special_tokens {tokens} cannot be honored"
                )));
            }
            let tokenizer = NemotronTokenizer::<ModelVocab>::parse(&tokenizer()?)?;
            let loaded = tokenizer.loaded_ids();
            // vLLM's `HYV4VLProcessor` takes the token that the tokenizer names for each id,
            // else the id's own token, and refuses the id when the token maps elsewhere.
            for (key, _) in HY_V4_VL_TOKEN_IDS {
                let value = hy_v4_vl_token_id(&config, key);
                let Some(id) = value.as_i64().and_then(|id| i32::try_from(id).ok()) else {
                    return Err(MmError::unsupported(format!(
                        "hy_v4_vl: config.json {key} = {value} cannot be honored"
                    )));
                };
                let name = key.trim_end_matches("_id");
                let token = match hy_v4_vl_named_token(&tokenizer_config, legacy.as_ref(), name)? {
                    Some(token) => token,
                    None => (tokenizer.added_tokens.iter())
                        .find(|token| token.id == id)
                        .map(|token| token.content.clone())
                        .ok_or_else(|| {
                            MmError::unsupported(format!(
                                "hy_v4_vl: config.json {key} = {id} without a tokenizer.json added token cannot be honored"
                            ))
                        })?,
                };
                // transformers adds a token that tokenizer.json lacks, and keeps one entry of a
                // repeated id or token.
                let added = &tokenizer.added_tokens;
                let mut same = added.iter().filter(|added| added.content == token);
                let mapped = match (same.next(), same.next()) {
                    (Some(one), None)
                        if added.iter().filter(|other| other.id == one.id).count() == 1 =>
                    {
                        one.id
                    }
                    _ => {
                        return Err(MmError::unsupported(format!(
                            "hy_v4_vl: tokenizer.json added_tokens give {name} {token} no single id, which cannot be honored"
                        )));
                    }
                };
                // transformers takes the ids of `added_tokens_decoder` over those of tokenizer.json.
                if decoder.is_some_and(|decoder| {
                    (decoder.iter()).any(|(at, entry)| {
                        (entry["content"] == token.as_str()) != (*at == mapped.to_string())
                    })
                }) {
                    return Err(MmError::unsupported(format!(
                        "hy_v4_vl: tokenizer_config.json added_tokens_decoder gives {token} another id than tokenizer.json, which cannot be honored"
                    )));
                }
                if let Some(encoded) = loaded.get(token.as_str())
                    && i64::from(*encoded) != i64::from(mapped)
                {
                    return Err(MmError::unsupported(format!(
                        "hy_v4_vl: tokenizer.json maps {token} to {mapped} in added_tokens but tokenizers loads it as {encoded}, which cannot be honored"
                    )));
                }
                if mapped != id {
                    return Err(MmError::invalid_input(format!(
                        "hy_v4_vl: config.json {key} = {id} but tokenizer.json maps {name} {token} to {mapped}"
                    )));
                }
            }
            Ok(ProcessorSpec::HyV4Vl(spec))
        }
        Some("gemma4" | "gemma4_unified") => {
            let sources = processor_sources_in(dir)?;
            // Gemma4Processor also loads its video processor, so an unreadable video file fails it.
            if sources.video.is_none() {
                read_optional_json(dir, "video_preprocessor_config.json")?;
            }
            // AutoProcessor reads the image settings only when preprocessor_config.json
            // exists, and the video settings only when it does not.
            let settings = if dir.join("preprocessor_config.json").exists() {
                sources.image.as_ref()
            } else if dir.join("video_preprocessor_config.json").exists() {
                sources.video.as_ref()
            } else {
                None
            };
            let tokenizer_config = read_optional_json(dir, "tokenizer_config.json")?;
            let selectors = [
                Some(&sources.processor),
                settings.and_then(Value::as_object),
                tokenizer_config.as_ref().and_then(Value::as_object),
            ];
            // Gemma4Processor takes its tokens from the tokenizer, not from config.json.
            let added = NemotronTokenizer::<ModelVocab>::parse(&tokenizer()?)?;
            let vocab = &added.model.vocab;
            let token_id = |content: &str| match vocab[content].as_i64() {
                Some(id) => i32::try_from(id).map_err(|_| {
                    MmError::invalid_input(format!("gemma4: tokenizer.json maps {content} to {id}"))
                }),
                None => added.token_id(content),
            };
            // A named extra_special_tokens entry replaces the top-level marker, and
            // either may be an AddedToken.
            fn marker(value: &Value) -> Option<&str> {
                value.as_str().or_else(|| value["content"].as_str())
            }
            let token = |key: &str| {
                let content = (tokenizer_config.as_ref())
                    .and_then(|document| {
                        marker(&document["extra_special_tokens"][key])
                            .or_else(|| marker(&document[key]))
                    })
                    .ok_or_else(|| {
                        MmError::invalid_input(format!(
                            "gemma4: tokenizer_config.json has no {key}"
                        ))
                    })?;
                token_id(content)
            };
            let mut config = config.clone();
            let mut wrappers_agree = true;
            for (field, key, default) in [
                ("image_token_id", "image_token", 258_880),
                ("boi_token_id", "boi_token", 255_999),
                ("eoi_token_id", "eoi_token", 258_882),
            ] {
                let id = json!(token(key)?);
                // The model reads config.json's ids, which Gemma4Config defaults when absent:
                // image slots by image_token_id, and vLLM's frame wrappers by boi and eoi.
                let model_id = config.get(field).cloned().unwrap_or_else(|| json!(default));
                if field == "image_token_id" && !model_id.is_null() && model_id != id {
                    return Err(MmError::invalid_input(format!(
                        "gemma4: the model's image_token_id {model_id} is not the tokenizer's image_token {id}"
                    )));
                }
                wrappers_agree &= field == "image_token_id" || model_id == id;
                config[field] = id;
            }
            // transformers may load a fast_tokenizer_files entry in place of tokenizer.json,
            // which can move the ids that each frame takes.
            let versioned = (tokenizer_config.as_ref())
                .map(|document| &document["fast_tokenizer_files"])
                .is_some_and(|files| {
                    !files.is_null() && files.as_array().is_none_or(|files| !files.is_empty())
                });
            // Loaders number a token that the vocabulary lacks in different orders, transformers
            // reads added_tokens_decoder first, and a `single_word` marker next to a word is text.
            let whole = |single_word: Vec<&Value>| {
                !single_word.is_empty() && single_word.iter().all(|flag| **flag != true)
            };
            let rows = (added.added_tokens.iter())
                .filter(|token| token.content == "<|video|>")
                .map(|token| &token.single_word);
            let added_everywhere = whole(rows.collect())
                && (tokenizer_config.as_ref())
                    .and_then(|document| document.get("added_tokens_decoder"))
                    .is_none_or(|decoder| {
                        let rows = (decoder.as_object().into_iter())
                            .flat_map(Map::values)
                            .filter(|token| marker(token) == Some("<|video|>"))
                            .map(|token| &token["single_word"]);
                        whole(rows.collect())
                    });
            if !wrappers_agree
                || versioned
                || !added_everywhere
                || vocab["<|video|>"] != config["video_token_id"]
            {
                config["video_token_id"] = Value::Null;
            }
            resolve_gemma4(&config, &sources, &selectors).map(ProcessorSpec::Gemma4)
        }
        _ => spec_from_sources(&config, &processor_sources_in(dir)?),
    }
}

const CONSUMED: &[&str] = &[
    "patch_size",
    "merge_size",
    "temporal_patch_size",
    "min_pixels",
    "max_pixels",
    "size",
    "image_mean",
    "image_std",
];

/// Knobs whose value must hold for the Rust arithmetic to match HF's: the
/// stages this pipeline hardcodes stay enabled, the ones it omits stay
/// disabled, and PIL BICUBIC (3) is the only mirrored kernel.
type Predicate = fn(&Value) -> bool;
const PINNED: &[(&str, Predicate)] = &[
    ("do_resize", |v| v.as_bool() == Some(true)),
    ("do_rescale", |v| v.as_bool() == Some(true)),
    ("do_normalize", |v| v.as_bool() == Some(true)),
    ("do_convert_rgb", |v| v.as_bool() == Some(true)),
    // HF treats null as disabled for these optional stages.
    ("do_center_crop", |v| {
        v.is_null() || v.as_bool() == Some(false)
    }),
    ("do_pad", |v| v.is_null() || v.as_bool() == Some(false)),
    ("cap_pixels_per_frame", |v| {
        v.is_null() || v.as_bool() == Some(false)
    }),
    ("resample", |v| v.as_i64() == Some(3)),
    ("rescale_factor", |v| v.as_f64() == Some(1.0 / 255.0)),
    ("data_format", |v| v.as_str() == Some("channels_first")),
    ("input_data_format", |v| {
        v.is_null() || v.as_str() == Some("channels_first")
    }),
    ("image_processor_type", |v| {
        matches!(
            v.as_str(),
            Some("Qwen2VLImageProcessor" | "Qwen2VLImageProcessorFast")
        )
    }),
];

/// Knobs recognized but irrelevant to the output: batching, output
/// packaging, naming, or gated behind a [`PINNED`] flag that stays off.
const INERT: &[&str] = &[
    "crop_size",
    "default_to_square",
    "disable_grouping",
    "return_tensors",
    "processor_class",
];

/// `qwen4_moe` ships `Qwen4VLProcessor` as remote code: `Qwen3VLProcessor`'s expansion,
/// on prompt ids, while `timestamp_anchor` is unset. The video knob check refuses it set.
fn qwen4_remote_code(config: &Value, auto_map: &Value) -> bool {
    config["model_type"] == "qwen4_moe"
        && *auto_map == json!({"AutoProcessor": "processing_qwen4.Qwen4VLProcessor"})
}

fn check_qwen_knobs(
    config: &Value,
    file: &str,
    knobs: &Map<String, Value>,
    consumed: &[&str],
) -> Result<()> {
    for (knob, value) in knobs {
        let knob = knob.as_str();
        if consumed.contains(&knob)
            || INERT.contains(&knob)
            || knob == "auto_map" && qwen4_remote_code(config, value)
        {
            continue;
        }
        match PINNED.iter().find(|(name, _)| *name == knob) {
            Some((_, honored)) if honored(value) => {}
            Some(_) => {
                return Err(MmError::unsupported(format!(
                    "{file} knob {knob} = {value} cannot be honored bit-exactly"
                )));
            }
            None if value.is_null() => {}
            None => {
                return Err(MmError::unsupported(format!(
                    "unrecognized {file} knob {knob}"
                )));
            }
        }
    }
    Ok(())
}

fn resolve_qwen_vl(config: &Value, knobs: &Map<String, Value>) -> Result<QwenVlSpec> {
    let set = |knob: &str| knobs.get(knob).filter(|value| !value.is_null());
    check_qwen_knobs(config, "preprocessor", knobs, CONSUMED)?;

    let to_usize = |knob: &str, value: Option<&Value>| {
        let value = value.and_then(Value::as_u64).ok_or_else(|| {
            MmError::invalid_input(format!("preprocessor knob {knob} is missing"))
        })?;
        usize::try_from(value).map_err(|_| {
            MmError::invalid_input(format!(
                "preprocessor knob {knob} = {value} does not fit usize"
            ))
        })
    };
    let usize_knob = |knob: &str| to_usize(knob, set(knob));
    // Qwen2/2.5 carry the pixel bounds at the top level; Qwen3 as
    // `size.{shortest,longest}_edge` (pixel counts despite the names).
    let size = set("size")
        .map(|value| {
            let size = value.as_object().ok_or_else(|| {
                MmError::invalid_input("preprocessor knob size must be an object")
            })?;
            for key in size.keys() {
                if !matches!(key.as_str(), "shortest_edge" | "longest_edge") {
                    return Err(MmError::unsupported(format!(
                        "unrecognized preprocessor size key {key}"
                    )));
                }
            }
            Ok(size)
        })
        .transpose()?;
    let pixels = |knob: &str, edge: &str| {
        let value = set(knob)
            .or_else(|| size?.get(edge))
            .filter(|value| !value.is_null());
        to_usize(knob, value)
    };

    Ok(QwenVlSpec {
        image_token_id: config["image_token_id"]
            .as_i64()
            .and_then(|id| i32::try_from(id).ok())
            .ok_or_else(|| MmError::invalid_input("config.json is missing image_token_id"))?,
        patch_size: usize_knob("patch_size")?,
        merge_size: usize_knob("merge_size")?,
        temporal_patch_size: usize_knob("temporal_patch_size")?,
        min_pixels: pixels("min_pixels", "shortest_edge")?,
        max_pixels: pixels("max_pixels", "longest_edge")?,
        image_mean: rgb_knob("preprocessor", knobs, "image_mean")?,
        image_std: rgb_knob("preprocessor", knobs, "image_std")?,
        resample: default_resampler(knobs),
        vision_start_token_id: optional_token_id(config, "vision_start_token_id")?,
        vision_end_token_id: optional_token_id(config, "vision_end_token_id")?,
        video: None,
        exif_transpose: false,
    })
}

/// The `WhisperFeatureExtractor` knobs that Qwen3-Omni's
/// `preprocessor_config.json` holds beside the image ones.
const QWEN3_OMNI_AUDIO_KNOBS: &[&str] = &[
    "chunk_length",
    "dither",
    "feature_extractor_type",
    "feature_size",
    "hop_length",
    "n_fft",
    "n_samples",
    "nb_max_frames",
    "padding_side",
    "padding_value",
    "return_attention_mask",
    "sampling_rate",
];

/// The image half of `Qwen3OmniMoeProcessor`: Qwen2-VL's image processor,
/// with the token ids of `thinker_config`.
fn resolve_qwen3_omni(config: &Value, knobs: &Map<String, Value>) -> Result<QwenVlSpec> {
    let mut knobs = knobs.clone();
    knobs.retain(|knob, _| !QWEN3_OMNI_AUDIO_KNOBS.contains(&knob.as_str()));
    resolve_qwen_vl(&config["thinker_config"], &knobs)
}

fn rgb_knob(file: &str, knobs: &Map<String, Value>, knob: &str) -> Result<[f32; 3]> {
    (knobs.get(knob))
        .and_then(|value| serde_json::from_value::<[f32; 3]>(value.clone()).ok())
        .ok_or_else(|| MmError::invalid_input(format!("{file} knob {knob} must be 3 numbers")))
}

const QWEN_PROCESSORS: &[&str] = &[
    "Qwen2VLProcessor",
    "Qwen2_5_VLProcessor",
    "Qwen3VLProcessor",
    "Qwen3OmniMoeProcessor",
    "Qwen4VLProcessor",
];

/// Qwen model types whose processor is `Qwen3VLProcessor`, or for `qwen4_moe`
/// the checkpoint's `Qwen4VLProcessor`, video included.
/// Qwen2-VL and Qwen2.5-VL size video with another rule and serve images only.
const QWEN3_VIDEO_MODEL_TYPES: &[&str] = &[
    "qwen3_vl",
    "qwen3_vl_moe",
    "qwen3_5",
    "qwen3_5_moe",
    "qwen4_exp",
    "qwen4_moe",
];

/// Knobs [`resolve_qwen_video`] reads. `max_video_tokens` acts only with
/// `cap_pixels_per_frame`, which the video spec refuses.
const QWEN_VIDEO_CONSUMED: &[&str] = &[
    "video_processor_type",
    "patch_size",
    "merge_size",
    "temporal_patch_size",
    "size",
    "image_mean",
    "image_std",
    "max_video_tokens",
];

/// The frame sampling knobs `save_pretrained` writes, at the defaults of
/// transformers' `Qwen3VLVideoProcessor`.
const QWEN_VIDEO_SAMPLING: &[(&str, Predicate)] = &[
    ("do_sample_frames", |v| v.is_boolean() || v.is_null()),
    ("fps", |v| v.as_f64() == Some(QWEN3_VL_FRAMES.fps)),
    ("min_frames", |v| {
        v.as_u64() == Some(QWEN3_VL_FRAMES.min_frames)
    }),
    ("max_frames", |v| {
        v.as_u64() == Some(QWEN3_VL_FRAMES.max_frames)
    }),
    ("num_frames", Value::is_null),
    ("video_metadata", Value::is_null),
    ("return_metadata", |v| v.as_bool() == Some(false)),
];

/// The video half of `Qwen3VLProcessor`.
fn resolve_qwen_video(config: &Value, pre: &Value) -> Result<QwenVlVideoSpec> {
    let mut knobs = pre
        .as_object()
        .ok_or_else(|| MmError::invalid_input("video_preprocessor_config.json is not an object"))?
        .clone();
    for (knob, honored) in QWEN_VIDEO_SAMPLING {
        if let Some(value) = knobs.remove(*knob)
            && !honored(&value)
        {
            return Err(MmError::unsupported(format!(
                "video preprocessor knob {knob} = {value} cannot be honored: the host samples the frames"
            )));
        }
    }
    check_qwen_knobs(config, "video preprocessor", &knobs, QWEN_VIDEO_CONSUMED)?;
    if pre["video_processor_type"] != "Qwen3VLVideoProcessor" {
        return Err(MmError::unsupported(format!(
            "video processor {} is not Qwen3VLVideoProcessor",
            pre["video_processor_type"]
        )));
    }
    // The vision tower reshapes rows with its own sizes (HF's defaults are 16
    // and 2): a mismatch fails there or mixes patches.
    for (knob, default) in [("patch_size", 16), ("temporal_patch_size", 2)] {
        let tower = config["vision_config"][knob].as_u64().unwrap_or(default);
        if pre[knob].as_u64() != Some(tower) {
            return Err(MmError::invalid_input(format!(
                "video processor {knob} = {} disagrees with vision_config.{knob} = {tower}",
                pre[knob]
            )));
        }
    }
    let token_id = |field: &str| {
        config[field]
            .as_i64()
            .and_then(|id| i32::try_from(id).ok())
            .ok_or_else(|| MmError::invalid_input(format!("config.json is missing {field}")))
    };
    Ok(QwenVlVideoSpec {
        video_token_id: token_id("video_token_id")?,
        vision_start_token_id: token_id("vision_start_token_id")?,
        vision_end_token_id: token_id("vision_end_token_id")?,
        processor: serde_json::from_value(pre.clone()).map_err(|error| {
            MmError::invalid_input_with_source("invalid video_preprocessor_config.json", error)
        })?,
        pre_resized: false,
        // HF tests the flag for truth, so `null` keeps every frame, as `false` does.
        pre_sampled: matches!(
            pre.get("do_sample_frames"),
            Some(Value::Bool(false) | Value::Null)
        ),
        image_mean: rgb_knob("video preprocessor", &knobs, "image_mean")?,
        image_std: rgb_knob("video preprocessor", &knobs, "image_std")?,
    })
}

/// Knobs [`resolve_nemotron_vl`] consumes; each must be present.
const NEMOTRON_VL_CONSUMED: &[&str] = &[
    "patch_size",
    "downsample_ratio",
    "min_num_patches",
    "max_num_patches",
    "max_model_len",
    "norm_mean",
    "norm_std",
];

/// The HF `_preprocess` hard-codes these (a literal 255, the factor from
/// `downsample_ratio`), so it would silently ignore another value.
const NEMOTRON_VL_PINNED: &[(&str, Predicate)] = &[
    ("image_processor_type", |v| {
        v.as_str() == Some("NemotronH_Omni_Reasoning_V3ImageProcessor")
    }),
    ("rescale_factor", |v| v.as_f64() == Some(1.0 / 255.0)),
    ("_downsample_factor", |v| v.as_u64() == Some(2)),
];

/// Naming knobs.
const NEMOTRON_VL_INERT: &[&str] = &["auto_map", "processor_class"];

/// Video knobs [`resolve_nemotron_vl_video`] reads.
const NEMOTRON_VL_VIDEO: &[&str] = &["video_target_num_patches", "video_maintain_aspect_ratio"];

#[derive(serde::Deserialize)]
struct AddedToken {
    id: i32,
    content: String,
    #[serde(default)]
    single_word: Value,
}

/// An Inkling 2 `tokenizer.json`, read apart from the shared reader so that the
/// fields it checks do not change how the other families parse theirs.
#[derive(serde::Deserialize)]
struct Inkling2Tokenizer {
    added_tokens: Vec<Inkling2Row>,
    #[serde(default)]
    model: Vocabulary,
    #[serde(default)]
    normalizer: Option<serde::de::IgnoredAny>,
    #[serde(default)]
    truncation: Option<serde::de::IgnoredAny>,
    #[serde(default)]
    padding: Option<serde::de::IgnoredAny>,
    #[serde(default)]
    post_processor: Option<Value>,
    #[serde(default)]
    pre_tokenizer: Option<Value>,
    #[serde(default)]
    decoder: Option<Value>,
    #[serde(default, deserialize_with = "present")]
    version: Option<Value>,
}

#[derive(serde::Deserialize)]
struct Inkling2Row {
    id: i32,
    content: String,
    #[serde(default, deserialize_with = "flag")]
    single_word: Option<bool>,
    #[serde(default, deserialize_with = "flag")]
    lstrip: Option<bool>,
    #[serde(default, deserialize_with = "flag")]
    rstrip: Option<bool>,
    #[serde(default, deserialize_with = "present")]
    special: Option<Value>,
    #[serde(default, deserialize_with = "present")]
    normalized: Option<Value>,
}

/// The `tokenizer.json` fields that the MiniMax-M3 resolver checks. Serde refuses a repeated
/// key only in a field that it reads.
#[derive(serde::Deserialize)]
struct MiniMaxM3Tokenizer {
    added_tokens: Vec<MiniMaxM3Row>,
    #[serde(default)]
    model: Vocabulary,
    #[serde(default)]
    truncation: Option<serde::de::IgnoredAny>,
    #[serde(default)]
    padding: Option<serde::de::IgnoredAny>,
    #[serde(default)]
    post_processor: Option<Value>,
}

#[derive(serde::Deserialize)]
struct MiniMaxM3Row {
    content: String,
    #[serde(default)]
    single_word: bool,
    #[serde(default)]
    lstrip: bool,
    #[serde(default)]
    rstrip: bool,
}

/// The vocabulary of a `tokenizer.json` model; a Unigram list fails to parse.
#[derive(Default, serde::Deserialize)]
struct Vocabulary {
    vocab: std::collections::HashMap<String, u32>,
    #[serde(default)]
    unk_token: Option<String>,
    #[serde(default)]
    byte_fallback: bool,
    merges: Vec<Merge>,
    #[serde(rename = "type", default, deserialize_with = "present")]
    kind: Option<Value>,
    #[serde(default, deserialize_with = "present")]
    dropout: Option<Value>,
    #[serde(default, deserialize_with = "present")]
    continuing_subword_prefix: Option<Value>,
    #[serde(default, deserialize_with = "present")]
    end_of_word_suffix: Option<Value>,
    #[serde(default, deserialize_with = "present")]
    fuse_unk: Option<Value>,
    #[serde(default, deserialize_with = "present")]
    ignore_merges: Option<Value>,
}

/// A BPE merge, as a pair or as the legacy `"left right"` text.
#[derive(serde::Deserialize)]
#[serde(untagged)]
enum Merge {
    Pair(String, String),
    Text(String),
}

/// A field that is present, `null` included.
fn present<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Option<Value>, D::Error> {
    serde::Deserialize::deserialize(deserializer).map(Some)
}

/// A boolean field that is present.
fn flag<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Option<bool>, D::Error> {
    serde::Deserialize::deserialize(deserializer).map(Some)
}

/// The ids that the tokenizers library (0.23) gives the added tokens on load. It
/// ignores a declared id: a vocabulary entry keeps its id, and each new token
/// takes the next id from the vocabulary size up.
fn loaded_ids<'a>(
    vocab_size: usize,
    vocab_id: impl Fn(&str) -> Option<u32>,
    added: impl Iterator<Item = &'a str>,
) -> std::collections::HashMap<&'a str, u32> {
    let mut next = u32::try_from(vocab_size).unwrap_or(u32::MAX);
    let mut ids = std::collections::HashMap::new();
    for content in added.filter(|content| !content.is_empty()) {
        if ids.contains_key(content) {
            continue;
        }
        let id = match vocab_id(content) {
            Some(id) => id,
            None => {
                let id = next;
                next = next.saturating_add(1);
                id
            }
        };
        ids.insert(content, id);
    }
    ids
}

/// The vocabulary of a `tokenizer.json` model: a map, or a Unigram list.
#[derive(Default, serde::Deserialize)]
struct ModelVocab {
    #[serde(default)]
    vocab: Value,
}

impl ModelVocab {
    /// The id of `content`, the last one in a Unigram list.
    fn id(&self, content: &str) -> Option<u32> {
        let id = match self.vocab.as_array() {
            Some(pieces) => pieces.iter().rposition(|piece| piece[0] == content)? as u64,
            None => self.vocab[content].as_u64()?,
        };
        u32::try_from(id).ok()
    }

    fn len(&self) -> usize {
        match &self.vocab {
            Value::Array(pieces) => pieces.len(),
            Value::Object(ids) => ids.len(),
            _ => 0,
        }
    }
}

impl NemotronTokenizer<ModelVocab> {
    fn loaded_ids(&self) -> std::collections::HashMap<&str, u32> {
        let added = self.added_tokens.iter().map(|token| token.content.as_str());
        loaded_ids(self.model.len(), |content| self.model.id(content), added)
    }
}

/// The parts of a Nemotron `tokenizer.json` that resolution reads. The image
/// ids need only `added_tokens`; `M = IgnoredAny` skips the vocabulary.
#[derive(serde::Deserialize)]
struct NemotronTokenizer<M> {
    added_tokens: Vec<AddedToken>,
    #[serde(default)]
    model: M,
}

impl<M: serde::de::DeserializeOwned + Default> NemotronTokenizer<M> {
    fn parse(json: &str) -> Result<Self> {
        serde_json::from_str(json)
            .map_err(|error| MmError::invalid_input_with_source("invalid tokenizer.json", error))
    }

    fn token_id(&self, content: &str) -> Result<i32> {
        (self.added_tokens.iter())
            .find(|token| token.content == content)
            .map(|token| token.id)
            .ok_or_else(|| {
                MmError::invalid_input(format!("tokenizer.json has no added token {content}"))
            })
    }

    /// The `<image>`, `<img>` and `</img>` ids, which `config.json` must not contradict.
    fn image_ids(&self, model_type: &str, config: &Value) -> Result<[i32; 3]> {
        let token_id = |content: &str| self.token_id(content);
        for (key, content) in [
            ("img_context_token", "<image>"),
            ("img_start_token", "<img>"),
            ("img_end_token", "</img>"),
        ] {
            if config.get(key).is_some_and(|declared| declared != content) {
                return Err(MmError::unsupported(format!(
                    "{model_type}: config.json {key} = {} is not {content}",
                    config[key]
                )));
            }
        }
        let image_token_id = token_id("<image>")?;
        if (config.get("img_context_token_id"))
            .is_some_and(|declared| !declared.is_null() && *declared != image_token_id)
        {
            return Err(MmError::invalid_input(format!(
                "{model_type}: config.json img_context_token_id = {} but tokenizer.json maps \
                 <image> to {image_token_id}",
                config["img_context_token_id"]
            )));
        }
        Ok([image_token_id, token_id("<img>")?, token_id("</img>")?])
    }
}

/// Refuses a knob outside `known`, and a pinned knob with another value.
fn check_knobs(
    model_type: &str,
    knobs: &Map<String, Value>,
    known: &[&str],
    pinned: &[(&str, Predicate)],
) -> Result<()> {
    for (knob, value) in knobs {
        if known.contains(&knob.as_str()) {
            continue;
        }
        match pinned.iter().find(|(name, _)| name == knob) {
            Some((_, honored)) if honored(value) => {}
            Some(_) => {
                return Err(MmError::unsupported(format!(
                    "{model_type} preprocessor knob {knob} = {value} cannot be honored"
                )));
            }
            None if value.is_null() => {}
            None => {
                return Err(MmError::unsupported(format!(
                    "unrecognized {model_type} preprocessor knob {knob}"
                )));
            }
        }
    }
    Ok(())
}

/// The spec of the checkpoint's HF processor. A host can also read the geometry
/// from `config.json`, so the files must agree.
fn resolve_nemotron_vl(
    config: &Value,
    sources: &ProcessorSources,
    tokenizer_json: &str,
) -> Result<NemotronVlSpec> {
    #[derive(serde::Deserialize)]
    struct Knobs {
        patch_size: u32,
        downsample_ratio: f64,
        min_num_patches: u32,
        max_num_patches: u32,
        max_model_len: u32,
        norm_mean: [f32; 3],
        norm_std: [f32; 3],
    }

    let tokenizer = NemotronTokenizer::<Value>::parse(tokenizer_json)?;
    let pre = sources.image.as_ref().ok_or_else(|| {
        MmError::invalid_input(
            "nemotron_h_omni: no preprocessor_config.json or image_processor entry",
        )
    })?;
    let knobs = pre
        .as_object()
        .ok_or_else(|| MmError::invalid_input("preprocessor_config.json is not an object"))?;
    let known = [NEMOTRON_VL_CONSUMED, NEMOTRON_VL_INERT, NEMOTRON_VL_VIDEO].concat();
    check_knobs("nemotron_h_omni", knobs, &known, NEMOTRON_VL_PINNED)?;
    let knobs: Knobs = serde_json::from_value(pre.clone()).map_err(|error| {
        MmError::invalid_input_with_source("invalid nemotron_h_omni image processor knobs", error)
    })?;
    if knobs.downsample_ratio != 0.5 {
        return Err(MmError::unsupported(format!(
            "nemotron_h_omni downsample_ratio = {} cannot be honored",
            knobs.downsample_ratio
        )));
    }
    let vision = &config["vision_config"];
    for (from_config, knob) in [
        (&vision["patch_size"], "patch_size"),
        (&vision["min_num_patches"], "min_num_patches"),
        (&vision["max_num_patches"], "max_num_patches"),
        (&config["downsample_ratio"], "downsample_ratio"),
        (&config["norm_mean"], "norm_mean"),
        (&config["norm_std"], "norm_std"),
    ] {
        if *from_config != pre[knob] {
            return Err(MmError::invalid_input(format!(
                "nemotron_h_omni: {knob} is {from_config} in config.json and {} in the \
                 processor config",
                pre[knob]
            )));
        }
    }

    let [image_token_id, image_start_token_id, image_end_token_id] =
        tokenizer.image_ids("nemotron_h_omni", config)?;
    Ok(NemotronVlSpec {
        image_token_id,
        image_start_token_id,
        image_end_token_id,
        patch_size: knobs.patch_size,
        downsample_factor: 2,
        min_num_patches: knobs.min_num_patches,
        max_num_patches: knobs.max_num_patches,
        max_model_len: knobs.max_model_len,
        image_mean: knobs.norm_mean,
        image_std: knobs.norm_std,
        exif_transpose: false,
        tile_rule: NemotronVlTileRule::ClosestPatch,
        request_budget: NemotronVlBudget::PerImage,
        // A placeholder that is one token or empty takes another expansion, which
        // `rewrite_prompt` does not implement, so video stays off.
        video: resolve_nemotron_vl_video(config, &sources.processor, pre).filter(|video| {
            let text = video.placeholder.as_str();
            let vocab = &tokenizer.model["vocab"];
            !(text.is_empty()
                || (tokenizer.added_tokens.iter()).any(|token| token.content == text)
                || vocab.get(text).is_some()
                || (vocab.as_array())
                    .is_some_and(|pieces| pieces.iter().any(|piece| piece[0] == text)))
        }),
    })
}

/// `model_type` of Nemotron 3 Nano Omni.
const NANO_OMNI: &str = "NemotronH_Nano_Omni_Reasoning_V3";

/// Knobs that the strict profile never reads: names, the InternVL tile path of
/// the FP8 and NVFP4 processor, the fixed budget of the BF16 one, and video,
/// which it reads from `config.json`.
const NANO_OMNI_INERT: &[&str] = &[
    "auto_map",
    "processor_class",
    "image_size",
    "max_num_tiles",
    "use_thumbnail",
    "max_model_len",
    "video_target_num_patches",
    "video_maintain_aspect_ratio",
];

const NANO_OMNI_PINNED: &[(&str, Predicate)] = &[("image_processor_type", |v| {
    v.as_str() == Some("NemotronH_Nano_Omni_Reasoning_V3ImageProcessor")
})];

/// The strict profile, the only one that the crate implements for Nano Omni:
/// the geometry from `config.json`, and the checkpoint's context length. The
/// processor file only has to agree with `config.json`. Parity reference: vLLM 0.34.0.
fn resolve_nemotron_nano_omni(
    config: &Value,
    knobs: &Map<String, Value>,
    tokenizer_json: &str,
) -> Result<NemotronVlSpec> {
    #[derive(serde::Deserialize)]
    struct Geometry {
        patch_size: u32,
        downsample_ratio: f64,
        min_num_patches: u32,
        max_num_patches: u32,
        norm_mean: [f32; 3],
        norm_std: [f32; 3],
    }

    // `BaseNanoNemotronVLProcessor.__init__`.
    let args = &config["vision_config"]["args"];
    let geometry: Map<String, Value> = [
        ("patch_size", &config["patch_size"]),
        ("downsample_ratio", &config["downsample_ratio"]),
        ("min_num_patches", &args["min_num_patches"]),
        ("max_num_patches", &args["max_num_patches"]),
        ("norm_mean", &config["norm_mean"]),
        ("norm_std", &config["norm_std"]),
    ]
    .into_iter()
    .map(|(knob, value)| (knob.to_owned(), value.clone()))
    .collect();
    let known: Vec<&str> = (geometry.keys().map(String::as_str))
        .chain(NANO_OMNI_INERT.iter().copied())
        .collect();
    check_knobs(NANO_OMNI, knobs, &known, NANO_OMNI_PINNED)?;
    if args.get("min_num_patches").is_none() {
        return Err(MmError::unsupported(format!(
            "{NANO_OMNI}: without vision_config.args.min_num_patches the checkpoint takes the \
             InternVL tile path, which is not implemented"
        )));
    }
    for (knob, value) in &geometry {
        if knobs.get(knob).is_some_and(|declared| declared != value) {
            return Err(MmError::invalid_input(format!(
                "{NANO_OMNI}: {knob} is {value} in config.json and {} in the processor config",
                knobs[knob]
            )));
        }
    }
    let geometry: Geometry = serde_json::from_value(Value::Object(geometry)).map_err(|error| {
        MmError::invalid_input_with_source(
            format!("invalid {NANO_OMNI} config.json geometry"),
            error,
        )
    })?;
    if geometry.downsample_ratio != 0.5 {
        return Err(MmError::unsupported(format!(
            "{NANO_OMNI} downsample_ratio = {} cannot be honored",
            geometry.downsample_ratio
        )));
    }
    // The checkpoint's context length; vLLM 0.34.0 derives its default from this key alone.
    let max_model_len = (config["llm_config"]["max_position_embeddings"].as_u64())
        .and_then(|len| u32::try_from(len).ok())
        .ok_or_else(|| {
            MmError::invalid_input(format!(
                "{NANO_OMNI}: config.json llm_config.max_position_embeddings is not a u32"
            ))
        })?;
    let [image_token_id, image_start_token_id, image_end_token_id] =
        NemotronTokenizer::<serde::de::IgnoredAny>::parse(tokenizer_json)?
            .image_ids(NANO_OMNI, config)?;
    Ok(NemotronVlSpec {
        image_token_id,
        image_start_token_id,
        image_end_token_id,
        patch_size: geometry.patch_size,
        downsample_factor: 2,
        min_num_patches: geometry.min_num_patches,
        max_num_patches: geometry.max_num_patches,
        max_model_len,
        image_mean: geometry.norm_mean,
        image_std: geometry.norm_std,
        exif_transpose: false,
        tile_rule: NemotronVlTileRule::ClosestPatch,
        request_budget: NemotronVlBudget::Strict,
        video: resolve_nano_omni_video(config),
    })
}

/// The video settings of `vision_config` in `config.json`, or `None`, so video
/// is off and images still resolve, when the crate cannot mirror them. The rate
/// is 0: the host sets the rate it serves.
fn resolve_nano_omni_video(config: &Value) -> Option<NemotronVlVideoSpec> {
    let vision = &config["vision_config"];
    if !vision["video_target_img_size"].is_null() {
        return None;
    }
    let count = |value: &Value| value.as_u64().and_then(|value| u32::try_from(value).ok());
    Some(NemotronVlVideoSpec {
        temporal_patch_size: count(&vision["video_temporal_patch_size"])?,
        target_num_patches: count(&vision["video_target_num_patches"]).filter(|n| *n > 0)?,
        maintain_aspect_ratio: match vision.get("video_maintain_aspect_ratio") {
            None | Some(Value::Null) => false,
            Some(value) => value.as_bool()?,
        },
        image_size: 0,
        pruning_rate: 0.0,
        pruned_tokens: NemotronVlPrunedTokens::FirstGroup,
        missing_fps: NemotronVlMissingFps::Refuse,
        placeholder: default_video_placeholder(),
        prompt: NemotronVlVideoPrompt::InlineReplacement,
    })
    .filter(|video| video.validate().is_ok())
}

/// `None`, so video is off and images still resolve, when a video knob is
/// malformed or refused, or `config.json` groups frames differently. The rate
/// is 0, because the HF processor writes every token.
fn resolve_nemotron_vl_video(
    config: &Value,
    processor: &Map<String, Value>,
    pre: &Value,
) -> Option<NemotronVlVideoSpec> {
    let vision = &config["vision_config"];
    let count = |value: &Value| value.as_u64().and_then(|value| u32::try_from(value).ok());
    let temporal_patch_size = match processor.get("video_temporal_patch_dim") {
        None => 2,
        Some(value) => count(value)?,
    };
    // Parity reference SGLang reads only this key and defaults it to 1.
    if count(&vision["video_temporal_patch_size"])? != temporal_patch_size {
        return None;
    }
    let image_size = match vision.get("image_size").or(config.get("force_image_size")) {
        None => 512,
        Some(Value::Array(sizes)) => count(sizes.first()?)?,
        Some(value) => count(value)?,
    };
    Some(NemotronVlVideoSpec {
        temporal_patch_size,
        target_num_patches: match pre.get("video_target_num_patches") {
            None => 1024,
            Some(value) => count(value)?,
        },
        maintain_aspect_ratio: match pre.get("video_maintain_aspect_ratio") {
            None => true,
            Some(value) => value.as_bool()?,
        },
        image_size,
        pruning_rate: 0.0,
        pruned_tokens: NemotronVlPrunedTokens::default(),
        missing_fps: NemotronVlMissingFps::Omit,
        placeholder: match config.get("video_context_token") {
            None => default_video_placeholder(),
            Some(value) => value.as_str()?.to_owned(),
        },
        prompt: NemotronVlVideoPrompt::SplitSpans,
    })
    .filter(|video| video.validate().is_ok())
}

/// Reads the ids from `tokenizer.json`, the cell from `config.json`
/// `vision_config`, and the `video_processor` values of `processor_config.json`.
/// The image bounds and normalization are fixed, and no image processor file is
/// read. Video or audio is off when the tokenizer lacks one of its ids, when an
/// id is past i32 or repeats another modality's, or when one of its settings is
/// malformed.
/// Images resolve either way, to [`ProcessorSpec::MuseSpark`] when both are off.
/// Parity reference: SGLang `muse_spark_omni.py` blob `bef644bb`.
fn resolve_muse_spark(
    config: &Value,
    processor: &Result<Option<Value>>,
    tokenizer_json: &str,
) -> Result<ProcessorSpec> {
    use serde::de::{Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};

    /// The image ids in `MuseSparkSpec` field order, then the video ids in
    /// `MuseSparkVideoSpec` and the audio ids in `MuseSparkAudioSpec` field order.
    const MARKERS: [&str; 10] = [
        "<|patch|>",
        "<|image_start|>",
        "<|image_end|>",
        "<|video|>",
        "<|vid_start|>",
        "<|vid_end|>",
        "<|vid_frame_separator|>",
        "<|audio|>",
        "<|soft_audio_start|>",
        "<|soft_audio_end|>",
    ];
    #[derive(serde::Deserialize)]
    struct AddedToken {
        id: i64,
        content: String,
    }
    #[derive(serde::Deserialize)]
    struct Tokenizer {
        #[serde(default)]
        added_tokens: Vec<AddedToken>,
        model: Option<Model>,
    }
    #[derive(serde::Deserialize)]
    struct Model {
        vocab: VocabIds,
    }
    /// The `MARKERS` ids in `model.vocab`, read without keeping the other
    /// entries. A Unigram vocabulary lists each piece at its id.
    struct VocabIds([Option<i64>; 10]);
    impl<'de> serde::Deserialize<'de> for VocabIds {
        fn deserialize<D: Deserializer<'de>>(
            deserializer: D,
        ) -> std::result::Result<Self, D::Error> {
            deserializer.deserialize_any(VocabIds([None; 10]))
        }
    }
    impl<'de> Visitor<'de> for VocabIds {
        type Value = Self;
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("a vocab map or list")
        }
        fn visit_map<A: MapAccess<'de>>(
            mut self,
            mut vocab: A,
        ) -> std::result::Result<Self, A::Error> {
            while let Some(Marker(marker)) = vocab.next_key()? {
                match marker {
                    Some(index) => self.0[index] = Some(vocab.next_value()?),
                    None => {
                        vocab.next_value::<IgnoredAny>()?;
                    }
                }
            }
            Ok(self)
        }
        fn visit_seq<A: SeqAccess<'de>>(
            mut self,
            mut vocab: A,
        ) -> std::result::Result<Self, A::Error> {
            let mut id = 0;
            while let Some((Marker(marker), IgnoredAny)) = vocab.next_element()? {
                if let Some(index) = marker {
                    self.0[index] = Some(id);
                }
                id += 1;
            }
            Ok(self)
        }
    }
    /// A vocab token's index in `MARKERS`.
    struct Marker(Option<usize>);
    impl<'de> serde::Deserialize<'de> for Marker {
        fn deserialize<D: Deserializer<'de>>(
            deserializer: D,
        ) -> std::result::Result<Self, D::Error> {
            deserializer.deserialize_str(Marker(None))
        }
    }
    impl Visitor<'_> for Marker {
        type Value = Self;
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("a token")
        }
        fn visit_str<E: serde::de::Error>(self, token: &str) -> std::result::Result<Self, E> {
            Ok(Marker(MARKERS.iter().position(|marker| *marker == token)))
        }
    }
    /// `MuseSparkVisionConfig`'s defaults fill an omitted value.
    #[derive(serde::Deserialize)]
    #[serde(default)]
    struct Vision {
        patch_size: u32,
        merge_size: u32,
    }
    impl Default for Vision {
        fn default() -> Self {
            Self {
                patch_size: 14,
                merge_size: 2,
            }
        }
    }

    let tokenizer: Tokenizer = serde_json::from_str(tokenizer_json)
        .map_err(|error| MmError::invalid_input_with_source("invalid tokenizer.json", error))?;
    let find = |index: usize| {
        (tokenizer.added_tokens.iter())
            .find(|token| token.content == MARKERS[index])
            .map(|token| token.id)
            // `convert_tokens_to_ids` then reads the base vocabulary.
            .or_else(|| tokenizer.model.as_ref()?.vocab.0[index])
            .and_then(|id| i32::try_from(id).ok())
    };
    let token = |index: usize| {
        find(index).ok_or_else(|| {
            MmError::invalid_input(format!(
                "muse_spark: tokenizer.json lacks {}",
                MARKERS[index]
            ))
        })
    };
    let vision = serde_json::from_value::<Option<Vision>>(config["vision_config"].clone())
        .map_err(|error| {
            MmError::invalid_input_with_source(
                "muse_spark: config.json vision_config has an invalid patch_size or merge_size",
                error,
            )
        })?
        .unwrap_or_default();
    let image = MuseSparkSpec {
        image_token_id: token(0)?,
        image_start_token_id: token(1)?,
        image_end_token_id: token(2)?,
        patch_size: vision.patch_size,
        merge_size: vision.merge_size,
        min_image_tokens: 1,
        max_image_tokens: 4096,
        image_mean: [0.5; 3],
        image_std: [0.5; 3],
        exif_transpose: false,
    };
    let mut spec = MuseSparkOmniSpec {
        image,
        video: None,
        audio: None,
    };
    spec.video = resolve_muse_spark_video(
        [find(3), find(4), find(5), find(6)],
        &config["vision_config"],
        processor,
    );
    if MuseSparkProcessor::omni(spec.clone()).is_err() {
        spec.video = None;
    }
    spec.audio = resolve_muse_spark_audio([find(7), find(8), find(9)], &config["audio_config"]);
    if MuseSparkProcessor::omni(spec.clone()).is_err() {
        spec.audio = None;
    }
    Ok(match spec {
        MuseSparkOmniSpec {
            image,
            video: None,
            audio: None,
        } => ProcessorSpec::MuseSpark(image),
        spec => ProcessorSpec::MuseSparkOmni(spec),
    })
}

/// The audio values: the three audio ids, which a tokenizer may leave as
/// reserved placeholders, and the product of `audio_config.patch_sizes`,
/// `MuseSparkAudioConfig`'s `[16, 6, 5, 4]` when omitted.
fn resolve_muse_spark_audio(
    ids: [Option<i32>; 3],
    audio_config: &Value,
) -> Option<MuseSparkAudioSpec> {
    let [audio_token_id, audio_start_token_id, audio_end_token_id] = ids;
    let samples_per_token = match audio_config.get("patch_sizes") {
        None | Some(Value::Null) => 16 * 6 * 5 * 4,
        Some(sizes) => (sizes.as_array()?.iter()).try_fold(1u32, |product, size| {
            product.checked_mul(u32::try_from(size.as_u64()?).ok()?)
        })?,
    };
    Some(MuseSparkAudioSpec {
        audio_token_id: audio_token_id?,
        audio_start_token_id: audio_start_token_id?,
        audio_end_token_id: audio_end_token_id?,
        samples_per_token,
    })
}

/// The `video_processor` values over fixed defaults: `num_frames` 96,
/// `max_video_frame_tokens` 144, `fps` 2 and `"Time: {s:.1f}s"` for a missing
/// key, and `vision_config.patch_temporal`, 2 when omitted. Parity reference:
/// SGLang's `_load_video_processor_config` over `PreprocessConfig`.
fn resolve_muse_spark_video(
    ids: [Option<i32>; 4],
    vision: &Value,
    processor: &Result<Option<Value>>,
) -> Option<MuseSparkVideoSpec> {
    let [
        video_token_id,
        video_start_token_id,
        video_end_token_id,
        frame_separator_token_id,
    ] = ids;
    let missing = Map::new();
    let video = match processor.as_ref().ok()? {
        None => &missing,
        Some(processor) => match processor.as_object()?.get("video_processor") {
            None => &missing,
            Some(video) => video.as_object()?,
        },
    };
    let value = |key: &str| video.get(key);
    let sampling_fps = match value("fps") {
        None => Some(2.0),
        Some(Value::Null) => None,
        // A zero rate means no rate: the count starts from every frame.
        Some(fps) => Some(fps.as_f64()?).filter(|fps| *fps != 0.0),
    };
    Some(MuseSparkVideoSpec {
        video_token_id: video_token_id?,
        video_start_token_id: video_start_token_id?,
        video_end_token_id: video_end_token_id?,
        frame_separator_token_id: frame_separator_token_id?,
        patch_temporal: match vision.get("patch_temporal") {
            None => 2,
            Some(patch_temporal) => u32::try_from(patch_temporal.as_u64()?).ok()?,
        },
        sampling_fps,
        max_frames: match value("num_frames") {
            None => 96,
            Some(frames) => u32::try_from(frames.as_u64()?).ok()?,
        },
        max_tokens_per_frame: match value("max_video_frame_tokens") {
            None => 144,
            // 0 or less becomes 0, which bounds frames by `MAX_VIDEO_TOKENS` instead.
            Some(tokens) => u32::try_from(tokens.as_i64()?.max(0)).ok()?,
        },
        timestamp_format: match value("frame_timestamp_format") {
            None => "Time: {s:.1f}s".to_owned(),
            Some(format) => format.as_str()?.to_owned(),
        },
    })
}

/// A model directory as an engine runs it: each JSON file that the resolver
/// reads, under the engine's RFC 7396 merge patch for that file.
struct ModelDir<'a> {
    path: &'a std::path::Path,
    patches: &'a BTreeMap<String, Value>,
    spec_patch: Option<&'a Map<String, Value>>,
    applied: RefCell<BTreeSet<String>>,
}

impl<'a> ModelDir<'a> {
    fn new(path: &'a std::path::Path, patches: &'a BTreeMap<String, Value>) -> Self {
        Self {
            path,
            patches,
            spec_patch: None,
            applied: RefCell::default(),
        }
    }

    fn join(&self, name: &str) -> std::path::PathBuf {
        self.path.join(name)
    }

    /// `Err` for a patch that did not merge into a file that the resolver read.
    fn check_patches_applied(&self) -> Result<()> {
        let applied = self.applied.borrow();
        match self.patches.keys().find(|name| !applied.contains(*name)) {
            Some(name) => Err(MmError::unsupported(format!(
                "the engine patches {name}, which the resolver does not read"
            ))),
            None => Ok(()),
        }
    }
}

fn read_optional(dir: &ModelDir, name: &str) -> Result<Option<Vec<u8>>> {
    match std::fs::read(dir.join(name)) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(MmError::internal_with_source(
            format!("cannot read {name}"),
            error,
        )),
    }
}

fn read_optional_json(dir: &ModelDir, name: &str) -> Result<Option<Value>> {
    let file = read_optional(dir, name)?
        .map(|json| serde_json::from_slice(&json))
        .transpose()
        .map_err(|error| MmError::invalid_input_with_source(format!("invalid {name}"), error))?;
    match (file, dir.patches.get(name)) {
        (file, None) => Ok(file),
        (None, Some(_)) => Err(MmError::unsupported(format!(
            "the engine patches {name}, which the model directory lacks"
        ))),
        (Some(mut file), Some(patch)) => {
            merge_patch(&mut file, patch);
            dir.applied.borrow_mut().insert(name.to_owned());
            Ok(Some(file))
        }
    }
}

/// RFC 7396: an object patch merges key by key and a null removes the key.
/// Any other patch replaces the target.
fn merge_patch(target: &mut Value, patch: &Value) {
    let Value::Object(patch) = patch else {
        *target = patch.clone();
        return;
    };
    if !target.is_object() {
        *target = Value::Object(Map::new());
    }
    if let Value::Object(target) = target {
        for (key, value) in patch {
            if value.is_null() {
                target.remove(key);
            } else {
                merge_patch(target.entry(key.clone()).or_insert(Value::Null), value);
            }
        }
    }
}

/// Checked before [`PINNED`], whose other knobs Pixtral shares. Without
/// padding HF cannot batch images of different sizes, so `do_pad` stays on.
const PIXTRAL_PINNED: &[(&str, Predicate)] = &[
    ("do_pad", |v| v.as_bool() == Some(true)),
    ("image_processor_type", |v| {
        matches!(
            v.as_str(),
            Some(
                "PixtralImageProcessor" | "PixtralImageProcessorFast" | "PixtralImageProcessorPil"
            )
        )
    }),
];

/// `params.json` `vision_encoder` holds the `[IMG_BREAK]` and `[IMG_END]` ids,
/// which `config.json` lacks. `config.json` is checked only for drift.
fn resolve_pixtral(
    params: &Value,
    config: Option<&Value>,
    sources: &ProcessorSources,
) -> Result<PixtralSpec> {
    let top = &sources.processor;
    let knobs = sources.image_knobs()?;
    let vision = &params["vision_encoder"];
    // `resample` keeps its default: every Pixtral image processor name loads
    // the torchvision class; `pil` is selected through the spec JSON.
    let mut fields = json!({
        "image_token_id": vision["image_token_id"],
        "image_break_token_id": vision["image_break_token_id"],
        "image_end_token_id": vision["image_end_token_id"],
        "patch_size": vision["patch_size"],
        "spatial_merge_size": vision["spatial_merge_size"],
        "longest_edge": vision["image_size"],
        "image_mean": knobs.get("image_mean"),
        "image_std": knobs.get("image_std"),
    });
    // Without the nulls serde names the field that a file lacks.
    if let Some(fields) = fields.as_object_mut() {
        fields.retain(|_, value| !value.is_null());
    }
    let spec: PixtralSpec = serde_json::from_value(fields).map_err(|error| {
        MmError::invalid_input_with_source(
            "pixtral: params.json vision_encoder (ids, patch_size, spatial_merge_size, \
             image_size as longest_edge) or processor_config.json image_processor \
             (image_mean, image_std) lacks a valid field",
            error,
        )
    })?;
    if (config.and_then(|config| config.get("image_token_index")))
        .is_some_and(|id| *id != json!(spec.image_token_id))
    {
        return Err(MmError::invalid_input(
            "config.json image_token_index disagrees with params.json image_token_id",
        ));
    }

    if top.get("processor_class") != Some(&json!("PixtralProcessor")) {
        return Err(MmError::unsupported(
            "pixtral: processor_config.json processor_class must be PixtralProcessor",
        ));
    }
    for (key, declared) in [
        ("patch_size", spec.patch_size),
        ("spatial_merge_size", spec.spatial_merge_size),
    ] {
        if top.get(key) != Some(&json!(declared)) {
            return Err(MmError::invalid_input(format!(
                "pixtral: processor_config.json {key} must equal vision_encoder {key} = {declared}"
            )));
        }
    }
    for (key, value) in top {
        let honored = match key.as_str() {
            "processor_class" | "patch_size" | "spatial_merge_size" | "image_processor" => true,
            "image_token" => value == "[IMG]",
            "image_break_token" => value == "[IMG_BREAK]",
            "image_end_token" => value == "[IMG_END]",
            _ => value.is_null(),
        };
        if !honored {
            return Err(MmError::unsupported(format!(
                "pixtral: processor_config.json {key} = {value} cannot be honored"
            )));
        }
    }

    for (knob, value) in knobs {
        let knob = knob.as_str();
        // `PixtralProcessor` passes its own `patch_size` on every call.
        if matches!(knob, "size" | "image_mean" | "image_std" | "patch_size")
            || INERT.contains(&knob)
        {
            continue;
        }
        match PIXTRAL_PINNED
            .iter()
            .chain(PINNED)
            .find(|(name, _)| *name == knob)
        {
            Some((_, honored)) if honored(value) => {}
            None if value.is_null() => {}
            _ => {
                return Err(MmError::unsupported(format!(
                    "pixtral: image_processor knob {knob} = {value} cannot be honored"
                )));
            }
        }
    }
    // HF cannot select an image processor class without the key.
    if !knobs.contains_key("image_processor_type") {
        return Err(MmError::unsupported(
            "pixtral: image_processor needs an image_processor_type",
        ));
    }
    if knobs.get("size") != Some(&json!({"longest_edge": spec.longest_edge})) {
        return Err(MmError::unsupported(format!(
            "pixtral: image_processor size must be longest_edge = {}, the vision_encoder \
             image_size",
            spec.longest_edge
        )));
    }
    Ok(spec)
}

/// `preprocessor_config.json` knobs that the LLaVA resolvers honor with one
/// value: every CLIP stage on, PIL's BICUBIC (3) and 1/255. A missing knob
/// takes the class default, which is the honored value.
const LLAVA_PINNED: &[(&str, Predicate)] = &[
    ("do_resize", |v| v.as_bool() == Some(true)),
    ("do_center_crop", |v| v.as_bool() == Some(true)),
    ("do_rescale", |v| v.as_bool() == Some(true)),
    ("do_normalize", |v| v.as_bool() == Some(true)),
    ("do_convert_rgb", |v| {
        v.is_null() || v.as_bool() == Some(true)
    }),
    ("resample", |v| v.as_i64() == Some(3)),
    ("rescale_factor", |v| v.as_f64() == Some(1.0 / 255.0)),
];

/// The `auto_map` references that load the checkpoints' remote `Phi3VProcessor`.
const PHI3_V_PROCESSORS: &[&str] = &[
    "processing_phi3_v.Phi3VProcessor",
    "microsoft/Phi-3-vision-128k-instruct--processing_phi3_v.Phi3VProcessor",
    "microsoft/Phi-3.5-vision-instruct--processing_phi3_v.Phi3VProcessor",
];

fn processor_selector(settings: &Map<String, Value>) -> (Option<&Value>, Option<&Value>) {
    (
        settings
            .get("processor_class")
            .filter(|class| !class.is_null()),
        (settings.get("auto_map")).and_then(|auto_map| auto_map.get("AutoProcessor")),
    )
}

fn check_auto_processor_class(
    dir: &ModelDir,
    config: &Value,
    sources: &ProcessorSources,
) -> Result<()> {
    let tokenizer = read_optional_json(dir, "tokenizer_config.json")?;
    let class = check_processor_class(
        config,
        auto_processor_files(dir, sources, tokenizer.as_ref()),
    )?;
    if class.is_none() && !has_default_classes(config) {
        return Err(MmError::unsupported(format!(
            "{}: AutoProcessor needs a processor_class",
            config["model_type"]
        )));
    }
    Ok(())
}

/// The settings that Transformers 5.19 `AutoProcessor` reads before `config.json`, in its
/// order. It reads the image settings only when `preprocessor_config.json` exists, and the
/// video settings only when it does not.
fn auto_processor_files<'a>(
    dir: &ModelDir,
    sources: &'a ProcessorSources,
    tokenizer: Option<&'a Value>,
) -> [Option<&'a Map<String, Value>>; 3] {
    let settings = if dir.join("preprocessor_config.json").is_file() {
        sources.image.as_ref()
    } else if dir.join("video_preprocessor_config.json").is_file() {
        sources.video.as_ref()
    } else {
        None
    };
    [
        Some(&sources.processor),
        settings.and_then(Value::as_object),
        tokenizer.and_then(Value::as_object),
    ]
}

/// The `processor_class` and the `auto_map` reference that `AutoProcessor` reads from
/// `settings`, given in the order it reads them. With trust_remote_code, the reference wins.
fn processor_class<'a>(
    settings: impl IntoIterator<Item = Result<Option<&'a Map<String, Value>>>>,
) -> Result<(Option<&'a Value>, Option<&'a Value>)> {
    let (mut class, mut remote) = (None, None);
    for settings in settings.into_iter().filter_map(Result::transpose) {
        let selector = processor_selector(settings?);
        (class, remote) = (selector.0, selector.1.or(remote));
        if class.is_some() {
            break;
        }
    }
    Ok((class, remote.filter(|remote| !remote.is_null())))
}

/// The image processor config of Phi-3-Vision and Phi-3.5-Vision. The remote
/// code hard-codes 144 features per tile, so `num_img_tokens` must say 144.
fn resolve_phi3_v(sources: &ProcessorSources, tokenizer: &Value) -> Result<Phi3VSpec> {
    // AutoProcessor with trust_remote_code: a null processor_config.json class falls
    // back to the image settings, whose auto_map entry replaces the outer one.
    let (mut class, mut remote) = processor_selector(&sources.processor);
    if class.is_none()
        && let Some(image) = sources.image.as_ref().and_then(Value::as_object)
    {
        let fallback = processor_selector(image);
        (class, remote) = (fallback.0, fallback.1.or(remote));
    }
    let remote = remote.filter(|remote| !remote.is_null());
    if let Some(selected) = remote.or(class)
        && match remote {
            Some(remote) => !PHI3_V_PROCESSORS.iter().any(|name| remote == name),
            None => selected != "Phi3VProcessor",
        }
    {
        return Err(MmError::unsupported(format!(
            "phi3_v: processor class {selected} cannot be honored"
        )));
    }
    let knobs = sources.image_knobs()?;
    for (knob, value) in knobs {
        let honored = match knob.as_str() {
            "num_crops" | "image_mean" | "image_std" | "auto_map" => true,
            "image_processor_type" => value == "Phi3VImageProcessor",
            "processor_class" => value == "Phi3VProcessor",
            "num_img_tokens" => value == 144,
            // The remote code converts to RGB whatever the flag says.
            "do_convert_rgb" => value.is_null() || value.is_boolean(),
            _ => value.is_null(),
        };
        if !honored {
            return Err(MmError::unsupported(format!(
                "phi3_v: preprocessor knob {knob} = {value} cannot be honored"
            )));
        }
    }
    // The remote class falls back to 1 crop and the CLIP mean and std, parsed
    // as the file's numbers are.
    let clip_default = |name: &str, values: &str| {
        (knobs.get(name).filter(|value| !value.is_null()).cloned())
            .unwrap_or_else(|| serde_json::from_str(values).unwrap_or_default())
    };
    let image_token_id = (tokenizer["added_tokens"].as_array().into_iter().flatten())
        .find(|token| token["content"] == "<|image|>")
        .and_then(|token| token["id"].as_i64())
        .ok_or_else(|| MmError::invalid_input("phi3_v: tokenizer.json lacks <|image|>"))?;
    let spec: Phi3VSpec = serde_json::from_value(json!({
        "image_token_id": image_token_id,
        "num_crops": knobs.get("num_crops").unwrap_or(&json!(1)),
        "image_mean": clip_default("image_mean", "[0.48145466, 0.4578275, 0.40821073]"),
        "image_std": clip_default("image_std", "[0.26862954, 0.26130258, 0.27577711]"),
    }))
    .map_err(|error| {
        MmError::invalid_input_with_source(
            "phi3_v: preprocessor_config.json needs a valid num_crops, image_mean and image_std",
            error,
        )
    })?;
    Phi3VProcessor::new(spec.clone())?;
    Ok(spec)
}

/// The model types of the checkpoints that run the remote-code `Step3VLProcessor`:
/// Step3-VL, Step-3.7-Flash, Step-5 and Step3-VL-10B.
const STEP3_VL: [&str; 4] = ["step3_vl", "step3p7", "step5_vl", "step_robotics"];
const STEP3_MARKERS: [&str; 6] = [
    "<im_patch>",
    "<im_start>",
    "<im_end>",
    "<patch_start>",
    "<patch_end>",
    "<patch_newline>",
];

/// The token ids of a Step3-VL family checkpoint. Its `Step3VLProcessor` hard-codes
/// the sizes and counts and reads only the tokenizer. Without the remote-code
/// reference, `AutoProcessor` finds no processor (transformers has no
/// `Step3VLProcessor`), so such a checkpoint (Step-5-Preview) runs only on vLLM's
/// port and takes `vllm` sizing, which also reads `vision_config.enable_patch`.
/// The checkpoint's processor ignores that flag, so `build_processor` refuses a
/// checkpoint that turns the patches off until the host sets `vllm` sizing. A
/// `step3p7` checkpoint without the reference loads transformers' own
/// `Step3p7Processor`, so it is refused.
/// `selectors` are the settings that `AutoProcessor` reads, in its order.
fn resolve_step3_vl(
    config: &Value,
    selectors: [Option<&Map<String, Value>>; 4],
    added: NemotronTokenizer<Value>,
) -> Result<Step3VlSpec> {
    let model_type = config["model_type"].as_str().unwrap_or_default();
    let refuse = |what: String| Err(MmError::unsupported(format!("{model_type}: {what}")));
    // The remote config code can pick any processor or rewrite any setting read here.
    let stock_config = match model_type {
        "step3_vl" => "configuration_step3.Step3VLConfig",
        "step3p7" => "configuration_step3p7.Step3p7Config",
        "step_robotics" => "configuration_step_vl.StepRoboticsConfig",
        _ => "",
    };
    let auto_config = &config["auto_map"]["AutoConfig"];
    if !auto_config.is_null() && auto_config != stock_config {
        return refuse(format!(
            "config.json AutoConfig {auto_config} cannot be honored"
        ));
    }
    let sizing = match processor_class(selectors.into_iter().map(Ok))? {
        (Some(class), _) if !class.is_string() => {
            return refuse(format!("processor class {class} cannot be honored"));
        }
        (_, Some(remote)) if remote != "processing_step3.Step3VLProcessor" => {
            return refuse(format!("AutoProcessor {remote} cannot be honored"));
        }
        (_, Some(_)) => Step3VlSizing::Hf,
        (_, None) if model_type == "step3p7" => {
            return refuse("transformers' Step3p7Processor cannot be honored".into());
        }
        (Some(class), None) if class != "Step3VLProcessor" => {
            return refuse(format!("processor class {class} cannot be honored"));
        }
        (_, None) => Step3VlSizing::Vllm,
    };
    let enable_patch = match config["vision_config"].get("enable_patch") {
        None => true,
        Some(Value::Bool(enable)) => *enable,
        Some(other) => {
            return refuse(format!(
                "vision_config.enable_patch = {other} cannot be honored"
            ));
        }
    };
    // The model sizes its features from these keys (patch_size defaults to 14; only step3_vl's
    // tower reads the stride, which defaults to 1), while the processor hard-codes 169 and 81.
    let (patch_size, stride) = (
        config["vision_config"].get("patch_size"),
        &config["understand_projector_stride"],
    );
    if patch_size.is_some_and(|size| *size != 14) || (model_type == "step3_vl" && *stride != 2) {
        return refuse(format!(
            "vision_config.patch_size = {} with understand_projector_stride = {stride} cannot be honored",
            patch_size.unwrap_or(&Value::from(14))
        ));
    }
    // The worker tokenizes the expanded markers, so a longer added token that holds one merges them.
    if let Some(token) = (added.added_tokens.iter()).find(|token| {
        !STEP3_MARKERS.contains(&token.content.as_str())
            && STEP3_MARKERS
                .iter()
                .any(|marker| token.content.contains(marker))
    }) {
        return refuse(format!(
            "added token {:?}, which holds an image marker, cannot be honored",
            token.content
        ));
    }
    let mut ids = [0; 6];
    for (id, marker) in ids.iter_mut().zip(STEP3_MARKERS) {
        *id = added.token_id(marker)?;
    }
    if let Some(token) = (added.added_tokens.iter()).find(|token| {
        (STEP3_MARKERS.iter().zip(ids))
            .any(|(marker, id)| token.content == *marker && token.id != id)
    }) {
        return refuse(format!(
            "the tokenizer files give {} two ids",
            token.content
        ));
    }
    // With a marker in the base vocabulary, transformers 5.19 encodes it as plain text.
    let vocab = &added.model["vocab"];
    let pieces = vocab.as_array().into_iter().flatten();
    if let Some(marker) = STEP3_MARKERS.iter().find(|marker| {
        vocab.get(**marker).is_some()
            || (pieces.clone()).any(|piece| piece.get(0).and_then(Value::as_str) == Some(**marker))
    }) {
        return refuse(format!(
            "{marker} in the tokenizer.json vocabulary cannot be honored"
        ));
    }
    let [image, start, end, patch_start, patch_end, patch_newline] = ids;
    let spec = Step3VlSpec {
        image_token_id: image,
        image_start_token_id: start,
        image_end_token_id: end,
        patch_start_token_id: patch_start,
        patch_end_token_id: patch_end,
        patch_newline_token_id: patch_newline,
        sizing,
        enable_patch,
    };
    // The model writes the features at config.json's id; its default differs by checkpoint.
    let declared = &config["image_token_id"];
    if *declared != spec.image_token_id {
        return refuse(format!(
            "config.json image_token_id = {declared} is not the <im_patch> id {}",
            spec.image_token_id
        ));
    }
    // Checked with `vllm` sizing, which a vLLM host may set and which honors enable_patch = false.
    Step3VlProcessor::new(Step3VlSpec {
        sizing: Step3VlSizing::Vllm,
        ..spec.clone()
    })?;
    Ok(spec)
}

/// The classes of one LLaVA family, and the image processor knobs it adds to
/// CLIP's.
struct LlavaClasses {
    model_type: &'static str,
    processor: &'static str,
    /// Also honored with the suffix `Fast` or `Pil`.
    image_processor: &'static str,
    knobs: &'static [(&'static str, Predicate)],
}

const LLAVA: LlavaClasses = LlavaClasses {
    model_type: "llava",
    processor: "LlavaProcessor",
    image_processor: "CLIPImageProcessor",
    knobs: &[],
};

/// `do_pad` pads only the batch, on the tile axis.
const LLAVA_NEXT: LlavaClasses = LlavaClasses {
    model_type: "llava_next",
    processor: "LlavaNextProcessor",
    image_processor: "LlavaNextImageProcessor",
    knobs: &[
        ("do_pad", Value::is_boolean),
        ("aspect_ratio_setting", |v| v.as_str() == Some("anyres")),
        ("image_grid_pinpoints", Value::is_array),
    ],
};

/// The `AutoProcessor` class of each model type whose loaders check it, and whether the
/// files of a checkpoint may leave its processor classes to a default.
const PROCESSOR_CLASSES: &[(&str, &str, bool)] = &[
    (LLAVA.model_type, LLAVA.processor, true),
    (LLAVA_NEXT.model_type, LLAVA_NEXT.processor, true),
    ("hy_v4_vl", "HYV4VLProcessor", true),
    ("glm5_next", "Glm5NextProcessor", true),
    ("glm_loop", "Glm5NextProcessor", false),
];

fn has_default_classes(config: &Value) -> bool {
    (PROCESSOR_CLASSES.iter())
        .all(|(model_type, _, default)| *default || config["model_type"] != *model_type)
}

/// The `AutoProcessor` class that the files of a model of [`PROCESSOR_CLASSES`] name. Refuses
/// the class of another family. `files` are the settings that `AutoProcessor` reads before
/// `config.json`, in its order.
fn check_processor_class<'a>(
    config: &'a Value,
    files: impl IntoIterator<Item = Option<&'a Map<String, Value>>>,
) -> Result<Option<&'a Value>> {
    let Some(&(model_type, processor, _)) = (PROCESSOR_CLASSES.iter())
        .find(|(model_type, ..)| config["model_type"].as_str() == Some(model_type))
    else {
        return Ok(None);
    };
    let model = std::iter::once_with(|| auto_config(model_type, config).map(Value::as_object));
    match processor_class(files.into_iter().map(Ok).chain(model))? {
        (_, Some(remote)) => Err(MmError::unsupported(format!(
            "{model_type}: AutoProcessor {remote} cannot be honored"
        ))),
        (Some(class), None) if class != processor => Err(MmError::unsupported(format!(
            "{model_type}: processor class {class} cannot be honored"
        ))),
        (class, _) => Ok(class),
    }
}

/// `config.json` as `AutoConfig` loads it. Custom config code can set any
/// class, so a model that reads it is refused.
fn auto_config<'a>(model_type: &str, config: &'a Value) -> Result<&'a Value> {
    match &config["auto_map"]["AutoConfig"] {
        Value::Null => Ok(config),
        class => Err(MmError::unsupported(format!(
            "{model_type}: config.json AutoConfig {class} cannot be honored"
        ))),
    }
}

const IMAGE_CLASS: [&str; 2] = ["image_processor_type", "AutoImageProcessor"];
const VIDEO_CLASS: [&str; 2] = ["video_processor_type", "AutoVideoProcessor"];

/// Refuses the class that transformers takes from `config.json` when the settings name none.
fn check_model_class(
    family: &str,
    config: &Value,
    [knob, auto]: [&str; 2],
    honored: Predicate,
) -> Result<()> {
    match (&config[knob], &config["auto_map"][auto]) {
        (Value::Null, Value::Null) if has_default_classes(config) => Ok(()),
        (class, Value::Null) if honored(class) => Ok(()),
        (class, Value::Null) | (_, class) => Err(MmError::unsupported(format!(
            "{family}: {auto} class {class} in config.json cannot be honored"
        ))),
    }
}

/// The LLaVA fields of a checkpoint with a CLIP vision tower, and its image
/// processor knobs. The placeholder count comes from the model config: the
/// tower's patch size, its CLS and the model's strategy. The HF processor
/// counts with `processor_config.json` instead, so a value there that
/// disagrees is refused: the model rejects that count. The loaders check
/// only the processor class that `AutoProcessor` selects.
fn resolve_llava_fields<'a>(
    classes: &LlavaClasses,
    config: &Value,
    sources: &'a ProcessorSources,
    processor_file: bool,
) -> Result<(LlavaSpec, &'a Map<String, Value>)> {
    let family = classes.model_type;
    let knobs = sources.image_knobs()?;
    let image_class = |value: &Value| {
        (value.as_str())
            .and_then(|name| name.strip_prefix(classes.image_processor))
            .is_some_and(|suffix| matches!(suffix, "" | "Fast" | "Pil"))
    };
    for (knob, value) in knobs {
        let pinned = (LLAVA_PINNED.iter().chain(classes.knobs)).find(|(name, _)| name == knob);
        let honored = match (pinned, knob.as_str()) {
            (Some((_, honored)), _) => honored(value),
            (None, "image_processor_type") => value.is_null() || image_class(value),
            (None, "feature_extractor_type") => value.is_null() || value.is_string(),
            (None, "size" | "crop_size" | "image_mean" | "image_std" | "processor_class") => true,
            (None, _) => value.is_null(),
        };
        if !honored {
            return Err(MmError::unsupported(format!(
                "{family}: preprocessor knob {knob} = {value} cannot be honored"
            )));
        }
    }
    // `AutoImageProcessor` reads a null class as missing. It then takes the class from the
    // legacy `feature_extractor_type`, else from `config.json`.
    if knobs.get("image_processor_type").is_none_or(Value::is_null) {
        let selected = match knobs.get("feature_extractor_type").and_then(Value::as_str) {
            Some(legacy) => (
                Value::from(legacy.replace("FeatureExtractor", "ImageProcessor")),
                Value::Null,
            ),
            None => {
                let model = auto_config(classes.model_type, config)?;
                (
                    model["image_processor_type"].clone(),
                    model["auto_map"]["AutoImageProcessor"].clone(),
                )
            }
        };
        match &selected {
            (class, Value::Null) if class.is_null() || image_class(class) => {}
            (class, Value::Null) | (_, class) => {
                return Err(MmError::unsupported(format!(
                    "{family}: image processor class {class} cannot be honored"
                )));
            }
        }
    }
    let vision = &config["vision_config"];
    if vision["model_type"] != "clip_vision_model" {
        return Err(MmError::unsupported(format!(
            "{family}: only a clip_vision_model vision tower is supported"
        )));
    }
    let counting = json!({
        "patch_size": vision["patch_size"],
        "vision_feature_select_strategy": (config.get("vision_feature_select_strategy"))
            .unwrap_or(&json!("default")),
        "num_additional_image_tokens": 1,
    });
    // A saved processor counts with the Transformers default of a setting it omits.
    let defaults = [
        ("patch_size", Value::Null),
        ("vision_feature_select_strategy", Value::Null),
        ("num_additional_image_tokens", json!(0)),
    ];
    let omitted = (defaults.iter())
        .filter(|(key, _)| processor_file && !sources.processor.contains_key(*key))
        .map(|(key, value)| (*key, value));
    for (key, value) in (sources.processor.iter())
        .map(|(key, value)| (key.as_str(), value))
        .chain(omitted)
    {
        let honored = match key {
            "image_processor" | "processor_class" => true,
            "image_token" => value == "<image>",
            key if counting.get(key).is_some() => *value == counting[key],
            _ => value.is_null(),
        };
        if !honored {
            return Err(MmError::unsupported(format!(
                "{family}: processor_config.json {key} = {value} cannot be honored"
            )));
        }
    }
    // CLIPImageProcessor's mean and std, parsed as the file's numbers are.
    let clip_default = |name: &str, values: &str| {
        (knobs.get(name).cloned())
            .unwrap_or_else(|| serde_json::from_str(values).unwrap_or_default())
    };
    let shortest_edge = (knobs.get("size").and_then(Value::as_object))
        .filter(|size| size.len() == 1)
        .and_then(|size| size.get("shortest_edge"))
        .ok_or_else(|| MmError::unsupported(format!("{family}: size must be {{shortest_edge}}")))?;
    let crop = (knobs.get("crop_size").and_then(Value::as_object))
        .filter(|crop| crop.len() == 2)
        .ok_or_else(|| {
            MmError::unsupported(format!("{family}: crop_size must be {{height, width}}"))
        })?;
    let fields = json!({
        "image_token_id": config.get("image_token_index").or_else(|| config.get("image_token_id")),
        "patch_size": counting["patch_size"],
        "vision_feature_select_strategy": counting["vision_feature_select_strategy"],
        "num_additional_image_tokens": counting["num_additional_image_tokens"],
        "shortest_edge": shortest_edge,
        "crop_size": [crop.get("height"), crop.get("width")],
        "image_mean": clip_default("image_mean", "[0.48145466, 0.4578275, 0.40821073]"),
        "image_std": clip_default("image_std", "[0.26862954, 0.26130258, 0.27577711]"),
    });
    let mut spec: LlavaSpec = serde_json::from_value(fields).map_err(|error| {
        MmError::invalid_input_with_source(
            format!(
                "{family}: config.json (image_token_index, vision_config.patch_size) or the image \
                 processor (size, crop_size, image_mean, image_std) lacks a valid field"
            ),
            error,
        )
    })?;
    spec.resample = default_resampler(knobs);
    Ok((spec, knobs))
}

fn resolve_llava(
    config: &Value,
    sources: &ProcessorSources,
    processor_file: bool,
) -> Result<LlavaSpec> {
    let (spec, _) = resolve_llava_fields(&LLAVA, config, sources, processor_file)?;
    LlavaProcessor::new(spec.clone())?;
    Ok(spec)
}

/// `preprocessor_config.json` knobs of `Llama4ImageProcessor` with one honored
/// value; the others with a value are `size`, `max_patches`,
/// `resize_to_max_canvas`, `image_mean` and `image_std`.
const LLAMA4_PINNED: &[(&str, Predicate)] = &[
    ("do_resize", |v| v.as_bool() == Some(true)),
    ("do_rescale", |v| v.as_bool() == Some(true)),
    ("do_normalize", |v| v.as_bool() == Some(true)),
    ("do_convert_rgb", |v| {
        v.is_null() || v.as_bool() == Some(true)
    }),
    ("resample", |v| v.as_i64() == Some(2)),
    ("rescale_factor", |v| v.as_f64() == Some(1.0 / 255.0)),
    ("data_format", |v| {
        v.is_null() || v.as_str() == Some("channels_first")
    }),
    ("default_to_square", |v| v.is_null() || v.is_boolean()),
    ("image_processor_type", |v| {
        matches!(
            v.as_str(),
            Some("Llama4ImageProcessor" | "Llama4ImageProcessorFast")
        )
    }),
    ("processor_class", |v| v.as_str() == Some("Llama4Processor")),
];

/// Llama 4 (`model_type: llama4`): the image token ids from `tokenizer.json`,
/// the tile geometry from `config.json`'s `vision_config`, the knobs from
/// the image processor.
fn resolve_llama4(
    config: &Value,
    sources: &ProcessorSources,
    tokenizer: &Value,
) -> Result<Llama4Spec> {
    let knobs = sources.image_knobs()?;
    for (knob, value) in knobs {
        let honored = match LLAMA4_PINNED.iter().find(|(name, _)| name == knob) {
            Some((_, honored)) => honored(value),
            None => {
                matches!(
                    knob.as_str(),
                    "size" | "max_patches" | "resize_to_max_canvas" | "image_mean" | "image_std"
                ) || value.is_null()
            }
        };
        if !honored {
            return Err(MmError::unsupported(format!(
                "llama4: preprocessor knob {knob} = {value} cannot be honored"
            )));
        }
    }
    let id = |content: &str| {
        (tokenizer["added_tokens"].as_array().into_iter().flatten())
            .find(|token| token["content"] == content)
            .and_then(|token| token["id"].as_i64())
            .and_then(|id| i32::try_from(id).ok())
            .ok_or_else(|| {
                MmError::invalid_input(format!("llama4: tokenizer.json lacks {content}"))
            })
    };
    let vision = &config["vision_config"];
    let (patch, shuffle) = (
        vision["patch_size"].as_u64(),
        vision["pixel_shuffle_ratio"].as_f64(),
    );
    let size = knobs.get("size").and_then(Value::as_object);
    let tile = (size.and_then(|size| size.get("height")))
        .filter(|height| size.and_then(|size| size.get("width")) == Some(height))
        .and_then(Value::as_u64);
    let (Some(patch), Some(shuffle), Some(tile)) = (patch, shuffle, tile) else {
        return Err(MmError::invalid_input(
            "llama4: needs vision_config.patch_size and pixel_shuffle_ratio, and a square size",
        ));
    };
    // `Llama4Processor` counts with its own patch size; the vision tower makes
    // one count only, so a processor_config.json that disagrees is refused.
    for (key, value) in &sources.processor {
        let honored = match key.as_str() {
            "image_processor" => true,
            "processor_class" => value == "Llama4Processor",
            "patch_size" => value.as_u64() == Some(patch),
            "image_token" | "fake_image_token" => value == "<|image|>",
            "start_of_image_token" => value == "<|image_start|>",
            "end_of_image_token" => value == "<|image_end|>",
            "patch_token" => value == "<|patch|>",
            "tile_x_separator_token" => value == "<|tile_x_separator|>",
            "tile_y_separator_token" => value == "<|tile_y_separator|>",
            "pixel_shuffle_ratio" => value.as_f64() == Some(shuffle),
            _ => value.is_null(),
        };
        if !honored {
            return Err(MmError::unsupported(format!(
                "llama4: processor_config.json {key} = {value} cannot be honored"
            )));
        }
    }
    let downsample = (1.0 / (shuffle * shuffle)).round() as u64;
    if patch == 0 || downsample == 0 || tile % patch != 0 {
        return Err(MmError::invalid_input(
            "llama4: the tile must be a whole number of patches",
        ));
    }
    let spec = serde_json::from_value(json!({
        "image_start_id": id("<|image_start|>")?,
        "image_end_id": id("<|image_end|>")?,
        "image_id": id("<|image|>")?,
        "patch_id": id("<|patch|>")?,
        "tile_x_separator_id": id("<|tile_x_separator|>")?,
        "tile_y_separator_id": id("<|tile_y_separator|>")?,
        "tile_size": tile,
        "max_patches": knobs.get("max_patches").unwrap_or(&json!(16)),
        "resize_to_max_canvas": knobs.get("resize_to_max_canvas").unwrap_or(&json!(false)),
        "tokens_per_tile": (tile / patch).pow(2) / downsample,
        // Llama4ImageProcessor's defaults.
        "image_mean": knobs.get("image_mean").unwrap_or(&json!([0.5, 0.5, 0.5])),
        "image_std": knobs.get("image_std").unwrap_or(&json!([0.5, 0.5, 0.5])),
    }))
    .map_err(|error| {
        MmError::invalid_input_with_source(
            "llama4: preprocessor_config.json lacks a valid field",
            error,
        )
    })?;
    if config["image_token_index"].as_i64() != Some(i64::from(id("<|patch|>")?)) {
        return Err(MmError::invalid_input(
            "llama4: config.json image_token_index must be the <|patch|> id",
        ));
    }
    Llama4Processor::new(Llama4Spec::clone(&spec))?;
    Ok(spec)
}

/// LLaVA-NeXT (`model_type: llava_next`): the fields of [`resolve_llava_fields`]
/// and the image processor's grid pinpoints. The model unpads the tiles with
/// its own pinpoints and tile (`vision_config.image_size`), so both must be the
/// processor's.
fn resolve_llava_next(
    config: &Value,
    sources: &ProcessorSources,
    processor_file: bool,
) -> Result<LlavaNextSpec> {
    let (llava, knobs) = resolve_llava_fields(&LLAVA_NEXT, config, sources, processor_file)?;
    // LlavaNextConfig and LlavaNextImageProcessor default to the same grid.
    let effective = |pinpoints: Option<&Value>| {
        (pinpoints.filter(|pinpoints| !pinpoints.is_null()).cloned()).unwrap_or_else(|| {
            json!([[336, 672], [672, 336], [672, 672], [1008, 336], [336, 1008]])
        })
    };
    let pinpoints = effective(knobs.get("image_grid_pinpoints"));
    if effective(config.get("image_grid_pinpoints")) != pinpoints {
        return Err(MmError::unsupported(
            "llava_next: config.json and the image processor must give the same image_grid_pinpoints",
        ));
    }
    if config["vision_config"]["image_size"] != llava.shortest_edge {
        return Err(MmError::unsupported(
            "llava_next: vision_config.image_size must equal size.shortest_edge",
        ));
    }
    let image_grid_pinpoints = serde_json::from_value(pinpoints).map_err(|error| {
        MmError::invalid_input_with_source(
            "llava_next: image_grid_pinpoints must be [height, width] pairs",
            error,
        )
    })?;
    let spec = LlavaNextSpec {
        image_token_id: llava.image_token_id,
        patch_size: llava.patch_size,
        num_additional_image_tokens: llava.num_additional_image_tokens,
        vision_feature_select_strategy: llava.vision_feature_select_strategy,
        shortest_edge: llava.shortest_edge,
        crop_size: llava.crop_size,
        image_grid_pinpoints,
        image_mean: llava.image_mean,
        image_std: llava.image_std,
        resample: llava.resample,
    };
    LlavaNextProcessor::new(spec.clone())?;
    Ok(spec)
}

/// Image processor knobs of Gemma 4 with one honored value. The others with a
/// value are `patch_size`, `pooling_kernel_size` and `max_soft_tokens`, and
/// `image_mean`, `image_std` and `image_seq_length`, which the image
/// processor does not read with `do_normalize` off.
const GEMMA4_PINNED: &[(&str, Predicate)] = &[
    ("do_resize", |v| v.as_bool() == Some(true)),
    ("do_rescale", |v| v.as_bool() == Some(true)),
    ("do_normalize", |v| {
        v.is_null() || v.as_bool() == Some(false)
    }),
    ("do_convert_rgb", |v| {
        v.is_null() || v.as_bool() == Some(true)
    }),
    ("resample", |v| v.as_i64() == Some(3)),
    ("rescale_factor", |v| v.as_f64() == Some(1.0 / 255.0)),
];

/// `gemma4` and `gemma4_unified`: the ids from `config.json`, the knobs from
/// the image processor, with `Gemma4ImageProcessor`'s defaults.
fn resolve_gemma4(
    config: &Value,
    sources: &ProcessorSources,
    selectors: &[Option<&Map<String, Value>>],
) -> Result<Gemma4Spec> {
    let unified = config["model_type"] == "gemma4_unified";
    let (processor, image_processors): (&str, &[&str]) = if unified {
        (
            "Gemma4UnifiedProcessor",
            &[
                "Gemma4UnifiedImageProcessor",
                "Gemma4UnifiedImageProcessorFast",
            ],
        )
    } else {
        (
            "Gemma4Processor",
            &[
                "Gemma4ImageProcessor",
                "Gemma4ImageProcessorFast",
                "Gemma4ImageProcessorPil",
            ],
        )
    };
    // AutoProcessor reads the documents up to the first that names a processor
    // class. Each AutoProcessor entry among them replaces the earlier one, and a
    // null entry clears it. It reads config.json last, through AutoConfig, which
    // a remote config class replaces.
    let named = |value: Option<&Value>| value.filter(|value| !value.is_null()).cloned();
    let remote = |document: &Map<String, Value>, key: &str| {
        named(
            document
                .get("auto_map")
                .and_then(|auto_map| auto_map.get(key)),
        )
    };
    let files = selectors
        .iter()
        .flatten()
        .map(|document| (*document, false));
    let mut remote_processor = None;
    for (document, last) in files.chain(config.as_object().map(|document| (document, true))) {
        if let Some(entry) =
            (document.get("auto_map")).and_then(|auto_map| auto_map.get("AutoProcessor"))
        {
            remote_processor = named(Some(entry));
        }
        if let Some(class) = remote(document, "AutoConfig").filter(|_| last) {
            return Err(MmError::unsupported(format!(
                "gemma4: auto_map class {class} cannot be honored"
            )));
        }
        if let Some(class) = named(document.get("processor_class")) {
            if class != processor {
                return Err(MmError::unsupported(format!(
                    "gemma4: processor class {class} cannot be honored"
                )));
            }
            break;
        }
    }
    if let Some(class) = remote_processor {
        return Err(MmError::unsupported(format!(
            "gemma4: auto_map class {class} cannot be honored"
        )));
    }
    let knobs = sources.image_knobs()?;
    // AutoImageProcessor reads config.json, through AutoConfig, only when the
    // image settings name no image_processor_type. An AutoImageProcessor entry
    // there replaces the one in the image settings, and a null entry clears it.
    let mut remote_image = remote(knobs, "AutoImageProcessor");
    let fallback = config
        .as_object()
        .filter(|_| named(knobs.get("image_processor_type")).is_none());
    if let Some(document) = fallback {
        if let Some(entry) =
            (document.get("auto_map")).and_then(|auto_map| auto_map.get("AutoImageProcessor"))
        {
            remote_image = named(Some(entry));
        }
        if let Some(class) = remote(document, "AutoConfig") {
            return Err(MmError::unsupported(format!(
                "gemma4: auto_map class {class} cannot be honored"
            )));
        }
        if let Some(class) = named(document.get("image_processor_type")).filter(|class| {
            !class
                .as_str()
                .is_some_and(|name| image_processors.contains(&name))
        }) {
            return Err(MmError::unsupported(format!(
                "gemma4: image processor class {class} cannot be honored"
            )));
        }
    }
    if let Some(class) = remote_image {
        return Err(MmError::unsupported(format!(
            "gemma4: auto_map class {class} cannot be honored"
        )));
    }
    // The checks above own the `owned` entries; another entry selects nothing
    // only when it is null.
    let inactive = |value: &Value, owned: &[&str]| {
        (value.as_object()).map_or(value.is_null(), |entries| {
            (entries.iter()).all(|(key, value)| owned.contains(&key.as_str()) || value.is_null())
        })
    };
    for (knob, value) in knobs {
        let honored = match GEMMA4_PINNED.iter().find(|(name, _)| name == knob) {
            Some((_, honored)) => honored(value),
            None => match knob.as_str() {
                "image_processor_type" => {
                    value.is_null()
                        || (value.as_str()).is_some_and(|name| image_processors.contains(&name))
                }
                "auto_map" => inactive(value, &["AutoProcessor", "AutoImageProcessor"]),
                "patch_size"
                | "pooling_kernel_size"
                | "max_soft_tokens"
                | "image_mean"
                | "image_std"
                | "image_seq_length"
                | "processor_class" => true,
                _ => value.is_null(),
            },
        };
        if !honored {
            return Err(MmError::unsupported(format!(
                "gemma4: image processor knob {knob} = {value} cannot be honored"
            )));
        }
    }
    // The prompt takes each image's own count, so `image_seq_length` is unread,
    // as are the video and audio settings.
    for (key, value) in &sources.processor {
        let honored = match key.as_str() {
            "processor_class" | "image_processor" | "video_processor" | "feature_extractor"
            | "image_seq_length" | "audio_seq_length" | "audio_ms_per_token" => true,
            "auto_map" => inactive(value, &["AutoProcessor"]),
            _ => value.is_null(),
        };
        if !honored {
            return Err(MmError::unsupported(format!(
                "gemma4: processor_config.json {key} = {value} cannot be honored"
            )));
        }
    }
    let knob =
        |name: &str, default: u32| knobs.get(name).cloned().unwrap_or_else(|| json!(default));
    let fields = json!({
        "image_token_id": config["image_token_id"],
        "boi_token_id": config["boi_token_id"],
        "eoi_token_id": config["eoi_token_id"],
        "patch_size": knob("patch_size", 16),
        "pooling_kernel_size": knob("pooling_kernel_size", 3),
        "max_soft_tokens": knob("max_soft_tokens", 280),
        "merge_patches": unified,
    });
    let mut spec: Gemma4Spec = serde_json::from_value(fields).map_err(|error| {
        MmError::invalid_input_with_source(
            "gemma4: config.json (image_token_id, boi_token_id, eoi_token_id) or the image \
             processor (patch_size, pooling_kernel_size, max_soft_tokens) lacks a valid field",
            error,
        )
    })?;
    spec.resample = default_resampler(knobs);
    // A video setting never fails a resolve: an unhonored block leaves video off. vLLM wraps
    // frames in the ids of the config that `configuration_files` selects for its version.
    let versioned = (config.get("configuration_files")).is_some_and(|files| {
        (files.as_array()).is_none_or(|files| files.iter().any(|file| *file != "config.json"))
    });
    spec.video = (sources.video.as_ref())
        .filter(|_| !versioned)
        .and_then(|video| resolve_gemma4_video(&spec, video, config).ok());
    // The vision tower takes patches only at the geometry of config.json
    // vision_config; gemma4_unified takes each merged window of patches.
    let vision = |key: &str, default: u64| match &config["vision_config"][key] {
        Value::Null => Ok(default),
        value => value.as_u64().ok_or_else(|| {
            MmError::invalid_input(format!(
                "gemma4: config.json vision_config.{key} = {value} is not a size"
            ))
        }),
    };
    let (patch, kernel) = (vision("patch_size", 16)?, vision("pooling_kernel_size", 3)?);
    let (spec_patch, spec_kernel) = (
        u64::from(spec.patch_size),
        u64::from(spec.pooling_kernel_size),
    );
    let fits = if unified {
        spec_patch * spec_kernel == patch * kernel
    } else {
        (spec_patch, spec_kernel) == (patch, kernel)
    };
    if !fits {
        return Err(MmError::invalid_input(format!(
            "gemma4: image processor patch_size {spec_patch} and pooling_kernel_size \
             {spec_kernel} do not fit config.json vision_config ({patch}, {kernel})"
        )));
    }
    Gemma4Processor::new(spec.clone())?;
    Ok(spec)
}

/// Knobs of the HY4-VL image processor with one honored value.
const HY_V4_VL_PINNED: &[(&str, Predicate)] = &[
    ("do_resize", |v| v.as_bool() == Some(true)),
    ("do_rescale", |v| v.as_bool() == Some(true)),
    ("do_normalize", |v| v.as_bool() == Some(true)),
    ("do_convert_rgb", |v| v.as_bool() == Some(true)),
    ("rescale_factor", |v| v.as_f64() == Some(1.0 / 255.0)),
    ("temporal_patch_size", |v| v.as_u64() == Some(1)),
    ("spatial_patch_size", |v| v.as_u64() == Some(1)),
    // vLLM resizes LANCZOS as BICUBIC.
    ("resample", |v| matches!(v.as_u64(), Some(1 | 3))),
    ("resize_mode", |v| {
        v.is_null() || v.as_str() == Some("stretch")
    }),
    // On another device, torchvision resizes with another kernel.
    ("device", |v| v.is_null() || v.as_str() == Some("cpu")),
    // `AutoImageProcessor` reads a null class as missing.
    ("image_processor_type", |v| {
        v.is_null() || hy_v4_vl_image_class(v)
    }),
];

/// Knobs that the resolver reads, or that the image processor does not read.
/// `check_processor_class` checks a flat file's `processor_class`.
const HY_V4_VL_FREE: &[&str] = &[
    "processor_class",
    "patch_size",
    "merge_size",
    "size",
    "min_pixels",
    "max_pixels",
    "max_image_size",
    "pad_value",
    "image_mean",
    "image_std",
    "do_sample_frames",
    "fps",
    "num_frames",
    "max_frames",
    "min_frames",
    "return_metadata",
    "timestamp_token_per_frame",
    "timestamp_token_reserve",
    "video_max_image_size",
];

/// The classes that `AutoImageProcessor` loads as `HYV4VLImageProcessor`, with the
/// legacy `Fast` suffix.
fn hy_v4_vl_image_class(class: &Value) -> bool {
    matches!(
        class.as_str(),
        Some("HYV4VLImageProcessor" | "HYV4VLImageProcessorFast" | "HYV4VLImageProcessorPil")
    )
}

/// `HYV4FlashConfig` loads an `hy_v4_flash` config with a `vision_config` as
/// `hy_v4_flash_vl`, which takes the HY4-VL processor.
fn hy_v4_vl_model(config: &Value) -> bool {
    match config["model_type"].as_str() {
        Some("hy_v4_vl" | "hy_v4_flash_vl") => true,
        Some("hy_v4_flash") => !config["vision_config"].is_null(),
        _ => false,
    }
}

fn check_hy_v4_vl_knobs(knobs: &Map<String, Value>) -> Result<()> {
    for (knob, value) in knobs {
        let honored = match HY_V4_VL_PINNED.iter().find(|(name, _)| name == knob) {
            Some((_, honored)) => honored(value),
            None => HY_V4_VL_FREE.contains(&knob.as_str()) || value.is_null(),
        };
        if !honored {
            return Err(MmError::unsupported(format!(
                "hy_v4_vl: image processor knob {knob} = {value} cannot be honored"
            )));
        }
    }
    let Some(size) = knobs.get("size").filter(|size| !size.is_null()) else {
        return Ok(());
    };
    let size = size.as_object().ok_or_else(|| {
        MmError::invalid_input("hy_v4_vl: image processor size must be an object")
    })?;
    if let Some(key) = size
        .keys()
        .find(|key| !matches!(key.as_str(), "shortest_edge" | "longest_edge"))
    {
        return Err(MmError::unsupported(format!(
            "hy_v4_vl: image processor size key {key} is not recognized"
        )));
    }
    Ok(())
}

/// The token ids that vLLM's `HYV4VLProcessor` checks against the tokenizer, with the
/// defaults of `HYV4VLConfig`.
const HY_V4_VL_TOKEN_IDS: [(&str, i32); 7] = [
    ("image_start_token_id", 120118),
    ("image_end_token_id", 120119),
    ("image_token_id", 120120),
    ("image_newline_token_id", 120121),
    ("video_start_token_id", 120122),
    ("video_end_token_id", 120123),
    ("video_token_id", 120124),
];

/// `config.json`'s token id `key`, or the `HYV4VLConfig` default when the key is missing.
fn hy_v4_vl_token_id(config: &Value, key: &str) -> Value {
    let default = HY_V4_VL_TOKEN_IDS.iter().find(|(name, _)| *name == key);
    config
        .get(key)
        .cloned()
        .unwrap_or(json!(default.map(|(_, id)| id)))
}

/// `tokenizer.<name>` (`image_token`, `video_start_token` and so on) as transformers loads
/// `tokenizer_config.json` and the legacy `special_tokens_map.json`, if it names one.
fn hy_v4_vl_named_token(
    config: &Value,
    legacy: Option<&Value>,
    name: &str,
) -> Result<Option<String>> {
    const NAMED: &[&str] = &[
        "bos_token",
        "eos_token",
        "unk_token",
        "sep_token",
        "pad_token",
        "cls_token",
        "mask_token",
    ];
    // String `*_token` keys and an `extra_special_tokens` map replace
    // `model_specific_special_tokens` when they name a token.
    let extra = &config["extra_special_tokens"];
    let named = (config.as_object().into_iter().flatten()).any(|(key, value)| {
        key.ends_with("_token") && !NAMED.contains(&key.as_str()) && value.is_string()
    }) || extra.as_object().is_some_and(|extra| !extra.is_empty());
    let legacy_extra = legacy.and_then(|legacy| legacy["extra_special_tokens"].get(name));
    if let Some(token) = [extra.get(name), legacy_extra]
        .into_iter()
        .flatten()
        .find(|token| !token.is_string())
    {
        return Err(MmError::unsupported(format!(
            "hy_v4_vl: extra_special_tokens {name} {token} cannot be honored"
        )));
    }
    let mut token = match named {
        true => (extra.get(name)).or_else(|| config.get(name).filter(|token| token.is_string())),
        false => config["model_specific_special_tokens"].get(name),
    };
    if legacy_extra.is_some() {
        token = legacy_extra;
    }
    // `__init__` falls back to an AddedToken, or to the legacy file's token, which
    // replaces it.
    let late = match legacy.and_then(|legacy| legacy.get(name)) {
        Some(token) => Some(token).filter(|token| token.is_string() || token.is_object()),
        None => config
            .get(name)
            .filter(|token| token["__type"] == "AddedToken"),
    };
    token
        .or(late)
        .map(|token| {
            (token.as_str().or_else(|| token["content"].as_str()))
                .map(str::to_string)
                .ok_or_else(|| {
                    MmError::unsupported(format!(
                        "hy_v4_vl: tokenizer {name} {token} cannot be honored"
                    ))
                })
        })
        .transpose()
}

/// `hy_v4_vl`: the ids from `config.json`, with the defaults of `HYV4VLConfig`, and
/// the knobs of the image processor, with the defaults of `HYV4VLImageProcessor`.
/// The video processor is not read.
fn resolve_hy_v4_vl(config: &Value, sources: &ProcessorSources) -> Result<HyV4VlSpec> {
    let config = auto_config("hy_v4_vl", config)?;
    // transformers loads the versioned config that `configuration_files` names for its version.
    let versioned = &config["configuration_files"];
    if !versioned.is_null() {
        return Err(MmError::unsupported(format!(
            "hy_v4_vl: config.json configuration_files {versioned} cannot be honored"
        )));
    }
    for (key, value) in &sources.processor {
        let honored = match key.as_str() {
            "processor_class" | "image_processor" | "video_processor" => true,
            _ => value.is_null(),
        };
        if !honored {
            return Err(MmError::unsupported(format!(
                "hy_v4_vl: processor_config.json {key} = {value} cannot be honored"
            )));
        }
    }
    let knobs = sources.image_knobs()?;
    check_hy_v4_vl_knobs(knobs)?;
    if knobs.get("image_processor_type").is_none_or(Value::is_null) {
        check_model_class("hy_v4_vl", config, IMAGE_CLASS, hy_v4_vl_image_class)?;
    }
    // `HYV4VLImageProcessor.__init__`: min_pixels and max_pixels replace the bounds of
    // `size`, and a `size` replaces the class default whole.
    let size = knobs.get("size").filter(|size| !size.is_null());
    let bound = |knob: &str, edge: &str, default: u64| {
        (knobs.get(knob).filter(|value| !value.is_null()))
            .or(size.map(|size| &size[edge]))
            .cloned()
            .unwrap_or_else(|| json!(default))
    };
    let knob = |name: &str, default: Value| knobs.get(name).cloned().unwrap_or(default);
    // `HYV4VLConfig` defaults a missing token id.
    let id = |key: &str| hy_v4_vl_token_id(config, key);
    let fields = json!({
        "image_token_id": id("image_token_id"),
        "image_start_token_id": id("image_start_token_id"),
        "image_end_token_id": id("image_end_token_id"),
        "patch_size": knob("patch_size", json!(16)),
        "merge_size": knob("merge_size", json!(2)),
        "min_pixels": bound("min_pixels", "shortest_edge", 512 * 512),
        "max_pixels": bound("max_pixels", "longest_edge", 2048 * 2048),
        "image_mean": knob("image_mean", json!([0.48145466, 0.4578275, 0.40821073])),
        "image_std": knob("image_std", json!([0.26862954, 0.26130258, 0.27577711])),
    });
    // vLLM builds `HYV4VLVideoProcessor` from the image processor section too.
    let video = json!({
        "video_token_id": id("video_token_id"),
        "video_start_token_id": id("video_start_token_id"),
        "video_end_token_id": id("video_end_token_id"),
        "fps": knob("fps", json!(2)),
        "min_frames": knob("min_frames", json!(4)),
        "max_frames": knob("max_frames", json!(100)),
        "timestamp_token_per_frame": knob("timestamp_token_per_frame", json!(4)),
        "timestamp_token_reserve": knob("timestamp_token_reserve", json!(2000)),
        "video_max_image_size": knob("video_max_image_size", json!(1024)),
        "max_pixels": bound("max_pixels", "longest_edge", 33_554_432),
    });
    let mut spec: HyV4VlSpec = serde_json::from_value(fields).map_err(|error| {
        MmError::invalid_input_with_source(
            "hy_v4_vl: config.json (image_token_id, video_token_id) or the image processor \
             (patch_size, merge_size, size, image_mean, image_std) lacks a valid field",
            error,
        )
    })?;
    // vLLM's `HYV4VLProcessor` refuses a null token id.
    if let Some((key, _)) =
        (HY_V4_VL_TOKEN_IDS.iter()).find(|(key, _)| config.get(*key).is_some_and(Value::is_null))
    {
        return Err(MmError::unsupported(format!(
            "hy_v4_vl: config.json {key} = null cannot be honored"
        )));
    }
    spec.resample = default_resampler(knobs);
    // A video mode that the crate does not run leaves video off and images on. The video
    // processor defaults a missing mean or std to 0.5, and `num_frames` samples a count.
    if ["image_mean", "image_std"]
        .iter()
        .all(|key| knobs.contains_key(*key))
        && knobs.get("num_frames").is_none_or(Value::is_null)
    {
        spec.video = serde_json::from_value(video).ok();
        // An image id that names a video wrapper would read the wrapper as an image.
        let wrapper = ["video_start_token_id", "video_end_token_id"]
            .into_iter()
            .any(|key| id(key).as_i64() == Some(spec.image_token_id.into()));
        if wrapper || HyV4VlProcessor::new(spec.clone()).is_err() {
            spec.video = None;
        }
    }
    // The text embedding has `vocab_size` rows: a larger id fails the model. `HYV4VLConfig`
    // fills a missing text_config key from the top level, then from `HYV4Config`.
    let ids = [
        Some(spec.image_token_id),
        spec.image_start_token_id,
        spec.image_end_token_id,
        spec.video.as_ref().map(|video| video.video_token_id),
        (spec.video.as_ref()).and_then(|video| video.video_start_token_id),
        (spec.video.as_ref()).and_then(|video| video.video_end_token_id),
    ];
    let vocab = match (config["text_config"].get("vocab_size")).or(config.get("vocab_size")) {
        None => 120832,
        Some(size) => size.as_u64().ok_or_else(|| {
            MmError::invalid_input(format!(
                "hy_v4_vl: config.json vocab_size {size} is not a size"
            ))
        })?,
    };
    if let Some(id) =
        (ids.into_iter().flatten()).find(|&id| u64::try_from(id).map_or(true, |id| id >= vocab))
    {
        return Err(MmError::invalid_input(format!(
            "hy_v4_vl: token id {id} is outside vocab_size {vocab}"
        )));
    }
    // The vision tower takes patches only at the geometry of config.json vision_config.
    // `HYV4VLVisionConfig` defaults patch_size, spatial_merge_size and num_channels; it
    // defines no other key here.
    let vision = &config["vision_config"];
    let geometry = |key: &str, want: usize, default: Option<u64>| match vision.get(key) {
        None | Some(Value::Null) if default.is_none() => true,
        value => value.map_or(default, Value::as_u64) == Some(want as u64),
    };
    if !(geometry("patch_size", spec.patch_size, Some(16))
        && geometry("spatial_merge_size", spec.merge_size, Some(2))
        && geometry("num_channels", 3, Some(3))
        && geometry("temporal_patch_size", 1, None)
        && geometry("spatial_patch_size", 1, None)
        && geometry("cat_extra_token", 0, None))
    {
        return Err(MmError::unsupported(format!(
            "hy_v4_vl: config.json vision_config {vision} does not take the image processor's patches"
        )));
    }
    // Without the newline token, each image row has `cols` tokens, not `cols + 1`.
    if let Some(newline) = vision.get("use_image_newline_token")
        && newline != true
    {
        return Err(MmError::unsupported(format!(
            "hy_v4_vl: config.json vision_config use_image_newline_token {newline} cannot be honored"
        )));
    }
    Ok(spec)
}

/// Video processor knobs of Gemma 4 with one honored value. With a zero mean
/// and a unit std, `do_normalize` divides by 255.
const GEMMA4_VIDEO_PINNED: &[(&str, Predicate)] = &[
    ("video_processor_type", |v| {
        v.is_null() || v.as_str() == Some("Gemma4VideoProcessor")
    }),
    ("do_convert_rgb", |v| v.as_bool() == Some(true)),
    ("do_resize", |v| v.as_bool() == Some(true)),
    ("do_rescale", |v| v.as_bool() == Some(true)),
    ("do_normalize", |v| v.as_bool() == Some(true)),
    ("do_sample_frames", |v| v.as_bool() == Some(true)),
    ("resample", |v| v.as_i64() == Some(3)),
    ("rescale_factor", |v| v.as_f64() == Some(1.0 / 255.0)),
    ("image_mean", |v| channels(v, 0.0)),
    ("image_std", |v| channels(v, 1.0)),
];

fn channels(value: &Value, each: f64) -> bool {
    (value.as_array())
        .is_some_and(|values| values.len() == 3 && values.iter().all(|v| v.as_f64() == Some(each)))
}

/// The `video_processor` block of a `gemma4` checkpoint, with
/// `Gemma4VideoProcessor`'s defaults. Its frames take the image patch
/// geometry, so the block must agree with it.
fn resolve_gemma4_video(
    spec: &Gemma4Spec,
    video: &Value,
    config: &Value,
) -> Result<Gemma4VideoSpec> {
    let knobs = (video.as_object())
        .ok_or_else(|| MmError::invalid_input("gemma4: video_processor is not an object"))?;
    let known = [
        "patch_size",
        "pooling_kernel_size",
        "max_soft_tokens",
        "num_frames",
        "return_metadata",
    ];
    check_knobs("gemma4 video", knobs, &known, GEMMA4_VIDEO_PINNED)?;
    let knob =
        |name: &str, default: u32| knobs.get(name).cloned().unwrap_or_else(|| json!(default));
    for (name, default, image) in [
        ("patch_size", 16, spec.patch_size),
        ("pooling_kernel_size", 3, spec.pooling_kernel_size),
    ] {
        if knob(name, default) != json!(image) {
            return Err(MmError::unsupported(format!(
                "gemma4: video {name} differs from the image processor's {image}"
            )));
        }
    }
    let video: Gemma4VideoSpec = serde_json::from_value(json!({
        "video_token_id": config["video_token_id"],
        "max_soft_tokens": knob("max_soft_tokens", 70),
        "num_frames": knob("num_frames", 32),
    }))
    .map_err(|error| {
        MmError::invalid_input_with_source(
            "gemma4: config.json video_token_id or the video processor (max_soft_tokens, \
             num_frames) lacks a valid field",
            error,
        )
    })?;
    Gemma4Processor::new(Gemma4Spec {
        video: Some(video.clone()),
        ..spec.clone()
    })?;
    Ok(video)
}

/// The remote code that MiniMax-M3 checkpoints name in `auto_map`: the classes whose
/// rules [`MiniMaxM3Processor`] follows.
const MINIMAX_M3_CODE: &[(&str, &str)] = &[
    (
        "AutoConfig",
        "configuration_minimax_m3_vl.MiniMaxM3VLConfig",
    ),
    ("AutoProcessor", "processing_minimax.MiniMaxVLProcessor"),
    (
        "AutoImageProcessor",
        "image_processor.MiniMaxM3VLImageProcessor",
    ),
    (
        "AutoVideoProcessor",
        "video_processor.MiniMaxM3VLVideoProcessor",
    ),
];

/// Image processor knobs that do not change the token count: `_preprocess` reads
/// `size` and the pixel knobs only for pixels, and the rest not at all.
const MINIMAX_M3_INERT: &[&str] = &[
    "size",
    "image_mean",
    "image_std",
    "rescale_factor",
    "do_rescale",
    "do_normalize",
    "do_convert_rgb",
    "resample",
    "process_image_mode",
    "img_token_compression_config",
    "add_start_end_special_tokens",
    "disable_grouping",
    "return_tensors",
    "data_format",
    "device",
];

/// The keys of `special_tokens_map.json` that resolution models: the named special tokens.
const MINIMAX_M3_LEGACY_KEYS: &[&str] = &[
    "bos_token",
    "eos_token",
    "unk_token",
    "sep_token",
    "pad_token",
    "cls_token",
    "mask_token",
];

/// `auto_map` of `file`: every reference must be one of [`MINIMAX_M3_CODE`].
fn check_minimax_m3_code(file: &str, auto_map: &Value) -> Result<()> {
    let map = match auto_map {
        Value::Null => &Map::new(),
        Value::Object(map) => map,
        other => {
            return Err(MmError::unsupported(format!(
                "minimax_m3_vl: {file} auto_map {other} cannot be honored"
            )));
        }
    };
    for (key, class) in map {
        if !class.is_null()
            && !MINIMAX_M3_CODE.contains(&(key.as_str(), class.as_str().unwrap_or("")))
        {
            return Err(MmError::unsupported(format!(
                "minimax_m3_vl: {file} auto_map {key} = {class} cannot be honored"
            )));
        }
    }
    Ok(())
}

/// `minimax_m3_vl` (MiniMax-M3, MiniMax-M3.1-Flash): the checkpoint's remote-code
/// `MiniMaxVLProcessor` and `MiniMaxM3VLImageProcessor` with the knobs of the image
/// processor and their class defaults, the image token ids from `tokenizer.json`, and
/// the vision geometry of `config.json`.
fn resolve_minimax_m3(
    config: &Value,
    sources: &ProcessorSources,
    tokenizer_configs: &[Value; 2],
    tokenizer: &str,
) -> Result<MiniMaxM3Spec> {
    check_minimax_m3_code("config.json", &config["auto_map"])?;
    // transformers loads the versioned config that `configuration_files` names for its version.
    let versioned = &config["configuration_files"];
    if !versioned.is_null() {
        return Err(MmError::unsupported(format!(
            "minimax_m3_vl: config.json configuration_files {versioned} cannot be honored"
        )));
    }
    // These tokenizer_config.json keys override the image processor, truncate or pad the
    // expanded prompt, or name another tokenizer file.
    let overrides = [
        "do_resize",
        "patch_size",
        "merge_size",
        "max_pixels",
        "temporal_patch_size",
        "fast_tokenizer_files",
        "input_data_format",
        "truncation",
        "padding",
        "max_length",
        "tokenizer_file",
    ];
    // The tokenizer takes its `max_length` from these when they are set.
    let limits = [
        "tokenizer_truncation",
        "tokenizer_padding",
        "_json_truncation",
        "_json_padding",
    ];
    let has = |key: &str, set: fn(&Value) -> bool| {
        (tokenizer_configs.iter()).any(|doc| doc.get(key).is_some_and(set))
    };
    if let Some(key) = (overrides.iter().find(|key| has(key, |_| true)))
        .or_else(|| limits.iter().find(|key| has(key, |value| !value.is_null())))
    {
        return Err(MmError::unsupported(format!(
            "minimax_m3_vl: tokenizer_config.json {key} cannot be honored"
        )));
    }
    // `split_special_tokens` encodes the markers as text.
    if (tokenizer_configs.iter()).any(|doc| {
        !matches!(
            doc.get("split_special_tokens"),
            None | Some(Value::Bool(false))
        )
    }) {
        return Err(MmError::unsupported(
            "minimax_m3_vl: tokenizer split_special_tokens cannot be honored",
        ));
    }
    // A tokenizer class can install its own post-processor. AutoTokenizer takes a remote class
    // from an `auto_map` list or its `AutoTokenizer` entry, then the class of
    // tokenizer_config.json, then that of config.json.
    let auto_map = &tokenizer_configs[0]["auto_map"];
    if !(auto_map.is_null() || (auto_map.is_object() && auto_map["AutoTokenizer"].is_null())) {
        return Err(MmError::unsupported(format!(
            "minimax_m3_vl: tokenizer_config.json auto_map {auto_map} cannot be honored"
        )));
    }
    let class =
        (tokenizer_configs[0].get("tokenizer_class")).or_else(|| config.get("tokenizer_class"));
    if let Some(class) = class.filter(|class| {
        !matches!(
            class.as_str(),
            Some("PreTrainedTokenizerFast" | "TokenizersBackend")
        )
    }) {
        return Err(MmError::unsupported(format!(
            "minimax_m3_vl: tokenizer_class {class} cannot be honored"
        )));
    }
    for (key, value) in &sources.processor {
        let honored = match key.as_str() {
            "image_processor" | "video_processor" => true,
            "auto_map" => {
                check_minimax_m3_code("processor_config.json", value)?;
                true
            }
            "processor_class" => value == "MiniMaxVLProcessor",
            _ => value.is_null(),
        };
        if !honored {
            return Err(MmError::unsupported(format!(
                "minimax_m3_vl: processor_config.json {key} = {value} cannot be honored"
            )));
        }
    }
    let knobs = sources.image_knobs()?;
    let auto_map = knobs.get("auto_map").unwrap_or(&Value::Null);
    check_minimax_m3_code("the image processor", auto_map)?;
    // AutoImageProcessor reads config.json only when the image settings name no
    // image_processor_type. An AutoImageProcessor entry there, even a null one, replaces theirs.
    let mut image_processor = &auto_map["AutoImageProcessor"];
    if knobs.get("image_processor_type").is_none_or(Value::is_null)
        && let Some(entry) = config["auto_map"].get("AutoImageProcessor")
    {
        image_processor = entry;
    }
    let reference = image_processor.as_str().unwrap_or_default();
    if !MINIMAX_M3_CODE.contains(&("AutoImageProcessor", reference)) {
        return Err(MmError::unsupported(format!(
            "minimax_m3_vl: AutoImageProcessor {image_processor} cannot be honored"
        )));
    }
    for (knob, value) in knobs {
        let honored = match knob.as_str() {
            "processor_class" => value == "MiniMaxVLProcessor",
            "image_processor_type" => value.is_null() || value == "MiniMaxM3VLImageProcessor",
            "do_resize" => value == true,
            "temporal_patch_size" => value.as_u64().is_some_and(|size| size > 0),
            "auto_map" => true,
            "patch_size" | "merge_size" | "max_pixels" => !value.is_null(),
            knob => MINIMAX_M3_INERT.contains(&knob) || value.is_null(),
        };
        if !honored {
            return Err(MmError::unsupported(format!(
                "minimax_m3_vl: image processor knob {knob} = {value} cannot be honored"
            )));
        }
    }
    let tokenizer: MiniMaxM3Tokenizer = serde_json::from_str(tokenizer)
        .map_err(|error| MmError::invalid_input_with_source("invalid tokenizer.json", error))?;
    // tokenizers picks a post-processor by its fields, whatever its `type`. Only the
    // ByteLevel fields add no token around the expanded prompt.
    let byte_level = |processor: &Value| {
        processor.as_object().is_some_and(|fields| {
            fields.len() == 4
                && fields.get("type").is_some_and(|kind| kind == "ByteLevel")
                && (["add_prefix_space", "trim_offsets", "use_regex"].iter())
                    .all(|key| fields.get(*key).is_some_and(Value::is_boolean))
        })
    };
    if tokenizer.truncation.is_some()
        || tokenizer.padding.is_some()
        || (tokenizer.post_processor.as_ref()).is_some_and(|processor| !byte_level(processor))
    {
        return Err(MmError::unsupported(
            "minimax_m3_vl: truncation, padding or a post-processor in tokenizer.json cannot be honored",
        ));
    }
    // The tokenizer encodes a marker by its `model.vocab` id when the vocabulary has one.
    // transformers also adds each token that `tokenizer_config.json` names.
    let config_tokens = (tokenizer_configs.iter())
        .flat_map(|doc| doc.as_object().into_iter().flatten())
        .filter(|(key, _)| {
            key.ends_with("_token") || key.ends_with("_tokens") || *key == "added_tokens_decoder"
        })
        .flat_map(|(key, value)| match value {
            Value::Array(items) => items.iter().collect::<Vec<_>>(),
            Value::Object(map) if !key.ends_with("_token") => map.values().collect(),
            value => vec![value],
        })
        .filter_map(|value| {
            let content = value.as_str().or_else(|| value["content"].as_str())?;
            let flags = ["single_word", "lstrip", "rstrip"];
            Some((content, flags.iter().any(|flag| value[*flag] == true)))
        });
    let tokens: Vec<_> = (tokenizer.added_tokens.iter())
        .map(|token| {
            let flags = [token.single_word, token.lstrip, token.rstrip];
            (token.content.as_str(), flags.contains(&true))
        })
        .chain(config_tokens)
        .collect();
    let vocab = &tokenizer.model.vocab;
    let loaded = loaded_ids(
        vocab.len(),
        |content| vocab.get(content).copied(),
        (tokenizer.added_tokens.iter()).map(|token| token.content.as_str()),
    );
    let token_id = |marker: &str| {
        // A word-boundary or strip flag on the marker, or another token that holds it,
        // changes how the tokenizer encodes the marker and the text beside it.
        if (tokens.iter()).any(|(content, flagged)| match *content == marker {
            true => *flagged,
            false => content.contains(marker),
        }) {
            return Err(MmError::unsupported(format!(
                "minimax_m3_vl: a token flag or another token changes how the tokenizer encodes {marker}"
            )));
        }
        let Some(&id) = loaded.get(marker) else {
            return Err(MmError::invalid_input(format!(
                "tokenizer.json has no added token {marker}"
            )));
        };
        // Another piece at the marker's id puts image ids outside the images.
        if (vocab.iter().map(|(piece, at)| (piece.as_str(), *at)))
            .chain(loaded.iter().map(|(content, at)| (*content, *at)))
            .any(|(piece, at)| at == id && piece != marker)
        {
            return Err(MmError::invalid_input(format!(
                "minimax_m3_vl: text other than {marker} can take its id {id}"
            )));
        }
        Ok(id)
    };
    let knob = |name: &str, default: Value| knobs.get(name).cloned().unwrap_or(default);
    let spec: MiniMaxM3Spec = serde_json::from_value(json!({
        "image_token_id": token_id("]<]image[>[")?,
        "image_start_token_id": token_id("]<]start of image[>[")?,
        "image_end_token_id": token_id("]<]end of image[>[")?,
        // `MiniMaxM3VLImageProcessor`'s class defaults.
        "patch_size": knob("patch_size", json!(14)),
        "merge_size": knob("merge_size", json!(2)),
        "max_pixels": knob("max_pixels", json!(451584)),
    }))
    .map_err(|error| {
        MmError::invalid_input_with_source(
            "minimax_m3_vl: the image processor's patch_size, merge_size or max_pixels is invalid",
            error,
        )
    })?;
    MiniMaxM3Processor::new(spec.clone())?;
    // The model fills the positions of `image_token_index`, which `MiniMaxVLBaseConfig`
    // defaults to 200025. The transformers config, used without an AutoConfig reference, sets it
    // from its alias `image_token_id`.
    let index = (config.get("image_token_index").cloned()).unwrap_or(json!(200025));
    let declared = [
        ("image_token_index", Some(&index)),
        ("image_token_id", config.get("image_token_id")),
    ];
    for (key, model_id) in declared {
        if let Some(model_id) = model_id
            && *model_id != spec.image_token_id
        {
            return Err(MmError::invalid_input(format!(
                "minimax_m3_vl: config.json {key} {model_id} is not the tokenizer's \
                 ]<]image[>[ id {}",
                spec.image_token_id
            )));
        }
    }
    // The vision tower embeds `vision_config.patch_size` patches and merges the cells of
    // `img_token_compression_config`. Without an AutoConfig reference, the transformers vision
    // config defaults the patch to 14. The checkpoint's config keeps `vision_config` as a plain
    // config, which has no patch default.
    let default_patch = config["auto_map"]["AutoConfig"]
        .is_null()
        .then(|| json!(14));
    let Some(patch) = (config["vision_config"].get("patch_size").cloned()).or(default_patch) else {
        return Err(MmError::unsupported(
            "minimax_m3_vl: config.json vision_config sets no patch_size",
        ));
    };
    let merges = [
        &config["img_token_compression_config"],
        &config["vision_config"]["img_token_compression_config"],
    ];
    let merged = |merge: &&Value| {
        merge.is_null() || merge["image_token_compression_method"] == "patch_merge"
    };
    // SGLang reads the sizes in `vision_config.img_token_compression_config` and vLLM reads them
    // in `vision_config`. Both use 2 for a size that the file leaves out.
    let sizes = |key: &str| {
        [merges[0], merges[1], &config["vision_config"]]
            .map(|cell| cell.get(key).cloned().unwrap_or(json!(2)))
    };
    if patch != spec.patch_size
        || merges[0].is_null()
        || !merges.iter().all(merged)
        || sizes("spatial_merge_size")
            .iter()
            .any(|size| *size != spec.merge_size)
    {
        return Err(MmError::unsupported(format!(
            "minimax_m3_vl: config.json vision_config patch_size {patch} or \
             img_token_compression_config {} does not take {}x{} patches merged {}x{}",
            merges[0], spec.patch_size, spec.patch_size, spec.merge_size, spec.merge_size
        )));
    }
    // The image processor packs RGB pixels.
    if let Some(channels) = config["vision_config"].get("num_channels")
        && *channels != 3
    {
        return Err(MmError::unsupported(format!(
            "minimax_m3_vl: config.json vision_config num_channels {channels} is not 3"
        )));
    }
    // The vision tower unpacks the frames that the image processor packs in groups of
    // `temporal_patch_size`.
    let temporal = knob("temporal_patch_size", json!(2));
    if let Some(model) = sizes("temporal_patch_size")
        .into_iter()
        .find(|size| *size != temporal)
    {
        return Err(MmError::unsupported(format!(
            "minimax_m3_vl: image processor temporal_patch_size {temporal} is not the vision \
             tower's temporal_patch_size {model}"
        )));
    }
    Ok(spec)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::hy_v4_vl::HyV4VlVideoSpec;
    use crate::models::qwen_vl::Qwen3VlVideo;

    /// The shared reader ignores a repeated key that it does not read, as transformers takes
    /// the last one.
    #[test]
    fn the_shared_tokenizer_reader_ignores_repeated_unread_keys() {
        let json = r#"{"added_tokens": [{"id": 0, "content": "a", "special": true, "special": true}],
            "decoder": null, "decoder": {}, "version": "1.0", "version": "1.0"}"#;
        assert!(NemotronTokenizer::<serde::de::IgnoredAny>::parse(json).is_ok());
    }

    // Trimmed from Qwen/Qwen2.5-VL-7B-Instruct.
    const QWEN25_CONFIG: &str = r#"{
        "architectures": ["Qwen2_5_VLForConditionalGeneration"],
        "image_token_id": 151655, "video_token_id": 151656,
        "model_type": "qwen2_5_vl", "vision_config": {"patch_size": 14}
    }"#;
    const QWEN25_PREPROCESSOR: &str = r#"{
        "min_pixels": 3136, "max_pixels": 12845056,
        "patch_size": 14, "temporal_patch_size": 2, "merge_size": 2,
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711],
        "image_processor_type": "Qwen2VLImageProcessor",
        "processor_class": "Qwen2_5_VLProcessor"
    }"#;
    // Trimmed from Qwen/Qwen3-VL-8B-Instruct (a fast-processor dump: pixel
    // bounds under `size`, inert knobs serialized as null).
    const QWEN3_CONFIG: &str = r#"{
        "architectures": ["Qwen3VLForConditionalGeneration"],
        "image_token_id": 151655, "model_type": "qwen3_vl"
    }"#;
    const QWEN3_PREPROCESSOR: &str = r#"{
        "size": {"longest_edge": 16777216, "shortest_edge": 65536},
        "patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
        "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
        "do_resize": true, "do_rescale": true, "do_normalize": true,
        "do_convert_rgb": true, "do_center_crop": null, "do_pad": null,
        "resample": 3, "rescale_factor": 0.00392156862745098,
        "crop_size": null, "data_format": "channels_first", "device": null,
        "default_to_square": true, "disable_grouping": null,
        "input_data_format": null, "return_tensors": null,
        "processor_class": "Qwen3VLProcessor",
        "image_processor_type": "Qwen2VLImageProcessorFast"
    }"#;

    // Trimmed from Qwen/Qwen3.5-27B: Qwen3-VL's processor under a new model_type.
    const QWEN35_CONFIG: &str = r#"{
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "image_token_id": 248056, "model_type": "qwen3_5",
        "text_config": {"model_type": "qwen3_5_text"}
    }"#;
    const QWEN35_PREPROCESSOR: &str = r#"{
        "size": {"longest_edge": 16777216, "shortest_edge": 65536},
        "patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
        "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
        "processor_class": "Qwen3VLProcessor",
        "image_processor_type": "Qwen2VLImageProcessorFast"
    }"#;

    fn qwen_spec(config: &str, pre: &str) -> Result<QwenVlSpec> {
        spec_from_hf_configs(config, pre).map(|spec| match spec {
            ProcessorSpec::QwenVl(spec) => spec,
            _ => panic!("expected Qwen spec"),
        })
    }

    #[test]
    fn resolves_qwen25_vl() {
        let spec = qwen_spec(QWEN25_CONFIG, QWEN25_PREPROCESSOR).unwrap();
        assert_eq!(spec.image_token_id, 151655);
        assert_eq!(
            (spec.patch_size, spec.merge_size, spec.temporal_patch_size),
            (14, 2, 2)
        );
        assert_eq!((spec.min_pixels, spec.max_pixels), (3136, 12845056));
        assert_eq!(spec.image_mean, [0.48145466, 0.4578275, 0.40821073]);
        assert_eq!(spec.resample, Resampler::AtenU8);
        assert!(build_processor(ProcessorSpec::QwenVl(spec)).is_ok());
    }

    #[test]
    fn image_processor_classes_map_to_their_kernels() {
        use Resampler::{AtenU8, Pil};
        for (class, kernel) in [
            ("Glm5NextImageProcessor", Some(AtenU8)),
            ("Glm5NextImageProcessorPil", Some(Pil)),
            ("KimiK3VisionProcessor", Some(Pil)),
            ("NemotronH_Omni_Reasoning_V3ImageProcessor", None),
            ("PixtralImageProcessor", Some(AtenU8)),
            ("PixtralImageProcessorFast", Some(AtenU8)),
            ("PixtralImageProcessorPil", Some(Pil)),
            ("Qwen2VLImageProcessor", Some(AtenU8)),
            ("Qwen2VLImageProcessorFast", Some(AtenU8)),
            ("Qwen2VLImageProcessorPil", Some(Pil)),
            ("SiglipImageProcessor", None),
        ] {
            assert_eq!(image_processor_resampler(class), kernel, "{class}");
        }
    }

    #[test]
    fn resolves_qwen3_vl_size_edges() {
        let spec = qwen_spec(QWEN3_CONFIG, QWEN3_PREPROCESSOR).unwrap();
        assert_eq!((spec.min_pixels, spec.max_pixels), (65536, 16777216));
        assert_eq!(spec.patch_size, 16);
    }

    #[test]
    fn resolves_qwen35() {
        let spec = qwen_spec(QWEN35_CONFIG, QWEN35_PREPROCESSOR).unwrap();
        assert_eq!(spec.image_token_id, 248056);
        assert_eq!((spec.min_pixels, spec.max_pixels), (65536, 16777216));
        let moe = QWEN35_CONFIG.replace("qwen3_5", "qwen3_5_moe");
        assert!(qwen_spec(&moe, QWEN35_PREPROCESSOR).is_ok());
    }

    #[test]
    fn resolves_qwen4_and_refuses_other_remote_code() {
        let with_map =
            |map: &str| QWEN35_PREPROCESSOR.replacen('{', &format!(r#"{{"auto_map": {map},"#), 1);
        let pre = with_map(r#"{"AutoProcessor": "processing_qwen4.Qwen4VLProcessor"}"#);
        let config = QWEN35_CONFIG.replace("qwen3_5", "qwen4_moe");
        assert!(qwen_spec(&config, &pre).is_ok());
        let other = with_map(
            r#"{"AutoProcessor": "processing_qwen4.Qwen4VLProcessor",
                "AutoImageProcessor": "image_processing_x.XImageProcessor"}"#,
        );
        for (config, pre) in [(QWEN35_CONFIG, &pre), (&config, &other)] {
            assert!(
                matches!(qwen_spec(config, pre), Err(MmError::Unsupported { .. })),
                "{config} {pre}"
            );
        }
        // AutoProcessor takes the class from processor_config.json first.
        let dir = std::env::temp_dir().join(format!("mm-registry-qwen4-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let resolve = |config: &str, processor: &str| {
            std::fs::write(dir.join("config.json"), config).unwrap();
            std::fs::write(dir.join("preprocessor_config.json"), QWEN35_PREPROCESSOR).unwrap();
            std::fs::write(dir.join("processor_config.json"), processor).unwrap();
            spec_from_model_dir(&dir)
        };
        for processor in [
            pre.as_str(),
            r#"{"auto_map": {}}"#,
            r#"{"auto_map": {"AutoProcessor": null}}"#,
        ] {
            assert!(resolve(&config, processor).is_ok(), "{processor}");
        }
        let foreign = r#"{"auto_map": {"AutoProcessor": "processing_x.XProcessor"}}"#;
        let nested = format!(
            r#"{{"auto_map": {{"AutoProcessor": "processing_x.XProcessor"}},
                "image_processor": {QWEN35_PREPROCESSOR}}}"#
        );
        for config in [config.as_str(), QWEN35_CONFIG] {
            for refused in [
                resolve(config, foreign),
                resolve(config, &nested),
                spec_from_hf_configs(config, &nested),
            ] {
                assert!(
                    matches!(&refused, Err(MmError::Unsupported { message, .. })
                        if message == r#"processor_config.json AutoProcessor "processing_x.XProcessor" cannot be honored"#),
                    "{config}: {refused:?}"
                );
            }
        }
    }

    #[test]
    fn qwen_resolution_refuses_a_foreign_processor_class() {
        let dir =
            std::env::temp_dir().join(format!("mm-registry-qwen-class-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), QWEN3_CONFIG).unwrap();
        let resolve = |class: &str| {
            let nested = format!(
                r#"{{"image_processor": {QWEN3_PREPROCESSOR}, "processor_class": {class}}}"#
            );
            std::fs::write(dir.join("processor_config.json"), &nested).unwrap();
            [
                spec_from_hf_configs(QWEN3_CONFIG, &nested),
                spec_from_model_dir(&dir),
            ]
        };
        for class in ["null", r#""Qwen3VLProcessor""#] {
            for resolved in resolve(class) {
                assert!(matches!(resolved, Ok(ProcessorSpec::QwenVl(_))), "{class}");
            }
        }
        for refused in resolve(r#""LlavaProcessor""#) {
            assert!(
                matches!(&refused, Err(MmError::Unsupported { message, .. })
                    if message == r#"processor_config.json processor_class "LlavaProcessor" cannot be honored"#),
                "{refused:?}"
            );
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    // Trimmed from Qwen/Qwen3-Omni-30B-A3B-Instruct; its preprocessor file as shipped.
    const QWEN3_OMNI_CONFIG: &str = r#"{
        "architectures": ["Qwen3OmniMoeForConditionalGeneration"],
        "model_type": "qwen3_omni_moe",
        "thinker_config": {
            "audio_token_id": 151675, "image_token_id": 151655,
            "model_type": "qwen3_omni_moe_thinker", "video_token_id": 151656,
            "vision_config": {"patch_size": 16, "spatial_merge_size": 2}
        }
    }"#;
    const QWEN3_OMNI_PREPROCESSOR: &str = r#"{
        "dither": 0.0, "feature_extractor_type": "WhisperFeatureExtractor",
        "feature_size": 128, "hop_length": 160,
        "image_mean": [0.5, 0.5, 0.5],
        "image_processor_type": "Qwen2VLImageProcessor",
        "image_std": [0.5, 0.5, 0.5],
        "max_pixels": 12845056, "merge_size": 2, "min_pixels": 3136,
        "n_fft": 400, "n_samples": 4800000, "nb_max_frames": 30000,
        "padding_side": "right", "padding_value": 0.0, "patch_size": 16,
        "processor_class": "Qwen3OmniMoeProcessor",
        "return_attention_mask": true, "sampling_rate": 16000,
        "temporal_patch_size": 2
    }"#;

    #[test]
    fn qwen3_omni_resolves_its_image_processor() {
        let expected: QwenVlSpec = serde_json::from_str(
            r#"{
                "image_token_id": 151655, "patch_size": 16, "merge_size": 2,
                "temporal_patch_size": 2, "min_pixels": 3136, "max_pixels": 12845056,
                "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
                "resample": "aten_u8"
            }"#,
        )
        .unwrap();
        let spec = qwen_spec(QWEN3_OMNI_CONFIG, QWEN3_OMNI_PREPROCESSOR).unwrap();
        assert_eq!(format!("{spec:?}"), format!("{expected:?}"));
        assert!(build_processor(ProcessorSpec::QwenVl(spec)).is_ok());

        let dir = std::env::temp_dir().join(format!("mm-registry-omni-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), QWEN3_OMNI_CONFIG).unwrap();
        std::fs::write(
            dir.join("preprocessor_config.json"),
            QWEN3_OMNI_PREPROCESSOR,
        )
        .unwrap();
        let ProcessorSpec::QwenVl(spec) = spec_from_model_dir(&dir).unwrap() else {
            panic!("expected Qwen spec");
        };
        // A transformers v5 save nests the image knobs; they win over the flat file.
        let saved = QWEN3_OMNI_PREPROCESSOR.replace("12845056", "50176");
        let nested = format!(r#"{{"feature_extractor": {{}}, "image_processor": {saved}}}"#);
        std::fs::write(dir.join("processor_config.json"), nested).unwrap();
        let max_pixels = || match spec_from_model_dir(&dir) {
            Ok(ProcessorSpec::QwenVl(spec)) => spec.max_pixels,
            other => panic!("expected Qwen spec, got {other:?}"),
        };
        assert_eq!(max_pixels(), 50176);
        std::fs::remove_file(dir.join("preprocessor_config.json")).unwrap();
        assert_eq!(max_pixels(), 50176);
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(format!("{spec:?}"), format!("{expected:?}"));

        let resaved = QWEN3_OMNI_PREPROCESSOR.replacen('{', r#"{"chunk_length": 30,"#, 1);
        let spec = qwen_spec(QWEN3_OMNI_CONFIG, &resaved).unwrap();
        assert_eq!(format!("{spec:?}"), format!("{expected:?}"));
        let unknown = QWEN3_OMNI_PREPROCESSOR.replacen('{', r#"{"image_seq_length": 64,"#, 1);
        assert!(matches!(
            qwen_spec(QWEN3_OMNI_CONFIG, &unknown),
            Err(MmError::Unsupported { .. })
        ));
        let flat = QWEN3_OMNI_CONFIG.replace(r#""thinker_config": {"#, r#""thinker": {"#);
        assert!(matches!(
            qwen_spec(&flat, QWEN3_OMNI_PREPROCESSOR),
            Err(MmError::InvalidInput { .. })
        ));
    }

    /// The audio knobs are inert only beside Qwen3-Omni's audio feature extractor.
    #[test]
    fn audio_knobs_are_refused_for_other_qwen_models() {
        for knob in QWEN3_OMNI_AUDIO_KNOBS {
            let mut pre: Value = serde_json::from_str(QWEN25_PREPROCESSOR).unwrap();
            pre[*knob] = 1.into();
            assert!(
                matches!(
                    qwen_spec(QWEN25_CONFIG, &pre.to_string()),
                    Err(MmError::Unsupported { .. })
                ),
                "{knob} should refuse resolution"
            );
        }
    }

    /// `size` is type-checked even when the top-level pixel bounds make it
    /// redundant, as HF does.
    #[test]
    fn malformed_size_is_invalid() {
        let pre = QWEN25_PREPROCESSOR.replacen('{', r#"{"size": "invalid","#, 1);
        assert!(matches!(
            qwen_spec(QWEN25_CONFIG, &pre),
            Err(MmError::InvalidInput { .. })
        ));
    }

    #[test]
    fn null_required_settings_are_unsupported() {
        for knob in [
            "do_resize",
            "do_rescale",
            "do_normalize",
            "do_convert_rgb",
            "resample",
            "rescale_factor",
            "data_format",
            "image_processor_type",
        ] {
            let mut pre: Value = serde_json::from_str(QWEN25_PREPROCESSOR).unwrap();
            pre[knob] = Value::Null;
            assert!(
                matches!(
                    qwen_spec(QWEN25_CONFIG, &pre.to_string()),
                    Err(MmError::Unsupported { .. })
                ),
                "{knob}: null must not select a pipeline with different behavior"
            );
        }
    }

    #[test]
    fn null_optional_settings_preserve_the_spec() {
        let mut pre: Value = serde_json::from_str(QWEN25_PREPROCESSOR).unwrap();
        for knob in ["do_center_crop", "do_pad", "input_data_format", "device"] {
            pre[knob] = Value::Null;
        }
        let spec = qwen_spec(QWEN25_CONFIG, &pre.to_string()).unwrap();
        assert_eq!(spec.resample, Resampler::AtenU8);
        assert_eq!((spec.min_pixels, spec.max_pixels), (3136, 12845056));
        assert!(build_processor(ProcessorSpec::QwenVl(spec)).is_ok());
    }

    #[test]
    fn normalization_requires_exactly_three_numeric_entries() {
        for knob in ["image_mean", "image_std"] {
            for values in [
                serde_json::json!([0.48, null, 0.45, 0.40]),
                serde_json::json!([0.48, null, 0.40]),
                serde_json::json!([0.48, 0.45]),
                serde_json::json!([0.48, 0.45, 0.40, 0.50]),
            ] {
                let mut pre: Value = serde_json::from_str(QWEN25_PREPROCESSOR).unwrap();
                pre[knob] = values;
                assert!(
                    matches!(
                        qwen_spec(QWEN25_CONFIG, &pre.to_string()),
                        Err(MmError::InvalidInput { .. })
                    ),
                    "{knob} = {} must be rejected",
                    pre[knob]
                );
            }
        }
    }

    #[test]
    fn unsupported_size_keys_are_rejected_even_with_top_level_bounds() {
        let mut pre: Value = serde_json::from_str(QWEN25_PREPROCESSOR).unwrap();
        pre["size"] = serde_json::json!({
            "shortest_edge": 65536, "longest_edge": 16777216, "alien": 512
        });
        assert!(matches!(
            qwen_spec(QWEN25_CONFIG, &pre.to_string()),
            Err(MmError::Unsupported { .. })
        ));
    }

    #[test]
    fn unknown_model_type_is_unsupported() {
        let config = r#"{"model_type": "llava", "image_token_id": 32000}"#;
        assert!(matches!(
            spec_from_hf_configs(config, QWEN25_PREPROCESSOR),
            Err(MmError::Unsupported { .. })
        ));
    }

    /// Any knob the pipeline cannot mirror bit-exactly must refuse resolution,
    /// whether it is a disabled stage, a foreign kernel, or a knob this crate
    /// has never seen.
    #[test]
    fn unhonorable_or_unknown_knobs_are_refused() {
        let mut refused =
            vec![QWEN25_PREPROCESSOR.replace("Qwen2VLImageProcessor", "LlavaImageProcessor")];
        for knob in [
            r#""do_normalize": false"#,
            r#""do_center_crop": true"#,
            r#""resample": 2"#,
            r#""rescale_factor": 0.5"#,
            r#""device": "cuda""#,
            r#""pad_size": {"height": 512}"#,
        ] {
            refused.push(QWEN25_PREPROCESSOR.replacen('{', &format!("{{{knob},"), 1));
        }
        for pre in refused {
            assert!(
                matches!(
                    qwen_spec(QWEN25_CONFIG, &pre),
                    Err(MmError::Unsupported { .. })
                ),
                "{pre} should refuse resolution"
            );
        }
    }

    #[test]
    fn model_dir_resolution_reads_both_configs() {
        let dir = std::env::temp_dir().join(format!("mm-registry-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), QWEN25_CONFIG).unwrap();
        std::fs::write(dir.join("preprocessor_config.json"), QWEN25_PREPROCESSOR).unwrap();
        let ProcessorSpec::QwenVl(spec) = spec_from_model_dir(&dir).unwrap() else {
            panic!("expected Qwen spec");
        };
        assert_eq!(spec.max_pixels, 12845056);
        // A transformers v5 save beside the flat file: its nested values win, so
        // 800x600 is 54 tokens, as transformers and vLLM count it, not 609.
        let tokens = || {
            let processor = build_processor(spec_from_model_dir(&dir).unwrap()).unwrap();
            let image = crate::processor::MediaMetadata::Image {
                width: 800,
                height: 600,
            };
            processor.num_media_tokens(&image).unwrap()
        };
        assert_eq!(tokens(), 609);
        let small = QWEN25_PREPROCESSOR.replace("12845056", "50176");
        let nested =
            format!(r#"{{"image_processor": {small}, "processor_class": "Qwen2_5_VLProcessor"}}"#);
        std::fs::write(dir.join("processor_config.json"), nested).unwrap();
        assert_eq!(tokens(), 54);
        std::fs::remove_file(dir.join("preprocessor_config.json")).unwrap();
        assert_eq!(tokens(), 54);
        // `config.json` selects the family: a stray params.json changes nothing.
        for params in ["not json", r#"{"vision_encoder": {}}"#] {
            std::fs::write(dir.join("params.json"), params).unwrap();
            assert!(matches!(
                spec_from_model_dir(&dir),
                Ok(ProcessorSpec::QwenVl(_))
            ));
        }
        std::fs::remove_dir_all(&dir).unwrap();

        assert!(spec_from_model_dir(std::path::Path::new("/nonexistent")).is_err());
    }

    #[test]
    fn processor_sources_follow_the_transformers_order() {
        let dir = std::env::temp_dir().join(format!("mm-registry-sources-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let write = |name: &str, json: &Value| {
            std::fs::write(dir.join(name), json.to_string()).unwrap();
        };
        let flat = json!({"file": "flat", "video_processor": null});
        write("preprocessor_config.json", &flat);
        let expected = ProcessorSources {
            image: Some(flat.clone()),
            video: Some(flat.clone()),
            processor: Map::new(),
        };
        assert_eq!(processor_sources(&dir).unwrap(), expected);
        // A null entry counts as missing, so a flat document stays flat.
        let document = ProcessorSources::from_document(flat.clone());
        assert_eq!((document.image, document.video), (Some(flat.clone()), None));
        let nested = json!({
            "image_processor": null,
            "video_processor": {"file": "nested video"},
            "patch_size": 14
        });
        write("processor_config.json", &nested);
        let sources = processor_sources(&dir).unwrap();
        assert_eq!(sources.image, Some(flat));
        assert_eq!(sources.video, Some(json!({"file": "nested video"})));
        assert_eq!(Value::Object(sources.processor), nested);
        write(
            "preprocessor_config.json",
            &serde_json::from_str(QWEN25_PREPROCESSOR).unwrap(),
        );
        write(
            "processor_config.json",
            &json!({"image_processor": {"max_pixels": 50176}}),
        );
        assert_eq!(
            processor_sources(&dir).unwrap().image,
            Some(json!({"max_pixels": 50176}))
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    // Qwen/Qwen3.5-27B's video_preprocessor_config.json.
    const QWEN35_VIDEO_PREPROCESSOR: &str = r#"{
        "size": {"longest_edge": 25165824, "shortest_edge": 4096},
        "patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
        "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
        "processor_class": "Qwen3VLProcessor",
        "video_processor_type": "Qwen3VLVideoProcessor"
    }"#;

    // Qwen/Qwen3.5-0.8B's video processor after transformers 5.19.0 save_pretrained.
    const QWEN35_SAVED_VIDEO_PREPROCESSOR: &str = r#"{
        "do_convert_rgb": true, "do_normalize": true, "do_rescale": true,
        "do_resize": true, "do_sample_frames": true, "fps": 2,
        "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
        "max_frames": 768, "max_video_tokens": 768, "merge_size": 2,
        "min_frames": 4, "patch_size": 16, "resample": 3,
        "rescale_factor": 0.00392156862745098, "return_metadata": false,
        "size": {"longest_edge": 25165824, "shortest_edge": 4096},
        "temporal_patch_size": 2, "video_processor_type": "Qwen3VLVideoProcessor"
    }"#;

    #[test]
    fn model_dir_resolution_reads_the_qwen_video_config() {
        let dir = std::env::temp_dir().join(format!("mm-registry-video-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let resolve = |config: &str, video: &str| {
            std::fs::write(dir.join("config.json"), config).unwrap();
            std::fs::write(dir.join("preprocessor_config.json"), QWEN35_PREPROCESSOR).unwrap();
            std::fs::write(dir.join("video_preprocessor_config.json"), video).unwrap();
            spec_from_model_dir(&dir).map(|spec| match spec {
                ProcessorSpec::QwenVl(spec) => spec.video,
                _ => panic!("expected Qwen spec"),
            })
        };
        let config = |model_type: &str, [video, start, end]: [i32; 3]| {
            let ids = format!(
                r#"{{"video_token_id": {video}, "vision_start_token_id": {start},
                "vision_end_token_id": {end},"#
            );
            (QWEN35_CONFIG.replacen('{', &ids, 1))
                .replace("\"qwen3_5\"", &format!("\"{model_type}\""))
        };
        let saved_with_nulls = (QWEN35_SAVED_VIDEO_PREPROCESSOR)
            .replace(
                r#""do_sample_frames": true"#,
                r#""do_sample_frames": false"#,
            )
            .replacen('{', r#"{"num_frames": null, "video_metadata": null,"#, 1);
        let saved_with_null_flag = (QWEN35_SAVED_VIDEO_PREPROCESSOR)
            .replace(r#""do_sample_frames": true"#, r#""do_sample_frames": null"#);
        for (model_type, ids) in [
            ("qwen3_vl", [151656, 151652, 151653]),
            ("qwen3_vl_moe", [151656, 151652, 151653]),
            ("qwen3_5", [248057, 248053, 248054]),
            ("qwen3_5_moe", [248057, 248053, 248054]),
            ("qwen4_exp", [248057, 248053, 248054]),
        ] {
            for file in [
                QWEN35_VIDEO_PREPROCESSOR,
                QWEN35_SAVED_VIDEO_PREPROCESSOR,
                &saved_with_nulls,
                &saved_with_null_flag,
            ] {
                let video = resolve(&config(model_type, ids), file).unwrap().unwrap();
                assert_eq!(
                    [
                        video.video_token_id,
                        video.vision_start_token_id,
                        video.vision_end_token_id
                    ],
                    ids
                );
                assert_eq!(
                    video.processor,
                    Qwen3VlVideo::new(16, 2, 2, 4096, 25165824).unwrap()
                );
                assert_eq!((video.image_mean, video.image_std), ([0.5; 3], [0.5; 3]));
                assert!(!video.pre_resized);
                assert_eq!(
                    video.pre_sampled,
                    file.contains(r#""do_sample_frames": false"#)
                        || file.contains(r#""do_sample_frames": null"#)
                );
            }
        }
        let qwen35 = config("qwen3_5", [248057, 248053, 248054]);
        let qwen2 =
            QWEN35_VIDEO_PREPROCESSOR.replace("Qwen3VLVideoProcessor", "Qwen2VLVideoProcessor");
        for video in [
            QWEN35_SAVED_VIDEO_PREPROCESSOR.replace(r#""fps": 2"#, r#""fps": 1"#),
            QWEN35_SAVED_VIDEO_PREPROCESSOR.replace(r#""max_frames": 768"#, r#""max_frames": 64"#),
            QWEN35_SAVED_VIDEO_PREPROCESSOR
                .replace(r#""do_sample_frames": true"#, r#""do_sample_frames": 7"#),
            QWEN35_SAVED_VIDEO_PREPROCESSOR.replace(r#""do_resize": true"#, r#""do_resize": null"#),
            QWEN35_SAVED_VIDEO_PREPROCESSOR
                .replace(r#""do_resize": true"#, r#""do_resize": false"#),
            QWEN35_SAVED_VIDEO_PREPROCESSOR.replacen('{', r#"{"cap_pixels_per_frame": true,"#, 1),
            qwen2.clone(),
        ] {
            let direct = resolve_qwen_video(
                &serde_json::from_str(&qwen35).unwrap(),
                &serde_json::from_str(&video).unwrap(),
            );
            assert!(
                matches!(direct, Err(MmError::Unsupported { .. })),
                "{video}"
            );
            assert!(resolve(&qwen35, &video).unwrap().is_none(), "{video}");
        }
        for video in [
            QWEN35_SAVED_VIDEO_PREPROCESSOR.replace(r#""merge_size": 2"#, r#""merge_size": 1"#),
            QWEN35_SAVED_VIDEO_PREPROCESSOR.replace(
                r#""image_std": [0.5, 0.5, 0.5]"#,
                r#""image_std": [0, 0.5, 0.5]"#,
            ),
        ] {
            let direct = resolve_qwen_video(
                &serde_json::from_str(&qwen35).unwrap(),
                &serde_json::from_str(&video).unwrap(),
            );
            assert!(direct.is_ok(), "{video}");
            assert!(resolve(&qwen35, &video).unwrap().is_none(), "{video}");
        }
        let tower14 = qwen35.replacen('{', r#"{"vision_config": {"patch_size": 14},"#, 1);
        for (config, video) in [
            (&tower14, QWEN35_SAVED_VIDEO_PREPROCESSOR.to_string()),
            (
                &qwen35,
                QWEN35_SAVED_VIDEO_PREPROCESSOR
                    .replace(r#""patch_size": 16"#, r#""patch_size": 14"#),
            ),
            (
                &qwen35,
                QWEN35_SAVED_VIDEO_PREPROCESSOR
                    .replace(r#""temporal_patch_size": 2"#, r#""temporal_patch_size": 1"#),
            ),
        ] {
            let direct = resolve_qwen_video(
                &serde_json::from_str(config).unwrap(),
                &serde_json::from_str(&video).unwrap(),
            );
            assert!(
                matches!(direct, Err(MmError::InvalidInput { .. })),
                "{config} {video}"
            );
            assert!(
                resolve(config, &video).unwrap().is_none(),
                "{config} {video}"
            );
        }
        let direct = resolve_qwen_video(
            &serde_json::from_str(QWEN35_CONFIG).unwrap(),
            &serde_json::from_str(QWEN35_VIDEO_PREPROCESSOR).unwrap(),
        );
        assert!(matches!(direct, Err(MmError::InvalidInput { .. })));
        assert!(
            resolve(QWEN35_CONFIG, QWEN35_VIDEO_PREPROCESSOR)
                .unwrap()
                .is_none()
        );
        assert!(resolve(&qwen35, "{").unwrap().is_none());
        for video in [qwen2.as_str(), "{"] {
            assert!(resolve(QWEN25_CONFIG, video).unwrap().is_none());
        }
        std::fs::write(dir.join("config.json"), &qwen35).unwrap();
        std::fs::write(
            dir.join("video_preprocessor_config.json"),
            QWEN35_VIDEO_PREPROCESSOR,
        )
        .unwrap();
        let with_processor_config = |json: &str| {
            std::fs::write(dir.join("processor_config.json"), json).unwrap();
            match spec_from_model_dir(&dir).unwrap() {
                ProcessorSpec::QwenVl(spec) => spec.video,
                _ => panic!("expected Qwen spec"),
            }
        };
        let nested = |video: &str| format!(r#"{{"video_processor": {video}}}"#);
        let fps1 = QWEN35_SAVED_VIDEO_PREPROCESSOR.replace(r#""fps": 2"#, r#""fps": 1"#);
        assert!(with_processor_config(r#"{"processor_class": "Qwen3VLProcessor"}"#).is_some());
        assert!(with_processor_config(r#"{"video_processor": null}"#).is_some());
        assert!(with_processor_config(&nested(&fps1)).is_none());
        std::fs::remove_file(dir.join("video_preprocessor_config.json")).unwrap();
        assert!(with_processor_config(&nested(QWEN35_SAVED_VIDEO_PREPROCESSOR)).is_some());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    // Trimmed from moonshotai/Kimi-K3; the preprocessor config is complete.
    const KIMI_K3_CONFIG: &str = r#"{
        "architectures": ["KimiK3ForConditionalGeneration"],
        "model_type": "kimi_k3", "media_placeholder_token_id": 163605,
        "vision_config": {"patch_size": 14, "merge_kernel_size": [2, 2]}
    }"#;
    const KIMI_K3_PREPROCESSOR: &str = r#"{
        "media_proc_cfg": {
            "in_patch_limit": 65536, "patch_size": 14,
            "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
            "merge_kernel_size": 2, "fixed_output_tokens": null,
            "patch_limit_on_one_side": 512, "in_patch_limit_each_frame": 16384,
            "in_patch_limit_video": 655360, "sample_fps": 8.0,
            "max_num_frames_each_video": null, "temporal_merge_kernel_size": 4,
            "timestamp_mode": "hh:mm:ss.fff",
            "transparent_bg_config": {
                "pattern": "chessboard", "chessboard_square_size": 8,
                "chessboard_square_on_top_left": true,
                "chessboard_white_value": 255, "chessboard_gray_value": 180
            },
            "transparent_bg_fill_stage": "after_resize",
            "config_type": "media_proc.processors.moonvit.MoonViTMediaProcessorConfig"
        },
        "auto_map": {
            "AutoProcessor": "kimi_k3_processor.KimiK3Processor",
            "AutoImageProcessor": "kimi_k3_vision_processing.KimiK3VisionProcessor"
        }
    }"#;

    fn kimi_spec(config: &str, pre: &str) -> Result<crate::models::kimi_k3::KimiK3Spec> {
        spec_from_hf_configs(config, pre).map(|spec| match spec {
            ProcessorSpec::KimiK3(spec) => spec,
            _ => panic!("expected Kimi-K3 spec"),
        })
    }

    /// The shipped value of each knob is the only one the pipeline mirrors.
    #[test]
    fn kimi_k3_resolves_the_shipped_config_and_refuses_other_values() {
        let spec = kimi_spec(KIMI_K3_CONFIG, KIMI_K3_PREPROCESSOR).unwrap();
        assert!(build_processor(ProcessorSpec::KimiK3(spec.clone())).is_ok());

        let changed = |from: &str, to: &str| {
            let pre = KIMI_K3_PREPROCESSOR.replace(from, to);
            assert_ne!(pre, KIMI_K3_PREPROCESSOR, "{from}");
            pre
        };
        // The keys `save_pretrained` adds, and the nested file of transformers v5.
        let resaved = changed(
            r#""auto_map""#,
            r#""image_processor_type": "KimiK3VisionProcessor",
               "processor_class": "KimiK3Processor", "auto_map""#,
        );
        let nested = |outer: &str| format!(r#"{{"image_processor": {resaved}, {outer}}}"#);
        for pre in [&resaved, &nested(r#""processor_class": "KimiK3Processor""#)] {
            let resolved = kimi_spec(KIMI_K3_CONFIG, pre).unwrap();
            assert_eq!(format!("{resolved:?}"), format!("{spec:?}"));
        }
        for outer in [r#""processor_class": "X""#, r#""media_proc_cfg": {}"#] {
            assert!(
                matches!(
                    kimi_spec(KIMI_K3_CONFIG, &nested(outer)),
                    Err(MmError::Unsupported { .. })
                ),
                "{outer} should refuse resolution"
            );
        }

        let refused =
            |from: &str, to: &str| kimi_spec(KIMI_K3_CONFIG, &changed(from, to)).err().unwrap();
        // Only K2.5's save_pretrained writes num_frames_per_chunk.
        let error = refused(r#""auto_map""#, r#""num_frames_per_chunk": 4, "auto_map""#);
        assert!(
            matches!(&error, MmError::Unsupported { message, .. }
                if message == "kimi_k3 processor config key num_frames_per_chunk cannot be honored"),
            "{error:?}"
        );
        // Values the checkpoint runs and the pipeline does not mirror, and
        // knobs the resolver does not know.
        for (from, to) in [
            (
                r#""fixed_output_tokens": null"#,
                r#""fixed_output_tokens": 64"#,
            ),
            ("after_resize", "before_resize"),
            (r#""transparent_bg_fill_stage": "after_resize","#, ""),
            (r#""pattern": "chessboard""#, r#""pattern": "white""#),
            (r#""pattern": "chessboard","#, ""),
            (r#""chessboard_square_size": 8,"#, ""),
            ("moonvit.MoonViT", "other.Other"),
            ("vision_processing.KimiK3", "vision_processing.KimiK25"),
            (r#""in_patch_limit""#, r#""in_patch_limit_x""#),
            (
                r#""auto_map""#,
                r#""image_processor_type": "X", "auto_map""#,
            ),
            (r#""auto_map""#, r#""processor_class": "X", "auto_map""#),
        ] {
            assert!(
                matches!(refused(from, to), MmError::Unsupported { .. }),
                "{to:?} should refuse resolution"
            );
        }
        // Without a background config the checkpoint drops alpha.
        let mut pre: Value = serde_json::from_str(KIMI_K3_PREPROCESSOR).unwrap();
        pre["media_proc_cfg"]["transparent_bg_config"] = Value::Null;
        assert!(matches!(
            kimi_spec(KIMI_K3_CONFIG, &pre.to_string()),
            Err(MmError::Unsupported { .. })
        ));
        // A config the checkpoint cannot run either.
        for (from, to) in [
            (
                r#""pattern": "chessboard","#,
                r#""pattern": "chessboard", "square": 8,"#,
            ),
            (r#""patch_size": 14,"#, ""),
            (r#""fixed_output_tokens": null,"#, ""),
        ] {
            assert!(
                matches!(refused(from, to), MmError::InvalidInput { .. }),
                "{to:?} should refuse resolution"
            );
        }
        let config = KIMI_K3_CONFIG.replace("163605", "null");
        assert!(matches!(
            kimi_spec(&config, KIMI_K3_PREPROCESSOR),
            Err(MmError::InvalidInput { .. })
        ));
    }

    // Trimmed from moonshotai/Kimi-K2.5; the preprocessor config is complete.
    const KIMI_K25_CONFIG: &str = r#"{
        "architectures": ["KimiK25ForConditionalGeneration"],
        "model_type": "kimi_k25", "media_placeholder_token_id": 163605,
        "vision_config": {"patch_size": 14, "merge_kernel_size": [2, 2]}
    }"#;
    const KIMI_K25_PREPROCESSOR: &str = r#"{
        "auto_map": {
            "AutoProcessor": "kimi_k25_processor.KimiK25Processor",
            "AutoImageProcessor": "kimi_k25_vision_processing.KimiK25VisionProcessor"
        },
        "media_proc_cfg": {
            "in_patch_limit": 16384, "patch_size": 14,
            "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
            "merge_kernel_size": 2, "fixed_output_tokens": null,
            "patch_limit_on_one_side": 512, "in_patch_limit_each_frame": 4096,
            "in_patch_limit_video": null, "sample_fps": 2.0,
            "max_num_frames_each_video": null, "temporal_merge_kernel_size": 4,
            "timestamp_mode": "hh:mm:ss.fff",
            "config_type": "media_proc.processors.moonvit.MoonViTMediaProcessorConfig"
        }
    }"#;

    #[test]
    fn kimi_k25_resolves_the_shipped_config_and_refuses_other_values() {
        let resolve = |config: &str, pre: &str| match spec_from_hf_configs(config, pre) {
            Ok(ProcessorSpec::KimiK25(spec)) => Ok(spec),
            Ok(other) => panic!("expected Kimi-K2.5 spec, got {other:?}"),
            Err(error) => Err(error),
        };
        let spec = resolve(KIMI_K25_CONFIG, KIMI_K25_PREPROCESSOR).unwrap();
        assert_eq!(
            format!("{spec:?}"),
            "KimiK25Spec { image_token_id: 163605, patch_size: 14, merge_kernel_size: 2, \
             in_patch_limit: 16384, patch_limit_on_one_side: 512, image_mean: [0.5, 0.5, 0.5], \
             image_std: [0.5, 0.5, 0.5], fixed_output_tokens: None, exif_transpose: false }"
        );
        // save_pretrained nests the file and adds the video-only num_frames_per_chunk.
        let saved = KIMI_K25_PREPROCESSOR.replacen('{', r#"{"num_frames_per_chunk": 4,"#, 1);
        let saved =
            format!(r#"{{"image_processor": {saved}, "processor_class": "KimiK25Processor"}}"#);
        assert_eq!(
            format!("{:?}", resolve(KIMI_K25_CONFIG, &saved).unwrap()),
            format!("{spec:?}")
        );
        assert!(build_processor(ProcessorSpec::KimiK25(spec)).is_ok());

        let changed = |from: &str, to: &str| {
            let pre = KIMI_K25_PREPROCESSOR.replace(from, to);
            assert_ne!(pre, KIMI_K25_PREPROCESSOR, "{from}");
            resolve(KIMI_K25_CONFIG, &pre).err().unwrap()
        };
        // K2.5 drops alpha: a K3 composite knob is not a K2.5 knob.
        for (from, to) in [
            (
                r#""fixed_output_tokens": null"#,
                r#""fixed_output_tokens": 64"#,
            ),
            (
                r#""timestamp_mode""#,
                r#""transparent_bg_fill_stage": "after_resize", "timestamp_mode""#,
            ),
            ("vision_processing.KimiK25", "vision_processing.KimiK3"),
            ("moonvit.MoonViT", "other.Other"),
            (
                r#""auto_map""#,
                r#""image_processor_type": "KimiK3VisionProcessor", "auto_map""#,
            ),
        ] {
            assert!(
                matches!(changed(from, to), MmError::Unsupported { .. }),
                "{to:?} should refuse resolution"
            );
        }
        assert!(matches!(
            changed(r#""fixed_output_tokens": null,"#, ""),
            MmError::InvalidInput { .. }
        ));
    }

    // Trimmed from llava-hf/llava-1.5-7b-hf.
    const LLAVA_CONFIG: &str = r#"{
        "image_token_index": 32000, "model_type": "llava",
        "vision_config": {"image_size": 336, "model_type": "clip_vision_model", "patch_size": 14},
        "vision_feature_layer": -2, "vision_feature_select_strategy": "default"
    }"#;
    const LLAVA_PREPROCESSOR: &str = r#"{
        "crop_size": {"height": 336, "width": 336},
        "do_center_crop": true, "do_convert_rgb": true, "do_normalize": true,
        "do_rescale": true, "do_resize": true,
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_processor_type": "CLIPImageProcessor",
        "image_std": [0.26862954, 0.26130258, 0.27577711],
        "processor_class": "LlavaProcessor", "resample": 3,
        "rescale_factor": 0.00392156862745098, "size": {"shortest_edge": 336}
    }"#;

    #[test]
    fn llava_resolves_the_clip_pipeline_and_refuses_other_stages() {
        let spec = LlavaSpec {
            image_token_id: 32000,
            patch_size: 14,
            num_additional_image_tokens: 1,
            vision_feature_select_strategy: crate::models::llava::FeatureSelect::Default,
            shortest_edge: 336,
            crop_size: [336, 336],
            image_mean: [0.481_454_66, 0.457_827_5, 0.408_210_73],
            image_std: [0.268_629_54, 0.261_302_6, 0.275_777_1],
            resample: Resampler::AtenU8,
        };
        let resolved = |config: &str, pre: &str| match spec_from_hf_configs(config, pre) {
            Ok(ProcessorSpec::Llava(spec)) => Ok(spec),
            Ok(_) => panic!("expected a LLaVA spec"),
            Err(error) => Err(error),
        };
        assert_eq!(resolved(LLAVA_CONFIG, LLAVA_PREPROCESSOR).unwrap(), spec);
        // Without the type, transformers loads LlavaImageProcessor: the same
        // pixels. Without mean or std, the CLIP class defaults hold.
        for knob in [
            r#""image_processor_type": "CLIPImageProcessor","#,
            r#""image_mean": [0.48145466, 0.4578275, 0.40821073],"#,
        ] {
            let pre = LLAVA_PREPROCESSOR.replace(knob, "");
            assert_ne!(pre, LLAVA_PREPROCESSOR);
            assert_eq!(resolved(LLAVA_CONFIG, &pre).unwrap(), spec);
        }
        for (from, to) in [
            (r#""do_center_crop": true"#, r#""do_center_crop": false"#),
            (r#""resample": 3"#, r#""resample": 2"#),
            (r#""CLIPImageProcessor""#, r#""LlavaImageProcessor""#),
            (
                r#""do_resize": true"#,
                r#""do_resize": true, "do_pad": true"#,
            ),
            (r#""shortest_edge": 336"#, r#""height": 336, "width": 336"#),
        ] {
            let pre = LLAVA_PREPROCESSOR.replace(from, to);
            assert!(
                matches!(
                    resolved(LLAVA_CONFIG, &pre),
                    Err(MmError::Unsupported { .. })
                ),
                "{to:?} should refuse resolution"
            );
        }
        let siglip = LLAVA_CONFIG.replace("clip_vision_model", "siglip_vision_model");
        assert!(matches!(
            resolved(&siglip, LLAVA_PREPROCESSOR),
            Err(MmError::Unsupported { .. })
        ));
        let no_patch = LLAVA_CONFIG.replace(r#", "patch_size": 14"#, "");
        assert!(matches!(
            resolved(&no_patch, LLAVA_PREPROCESSOR),
            Err(MmError::InvalidInput { .. })
        ));

        // A transformers v5 save nests the image processor. Its counting fields
        // must agree with the model's.
        let saved = format!(
            r#"{{"image_processor": {LLAVA_PREPROCESSOR}, "image_token": "<image>",
                "num_additional_image_tokens": 1, "patch_size": 14,
                "processor_class": "LlavaProcessor", "vision_feature_select_strategy": "default"}}"#
        );
        assert_eq!(resolved(LLAVA_CONFIG, &saved).unwrap(), spec);
        for (from, to) in [
            (r#""patch_size": 14,"#, r#""patch_size": 16,"#),
            (r#""image_token": "<image>""#, r#""image_token": "<img>""#),
            (
                r#""num_additional_image_tokens": 1,"#,
                r#""num_additional_image_tokens": 0,"#,
            ),
        ] {
            assert!(matches!(
                resolved(LLAVA_CONFIG, &saved.replace(from, to)),
                Err(MmError::Unsupported { .. })
            ));
        }

        // A directory: processor_config.json is checked, and a nested image
        // processor wins over preprocessor_config.json, as in transformers v5.
        let dir = std::env::temp_dir().join(format!("mm-registry-llava-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), LLAVA_CONFIG).unwrap();
        std::fs::write(dir.join("preprocessor_config.json"), LLAVA_PREPROCESSOR).unwrap();
        std::fs::write(
            dir.join("processor_config.json"),
            r#"{"num_additional_image_tokens": 0, "patch_size": 14}"#,
        )
        .unwrap();
        let disagrees = spec_from_model_dir(&dir);
        std::fs::write(
            dir.join("processor_config.json"),
            saved.replace("336", "224"),
        )
        .unwrap();
        let nested_first = spec_from_model_dir(&dir);
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(matches!(disagrees, Err(MmError::Unsupported { .. })));
        assert!(matches!(
            nested_first,
            Ok(ProcessorSpec::Llava(LlavaSpec {
                crop_size: [224, 224],
                ..
            }))
        ));
    }

    #[test]
    fn llama4_resolves_from_a_model_dir_with_its_tokenizer() {
        // Trimmed from meta-llama/Llama-4-Scout-17B-16E-Instruct.
        let config = r#"{"model_type": "llama4", "image_token_index": 200092,
            "vision_config": {"patch_size": 14, "pixel_shuffle_ratio": 0.5}}"#;
        let pre = r#"{"do_convert_rgb": true, "do_normalize": true, "do_rescale": true,
            "do_resize": true, "image_mean": [0.5, 0.5, 0.5],
            "image_processor_type": "Llama4ImageProcessorFast", "image_std": [0.5, 0.5, 0.5],
            "max_patches": 16, "processor_class": "Llama4Processor", "resample": 2,
            "rescale_factor": 0.00392156862745098, "resize_to_max_canvas": false,
            "size": {"height": 336, "width": 336}}"#;
        let tokenizer = r#"{"added_tokens": [{"id": 200080, "content": "<|image_start|>"}, {"id": 200081, "content": "<|image_end|>"}, {"id": 200084, "content": "<|tile_x_separator|>"}, {"id": 200085, "content": "<|tile_y_separator|>"}, {"id": 200090, "content": "<|image|>"}, {"id": 200092, "content": "<|patch|>"}]}"#;
        assert!(matches!(
            spec_from_hf_configs(config, pre),
            Err(MmError::Unsupported { .. })
        ));
        let dir = std::env::temp_dir().join(format!("mm-registry-llama4-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), config).unwrap();
        std::fs::write(dir.join("tokenizer.json"), tokenizer).unwrap();
        let resolve = |pre: &str| {
            std::fs::write(dir.join("preprocessor_config.json"), pre).unwrap();
            spec_from_model_dir(&dir)
        };
        let shipped = resolve(pre);
        let bilinear = resolve(&pre.replace(r#""resample": 2"#, r#""resample": 3"#));
        std::fs::write(
            dir.join("processor_config.json"),
            r#"{"fake_image_token": "<|image|>", "image_token": "<|image|>", "patch_size": 28,
                "processor_class": "Llama4Processor"}"#,
        )
        .unwrap();
        let disagrees = resolve(pre);
        std::fs::remove_file(dir.join("preprocessor_config.json")).unwrap();
        std::fs::write(
            dir.join("processor_config.json"),
            format!(r#"{{"image_processor": {pre}, "patch_size": 14, "processor_class": "Llama4Processor"}}"#),
        )
        .unwrap();
        let saved = spec_from_model_dir(&dir);
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(matches!(disagrees, Err(MmError::Unsupported { .. })));
        assert!(matches!(&saved, Ok(ProcessorSpec::Llama4(spec)) if spec.tokens_per_tile == 144));
        let Ok(ProcessorSpec::Llama4(spec)) = shipped else {
            panic!("expected a Llama 4 spec");
        };
        assert_eq!(
            (
                spec.patch_id,
                spec.image_id,
                spec.tokens_per_tile,
                spec.max_patches
            ),
            (200092, 200090, 144, 16)
        );
        assert!(matches!(bilinear, Err(MmError::Unsupported { .. })));
    }

    // Trimmed from google/gemma-4-31B-it.
    const GEMMA4_CONFIG: &str = r#"{"model_type": "gemma4", "image_token_id": 258880,
        "boi_token_id": 255999, "eoi_token_id": 258882, "video_token_id": 258884}"#;
    const GEMMA4_PROCESSOR: &str = r#"{
        "audio_ms_per_token": 40, "audio_seq_length": 750,
        "feature_extractor": {"feature_extractor_type": "Gemma4AudioFeatureExtractor"},
        "image_processor": {"do_convert_rgb": true, "do_normalize": false, "do_rescale": true,
            "do_resize": true, "image_mean": [0, 0, 0],
            "image_processor_type": "Gemma4ImageProcessor", "image_seq_length": 280,
            "image_std": [1, 1, 1], "max_soft_tokens": 280, "patch_size": 16,
            "pooling_kernel_size": 3, "resample": 3, "rescale_factor": 0.00392156862745098},
        "image_seq_length": 280, "processor_class": "Gemma4Processor",
        "video_processor": {"video_processor_type": "Gemma4VideoProcessor"}
    }"#;
    const GEMMA4_TOKENIZER: &str = r#"{"added_tokens": [
        {"id": 255999, "content": "<|image>"}, {"id": 258880, "content": "<|image|>"},
        {"id": 258882, "content": "<image|>"}, {"id": 258884, "content": "<|video|>"}
    ], "model": {"vocab": {
        "<|image>": 255999, "<|image|>": 258880, "<image|>": 258882, "<|video|>": 258884
    }}}"#;

    const HY4_CONFIG: &str = include_str!("../tests/fixtures/hy_v4_vl/config.json");
    const HY4_PROCESSOR: &str = include_str!("../tests/fixtures/hy_v4_vl/processor_config.json");
    const HY4_IMAGE_TOKEN: &str = "<｜hy_image▁pad:opensource｜>";
    const HY4_IMAGE_START: &str = "<｜hy_image▁start:opensource｜>";
    const HY4_IMAGE_END: &str = "<｜hy_image▁end:opensource｜>";
    const HY4_IMAGE_NEWLINE: &str = "<｜hy_image▁newline:opensource｜>";
    const HY4_VIDEO_TOKEN: &str = "<｜hy_video▁pad:opensource｜>";

    /// The added tokens of tencent/Hy4 that name an image or a video.
    fn hy4_tokenizer() -> String {
        json!({"added_tokens": [
            {"id": 120118, "content": HY4_IMAGE_START},
            {"id": 120119, "content": HY4_IMAGE_END},
            {"id": 120120, "content": HY4_IMAGE_TOKEN},
            {"id": 120121, "content": HY4_IMAGE_NEWLINE},
            {"id": 120122, "content": "<｜hy_video▁start:opensource｜>"},
            {"id": 120123, "content": "<｜hy_video▁end:opensource｜>"},
            {"id": 120124, "content": HY4_VIDEO_TOKEN},
        ], "model": {"vocab": {
            HY4_IMAGE_START: 120118, HY4_IMAGE_END: 120119, HY4_IMAGE_TOKEN: 120120,
            HY4_IMAGE_NEWLINE: 120121, "<｜hy_video▁start:opensource｜>": 120122,
            "<｜hy_video▁end:opensource｜>": 120123, HY4_VIDEO_TOKEN: 120124,
        }}})
        .to_string()
    }

    #[test]
    fn hy_v4_flash_takes_the_hy4_vl_spec() {
        // tencent/Hy4-flash at 1e3e4005: Hy4's files with these values.
        let mut config: Value = serde_json::from_str(HY4_CONFIG).unwrap();
        config["model_type"] = json!("hy_v4_flash");
        let mut processor: Value = serde_json::from_str(HY4_PROCESSOR).unwrap();
        processor["processor_class"] = json!("HYV4FlashProcessor");
        let video = &mut processor["video_processor"];
        video["max_frames"] = json!(2048);
        video["max_pixels"] = json!(61_440_000);
        video["min_pixels"] = json!(16384);
        video["size"] = json!({"longest_edge": 61_440_000, "shortest_edge": 16384});
        // tencent/Hy4.1-flash at e0835510 adds these image values.
        let mut flash41 = processor.clone();
        flash41["image_processor"]["pad_value"] = json!(0);
        flash41["image_processor"]["resize_mode"] = json!("stretch");
        let mut padded = flash41.clone();
        padded["image_processor"]["resize_mode"] = json!("pad");
        let (config, processor) = (config.to_string(), processor.to_string());
        let dir =
            std::env::temp_dir().join(format!("mm-registry-hy4-flash-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), &config).unwrap();
        std::fs::write(dir.join("processor_config.json"), &processor).unwrap();
        std::fs::write(dir.join("tokenizer.json"), hy4_tokenizer()).unwrap();
        let from_dir = spec_from_model_dir(&dir);
        std::fs::remove_dir_all(&dir).unwrap();
        // The video knobs come from the image section, as `HYV4VLProcessor.from_pretrained`
        // reads them, so they are Hy4's.
        let Ok(ProcessorSpec::HyV4Vl(want)) = spec_from_hf_configs(HY4_CONFIG, HY4_PROCESSOR)
        else {
            panic!("tencent/Hy4 resolves no HY4-VL spec");
        };
        let flash_vl = config.replace(r#""hy_v4_flash""#, r#""hy_v4_flash_vl""#);
        for result in [
            spec_from_hf_configs(&config, &processor),
            spec_from_hf_configs(&flash_vl, &processor),
            spec_from_hf_configs(&config, &flash41.to_string()),
            from_dir,
        ] {
            assert!(
                matches!(&result, Ok(ProcessorSpec::HyV4Vl(spec)) if *spec == want),
                "{result:?}"
            );
        }
        assert!(matches!(
            spec_from_hf_configs(&config, &padded.to_string()),
            Err(MmError::Unsupported { message, .. })
                if message == r#"hy_v4_vl: image processor knob resize_mode = "pad" cannot be honored"#
        ));
        let mut text: Value = serde_json::from_str(&config).unwrap();
        text.as_object_mut().unwrap().remove("vision_config");
        assert!(matches!(
            spec_from_hf_configs(&text.to_string(), &processor),
            Err(MmError::Unsupported { message, .. })
                if message == r#"no native processor for model_type "hy_v4_flash""#
        ));
    }

    #[test]
    fn hy_v4_vl_dirs_take_the_auto_processor_class_in_transformers_order() {
        let dir = std::env::temp_dir().join(format!(
            "mm-registry-hy4-processor-class-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let mut processor: Value = serde_json::from_str(HY4_PROCESSOR).unwrap();
        processor.as_object_mut().unwrap().remove("processor_class");
        std::fs::write(dir.join("config.json"), HY4_CONFIG).unwrap();
        std::fs::write(dir.join("processor_config.json"), processor.to_string()).unwrap();
        std::fs::write(dir.join("tokenizer.json"), hy4_tokenizer()).unwrap();
        let resolve = |tokenizer_class: &str| {
            std::fs::write(
                dir.join("tokenizer_config.json"),
                json!({"processor_class": tokenizer_class, "image_token": HY4_IMAGE_TOKEN})
                    .to_string(),
            )
            .unwrap();
            spec_from_model_dir(&dir)
        };
        let (other, own) = (resolve("Qwen2VLProcessor"), resolve("HYV4VLProcessor"));
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(matches!(
            other,
            Err(MmError::Unsupported { message, .. })
                if message == r#"hy_v4_vl: processor class "Qwen2VLProcessor" cannot be honored"#
        ));
        let (Ok(ProcessorSpec::HyV4Vl(own)), Ok(ProcessorSpec::HyV4Vl(expected))) =
            (own, spec_from_hf_configs(HY4_CONFIG, HY4_PROCESSOR))
        else {
            panic!("expected HY4-VL specs");
        };
        assert_eq!(own, expected);
    }

    /// `tokenizer.<name>` of each token id as transformers 5.27 `AutoTokenizer` loads these
    /// files, else the token of the id.
    #[test]
    fn hy_v4_vl_dirs_take_the_tokens_of_the_tokenizer() {
        let dir = std::env::temp_dir().join(format!(
            "mm-registry-hy4-image-token-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), HY4_CONFIG).unwrap();
        std::fs::write(dir.join("processor_config.json"), HY4_PROCESSOR).unwrap();
        std::fs::write(dir.join("tokenizer.json"), hy4_tokenizer()).unwrap();
        let (pad, start, end) = (HY4_IMAGE_TOKEN, HY4_IMAGE_START, HY4_IMAGE_END);
        let rows = [
            (json!({"image_token": pad}), None, true),
            (json!({"image_token": start}), None, false),
            (json!({"image_start_token": end}), None, false),
            (
                json!({"image_start_token": {"__type": "AddedToken", "content": end}}),
                None,
                false,
            ),
            (
                json!({"image_token": pad, "extra_special_tokens": {"image_token": start}}),
                None,
                false,
            ),
            (
                json!({"extra_special_tokens": {"video_start_token": start}}),
                None,
                false,
            ),
            (
                json!({"model_specific_special_tokens": {"image_token": pad}}),
                None,
                true,
            ),
            (
                json!({"model_specific_special_tokens": {"image_start_token": end}}),
                None,
                false,
            ),
            // Another string token makes transformers ignore model_specific_special_tokens.
            (
                json!({"model_specific_special_tokens": {"image_start_token": end}, "video_token": HY4_VIDEO_TOKEN}),
                None,
                true,
            ),
            (json!({}), None, true),
            (json!({}), Some(json!({"image_token": pad})), true),
            (
                json!({"image_token": pad}),
                Some(json!({"image_start_token": end})),
                false,
            ),
            (
                json!({"image_token": pad}),
                Some(json!({"extra_special_tokens": {"image_token": start}})),
                false,
            ),
            (
                json!({"image_token": pad, "added_tokens_decoder": {}}),
                Some(json!({"extra_special_tokens": {"image_token": start}})),
                true,
            ),
        ];
        let results: Vec<_> = (rows.iter())
            .map(|(config, legacy, _)| {
                std::fs::write(dir.join("tokenizer_config.json"), config.to_string()).unwrap();
                match legacy {
                    Some(legacy) => {
                        std::fs::write(dir.join("special_tokens_map.json"), legacy.to_string())
                    }
                    None => std::fs::remove_file(dir.join("special_tokens_map.json")).or(Ok(())),
                }
                .unwrap();
                spec_from_model_dir(&dir)
            })
            .collect();
        std::fs::remove_dir_all(&dir).unwrap();
        let Ok(ProcessorSpec::HyV4Vl(expected)) = spec_from_hf_configs(HY4_CONFIG, HY4_PROCESSOR)
        else {
            panic!("expected an HY4-VL spec");
        };
        for ((config, legacy, resolves), result) in rows.iter().zip(results) {
            match resolves {
                true => assert!(
                    matches!(&result, Ok(ProcessorSpec::HyV4Vl(spec)) if *spec == expected),
                    "{config} {legacy:?} should resolve"
                ),
                false => assert!(
                    matches!(result, Err(MmError::InvalidInput { .. })),
                    "{config} {legacy:?} should refuse resolution"
                ),
            }
        }
    }

    /// transformers 5.27 loads a versioned tokenizer file, and encodes an added token by its
    /// `model.vocab` entry.
    #[test]
    fn hy_v4_vl_dirs_refuse_a_tokenizer_that_transformers_reads_otherwise() {
        let dir = std::env::temp_dir().join(format!(
            "mm-registry-hy4-tokenizer-files-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), HY4_CONFIG).unwrap();
        std::fs::write(dir.join("processor_config.json"), HY4_PROCESSOR).unwrap();
        let resolve = |tokenizer_config: Value, tokenizer: &Value| {
            std::fs::write(
                dir.join("tokenizer_config.json"),
                tokenizer_config.to_string(),
            )
            .unwrap();
            std::fs::write(dir.join("tokenizer.json"), tokenizer.to_string()).unwrap();
            spec_from_model_dir(&dir)
        };
        let added: Value = serde_json::from_str(&hy4_tokenizer()).unwrap();
        let mut conflict = added.clone();
        conflict["model"]["vocab"][HY4_IMAGE_TOKEN] = json!(120000);
        let mut absent = added.clone();
        (absent["model"]["vocab"].as_object_mut().unwrap()).remove(HY4_IMAGE_TOKEN);
        // A Unigram vocab gives each piece the id of its position.
        let mut unigram = added.clone();
        unigram["model"]["vocab"] = json!([["<unk>", 0.0], [HY4_IMAGE_START, 0.0]]);
        let mut repeated = added.clone();
        repeated["added_tokens"][4]["id"] = json!(120124);
        let image_token = json!({"image_token": HY4_IMAGE_TOKEN});
        let with = |key: &str, value: Value| {
            let mut config = image_token.clone();
            config[key] = value;
            config
        };
        let video_start = "<｜hy_video▁start:opensource｜>";
        let results = [
            resolve(
                with("fast_tokenizer_files", json!(["tokenizer.5.0.0.json"])),
                &added,
            ),
            resolve(image_token.clone(), &conflict),
            resolve(image_token.clone(), &absent),
            resolve(image_token.clone(), &unigram),
            resolve(with("video_start_token", json!(video_start)), &repeated),
            resolve(with("video_start_token", json!("!")), &added),
            resolve(
                with(
                    "additional_special_tokens",
                    json!({"video_start_token": video_start}),
                ),
                &added,
            ),
            resolve(
                with(
                    "extra_special_tokens",
                    json!({"video_start_token": {"content": video_start}}),
                ),
                &added,
            ),
            resolve(with("added_tokens_decoder", Value::Null), &added),
            resolve(
                with(
                    "added_tokens_decoder",
                    json!({"120125": {"content": video_start}}),
                ),
                &added,
            ),
            resolve(image_token.clone(), &added),
        ];
        std::fs::remove_dir_all(&dir).unwrap();
        let [refused @ .., agrees] = results;
        assert!(matches!(agrees, Ok(ProcessorSpec::HyV4Vl(_))));
        let messages: Vec<_> = (refused.into_iter())
            .map(|result| match result {
                Err(MmError::Unsupported { message, .. }) => message,
                other => panic!("expected Unsupported, got {other:?}"),
            })
            .collect();
        assert_eq!(
            messages,
            [
                r#"hy_v4_vl: tokenizer_config.json fast_tokenizer_files ["tokenizer.5.0.0.json"] cannot be honored"#,
                "hy_v4_vl: tokenizer.json maps <｜hy_image▁pad:opensource｜> to 120120 in added_tokens but tokenizers loads it as 120000, which cannot be honored",
                "hy_v4_vl: tokenizer.json maps <｜hy_image▁pad:opensource｜> to 120120 in added_tokens but tokenizers loads it as 6, which cannot be honored",
                "hy_v4_vl: tokenizer.json maps <｜hy_image▁start:opensource｜> to 120118 in added_tokens but tokenizers loads it as 1, which cannot be honored",
                "hy_v4_vl: tokenizer.json added_tokens give video_start_token <｜hy_video▁start:opensource｜> no single id, which cannot be honored",
                "hy_v4_vl: tokenizer.json added_tokens give video_start_token ! no single id, which cannot be honored",
                r#"hy_v4_vl: additional_special_tokens {"video_start_token":"<｜hy_video▁start:opensource｜>"} cannot be honored"#,
                r#"hy_v4_vl: extra_special_tokens video_start_token {"content":"<｜hy_video▁start:opensource｜>"} cannot be honored"#,
                "hy_v4_vl: tokenizer_config.json added_tokens_decoder null cannot be honored",
                "hy_v4_vl: tokenizer_config.json added_tokens_decoder gives <｜hy_video▁start:opensource｜> another id than tokenizer.json, which cannot be honored",
            ]
        );
    }

    /// vLLM's `HYV4VLProcessor` checks each token id of `config.json`, and `HYV4VLConfig`
    /// defaults a missing one.
    #[test]
    fn hy_v4_vl_dirs_check_each_token_id_of_the_config() {
        let dir =
            std::env::temp_dir().join(format!("mm-registry-hy4-token-ids-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("processor_config.json"), HY4_PROCESSOR).unwrap();
        std::fs::write(dir.join("tokenizer.json"), hy4_tokenizer()).unwrap();
        let named =
            json!({"image_token": HY4_IMAGE_TOKEN, "image_newline_token": HY4_IMAGE_NEWLINE});
        std::fs::write(dir.join("tokenizer_config.json"), named.to_string()).unwrap();
        let stock: Value = serde_json::from_str(HY4_CONFIG).unwrap();
        let resolve = |edit: fn(&mut serde_json::Map<String, Value>)| {
            let mut config = stock.clone();
            edit(config.as_object_mut().unwrap());
            std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
            spec_from_model_dir(&dir)
        };
        let results = [
            resolve(|config| {
                config.remove("image_start_token_id");
                config.remove("image_end_token_id");
            }),
            resolve(|config| {
                config.insert("image_newline_token_id".into(), json!(120122));
            }),
            resolve(|config| {
                config.insert("video_end_token_id".into(), json!(120200));
            }),
            resolve(|config| {
                config.insert("video_start_token_id".into(), Value::Null);
            }),
            resolve(|config| {
                config.insert("video_start_token_id".into(), json!(120122.0));
            }),
        ];
        std::fs::remove_dir_all(&dir).unwrap();
        let Ok(ProcessorSpec::HyV4Vl(expected)) = spec_from_hf_configs(HY4_CONFIG, HY4_PROCESSOR)
        else {
            panic!("expected an HY4-VL spec");
        };
        let [defaults, newline, unknown, null, float] = results;
        assert!(matches!(&defaults, Ok(ProcessorSpec::HyV4Vl(spec)) if *spec == expected));
        assert!(matches!(
            newline,
            Err(MmError::InvalidInput { message, .. }) if message == "hy_v4_vl: config.json \
                image_newline_token_id = 120122 but tokenizer.json maps image_newline_token \
                <｜hy_image▁newline:opensource｜> to 120121"
        ));
        assert!(matches!(
            unknown,
            Err(MmError::Unsupported { message, .. }) if message == "hy_v4_vl: config.json \
                video_end_token_id = 120200 without a tokenizer.json added token cannot be honored"
        ));
        assert!(matches!(
            null,
            Err(MmError::Unsupported { message, .. })
                if message == "hy_v4_vl: config.json video_start_token_id = null cannot be honored"
        ));
        assert!(matches!(
            float,
            Err(MmError::Unsupported { message, .. })
                if message == "hy_v4_vl: config.json video_start_token_id = 120122.0 cannot be honored"
        ));
    }

    #[test]
    fn hy_v4_vl_resolves_hy4_and_refuses_other_knobs() {
        let resolved = |config: &Value, processor: &Value| match spec_from_hf_configs(
            &config.to_string(),
            &processor.to_string(),
        ) {
            Ok(ProcessorSpec::HyV4Vl(spec)) => Ok(spec),
            Ok(_) => panic!("expected an HY4-VL spec"),
            Err(error) => Err(error),
        };
        let parse = |text: &str| serde_json::from_str::<Value>(text).unwrap();
        let (config, processor) = (parse(HY4_CONFIG), parse(HY4_PROCESSOR));
        let edited = |edit: fn(&mut Value)| {
            let mut processor = processor.clone();
            edit(&mut processor);
            processor
        };
        let spec = HyV4VlSpec {
            image_token_id: 120120,
            image_start_token_id: Some(120118),
            image_end_token_id: Some(120119),
            patch_size: 16,
            merge_size: 2,
            min_pixels: 4096,
            max_pixels: 4_194_304,
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
            resample: Resampler::AtenU8,
            video: Some(HyV4VlVideoSpec {
                video_token_id: 120124,
                video_start_token_id: Some(120122),
                video_end_token_id: Some(120123),
                fps: 2.0,
                min_frames: 2,
                max_frames: 1024,
                timestamp_token_per_frame: 6,
                timestamp_token_reserve: 1000,
                video_max_image_size: 1024,
                max_pixels: 4_194_304,
            }),
        };
        // The video processor reads the image's `max_pixels` and `size` as well.
        let video_max = |max_pixels| {
            Some(HyV4VlVideoSpec {
                max_pixels,
                ..spec.video.clone().unwrap()
            })
        };
        assert_eq!(resolved(&config, &processor).unwrap(), spec);
        let without = |keys: &[&str]| {
            let mut config = config.clone();
            for key in keys {
                let (object, key) = match key.split_once('.') {
                    Some((outer, key)) => (&mut config[outer], key),
                    None => (&mut config, *key),
                };
                object.as_object_mut().unwrap().remove(key);
            }
            config
        };
        let untyped = edited(|p| {
            let image = p["image_processor"].as_object_mut().unwrap();
            image.remove("image_processor_type");
        });
        let mut hy4_image_class = config.clone();
        hy4_image_class["image_processor_type"] = json!("HYV4VLImageProcessor");
        // `HYV4VLConfig` and `HYV4VLVisionConfig` give Hy4's values to a missing key.
        for keys in [
            &["image_token_id"][..],
            &[
                "vision_config.patch_size",
                "vision_config.spatial_merge_size",
            ],
        ] {
            assert_eq!(
                resolved(&without(keys), &processor).unwrap(),
                spec,
                "{keys:?}"
            );
        }
        assert_eq!(
            [
                resolved(
                    &config,
                    &edited(|p| {
                        p["image_processor"]["image_processor_type"] =
                            json!("HYV4VLImageProcessorPil")
                    })
                ),
                resolved(
                    &config,
                    &edited(|p| {
                        p["image_processor"]["image_processor_type"] =
                            json!("HYV4VLImageProcessorFast")
                    })
                ),
                // `AutoImageProcessor` takes the class that the settings omit from config.json.
                resolved(&hy4_image_class, &untyped),
                // `HYV4VLImageProcessor.__init__`: min_pixels and max_pixels replace size.
                resolved(
                    &config,
                    &edited(|p| p["image_processor"]["max_pixels"] = json!(65536))
                ),
                resolved(
                    &config,
                    &edited(|p| {
                        let image = p["image_processor"].as_object_mut().unwrap();
                        image.remove("min_pixels");
                        image.remove("max_pixels");
                        image["size"] = json!({"shortest_edge": 1024, "longest_edge": 8192});
                    })
                ),
                // A null knob falls back to `size`.
                resolved(
                    &config,
                    &edited(|p| p["image_processor"]["min_pixels"] = Value::Null)
                ),
                // A flat preprocessor_config.json names the processor class.
                resolved(&config, &{
                    let mut flat = processor["image_processor"].clone();
                    flat["processor_class"] = json!("HYV4VLProcessor");
                    flat
                }),
            ]
            .map(Result::unwrap),
            [
                // Transformers 5 loads the torchvision class for a declared Pil class.
                spec.clone(),
                spec.clone(),
                spec.clone(),
                HyV4VlSpec {
                    max_pixels: 65536,
                    video: video_max(65536),
                    ..spec.clone()
                },
                HyV4VlSpec {
                    min_pixels: 1024,
                    max_pixels: 8192,
                    video: video_max(8192),
                    ..spec.clone()
                },
                spec.clone(),
                spec.clone(),
            ]
        );
        // vLLM resizes LANCZOS as BICUBIC.
        let bicubic = edited(|p| p["image_processor"]["resample"] = json!(3));
        assert_eq!(resolved(&config, &bicubic).unwrap(), spec);
        // A video mode that the crate does not run leaves video off and images on.
        let images_only = HyV4VlSpec {
            video: None,
            ..spec.clone()
        };
        for processor in [
            edited(|p| p["image_processor"]["fps"] = json!(0)),
            // vLLM refuses `num_frames` next to an fps, and samples a count without one.
            edited(|p| p["image_processor"]["num_frames"] = json!(3)),
            edited(|p| {
                p["image_processor"]["fps"] = Value::Null;
                p["image_processor"]["num_frames"] = json!(3);
            }),
        ] {
            assert_eq!(resolved(&config, &processor).unwrap(), images_only);
        }
        // The video processor defaults a missing mean or std to 0.5, not to CLIP's values.
        for key in ["image_mean", "image_std"] {
            let mut processor = processor.clone();
            processor["image_processor"]
                .as_object_mut()
                .unwrap()
                .remove(key);
            assert_eq!(resolved(&config, &processor).unwrap().video, None, "{key}");
        }
        // A video id that names an image wrapper would read the wrapper as a video.
        for id in [120118, 120119] {
            let mut config = config.clone();
            config["video_token_id"] = json!(id);
            assert_eq!(resolved(&config, &processor).unwrap(), images_only, "{id}");
        }
        // An image id that names a video wrapper would read the wrapper as an image.
        for (key, id) in [
            ("image_token_id", 120122),
            ("image_token_id", 120123),
            ("video_start_token_id", 120120),
            ("video_end_token_id", 120120),
        ] {
            let mut config = config.clone();
            config[key] = json!(id);
            let expected = HyV4VlSpec {
                image_token_id: id,
                ..images_only.clone()
            };
            assert_eq!(resolved(&config, &processor).unwrap(), expected, "{key}");
        }
        // The crate reads no video processor.
        for processor in [
            edited(|p| p["video_processor"]["resample"] = json!(0)),
            edited(|p| p["video_processor"]["do_pad"] = json!(true)),
            edited(|p| {
                p.as_object_mut().unwrap().remove("video_processor");
            }),
        ] {
            assert_eq!(resolved(&config, &processor).unwrap(), spec);
        }
        let mut patch_14 = config.clone();
        patch_14["vision_config"]["patch_size"] = json!(14);
        let mut temporal_2 = config.clone();
        temporal_2["vision_config"]["temporal_patch_size"] = json!(2);
        let no_patch_size = without(&["vision_config.patch_size"]);
        let no_merge_size = without(&["vision_config.spatial_merge_size"]);
        let mut class_in_config = config.clone();
        class_in_config["processor_class"] = json!("Qwen2VLProcessor");
        let mut qwen_image_class = config.clone();
        qwen_image_class["image_processor_type"] = json!("Qwen2VLImageProcessor");
        let mut remote_image_class = config.clone();
        remote_image_class["auto_map"] = json!({"AutoImageProcessor": "image_x.XImageProcessor"});
        let mut channels_4 = config.clone();
        channels_4["vision_config"]["num_channels"] = json!(4);
        let mut newline = config.clone();
        newline["vision_config"]["use_image_newline_token"] = json!(true);
        assert_eq!(resolved(&newline, &processor).unwrap(), spec);
        let mut no_newline = config.clone();
        no_newline["vision_config"]["use_image_newline_token"] = json!(false);
        let mut versioned = config.clone();
        versioned["configuration_files"] = json!(["config.5.0.0.json"]);
        let mut custom_config = config.clone();
        custom_config["auto_map"] = json!({"AutoConfig": "configuration_x.XConfig"});
        let classless = edited(|p| {
            p.as_object_mut().unwrap().remove("processor_class");
        });
        for (config, processor) in [
            (
                &config,
                edited(|p| p["image_processor"]["do_normalize"] = json!(false)),
            ),
            (
                &config,
                edited(|p| p["image_processor"]["do_pad"] = json!(true)),
            ),
            (
                &config,
                edited(|p| p["image_processor"]["size"]["height"] = json!(64)),
            ),
            (
                &config,
                edited(|p| p["image_processor"]["temporal_patch_size"] = json!(2)),
            ),
            (
                &config,
                edited(|p| p["image_processor"]["resample"] = json!(2)),
            ),
            (
                &config,
                edited(|p| p["image_processor"]["resample"] = Value::Null),
            ),
            (
                &config,
                edited(|p| p["processor_class"] = json!("Qwen2VLProcessor")),
            ),
            (
                &config,
                edited(|p| p["chat_template"] = json!("{{ messages }}")),
            ),
            (&patch_14, processor.clone()),
            (&temporal_2, processor.clone()),
            (
                &no_patch_size,
                edited(|p| p["image_processor"]["patch_size"] = json!(8)),
            ),
            (
                &no_merge_size,
                edited(|p| p["image_processor"]["merge_size"] = json!(1)),
            ),
            (
                &config,
                edited(|p| p["auto_map"] = json!({"AutoProcessor": "processing_x.XProcessor"})),
            ),
            (&class_in_config, classless.clone()),
            (&qwen_image_class, untyped.clone()),
            (&remote_image_class, untyped.clone()),
            (&channels_4, processor.clone()),
            (&no_newline, processor.clone()),
            (&versioned, processor.clone()),
            (&custom_config, processor.clone()),
        ] {
            assert!(
                matches!(
                    resolved(config, &processor),
                    Err(MmError::Unsupported { .. })
                ),
                "{config} {processor} should refuse resolution"
            );
        }
        // `HYV4VLConfig` raises on a null token id.
        let mut null_image_token = config.clone();
        null_image_token["image_token_id"] = Value::Null;
        // HF raises when a `size` lacks a bound that no knob replaces.
        let partial_size = edited(|p| {
            let image = p["image_processor"].as_object_mut().unwrap();
            image.remove("min_pixels");
            image["size"] = json!({"longest_edge": 4194304});
        });
        let scalar_size = edited(|p| p["image_processor"]["size"] = json!(64));
        // The text embedding of 120120 rows has no row for the image id.
        let mut vocab_120120 = config.clone();
        vocab_120120["text_config"]["vocab_size"] = json!(120120);
        let mut vocab_120124 = config.clone();
        vocab_120124["text_config"]["vocab_size"] = json!(120124);
        let mut vocab_120125 = config.clone();
        vocab_120125["text_config"]["vocab_size"] = json!(120125);
        let mut video_end_120125 = vocab_120125.clone();
        video_end_120125["video_end_token_id"] = json!(120125);
        let mut top_vocab_120120 = config.clone();
        top_vocab_120120["vocab_size"] = json!(120120);
        // `HYV4VLConfig` takes the nested value first and refuses a null one.
        let mut null_vocab = config.clone();
        null_vocab["text_config"]["vocab_size"] = Value::Null;
        null_vocab["vocab_size"] = json!(120832);
        assert_eq!(resolved(&vocab_120125, &processor).unwrap(), spec);
        for (config, processor) in [
            (&vocab_120120, &processor),
            (&vocab_120124, &processor),
            (&video_end_120125, &processor),
            (&top_vocab_120120, &processor),
            (&null_vocab, &processor),
            (&null_image_token, &processor),
            (&config, &partial_size),
            (&config, &scalar_size),
        ] {
            assert!(matches!(
                resolved(config, processor),
                Err(MmError::InvalidInput { .. })
            ));
        }
        // An omitted id takes its default; vLLM refuses a null one, as the directory loader does.
        let mut null_video_start = config.clone();
        null_video_start["video_start_token_id"] = Value::Null;
        let Err(MmError::Unsupported { message, .. }) = resolved(&null_video_start, &processor)
        else {
            panic!("a null video_start_token_id must be refused");
        };
        assert_eq!(
            message,
            "hy_v4_vl: config.json video_start_token_id = null cannot be honored"
        );
    }

    #[test]
    fn gemma4_resolves_both_processors_and_refuses_other_knobs() {
        let spec = Gemma4Spec {
            image_token_id: 258880,
            boi_token_id: 255999,
            eoi_token_id: 258882,
            patch_size: 16,
            pooling_kernel_size: 3,
            max_soft_tokens: 280,
            merge_patches: false,
            resample: Resampler::AtenU8,
            video: Some(gemma4_video()),
        };
        let resolved = |config: &str, processor: &str| match spec_from_hf_configs(config, processor)
        {
            Ok(ProcessorSpec::Gemma4(spec)) => Ok(spec),
            Ok(_) => panic!("expected a Gemma 4 spec"),
            Err(error) => Err(error),
        };
        assert_eq!(resolved(GEMMA4_CONFIG, GEMMA4_PROCESSOR).unwrap(), spec);
        let pil =
            GEMMA4_PROCESSOR.replace(r#""Gemma4ImageProcessor""#, r#""Gemma4ImageProcessorPil""#);
        let budget =
            GEMMA4_PROCESSOR.replace(r#""max_soft_tokens": 280"#, r#""max_soft_tokens": 1120"#);
        let unified_config = GEMMA4_CONFIG.replace(r#""gemma4""#, r#""gemma4_unified""#);
        let unified = GEMMA4_PROCESSOR
            .replace(
                r#""Gemma4ImageProcessor""#,
                r#""Gemma4UnifiedImageProcessor""#,
            )
            .replace(r#""Gemma4Processor""#, r#""Gemma4UnifiedProcessor""#);
        assert_eq!(
            [
                resolved(GEMMA4_CONFIG, &pil).unwrap(),
                resolved(GEMMA4_CONFIG, &budget).unwrap(),
                resolved(&unified_config, &unified).unwrap(),
            ],
            [
                // Transformers 5 loads the torchvision class for a declared Pil class.
                spec.clone(),
                Gemma4Spec {
                    max_soft_tokens: 1120,
                    ..spec.clone()
                },
                Gemma4Spec {
                    merge_patches: true,
                    video: None,
                    ..spec.clone()
                },
            ]
        );
        for (config, processor) in [
            (
                GEMMA4_CONFIG,
                GEMMA4_PROCESSOR.replace(r#""do_normalize": false"#, r#""do_normalize": true"#),
            ),
            (
                GEMMA4_CONFIG,
                GEMMA4_PROCESSOR.replace(r#""resample": 3"#, r#""resample": 2"#),
            ),
            (
                GEMMA4_CONFIG,
                GEMMA4_PROCESSOR.replace(
                    r#""do_resize": true,"#,
                    r#""do_resize": true, "do_pan_and_scan": true,"#,
                ),
            ),
            (
                GEMMA4_CONFIG,
                GEMMA4_PROCESSOR.replace(
                    r#""image_seq_length": 280, "processor_class""#,
                    r#""image_token": "<img>", "processor_class""#,
                ),
            ),
            (
                unified_config.as_str(),
                pil.replace(r#""Gemma4Processor""#, r#""Gemma4UnifiedProcessor""#),
            ),
            (GEMMA4_CONFIG, unified.clone()),
        ] {
            assert!(
                matches!(
                    resolved(config, &processor),
                    Err(MmError::Unsupported { .. })
                ),
                "{config} {processor} should refuse resolution"
            );
        }
        let off_budget =
            GEMMA4_PROCESSOR.replace(r#""max_soft_tokens": 280"#, r#""max_soft_tokens": 300"#);
        let null_budget =
            GEMMA4_PROCESSOR.replace(r#""max_soft_tokens": 280"#, r#""max_soft_tokens": null"#);
        let no_boi = GEMMA4_CONFIG.replace(r#""boi_token_id": 255999,"#, "");
        // The model's vision tower takes only patches of its own vision_config geometry.
        let kernel_2 = |processor: &str| {
            processor.replace(r#""pooling_kernel_size": 3"#, r#""pooling_kernel_size": 2"#)
        };
        let patch_14 = GEMMA4_PROCESSOR.replace(r#""patch_size": 16"#, r#""patch_size": 14"#);
        let vision_kernel_2 =
            GEMMA4_CONFIG.replace('}', r#", "vision_config": {"pooling_kernel_size": 2}}"#);
        // The video block keeps the class default pooling of 3.
        assert_eq!(
            resolved(&vision_kernel_2, &kernel_2(GEMMA4_PROCESSOR)).unwrap(),
            Gemma4Spec {
                pooling_kernel_size: 2,
                video: None,
                ..spec.clone()
            }
        );
        for (config, processor) in [
            (GEMMA4_CONFIG, off_budget.as_str()),
            (GEMMA4_CONFIG, null_budget.as_str()),
            (&no_boi, GEMMA4_PROCESSOR),
            (GEMMA4_CONFIG, &kernel_2(GEMMA4_PROCESSOR)),
            (GEMMA4_CONFIG, &patch_14),
            (&unified_config, &kernel_2(&unified)),
            (&vision_kernel_2, GEMMA4_PROCESSOR),
        ] {
            assert!(matches!(
                resolved(config, processor),
                Err(MmError::InvalidInput { .. })
            ));
        }
    }

    /// `Gemma4VideoProcessor`'s class defaults.
    fn gemma4_video() -> Gemma4VideoSpec {
        serde_json::from_str(
            r#"{"video_token_id": 258884, "max_soft_tokens": 70, "num_frames": 32}"#,
        )
        .unwrap()
    }

    #[test]
    fn gemma4_resolves_the_video_block_or_leaves_video_off() {
        let video = |block: &str| {
            let processor = GEMMA4_PROCESSOR.replace(
                r#""video_processor_type": "Gemma4VideoProcessor""#,
                &format!(r#""video_processor_type": "Gemma4VideoProcessor", {block}"#),
            );
            match spec_from_hf_configs(GEMMA4_CONFIG, &processor) {
                Ok(ProcessorSpec::Gemma4(spec)) => spec.video,
                _ => panic!("{block}: expected a Gemma 4 spec"),
            }
        };
        // google/gemma-4-31B-it's block.
        let shipped = r#""do_convert_rgb": true, "do_normalize": true, "do_rescale": true,
            "do_resize": true, "do_sample_frames": true, "image_mean": [0.0, 0.0, 0.0],
            "image_std": [1.0, 1.0, 1.0], "max_soft_tokens": 70, "num_frames": 32,
            "patch_size": 16, "pooling_kernel_size": 3, "resample": 3,
            "rescale_factor": 0.00392156862745098, "return_metadata": false"#;
        assert_eq!(video(shipped), Some(gemma4_video()));
        assert_eq!(
            video(r#""max_soft_tokens": 280, "num_frames": 8"#),
            Some(Gemma4VideoSpec {
                max_soft_tokens: 280,
                num_frames: 8,
                ..gemma4_video()
            })
        );
        for block in [
            r#""fps": 2"#,
            r#""do_normalize": false"#,
            r#""do_sample_frames": false"#,
            r#""image_std": [0.5, 0.5, 0.5]"#,
            r#""patch_size": 14"#,
            r#""max_soft_tokens": 100"#,
            r#""num_frames": 0"#,
            r#""do_rescale": null"#,
        ] {
            assert_eq!(video(block), None, "{block}");
        }
        let no_video_id = GEMMA4_CONFIG.replace(r#", "video_token_id": 258884"#, "");
        let Ok(ProcessorSpec::Gemma4(spec)) = spec_from_hf_configs(&no_video_id, GEMMA4_PROCESSOR)
        else {
            panic!("a checkpoint without a video id still resolves its images");
        };
        assert_eq!(spec.video, None);
    }

    #[test]
    fn gemma4_reads_the_image_class_from_config_only_without_an_image_type() {
        let gemma4 = |result: Result<ProcessorSpec>| match result {
            Ok(ProcessorSpec::Gemma4(spec)) => Ok(spec),
            Ok(_) => panic!("expected a Gemma 4 spec"),
            Err(error) => Err(error),
        };
        let expected = gemma4(spec_from_hf_configs(GEMMA4_CONFIG, GEMMA4_PROCESSOR)).unwrap();
        let untyped =
            GEMMA4_PROCESSOR.replace(r#""image_processor_type": "Gemma4ImageProcessor","#, "");
        let null_type = GEMMA4_PROCESSOR.replace(
            r#""image_processor_type": "Gemma4ImageProcessor""#,
            r#""image_processor_type": null"#,
        );
        let with = |extra: &str| GEMMA4_CONFIG.replace('}', &format!(", {extra}}}"));
        let remote_image = with(r#""auto_map": {"AutoImageProcessor": "x.XImageProcessor"}"#);
        let typed = |class: &str| {
            GEMMA4_PROCESSOR.replace(r#""Gemma4ImageProcessor""#, &format!(r#""{class}""#))
        };
        let (fast, pil_fast) = (
            typed("Gemma4ImageProcessorFast"),
            typed("Gemma4ImageProcessorPilFast"),
        );
        let fast_config = with(r#""image_processor_type": "Gemma4ImageProcessorFast""#);
        let null_image = with(r#""auto_map": {"AutoImageProcessor": null}"#);
        let nested_remote = |processor: &str| {
            processor.replace(
                r#""image_processor": {"#,
                r#""image_processor": {"auto_map": {"AutoImageProcessor": "x.XImageProcessor"}, "#,
            )
        };
        let clip = with(r#""image_processor_type": "CLIPImageProcessor""#);
        for (config, processor, honored) in [
            (GEMMA4_CONFIG.to_owned(), untyped.as_str(), true),
            (GEMMA4_CONFIG.to_owned(), fast.as_str(), true),
            (GEMMA4_CONFIG.to_owned(), pil_fast.as_str(), false),
            (fast_config, untyped.as_str(), true),
            (remote_image.clone(), GEMMA4_PROCESSOR, true),
            (remote_image, untyped.as_str(), false),
            (
                with(r#""auto_map": {"AutoConfig": "x.XConfig"}"#),
                untyped.as_str(),
                false,
            ),
            (clip.clone(), GEMMA4_PROCESSOR, true),
            (clip.clone(), untyped.as_str(), false),
            (GEMMA4_CONFIG.to_owned(), null_type.as_str(), true),
            (clip, null_type.as_str(), false),
            (
                with(r#""image_processor_type": "Gemma4ImageProcessor""#),
                untyped.as_str(),
                true,
            ),
            (null_image.clone(), untyped.as_str(), true),
            // Without an image type, the model config's entry replaces the nested one.
            (null_image.clone(), &nested_remote(&untyped), true),
            (GEMMA4_CONFIG.to_owned(), &nested_remote(&untyped), false),
            (null_image, &nested_remote(GEMMA4_PROCESSOR), false),
        ] {
            let resolved = gemma4(spec_from_hf_configs(&config, processor));
            if honored {
                assert_eq!(resolved.unwrap(), expected, "{config} {processor}");
            } else {
                assert!(
                    matches!(resolved, Err(MmError::Unsupported { .. })),
                    "{config} {processor}"
                );
            }
        }
        let null_maps = [
            GEMMA4_PROCESSOR.replacen('{', r#"{"auto_map": {"AutoProcessor": null}, "#, 1),
            GEMMA4_PROCESSOR.replace(
                r#""image_processor": {"#,
                r#""image_processor": {"auto_map": {"AutoImageProcessor": null}, "#,
            ),
        ];
        for processor in null_maps {
            let resolved = gemma4(spec_from_hf_configs(GEMMA4_CONFIG, &processor));
            assert_eq!(resolved.unwrap(), expected, "{processor}");
        }
    }

    #[test]
    fn gemma4_takes_the_processor_class_in_autoprocessor_order() {
        let gemma4 = |result: Result<ProcessorSpec>| match result {
            Ok(ProcessorSpec::Gemma4(spec)) => Ok(spec),
            Ok(_) => panic!("expected a Gemma 4 spec"),
            Err(error) => Err(error),
        };
        let expected = gemma4(spec_from_hf_configs(GEMMA4_CONFIG, GEMMA4_PROCESSOR)).unwrap();
        let classless = GEMMA4_PROCESSOR.replace(r#""processor_class": "Gemma4Processor","#, "");
        let llava_config = GEMMA4_CONFIG.replace('}', r#", "processor_class": "LlavaProcessor"}"#);
        let custom_config = GEMMA4_CONFIG.replace(
            '}',
            r#", "auto_map": {"AutoConfig": "configuration_x.XConfig"}}"#,
        );
        let flat = |class: &str| {
            let processor: Value = serde_json::from_str(GEMMA4_PROCESSOR).unwrap();
            let mut image = processor["image_processor"].clone();
            image["processor_class"] = json!(class);
            image.to_string()
        };
        let image_only = Gemma4Spec {
            video: None,
            ..expected.clone()
        };
        for (config, processor, want) in [
            (GEMMA4_CONFIG, flat("Gemma4Processor"), Some(&image_only)),
            (GEMMA4_CONFIG, flat("LlavaProcessor"), None),
            (
                llava_config.as_str(),
                GEMMA4_PROCESSOR.to_owned(),
                Some(&expected),
            ),
            (llava_config.as_str(), classless.clone(), None),
            (
                custom_config.as_str(),
                GEMMA4_PROCESSOR.to_owned(),
                Some(&expected),
            ),
            (custom_config.as_str(), classless.clone(), None),
        ] {
            let resolved = gemma4(spec_from_hf_configs(config, &processor));
            match want {
                Some(want) => assert_eq!(&resolved.unwrap(), want, "{config} {processor}"),
                None => assert!(
                    matches!(resolved, Err(MmError::Unsupported { .. })),
                    "{config} {processor}"
                ),
            }
        }
        let dir = std::env::temp_dir().join(format!("mm-registry-gemma4-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("tokenizer.json"), GEMMA4_TOKENIZER).unwrap();
        let in_dir = |config: &str, processor: &str, tokenizer: &Value| {
            let mut tokenizer = tokenizer.clone();
            for (key, token) in [
                ("image_token", "<|image|>"),
                ("boi_token", "<|image>"),
                ("eoi_token", "<image|>"),
            ] {
                (tokenizer.as_object_mut().unwrap())
                    .entry(key)
                    .or_insert(json!(token));
            }
            std::fs::write(dir.join("config.json"), config).unwrap();
            std::fs::write(dir.join("processor_config.json"), processor).unwrap();
            std::fs::write(dir.join("tokenizer_config.json"), tokenizer.to_string()).unwrap();
            gemma4(spec_from_model_dir(&dir))
        };
        // Without preprocessor_config.json, AutoProcessor skips the nested image settings.
        let nested = |class: &str| {
            let marker = format!(r#""image_processor": {{"processor_class": "{class}", "#);
            classless.replace(r#""image_processor": {"#, &marker)
        };
        let remote_config = GEMMA4_CONFIG.replace(
            '}',
            r#", "auto_map": {"AutoProcessor": "processing_x.XProcessor"}}"#,
        );
        let class = |name: &str| json!({"processor_class": name});
        let remote = json!({"auto_map": {"AutoProcessor": "processing_x.XProcessor"}});
        let classless_with = |entry: &str| {
            let auto_map = format!(r#"{{"auto_map": {{"AutoProcessor": {entry}}}, "#);
            classless.replacen('{', &auto_map, 1)
        };
        let class_with = |entry: Value| json!({"processor_class": "Gemma4Processor", "auto_map": {"AutoProcessor": entry}});
        for (config, processor, tokenizer, honored) in [
            (
                llava_config.as_str(),
                classless.clone(),
                class("Gemma4Processor"),
                true,
            ),
            (
                llava_config.as_str(),
                classless.clone(),
                class("LlavaProcessor"),
                false,
            ),
            (
                GEMMA4_CONFIG,
                nested("LlavaProcessor"),
                class("Gemma4Processor"),
                true,
            ),
            (
                GEMMA4_CONFIG,
                nested("Gemma4Processor"),
                class("LlavaProcessor"),
                false,
            ),
            (
                GEMMA4_CONFIG,
                GEMMA4_PROCESSOR.to_owned(),
                remote.clone(),
                true,
            ),
            (GEMMA4_CONFIG, classless.clone(), remote, false),
            (remote_config.as_str(), classless.clone(), json!({}), false),
            (
                custom_config.as_str(),
                classless.clone(),
                class("Gemma4Processor"),
                true,
            ),
            (custom_config.as_str(), classless.clone(), json!({}), false),
            (
                GEMMA4_CONFIG,
                classless_with(r#""processing_x.XProcessor""#),
                class_with(Value::Null),
                true,
            ),
            (
                GEMMA4_CONFIG,
                classless_with(r#""processing_x.XProcessor""#),
                class("Gemma4Processor"),
                false,
            ),
            (
                GEMMA4_CONFIG,
                classless_with("null"),
                class_with(json!("processing_x.XProcessor")),
                false,
            ),
        ] {
            let resolved = in_dir(config, &processor, &tokenizer);
            if honored {
                assert_eq!(
                    resolved.unwrap(),
                    expected,
                    "{config} {processor} {tokenizer}"
                );
            } else {
                assert!(
                    matches!(resolved, Err(MmError::Unsupported { .. })),
                    "{config} {processor} {tokenizer}"
                );
            }
        }
        // Without nested video settings, the video processor reads the standalone file.
        let mut no_video: Value = serde_json::from_str(GEMMA4_PROCESSOR).unwrap();
        no_video.as_object_mut().unwrap().remove("video_processor");
        std::fs::write(dir.join("video_preprocessor_config.json"), "{not json").unwrap();
        assert!(matches!(
            in_dir(GEMMA4_CONFIG, &no_video.to_string(), &json!({})),
            Err(MmError::InvalidInput { .. })
        ));
        assert_eq!(
            in_dir(GEMMA4_CONFIG, GEMMA4_PROCESSOR, &json!({})).unwrap(),
            expected
        );
        // Gemma4Processor takes its tokens from the tokenizer, not from config.json. vLLM
        // wraps each frame in config.json's boi and eoi ids, so a mismatch leaves video off.
        for config in [
            GEMMA4_CONFIG.replace("255999", "42"),
            GEMMA4_CONFIG.replace("258882", "42"),
        ] {
            assert_eq!(
                in_dir(&config, GEMMA4_PROCESSOR, &json!({})).unwrap(),
                image_only,
                "{config}"
            );
        }
        let mut absent: Value = serde_json::from_str(GEMMA4_CONFIG).unwrap();
        let mut null = absent.clone();
        for key in ["image_token_id", "boi_token_id", "eoi_token_id"] {
            absent.as_object_mut().unwrap().remove(key);
            null[key] = Value::Null;
        }
        for (config, want) in [(absent, &expected), (null, &image_only)] {
            assert_eq!(
                in_dir(&config.to_string(), GEMMA4_PROCESSOR, &json!({})).unwrap(),
                *want,
                "{config}"
            );
        }
        // transformers may load another config or tokenizer for its version, so a list that
        // can select one leaves video off.
        let versioned =
            GEMMA4_CONFIG.replace('}', r#", "configuration_files": ["config.5.0.0.json"]}"#);
        assert_eq!(
            in_dir(&versioned, GEMMA4_PROCESSOR, &json!({})).unwrap(),
            image_only
        );
        assert_eq!(
            gemma4(spec_from_hf_configs(&versioned, GEMMA4_PROCESSOR)).unwrap(),
            image_only
        );
        let root_only = GEMMA4_CONFIG.replace('}', r#", "configuration_files": ["config.json"]}"#);
        assert_eq!(
            in_dir(&root_only, GEMMA4_PROCESSOR, &json!({})).unwrap(),
            expected
        );
        for (files, want) in [
            (json!(["tokenizer.5.0.0.json"]), &image_only),
            (json!([]), &expected),
        ] {
            let tokenizer = json!({ "fast_tokenizer_files": files });
            assert_eq!(
                in_dir(GEMMA4_CONFIG, GEMMA4_PROCESSOR, &tokenizer).unwrap(),
                *want,
                "{tokenizer}"
            );
        }
        // The model finds video slots by config.json's video_token_id.
        for config in [
            GEMMA4_CONFIG.replace("258884", "258885"),
            GEMMA4_CONFIG.replace(r#", "video_token_id": 258884"#, ""),
        ] {
            assert_eq!(
                in_dir(&config, GEMMA4_PROCESSOR, &json!({})).unwrap(),
                image_only,
                "{config}"
            );
        }
        // The vocabulary's id wins over the declared one. For a token that the vocabulary lacks,
        // transformers and tokenizers can assign different ids, so video stays off.
        let video_moved =
            GEMMA4_TOKENIZER.replace(r#""<|video|>": 258884"#, r#""<|video|>": 258885"#);
        let video_absent = GEMMA4_TOKENIZER.replace(r#", "<|video|>": 258884"#, "");
        for (tokenizer, moved_id, on) in [(video_moved, 258885, true), (video_absent, 3, false)] {
            std::fs::write(dir.join("tokenizer.json"), tokenizer).unwrap();
            assert_eq!(
                in_dir(GEMMA4_CONFIG, GEMMA4_PROCESSOR, &json!({})).unwrap(),
                image_only,
                "{moved_id}"
            );
            let moved = GEMMA4_CONFIG.replace("258884", &moved_id.to_string());
            let video = in_dir(&moved, GEMMA4_PROCESSOR, &json!({})).unwrap().video;
            assert_eq!(
                video.map(|video| video.video_token_id),
                on.then_some(moved_id)
            );
        }
        std::fs::write(dir.join("tokenizer.json"), GEMMA4_TOKENIZER).unwrap();
        for (token, want) in [
            (json!({"content": "<|video|>"}), &expected),
            (
                json!({"content": "<|video|>", "single_word": false}),
                &expected,
            ),
            (
                json!({"content": "<|video|>", "single_word": true}),
                &image_only,
            ),
            (json!({"content": "<|audio|>"}), &image_only),
        ] {
            let decoder = json!({"added_tokens_decoder": {"258884": token}});
            assert_eq!(
                in_dir(GEMMA4_CONFIG, GEMMA4_PROCESSOR, &decoder).unwrap(),
                *want,
                "{decoder}"
            );
        }
        let single_word = GEMMA4_TOKENIZER.replace(
            r#""content": "<|video|>"}"#,
            r#""content": "<|video|>", "single_word": true}"#,
        );
        assert_ne!(single_word, GEMMA4_TOKENIZER);
        // tokenizers keeps the flags of the last row.
        let repeated = |single_word: bool| {
            let mut tokenizer: Value = serde_json::from_str(GEMMA4_TOKENIZER).unwrap();
            tokenizer["added_tokens"]
                .as_array_mut()
                .unwrap()
                .push(json!({"id": 258884, "content": "<|video|>", "single_word": single_word}));
            tokenizer.to_string()
        };
        for (tokenizer, want) in [
            (single_word, &image_only),
            (repeated(true), &image_only),
            (repeated(false), &expected),
        ] {
            std::fs::write(dir.join("tokenizer.json"), &tokenizer).unwrap();
            assert_eq!(
                in_dir(GEMMA4_CONFIG, GEMMA4_PROCESSOR, &json!({})).unwrap(),
                *want,
                "{tokenizer}"
            );
        }
        std::fs::write(dir.join("tokenizer.json"), GEMMA4_TOKENIZER).unwrap();
        let decoder = json!({"added_tokens_decoder": {
            "258884": {"content": "<|video|>"},
            "258885": {"content": "<|video|>", "single_word": true}
        }});
        assert_eq!(
            in_dir(GEMMA4_CONFIG, GEMMA4_PROCESSOR, &decoder).unwrap(),
            image_only
        );
        // Text gives a vocabulary entry's id only when the entry is also an added token.
        let vocab_only =
            GEMMA4_TOKENIZER.replace(r#", {"id": 258884, "content": "<|video|>"}"#, "");
        assert_ne!(vocab_only, GEMMA4_TOKENIZER);
        std::fs::write(dir.join("tokenizer.json"), vocab_only).unwrap();
        assert_eq!(
            in_dir(GEMMA4_CONFIG, GEMMA4_PROCESSOR, &json!({})).unwrap(),
            image_only
        );
        let image_moved =
            GEMMA4_TOKENIZER.replace(r#""<|image|>": 258880"#, r#""<|image|>": 258885"#);
        std::fs::write(dir.join("tokenizer.json"), image_moved).unwrap();
        for config in [
            GEMMA4_CONFIG.to_owned(),
            GEMMA4_CONFIG.replace(r#""image_token_id": 258880,"#, ""),
        ] {
            assert!(
                matches!(
                    in_dir(&config, GEMMA4_PROCESSOR, &json!({})),
                    Err(MmError::InvalidInput { .. })
                ),
                "{config}"
            );
        }
        let moved = GEMMA4_CONFIG.replace("258880", "258885");
        let spec = in_dir(&moved, GEMMA4_PROCESSOR, &json!({})).unwrap();
        assert_eq!(spec.image_token_id, 258885);
        std::fs::write(dir.join("tokenizer.json"), GEMMA4_TOKENIZER).unwrap();
        // A named extra_special_tokens entry replaces the top-level marker; either
        // may be an AddedToken. The list form names no marker.
        let added = json!({"__type": "AddedToken", "content": "<|video|>"});
        for (tokenizer, boi) in [
            (json!({"boi_token": "<|video|>"}), 258884),
            (
                json!({"extra_special_tokens": {"boi_token": "<|video|>"}}),
                258884,
            ),
            (
                json!({"extra_special_tokens": {"boi_token": added}}),
                258884,
            ),
            (json!({"boi_token": added}), 258884),
            (
                json!({"boi_token": null, "extra_special_tokens": {"boi_token": "<|video|>"}}),
                258884,
            ),
            (json!({"extra_special_tokens": ["<|video|>"]}), 255999),
        ] {
            let resolved = in_dir(GEMMA4_CONFIG, GEMMA4_PROCESSOR, &tokenizer).unwrap();
            assert_eq!(
                (resolved.boi_token_id, resolved.video.is_some()),
                (boi, boi == 255999),
                "{tokenizer}"
            );
        }
        assert!(matches!(
            in_dir(GEMMA4_CONFIG, GEMMA4_PROCESSOR, &json!({"boi_token": null})),
            Err(MmError::InvalidInput { .. })
        ));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    // microsoft/Phi-3.5-vision-instruct's preprocessor_config.json.
    const PHI35_PREPROCESSOR: &str = r#"{
        "auto_map": {"AutoImageProcessor": "processing_phi3_v.Phi3VImageProcessor",
                     "AutoProcessor": "processing_phi3_v.Phi3VProcessor"},
        "do_convert_rgb": true,
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_processor_type": "Phi3VImageProcessor",
        "image_std": [0.26862954, 0.26130258, 0.27577711],
        "num_crops": 4, "num_img_tokens": 144, "processor_class": "Phi3VProcessor"
    }"#;

    #[test]
    fn phi3_v_resolves_its_crop_budget_and_refuses_other_knobs() {
        let config = r#"{"model_type": "phi3_v"}"#;
        assert!(matches!(
            spec_from_hf_configs(config, PHI35_PREPROCESSOR),
            Err(MmError::Unsupported { .. })
        ));
        let dir = std::env::temp_dir().join(format!("mm-registry-phi3-v-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), config).unwrap();
        // Trimmed from the checkpoint's tokenizer.json.
        std::fs::write(
            dir.join("tokenizer.json"),
            r#"{"added_tokens": [{"id": 32010, "content": "<|user|>"}, {"id": 32044, "content": "<|image|>"}]}"#,
        )
        .unwrap();
        let resolve = |pre: &str| {
            std::fs::write(dir.join("preprocessor_config.json"), pre).unwrap();
            spec_from_model_dir(&dir)
        };
        assert!(matches!(
            resolve(PHI35_PREPROCESSOR),
            Ok(ProcessorSpec::Phi3V(Phi3VSpec {
                image_token_id: 32044,
                num_crops: 4,
                ..
            }))
        ));
        for (from, to) in [
            (r#""num_img_tokens": 144"#, r#""num_img_tokens": 169"#),
            (r#""Phi3VImageProcessor","#, r#""CLIPImageProcessor","#),
            (r#""num_crops": 4,"#, r#""num_crops": 4, "do_pad": true,"#),
        ] {
            assert!(matches!(
                resolve(&PHI35_PREPROCESSOR.replace(from, to)),
                Err(MmError::Unsupported { .. })
            ));
        }
        // The remote class defaults to 1 crop and converts to RGB anyway.
        let defaults = PHI35_PREPROCESSOR
            .replace(r#""num_crops": 4,"#, "")
            .replace(r#""do_convert_rgb": true"#, r#""do_convert_rgb": false"#);
        assert!(matches!(
            resolve(&defaults),
            Ok(ProcessorSpec::Phi3V(Phi3VSpec { num_crops: 1, .. }))
        ));
        assert!(matches!(
            resolve(&PHI35_PREPROCESSOR.replace(r#""num_crops": 4"#, r#""num_crops": 0"#)),
            Err(MmError::InvalidInput { .. })
        ));
        let no_mean =
            PHI35_PREPROCESSOR.replace(r#""image_mean": [0.48145466, 0.4578275, 0.40821073],"#, "");
        assert!(matches!(
            resolve(&no_mean),
            Ok(ProcessorSpec::Phi3V(Phi3VSpec { image_mean, .. }))
                if image_mean == [0.481_454_66, 0.457_827_5, 0.408_210_73]
        ));
        // transformers v5 saves 16 crops as the nested image processor of
        // processor_config.json, which wins over a stale flat file.
        let nested = PHI35_PREPROCESSOR.replace(
            r#""num_crops": 4, "num_img_tokens": 144, "processor_class": "Phi3VProcessor""#,
            r#""num_crops": 16, "num_img_tokens": 144"#,
        );
        std::fs::write(
            dir.join("processor_config.json"),
            format!(
                r#"{{"auto_map": {{"AutoProcessor": "processing_phi3_v.Phi3VProcessor"}},
                    "image_processor": {nested}, "processor_class": "Phi3VProcessor"}}"#
            ),
        )
        .unwrap();
        let tokens = || -> Result<usize> {
            build_processor(spec_from_model_dir(&dir)?)?.num_media_tokens(
                &crate::processor::MediaMetadata::Image {
                    width: 800,
                    height: 600,
                },
            )
        };
        let stale_flat = tokens();
        std::fs::remove_file(dir.join("preprocessor_config.json")).unwrap();
        let nested_only = tokens();
        assert_eq!(stale_flat.unwrap(), 1921);
        assert_eq!(nested_only.unwrap(), 1921);
        let saved = |selector: &str| {
            std::fs::write(
                dir.join("processor_config.json"),
                format!(r#"{{"image_processor": {nested}, {selector}}}"#),
            )
            .unwrap();
            tokens()
        };
        assert_eq!(saved(r#""processor_class": null"#).unwrap(), 1921);
        assert!(matches!(
            saved(r#""processor_class": "LlavaProcessor""#),
            Err(MmError::Unsupported { message, .. })
                if message == r#"phi3_v: processor class "LlavaProcessor" cannot be honored"#
        ));
        let remote = |reference: &str, class: &str| {
            saved(&format!(
                r#""auto_map": {{"AutoProcessor": "{reference}"}}, "processor_class": {class}"#
            ))
        };
        // The nested settings win, so the flat file is never read.
        std::fs::write(dir.join("preprocessor_config.json"), b"{\xff}").unwrap();
        assert_eq!(
            remote("processing_phi3_v.Phi3VProcessor", r#""Phi3VProcessor""#).unwrap(),
            1921
        );
        std::fs::write(dir.join("preprocessor_config.json"), PHI35_PREPROCESSOR).unwrap();
        for reference in [
            "microsoft/Phi-3-vision-128k-instruct--processing_phi3_v.Phi3VProcessor",
            "microsoft/Phi-3.5-vision-instruct--processing_phi3_v.Phi3VProcessor",
        ] {
            assert_eq!(remote(reference, r#""Phi3VProcessor""#).unwrap(), 1921);
        }
        // A null class takes the auto_map of the image settings.
        assert_eq!(remote("custom_phi.Phi3VProcessor", "null").unwrap(), 1921);
        assert!(matches!(
            remote("custom_phi.Phi3VProcessor", r#""Phi3VProcessor""#),
            Err(MmError::Unsupported { message, .. })
                if message == r#"phi3_v: processor class "custom_phi.Phi3VProcessor" cannot be honored"#
        ));
        std::fs::remove_file(dir.join("processor_config.json")).unwrap();
        std::fs::write(dir.join("tokenizer.json"), r#"{"added_tokens": []}"#).unwrap();
        assert!(matches!(
            resolve(PHI35_PREPROCESSOR),
            Err(MmError::InvalidInput { .. })
        ));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    // Trimmed from llava-hf/llava-v1.6-mistral-7b-hf.
    const LLAVA_NEXT_CONFIG: &str = r#"{
        "image_grid_pinpoints": [[336, 672], [672, 336], [672, 672], [1008, 336], [336, 1008]],
        "image_token_index": 32000, "model_type": "llava_next",
        "vision_config": {"image_size": 336, "model_type": "clip_vision_model", "patch_size": 14},
        "vision_feature_layer": -2, "vision_feature_select_strategy": "default"
    }"#;
    const LLAVA_NEXT_PREPROCESSOR: &str = r#"{
        "aspect_ratio_setting": "anyres", "crop_size": {"height": 336, "width": 336},
        "do_center_crop": true, "do_convert_rgb": true, "do_normalize": true,
        "do_pad": true, "do_rescale": true, "do_resize": true,
        "image_grid_pinpoints": [[336, 672], [672, 336], [672, 672], [1008, 336], [336, 1008]],
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_processor_type": "LlavaNextImageProcessor",
        "image_std": [0.26862954, 0.26130258, 0.27577711],
        "processor_class": "LlavaNextProcessor", "resample": 3,
        "rescale_factor": 0.00392156862745098, "size": {"shortest_edge": 336}
    }"#;

    /// A transformers v5 save of the llava-v1.6-mistral-7b-hf processor.
    fn llava_next_saved(outer: &str, image: &str) -> String {
        format!(
            r#"{{{outer}"image_processor": {image}, "num_additional_image_tokens": 1,
                "patch_size": 14, "vision_feature_select_strategy": "default",
                "image_token": "<image>"}}"#
        )
    }

    fn tokens_for_64x48(spec: Result<ProcessorSpec>) -> Result<usize> {
        build_processor(spec?)?.num_media_tokens(&crate::processor::MediaMetadata::Image {
            width: 64,
            height: 48,
        })
    }

    #[test]
    fn llava_next_resolves_the_pinpoints_and_refuses_a_model_that_tiles_otherwise() {
        let spec = LlavaNextSpec {
            image_token_id: 32000,
            patch_size: 14,
            num_additional_image_tokens: 1,
            vision_feature_select_strategy: crate::models::llava::FeatureSelect::Default,
            shortest_edge: 336,
            crop_size: [336, 336],
            image_grid_pinpoints: vec![
                [336, 672],
                [672, 336],
                [672, 672],
                [1008, 336],
                [336, 1008],
            ],
            image_mean: [0.481_454_66, 0.457_827_5, 0.408_210_73],
            image_std: [0.268_629_54, 0.261_302_6, 0.275_777_1],
            resample: Resampler::AtenU8,
        };
        let resolved = |config: &str, pre: &str| match spec_from_hf_configs(config, pre) {
            Ok(ProcessorSpec::LlavaNext(spec)) => Ok(spec),
            Ok(_) => panic!("expected a LLaVA-NeXT spec"),
            Err(error) => Err(error),
        };
        assert_eq!(
            resolved(LLAVA_NEXT_CONFIG, LLAVA_NEXT_PREPROCESSOR).unwrap(),
            spec
        );
        // llava-hf/llava-v1.6-34b-hf: another image id, and do_pad left at its default.
        let yi = LLAVA_NEXT_CONFIG.replace("32000", "64000");
        let no_pad = LLAVA_NEXT_PREPROCESSOR.replace(r#""do_pad": true, "#, "");
        assert_eq!(
            resolved(&yi, &no_pad).unwrap(),
            LlavaNextSpec {
                image_token_id: 64000,
                ..spec.clone()
            }
        );
        let pil = LLAVA_NEXT_PREPROCESSOR.replace(
            r#""LlavaNextImageProcessor""#,
            r#""LlavaNextImageProcessorPil""#,
        );
        assert_eq!(resolved(LLAVA_NEXT_CONFIG, &pil).unwrap(), spec);
        for (from, to) in [
            (r#""anyres""#, r#""pad""#),
            (r#""LlavaNextImageProcessor""#, r#""CLIPImageProcessor""#),
            (r#""LlavaNextProcessor""#, r#""LlavaProcessor""#),
            (r#""do_center_crop": true"#, r#""do_center_crop": false"#),
            (r#"[1008, 336], [336, 1008]]"#, r#"[1008, 336]]"#),
        ] {
            let pre = LLAVA_NEXT_PREPROCESSOR.replace(from, to);
            assert_ne!(pre, LLAVA_NEXT_PREPROCESSOR);
            assert!(
                matches!(
                    resolved(LLAVA_NEXT_CONFIG, &pre),
                    Err(MmError::Unsupported { .. })
                ),
                "{to:?} should refuse resolution"
            );
        }
        for (from, to) in [
            (r#""image_size": 336"#, r#""image_size": 224"#),
            (r#"[1008, 336], [336, 1008]]"#, r#"[1008, 336]]"#),
        ] {
            let config = LLAVA_NEXT_CONFIG.replace(from, to);
            assert_ne!(config, LLAVA_NEXT_CONFIG);
            assert!(matches!(
                resolved(&config, LLAVA_NEXT_PREPROCESSOR),
                Err(MmError::Unsupported { .. })
            ));
        }
        let full = |json: &str| json.replace(r#""default""#, r#""full""#);
        assert!(matches!(
            resolved(
                &full(LLAVA_NEXT_CONFIG),
                &full(&llava_next_saved("", LLAVA_NEXT_PREPROCESSOR))
            ),
            Err(MmError::Unsupported { message, .. })
                if message == "llava_next spec: vision_feature_select_strategy must be default"
        ));
        // Both files agree on a pinpoint that is not whole tiles.
        let odd = |json: &str| json.replace("[336, 1008]]", "[336, 1000]]");
        assert!(matches!(
            resolved(&odd(LLAVA_NEXT_CONFIG), &odd(LLAVA_NEXT_PREPROCESSOR)),
            Err(MmError::InvalidInput { .. })
        ));

        // A directory: the flat processor_config.json of the checkpoint must
        // agree with the model's count.
        let dir =
            std::env::temp_dir().join(format!("mm-registry-llava-next-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), LLAVA_NEXT_CONFIG).unwrap();
        std::fs::write(
            dir.join("preprocessor_config.json"),
            LLAVA_NEXT_PREPROCESSOR,
        )
        .unwrap();
        let processor = r#"{"image_token": "<image>", "num_additional_image_tokens": 1,
            "patch_size": 14, "processor_class": "LlavaNextProcessor",
            "vision_feature_select_strategy": "default"}"#;
        std::fs::write(dir.join("processor_config.json"), processor).unwrap();
        let agrees = spec_from_model_dir(&dir);
        std::fs::write(
            dir.join("processor_config.json"),
            processor.replace("LlavaNextProcessor", "LlavaProcessor"),
        )
        .unwrap();
        let other_class = spec_from_model_dir(&dir);
        // transformers v5's order: a non-null nested image processor wins, so
        // the flat file need not parse; a null one falls back to the flat file.
        std::fs::write(dir.join("preprocessor_config.json"), "{").unwrap();
        std::fs::write(
            dir.join("processor_config.json"),
            processor.replacen(
                '{',
                &format!(r#"{{"image_processor": {LLAVA_NEXT_PREPROCESSOR}, "#),
                1,
            ),
        )
        .unwrap();
        let malformed_flat = spec_from_model_dir(&dir);
        std::fs::write(
            dir.join("preprocessor_config.json"),
            LLAVA_NEXT_PREPROCESSOR,
        )
        .unwrap();
        std::fs::write(
            dir.join("processor_config.json"),
            processor.replacen('{', r#"{"image_processor": null, "#, 1),
        )
        .unwrap();
        let null_nested = spec_from_model_dir(&dir);
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(matches!(agrees, Ok(ProcessorSpec::LlavaNext(resolved)) if resolved == spec));
        assert!(matches!(other_class, Err(MmError::Unsupported { .. })));
        assert!(
            matches!(malformed_flat, Ok(ProcessorSpec::LlavaNext(resolved)) if resolved == spec)
        );
        assert!(matches!(null_nested, Ok(ProcessorSpec::LlavaNext(resolved)) if resolved == spec));
    }

    #[test]
    fn llava_dirs_take_the_auto_processor_class_in_transformers_order() {
        // For a 64 x 48 image, Transformers 5.19 gives 576 tokens with LlavaProcessor.
        let dir = std::env::temp_dir().join(format!(
            "mm-registry-llava-processor-class-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let image =
            LLAVA_NEXT_PREPROCESSOR.replace(r#""processor_class": "LlavaNextProcessor", "#, "");
        let tokens = |config: &str, image: &str, tokenizer_class: &str| -> Result<usize> {
            std::fs::write(dir.join("config.json"), config).unwrap();
            std::fs::write(
                dir.join("processor_config.json"),
                llava_next_saved("", image),
            )
            .unwrap();
            std::fs::write(
                dir.join("tokenizer_config.json"),
                format!(r#"{{"processor_class": {tokenizer_class}}}"#),
            )
            .unwrap();
            build_processor(spec_from_model_dir(&dir)?)?.num_media_tokens(
                &crate::processor::MediaMetadata::Image {
                    width: 64,
                    height: 48,
                },
            )
        };
        let refused = |result: Result<usize>, expected: &str| match result {
            Err(MmError::Unsupported { message, .. }) => message == expected,
            _ => false,
        };
        let llava_next = r#"llava_next: processor class "LlavaProcessor" cannot be honored"#;
        let llava_config =
            LLAVA_NEXT_CONFIG.replacen('{', r#"{"processor_class": "LlavaProcessor", "#, 1);
        assert!(refused(
            tokens(LLAVA_NEXT_CONFIG, &image, r#""LlavaProcessor""#),
            llava_next
        ));
        assert_eq!(
            tokens(LLAVA_NEXT_CONFIG, &image, r#""LlavaNextProcessor""#).unwrap(),
            1368
        );
        assert!(refused(tokens(&llava_config, &image, "null"), llava_next));
        assert_eq!(
            tokens(&llava_config, &image, r#""LlavaNextProcessor""#).unwrap(),
            1368
        );
        // Without preprocessor_config.json, the class of the nested image settings is skipped.
        assert!(refused(
            tokens(
                LLAVA_NEXT_CONFIG,
                LLAVA_NEXT_PREPROCESSOR,
                r#""LlavaProcessor""#
            ),
            llava_next
        ));
        std::fs::write(
            dir.join("preprocessor_config.json"),
            LLAVA_NEXT_PREPROCESSOR,
        )
        .unwrap();
        assert_eq!(
            tokens(
                LLAVA_NEXT_CONFIG,
                LLAVA_NEXT_PREPROCESSOR,
                r#""LlavaProcessor""#
            )
            .unwrap(),
            1368
        );
        std::fs::remove_file(dir.join("preprocessor_config.json")).unwrap();
        let llava_image =
            LLAVA_PREPROCESSOR.replace(r#""processor_class": "LlavaProcessor", "#, "");
        assert_eq!(
            tokens(LLAVA_CONFIG, &llava_image, r#""LlavaProcessor""#).unwrap(),
            576
        );
        assert!(refused(
            tokens(LLAVA_CONFIG, &llava_image, r#""LlavaNextProcessor""#),
            r#"llava: processor class "LlavaNextProcessor" cannot be honored"#
        ));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn llava_configs_take_the_auto_processor_class_in_transformers_order() {
        let llava_config =
            LLAVA_NEXT_CONFIG.replacen('{', r#"{"processor_class": "LlavaProcessor", "#, 1);
        // Transformers 5.19 reads a nested image class only beside preprocessor_config.json.
        assert!(matches!(
            tokens_for_64x48(spec_from_hf_configs(
                &llava_config,
                &llava_next_saved("", LLAVA_NEXT_PREPROCESSOR)
            )),
            Err(MmError::Unsupported { message, .. })
                if message == r#"llava_next: processor class "LlavaProcessor" cannot be honored"#
        ));
        let outer = llava_next_saved(
            r#""processor_class": "LlavaNextProcessor", "#,
            LLAVA_NEXT_PREPROCESSOR,
        );
        assert_eq!(
            tokens_for_64x48(spec_from_hf_configs(&llava_config, &outer)).unwrap(),
            1368
        );
        assert_eq!(
            tokens_for_64x48(spec_from_hf_configs(&llava_config, LLAVA_NEXT_PREPROCESSOR)).unwrap(),
            1368
        );
    }

    #[test]
    fn llava_processors_count_an_omitted_setting_at_its_transformers_default() {
        let dir =
            std::env::temp_dir().join(format!("mm-registry-llava-defaults-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), LLAVA_NEXT_CONFIG).unwrap();
        let saved = llava_next_saved(
            r#""processor_class": "LlavaNextProcessor", "#,
            LLAVA_NEXT_PREPROCESSOR,
        );
        let mut refusals = Vec::new();
        for omitted in [
            r#""num_additional_image_tokens": 1,"#,
            r#""patch_size": 14,"#,
            r#""vision_feature_select_strategy": "default","#,
        ] {
            let processor = saved.replace(omitted, "");
            assert_ne!(processor, saved);
            std::fs::write(dir.join("processor_config.json"), &processor).unwrap();
            for result in [
                spec_from_hf_configs(LLAVA_NEXT_CONFIG, &processor),
                spec_from_model_dir(&dir),
            ] {
                refusals.push(match result {
                    Err(MmError::Unsupported { message, .. }) => message,
                    other => format!("{other:?}"),
                });
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
        let refused = |setting: &str| {
            format!("llava_next: processor_config.json {setting} cannot be honored")
        };
        assert_eq!(
            refusals,
            [
                refused("num_additional_image_tokens = 0"),
                refused("num_additional_image_tokens = 0"),
                refused("patch_size = null"),
                refused("patch_size = null"),
                refused("vision_feature_select_strategy = null"),
                refused("vision_feature_select_strategy = null"),
            ]
        );
    }

    #[test]
    fn llava_checks_only_the_processor_class_that_auto_processor_selects() {
        let dir = std::env::temp_dir().join(format!(
            "mm-registry-llava-selected-class-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), LLAVA_NEXT_CONFIG).unwrap();
        let shadowed = LLAVA_NEXT_PREPROCESSOR.replace("LlavaNextProcessor", "LlavaProcessor");
        let outer = llava_next_saved(r#""processor_class": "LlavaNextProcessor", "#, &shadowed);
        std::fs::write(dir.join("processor_config.json"), &outer).unwrap();
        let outer_dir = tokens_for_64x48(spec_from_model_dir(&dir));
        let null_outer = llava_next_saved(r#""processor_class": null, "#, &shadowed);
        std::fs::write(dir.join("processor_config.json"), null_outer).unwrap();
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"processor_class": "LlavaNextProcessor"}"#,
        )
        .unwrap();
        let tokenizer_dir = tokens_for_64x48(spec_from_model_dir(&dir));
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(outer_dir.unwrap(), 1368);
        assert_eq!(tokenizer_dir.unwrap(), 1368);
        assert_eq!(
            tokens_for_64x48(spec_from_hf_configs(LLAVA_NEXT_CONFIG, &outer)).unwrap(),
            1368
        );
    }

    fn outcome_for_64x48(spec: Result<ProcessorSpec>) -> String {
        match tokens_for_64x48(spec) {
            Ok(tokens) => tokens.to_string(),
            Err(MmError::Unsupported { message, .. }) => message,
            Err(other) => format!("{other:?}"),
        }
    }

    #[test]
    fn llava_takes_the_image_processor_class_from_config_json_when_the_settings_omit_it() {
        let dir = std::env::temp_dir().join(format!(
            "mm-registry-llava-image-class-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let outer = r#""processor_class": "LlavaNextProcessor", "#;
        let untyped = LLAVA_NEXT_PREPROCESSOR
            .replace(r#""image_processor_type": "LlavaNextImageProcessor","#, "");
        let config = |selector: &str| {
            LLAVA_NEXT_CONFIG.replace(
                r#""model_type": "llava_next""#,
                &format!(r#"{selector}, "model_type": "llava_next""#),
            )
        };
        let clip = config(r#""image_processor_type": "CLIPImageProcessor""#);
        let mut outcomes = Vec::new();
        for (config, image) in [
            (clip.clone(), untyped.as_str()),
            (
                config(r#""auto_map": {"AutoImageProcessor": "x.XImageProcessor"}"#),
                &untyped,
            ),
            (
                config(r#""image_processor_type": "LlavaNextImageProcessorPil""#),
                &untyped,
            ),
            (clip, LLAVA_NEXT_PREPROCESSOR),
        ] {
            let processor = llava_next_saved(outer, image);
            std::fs::write(dir.join("config.json"), &config).unwrap();
            std::fs::write(dir.join("processor_config.json"), &processor).unwrap();
            outcomes.push(outcome_for_64x48(spec_from_hf_configs(&config, &processor)));
            outcomes.push(outcome_for_64x48(spec_from_model_dir(&dir)));
        }
        std::fs::remove_dir_all(&dir).unwrap();
        let refused =
            |class: &str| format!("llava_next: image processor class {class:?} cannot be honored");
        assert_eq!(
            outcomes,
            [
                refused("CLIPImageProcessor"),
                refused("CLIPImageProcessor"),
                refused("x.XImageProcessor"),
                refused("x.XImageProcessor"),
                "1368".to_string(),
                "1368".to_string(),
                "1368".to_string(),
                "1368".to_string(),
            ]
        );
    }

    #[test]
    fn llava_reads_a_null_or_legacy_image_class_as_transformers_does() {
        let dir = std::env::temp_dir().join(format!(
            "mm-registry-llava-null-image-class-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let image = |class: &str| {
            LLAVA_NEXT_PREPROCESSOR.replace(
                r#""image_processor_type": "LlavaNextImageProcessor""#,
                class,
            )
        };
        let null = image(r#""image_processor_type": null"#);
        let legacy = image(r#""feature_extractor_type": "LlavaNextFeatureExtractor""#);
        let alias_as_class = image(r#""image_processor_type": "LlavaNextFeatureExtractor""#);
        let config = |class: &str| {
            LLAVA_NEXT_CONFIG.replace(
                r#""model_type": "llava_next""#,
                &format!(r#""image_processor_type": {class}, "model_type": "llava_next""#),
            )
        };
        let clip = config(r#""CLIPImageProcessor""#);
        let mut outcomes = Vec::new();
        for (config, image) in [
            (LLAVA_NEXT_CONFIG.to_string(), &null),
            (config(r#""LlavaNextImageProcessorPil""#), &null),
            (clip.clone(), &legacy),
            (clip, &null),
            (LLAVA_NEXT_CONFIG.to_string(), &alias_as_class),
        ] {
            let processor = llava_next_saved(r#""processor_class": "LlavaNextProcessor", "#, image);
            std::fs::write(dir.join("config.json"), &config).unwrap();
            std::fs::write(dir.join("processor_config.json"), &processor).unwrap();
            outcomes.push(outcome_for_64x48(spec_from_hf_configs(&config, &processor)));
            outcomes.push(outcome_for_64x48(spec_from_model_dir(&dir)));
        }
        std::fs::remove_dir_all(&dir).unwrap();
        // Transformers 5.19 gives 1368 tokens for the first three and fails on the last two.
        let clip = r#"llava_next: image processor class "CLIPImageProcessor" cannot be honored"#;
        let alias = r#"llava_next: preprocessor knob image_processor_type = "LlavaNextFeatureExtractor" cannot be honored"#;
        assert_eq!(
            outcomes,
            [
                "1368", "1368", "1368", "1368", "1368", "1368", clip, clip, alias, alias
            ]
        );
    }

    #[test]
    fn llava_next_compares_the_default_of_an_omitted_pinpoint_grid() {
        let dir = std::env::temp_dir().join(format!(
            "mm-registry-llava-next-default-grid-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let grid = r#""image_grid_pinpoints": [[336, 672], [672, 336], [672, 672], [1008, 336], [336, 1008]],"#;
        let with = |json: &str, value: &str| {
            let edited = json.replace(grid, value);
            assert_ne!(edited, json);
            edited
        };
        let (config, image) = (LLAVA_NEXT_CONFIG, LLAVA_NEXT_PREPROCESSOR);
        let mut outcomes = Vec::new();
        for (config, image) in [
            (with(config, ""), image.to_string()),
            (config.to_string(), with(image, "")),
            (with(config, ""), with(image, "")),
            (
                with(config, r#""image_grid_pinpoints": null,"#),
                with(image, ""),
            ),
            (
                with(
                    config,
                    r#""image_grid_pinpoints": [[336, 672], [672, 336]],"#,
                ),
                with(image, ""),
            ),
            (
                config.to_string(),
                with(image, r#""image_grid_pinpoints": null,"#),
            ),
        ] {
            let processor =
                llava_next_saved(r#""processor_class": "LlavaNextProcessor", "#, &image);
            std::fs::write(dir.join("config.json"), &config).unwrap();
            std::fs::write(dir.join("processor_config.json"), &processor).unwrap();
            outcomes.push(outcome_for_64x48(spec_from_hf_configs(&config, &processor)));
            outcomes.push(outcome_for_64x48(spec_from_model_dir(&dir)));
        }
        std::fs::remove_dir_all(&dir).unwrap();
        // Transformers 5.19 fills an omitted grid, or a null one in config.json, with
        // the same five pinpoints, and fails on a null grid in the image settings.
        let other = "llava_next: config.json and the image processor must give the same \
                     image_grid_pinpoints";
        let null = "llava_next: preprocessor knob image_grid_pinpoints = null cannot be honored";
        assert_eq!(
            outcomes,
            [
                "1368", "1368", "1368", "1368", "1368", "1368", "1368", "1368", other, other, null,
                null
            ]
        );
    }

    #[test]
    fn llava_refuses_a_winning_auto_processor_reference() {
        let dir = std::env::temp_dir().join(format!(
            "mm-registry-llava-remote-processor-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let reference = r#""auto_map": {"AutoProcessor": "LlavaNextProcessor"}, "#;
        let remote_config = LLAVA_NEXT_CONFIG.replacen('{', &format!("{{{reference}"), 1);
        let class = r#""processor_class": "LlavaNextProcessor", "#;
        let mut outcomes = Vec::new();
        for (config, outer) in [
            (remote_config.as_str(), String::new()),
            (LLAVA_NEXT_CONFIG, format!("{reference}{class}")),
            (remote_config.as_str(), class.to_string()),
        ] {
            let processor = llava_next_saved(&outer, LLAVA_NEXT_PREPROCESSOR);
            std::fs::write(dir.join("config.json"), config).unwrap();
            std::fs::write(dir.join("processor_config.json"), &processor).unwrap();
            outcomes.push(outcome_for_64x48(spec_from_hf_configs(config, &processor)));
            outcomes.push(outcome_for_64x48(spec_from_model_dir(&dir)));
        }
        std::fs::remove_dir_all(&dir).unwrap();
        // Transformers 5.19 with trust_remote_code=True cannot import the reference; a
        // processor_class read before config.json keeps config.json unread.
        let refused = r#"llava_next: AutoProcessor "LlavaNextProcessor" cannot be honored"#;
        assert_eq!(
            outcomes,
            [refused, refused, refused, refused, "1368", "1368"]
        );
    }

    #[test]
    fn llava_refuses_custom_config_code_when_auto_processor_reaches_config_json() {
        let dir = std::env::temp_dir().join(format!(
            "mm-registry-llava-auto-config-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let config = LLAVA_NEXT_CONFIG.replace(
            r#""model_type": "llava_next""#,
            r#""auto_map": {"AutoConfig": "configuration_x.XConfig"}, "model_type": "llava_next""#,
        );
        std::fs::write(dir.join("config.json"), &config).unwrap();
        let mut outcomes = Vec::new();
        for outer in ["", r#""processor_class": "LlavaNextProcessor", "#] {
            let processor = llava_next_saved(outer, LLAVA_NEXT_PREPROCESSOR);
            std::fs::write(dir.join("processor_config.json"), &processor).unwrap();
            outcomes.push(outcome_for_64x48(spec_from_hf_configs(&config, &processor)));
            outcomes.push(outcome_for_64x48(spec_from_model_dir(&dir)));
        }
        std::fs::remove_dir_all(&dir).unwrap();
        let refused =
            r#"llava_next: config.json AutoConfig "configuration_x.XConfig" cannot be honored"#;
        assert_eq!(outcomes, [refused, refused, "1368", "1368"]);
    }

    #[test]
    fn llava_counts_an_empty_processor_config_at_its_transformers_defaults() {
        let dir = std::env::temp_dir().join(format!(
            "mm-registry-llava-empty-processor-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), LLAVA_NEXT_CONFIG).unwrap();
        std::fs::write(
            dir.join("preprocessor_config.json"),
            LLAVA_NEXT_PREPROCESSOR,
        )
        .unwrap();
        let without = outcome_for_64x48(spec_from_model_dir(&dir));
        std::fs::write(dir.join("processor_config.json"), "{}").unwrap();
        let empty = outcome_for_64x48(spec_from_model_dir(&dir));
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(
            [without, empty],
            [
                "1368",
                "llava_next: processor_config.json patch_size = null cannot be honored"
            ]
        );
    }
}
