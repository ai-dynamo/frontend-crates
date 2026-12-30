// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What an engine runs beyond the checkpoint for each modality, as its model
//! info reports it, and the spec that serves each modality under it.

use std::collections::BTreeMap;
use std::path::Path;

use serde::de::DeserializeOwned;
use serde_json::{Map, Value};

use super::{ModelDir, ProcessorSpec, build_processor, spec_from_files};
use crate::models::nemotron_vl::check_profile;
use crate::processor::Modality;
use crate::video::sample::{CountRule, FrameRule, Rounding, UniformFrames};
use crate::{MmError, Result};

/// What an engine runs beyond the checkpoint for each modality. The default
/// runs the checkpoint as it is.
#[derive(Clone, Debug, Default, PartialEq, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MediaSettings {
    pub image: ModalitySettings,
    pub video: ModalitySettings,
    pub audio: ModalitySettings,
}

/// What an engine runs beyond the checkpoint for one modality.
#[derive(Clone, Debug, Default, PartialEq, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ModalitySettings {
    /// An RFC 7396 JSON merge patch per checkpoint file, by file name. The
    /// patched file holds the values that the engine runs.
    pub config_patches: BTreeMap<String, Value>,
    /// A merge patch on the serialized spec, after the config patches and
    /// before the stages: the knobs that the engine runs and no file holds.
    /// A patch object at a null value of the spec does nothing.
    pub spec_patch: Map<String, Value>,
    /// The stages that the engine runs and the checkpoint's processor does
    /// not, in media order.
    pub stages: Vec<MediaStage>,
    /// The engine's token count depends on something that these settings do
    /// not state.
    pub inexact: bool,
}

/// One stage that the engine runs on the media. [`MediaSettings::specs`]
/// lists the rules that the crate runs.
#[derive(Clone, Debug, PartialEq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MediaStage {
    pub kind: MediaStageKind,
    pub rule: String,
    #[serde(default)]
    pub params: Map<String, Value>,
}

/// Where a stage runs on the media path.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum MediaStageKind {
    /// Bytes to frames or samples.
    Decode,
    /// The frames or items that the engine keeps.
    Select,
    /// The size of each image or frame before the processor.
    Fit,
    /// The processor.
    Process,
    /// The tokens that the engine drops after the processor.
    Reduce,
    /// A kind that the crate does not know.
    #[serde(other)]
    Unknown,
}

/// The spec that serves one modality.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ModalitySpec {
    pub spec: ProcessorSpec,
    /// The rule that the engine picks the frames by. With a rule, the host
    /// picks them with [`plan_frames`](crate::video::sample::plan_frames), and
    /// `spec.frame_rule()` gives `Ok(None)`.
    pub frames: Option<FrameRule>,
}

/// The spec of each modality, resolved under the settings of that modality
/// alone. An `Err` means that the crate cannot give the engine's token count
/// for that modality, so a router routes its media by text.
#[derive(Debug)]
#[non_exhaustive]
pub struct MediaSpecs {
    pub image: Result<ModalitySpec>,
    pub video: Result<ModalitySpec>,
    pub audio: Result<ModalitySpec>,
}

impl MediaSettings {
    /// The spec of each modality of the model directory `dir`. Each modality
    /// reads the files of [`spec_from_model_dir`](super::spec_from_model_dir)
    /// under its own config patches, applies its spec patch with
    /// [`ProcessorSpec::merge_patch`], then runs its stages. The crate runs
    /// these stages:
    ///
    /// - video `select` `uniform`: the fields of [`UniformFrames`];
    /// - video `select` `up_to`: `max_frames`, which keeps that many frames
    ///   of a longer clip at truncated, even steps, and every frame of a
    ///   shorter one;
    /// - video `select` `rate_walk`: the fields of
    ///   [`GlmWalk`](crate::video::sample::GlmWalk);
    /// - video `reduce` `token_pruning`: `rate`, the share of video tokens
    ///   that the engine drops, in `[0, 1)`.
    ///
    /// A modality is `Err` when it is `inexact`, when it patches a file that
    /// the directory lacks or that the resolver does not read, when its spec
    /// patch does not take effect or changes the processor, when it has
    /// another stage, another param or a second `select` or `token_pruning`
    /// stage, or when [`build_processor`] refuses its spec or gives a
    /// processor that does not take that modality.
    pub fn specs(&self, dir: &Path) -> MediaSpecs {
        MediaSpecs {
            image: self.image.spec(dir, Modality::Image),
            video: self.video.spec(dir, Modality::Video),
            audio: self.audio.spec(dir, Modality::Audio),
        }
    }
}

impl ModalitySettings {
    fn spec(&self, dir: &Path, modality: Modality) -> Result<ModalitySpec> {
        let name = name(modality);
        if self.inexact {
            return Err(MmError::unsupported(format!(
                "the engine's {name} token count depends on a setting that it does not state"
            )));
        }
        let files = ModelDir {
            spec_patch: Some(&self.spec_patch),
            ..ModelDir::new(dir, &self.config_patches)
        };
        let spec = spec_from_files(&files)?;
        files.check_patches_applied()?;
        let served = run_stages(spec.merge_patch(&self.spec_patch)?, &self.stages, modality)?;
        if !(build_processor(served.spec.clone())?.capabilities()).supports(modality) {
            return Err(MmError::unsupported(format!("the spec takes no {name}")));
        }
        Ok(served)
    }
}

impl ProcessorSpec {
    /// The spec under `patch`, an RFC 7396 JSON merge patch on the serialized
    /// spec, except that a patch object whose target is null does not merge.
    /// `InvalidInput` when the patch is not empty and the spec does not read
    /// back from its JSON, as for a non-finite value, when the patched JSON is
    /// no spec or selects another processor, or when a value of the patch does
    /// not appear at its path in the patched spec, as for a key that the spec
    /// does not have. `Err` when the patched spec fails
    /// [`ProcessorSpec::validate`].
    pub fn merge_patch(self, patch: &Map<String, Value>) -> Result<Self> {
        if patch.is_empty() {
            return self.validate().map(|()| self);
        }
        let invalid =
            |error| MmError::invalid_input_with_source("the spec patch gives no spec", error);
        let mut value = serde_json::to_value(&self).map_err(invalid)?;
        // JSON writes a non-finite float as null, which reads back as another spec.
        if (Self::try_from(value.clone()).map(|spec| format!("{spec:?}"))).ok()
            != Some(format!("{self:?}"))
        {
            return Err(MmError::invalid_input(
                "the spec does not read back from its JSON",
            ));
        }
        let mut leaves = Vec::new();
        if let Value::Object(spec) = &mut value {
            merge_present(spec, patch, "", &mut leaves);
        }
        let spec = Self::try_from(value).map_err(invalid)?;
        // `merge_patches` selects `Gemma4UnifiedProcessor`, which the resolver
        // reads from `config.json` `model_type`.
        let unified = |spec: &Self| matches!(spec, Self::Gemma4(gemma) if gemma.merge_patches);
        if std::mem::discriminant(&spec) != std::mem::discriminant(&self)
            || unified(&spec) != unified(&self)
        {
            return Err(MmError::invalid_input(
                "the spec patch changes the processor",
            ));
        }
        let served = serde_json::to_value(&spec).map_err(invalid)?;
        for (path, value) in leaves {
            if !same(served.pointer(&path).unwrap_or(&Value::Null), &value) {
                return Err(MmError::invalid_input(format!(
                    "the spec patch sets {path} to {value}, which the spec does not keep"
                )));
            }
        }
        spec.validate()?;
        Ok(spec)
    }
}

/// RFC 7396 on `target`, except that a patch object whose target is null
/// does not merge. `leaves` gets the JSON pointer and value of each
/// patch value that merges whole.
fn merge_present(
    target: &mut Map<String, Value>,
    patch: &Map<String, Value>,
    path: &str,
    leaves: &mut Vec<(String, Value)>,
) {
    for (key, value) in patch {
        let path = format!("{path}/{}", key.replace('~', "~0").replace('/', "~1"));
        match (target.get_mut(key), value) {
            (Some(Value::Object(inner)), Value::Object(patch)) => {
                merge_present(inner, patch, &path, leaves);
            }
            (Some(Value::Null), Value::Object(_)) => {}
            (_, Value::Null) => {
                target.remove(key);
                leaves.push((path, Value::Null));
            }
            _ => {
                target.insert(key.clone(), value.clone());
                leaves.push((path, value.clone()));
            }
        }
    }
}

/// JSON equality, with numbers equal when they round to the same `f32`,
/// because a spec holds some numbers as `f32`.
fn same(served: &Value, patched: &Value) -> bool {
    match (served, patched) {
        (Value::Number(a), Value::Number(b)) => a
            .as_f64()
            .zip(b.as_f64())
            .is_some_and(|(a, b)| a as f32 == b as f32),
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same(a, b))
        }
        _ => served == patched,
    }
}

fn run_stages(
    spec: ProcessorSpec,
    stages: &[MediaStage],
    modality: Modality,
) -> Result<ModalitySpec> {
    let mut served = ModalitySpec { spec, frames: None };
    let mut pruned = false;
    for stage in stages {
        match (modality, stage.kind, stage.rule.as_str()) {
            (Modality::Video, MediaStageKind::Select, _) if served.frames.is_some() => {
                return Err(MmError::unsupported(
                    "the crate plans one video select stage",
                ));
            }
            (Modality::Video, MediaStageKind::Select, rule) => {
                let frames = frame_rule(stage, rule)?;
                frames.validate()?;
                served.spec = host_frames(served.spec)?;
                served.frames = Some(frames);
            }
            (Modality::Video, MediaStageKind::Reduce, "token_pruning") if pruned => {
                return Err(MmError::unsupported(
                    "the crate plans one video token_pruning stage",
                ));
            }
            (Modality::Video, MediaStageKind::Reduce, "token_pruning") => {
                #[derive(serde::Deserialize)]
                #[serde(deny_unknown_fields)]
                struct TokenPruning {
                    rate: f64,
                }
                let TokenPruning { rate } = params(stage)?;
                served.spec = video_pruning(served.spec, rate)?;
                pruned = true;
            }
            _ => return Err(no_stage(stage, modality)),
        }
    }
    Ok(served)
}

fn frame_rule(stage: &MediaStage, rule: &str) -> Result<FrameRule> {
    match rule {
        "uniform" => params(stage).map(FrameRule::Uniform),
        "rate_walk" => params(stage).map(FrameRule::GlmWalk),
        "up_to" => {
            #[derive(serde::Deserialize)]
            #[serde(deny_unknown_fields)]
            struct UpTo {
                max_frames: u64,
            }
            let UpTo { max_frames } = params(stage)?;
            // With min_frames equal to max_frames, the rate does not change the count.
            Ok(FrameRule::Uniform(UniformFrames {
                fps: 1.0,
                min_frames: max_frames,
                max_frames,
                num_frames: None,
                count: CountRule::Trunc,
                rounding: Rounding::TruncF64Unique,
            }))
        }
        _ => Err(no_stage(stage, Modality::Video)),
    }
}

fn params<T: DeserializeOwned>(stage: &MediaStage) -> Result<T> {
    serde_json::from_value(Value::Object(stage.params.clone())).map_err(|error| {
        MmError::invalid_input_with_source(
            format!("invalid params of the {} stage", stage.rule),
            error,
        )
    })
}

fn no_stage(stage: &MediaStage, modality: Modality) -> MmError {
    MmError::unsupported(format!(
        "the crate runs no {} {:?} stage named {}",
        name(modality),
        stage.kind,
        stage.rule
    ))
}

fn name(modality: Modality) -> &'static str {
    match modality {
        Modality::Image => "image",
        Modality::Video => "video",
        Modality::Audio => "audio",
    }
}

/// `spec` with the frames that the host picks, so that its own frame rule
/// gives `Ok(None)`.
fn host_frames(mut spec: ProcessorSpec) -> Result<ProcessorSpec> {
    let takes_frames = match &mut spec {
        ProcessorSpec::QwenVl(spec) => spec.video.as_mut().map(|video| video.pre_sampled = true),
        ProcessorSpec::Glm5NextImage(spec) => {
            (spec.planner.video.as_mut()).map(|video| video.pre_sampled = true)
        }
        ProcessorSpec::NemotronVl(spec) => spec.video.as_ref().map(|_| ()),
        _ => None,
    };
    takes_frames
        .ok_or_else(|| MmError::unsupported("the spec takes no frames that the host picks"))?;
    Ok(spec)
}

/// `spec` with the share of video tokens that the engine drops. Every spec
/// takes a share of 0. A share above 0 needs a Nemotron VL profile whose
/// processor plans the drop.
fn video_pruning(mut spec: ProcessorSpec, rate: f64) -> Result<ProcessorSpec> {
    if !(0.0..1.0).contains(&rate) {
        return Err(MmError::invalid_input(
            "the video pruning rate must be in [0, 1)",
        ));
    }
    if let ProcessorSpec::NemotronVl(spec) = &mut spec
        && let Some(video) = &mut spec.video
    {
        video.pruning_rate = rate;
        check_profile(spec)?;
    } else if rate > 0.0 {
        return Err(MmError::unsupported("the spec plans no video pruning"));
    }
    Ok(spec)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::glm5_next::{Glm5NextImageSpec, Glm5NextVideoBudget};
    use serde_json::json;

    fn qwen() -> ProcessorSpec {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/qwen3_vl_video/models/qwen3_5");
        super::super::spec_from_model_dir(&dir).unwrap()
    }

    fn glm() -> Glm5NextImageSpec {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/glm5_next_video/fps30_3s/case.json");
        let case: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        serde_json::from_value(case["spec"].clone()).unwrap()
    }

    /// A Nemotron VL checkpoint under one of the profiles that the crate covers.
    fn nemotron(profile: &str) -> ProcessorSpec {
        let (tile_rule, video_rules) = match profile {
            "per_image" => (
                "closest_patch",
                json!({"missing_fps": "omit", "prompt": "split_spans"}),
            ),
            "text_aware" => (
                "native_round",
                json!({"pruned_tokens": "spread", "missing_fps": "zero", "prompt": "split_spans"}),
            ),
            "strict" => (
                "closest_patch",
                json!({"pruned_tokens": "first_group", "missing_fps": "refuse", "prompt": "inline_replacement"}),
            ),
            _ => unreachable!("{profile}"),
        };
        let mut video = json!({
            "temporal_patch_size": 2, "target_num_patches": 1024,
            "maintain_aspect_ratio": true, "image_size": 0, "pruning_rate": 0.0
        });
        video
            .as_object_mut()
            .unwrap()
            .extend(video_rules.as_object().unwrap().clone());
        serde_json::from_value(json!({
            "family": "nemotron_vl", "tile_rule": tile_rule, "request_budget": profile,
            "max_model_len": 262144,
            "image_token_id": 18, "image_start_token_id": 19, "image_end_token_id": 20,
            "patch_size": 16, "downsample_factor": 2,
            "min_num_patches": 1024, "max_num_patches": 13312,
            "image_mean": [0.48145466, 0.4578275, 0.40821073],
            "image_std": [0.26862954, 0.26130258, 0.27577711],
            "video": video
        }))
        .unwrap()
    }

    fn gemma4(merge_patches: bool) -> ProcessorSpec {
        serde_json::from_value(json!({
            "family": "gemma4", "image_token_id": 258880, "boi_token_id": 255999,
            "eoi_token_id": 258882, "patch_size": 16, "pooling_kernel_size": 3,
            "max_soft_tokens": 280, "merge_patches": merge_patches
        }))
        .unwrap()
    }

    /// `qwen()` with `max_pixels` below its `min_pixels`.
    fn narrow_qwen() -> ProcessorSpec {
        let ProcessorSpec::QwenVl(mut spec) = qwen() else {
            unreachable!("qwen() is a qwen_vl spec");
        };
        spec.max_pixels = 65_535;
        ProcessorSpec::QwenVl(spec)
    }

    fn stage(kind: &str, rule: &str, params: Value) -> MediaStage {
        serde_json::from_value(json!({"kind": kind, "rule": rule, "params": params})).unwrap()
    }

    #[test]
    fn the_host_picks_the_frames_where_the_processor_takes_them() {
        let up_to = [stage("select", "up_to", json!({"max_frames": 8}))];
        let mut images_only = qwen();
        if let ProcessorSpec::QwenVl(spec) = &mut images_only {
            spec.video = None;
        }
        let no_frames = Err("the spec takes no frames that the host picks");
        for (name, spec, expected) in [
            ("qwen", qwen(), Ok(None)),
            ("glm pixels", ProcessorSpec::Glm5NextImage(glm()), Ok(None)),
            (
                "glm metadata",
                ProcessorSpec::Glm5Next(glm().planner),
                no_frames,
            ),
            ("nemotron", nemotron("text_aware"), Ok(None)),
            ("qwen images only", images_only, no_frames),
        ] {
            let rule = run_stages(spec, &up_to, Modality::Video)
                .map(|served| served.spec.frame_rule().unwrap())
                .map_err(|error| error.to_string());
            assert_eq!(rule, expected.map_err(str::to_owned), "{name}");
        }
    }

    fn patch(value: Value) -> Map<String, Value> {
        serde_json::from_value(value).unwrap()
    }

    fn refusal(patched: Result<ProcessorSpec>) -> String {
        match patched {
            Err(MmError::InvalidInput { message, .. }) => message,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_spec_patch_sets_spec_fields() {
        let patched = qwen().merge_patch(&patch(json!({
            "max_pixels": 1003520, "image_mean": [0.1, 0.2, 0.3]
        })));
        match patched {
            Ok(ProcessorSpec::QwenVl(spec)) => {
                assert_eq!(
                    (spec.max_pixels, spec.image_mean),
                    (1003520, [0.1, 0.2, 0.3])
                );
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_spec_patch_refuses_what_the_spec_does_not_keep() {
        let other = "the spec patch changes the processor";
        for (spec, value, error) in [
            (
                qwen(),
                json!({"image_size": 448}),
                "the spec patch sets /image_size to 448, which the spec does not keep",
            ),
            (
                qwen(),
                json!({"vidoe": {"fps": 2}}),
                r#"the spec patch sets /vidoe to {"fps":2}, which the spec does not keep"#,
            ),
            // Past the f32 range, the field holds infinity, which serializes as null.
            (
                qwen(),
                json!({"image_mean": [1e39, 0.5, 0.5]}),
                "the spec patch sets /image_mean to [1e+39,0.5,0.5], which the spec does not keep",
            ),
            (
                qwen(),
                json!({"patch_size": "large"}),
                "the spec patch gives no spec",
            ),
            (qwen(), json!({"family": "phi3_v", "num_crops": 4}), other),
            (
                ProcessorSpec::Glm5Next(glm().planner),
                json!({"image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}),
                other,
            ),
            (
                ProcessorSpec::Glm5NextImage(glm()),
                json!({"image_mean": null, "image_std": null, "resample": null}),
                other,
            ),
            (gemma4(false), json!({"merge_patches": true}), other),
            (gemma4(true), json!({"merge_patches": false}), other),
            (
                qwen(),
                json!({"max_pixels": 65_535}),
                "qwen_vl spec: min_pixels must be positive and no greater than max_pixels",
            ),
            (
                narrow_qwen(),
                json!({}),
                "qwen_vl spec: min_pixels must be positive and no greater than max_pixels",
            ),
        ] {
            assert_eq!(
                refusal(spec.merge_patch(&patch(value.clone()))),
                error,
                "{value}"
            );
        }
    }

    #[test]
    fn a_spec_patch_value_that_the_processor_does_not_support_fails_the_patch() {
        let patched =
            nemotron("per_image").merge_patch(&patch(json!({"video": {"pruning_rate": 0.5}})));
        assert_eq!(
            patched.unwrap_err().to_string(),
            "nemotron_vl: the selected profile writes every video token, so pruning_rate must be 0"
        );
    }

    #[test]
    fn a_spec_patch_keeps_the_gemma4_processor_that_the_checkpoint_names() {
        for unified in [false, true] {
            let keep = json!({"merge_patches": unified});
            assert!(gemma4(unified).merge_patch(&patch(keep)).is_ok());
        }
    }

    #[test]
    fn a_spec_patch_object_merges_only_into_an_object_that_the_spec_has() {
        let budget = |spec| match ProcessorSpec::Glm5NextImage(spec)
            .merge_patch(&patch(json!({"video": {"budget": "per_video"}})))
        {
            Ok(ProcessorSpec::Glm5NextImage(spec)) => spec.planner.video.map(|video| video.budget),
            other => panic!("{other:?}"),
        };
        let mut images_only = glm();
        images_only.planner.video = None;
        assert_eq!(budget(glm()), Some(Glm5NextVideoBudget::PerVideo));
        assert_eq!(budget(images_only), None);
    }

    #[test]
    fn a_spec_patch_null_deletes_an_optional_field() {
        match qwen().merge_patch(&patch(json!({"video": null}))) {
            Ok(ProcessorSpec::QwenVl(spec)) => assert!(spec.video.is_none()),
            other => panic!("{other:?}"),
        }
        let unpatched = serde_json::to_value(qwen()).unwrap();
        let patched = qwen().merge_patch(&patch(json!({"audio": null}))).unwrap();
        assert_eq!(serde_json::to_value(patched).unwrap(), unpatched);
    }

    #[test]
    fn a_pruning_share_reaches_only_a_spec_that_plans_it() {
        let pruning = |served: ModalitySpec| match served.spec {
            ProcessorSpec::NemotronVl(spec) => spec.video.map(|video| video.pruning_rate),
            _ => None,
        };
        for (name, spec, rate, kept) in [
            ("per_image", nemotron("per_image"), 0.0, Ok(Some(0.0))),
            (
                "per_image",
                nemotron("per_image"),
                0.5,
                Err(
                    "nemotron_vl: the selected profile writes every video token, so pruning_rate must be 0",
                ),
            ),
            ("text_aware", nemotron("text_aware"), 0.5, Ok(Some(0.5))),
            ("strict", nemotron("strict"), 0.5, Ok(Some(0.5))),
            (
                "strict",
                nemotron("strict"),
                1.0,
                Err("the video pruning rate must be in [0, 1)"),
            ),
            ("qwen", qwen(), 0.0, Ok(None)),
            ("qwen", qwen(), 0.5, Err("the spec plans no video pruning")),
        ] {
            let stages = [stage("reduce", "token_pruning", json!({"rate": rate}))];
            let read = run_stages(spec, &stages, Modality::Video)
                .map(pruning)
                .map_err(|error| error.to_string());
            assert_eq!(read, kept.map_err(str::to_owned), "{name} {rate}");
        }
    }
}
