// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Expansion adapted from transformers' processing_llava.py (Apache-2.0), v5.19.0.

//! LLaVA-1.5 images as transformers' `LlavaProcessor` runs them: `load_image`
//! decodes with the EXIF orientation applied, the CLIP pipeline
//! ([`crate::models::clip`]) gives one `[1, 3, H, W]` crop per image, and each
//! `<image>` expands to one copy of itself per vision feature.

use crate::engine_fields::EngineField;
use crate::image::decode::{DecodeLimits, decode_rgb_exif_transposed};
use crate::models::clip::ClipPipeline;
use crate::models::qwen_vl::Resampler;
use crate::processor::{
    DecodedMedia, MediaMetadata, MmFamilyProcessor, ProcessedItem, Tensor, TensorData, TokenLayout,
    try_vec,
};
use crate::token_layout::layout_by_placeholder;
use crate::{MmError, Result, error_text, execution};

/// Resolved processor params: the ids and the vision tower from `config.json`,
/// the knobs from `preprocessor_config.json`.
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct LlavaSpec {
    /// `<image>`: the chat-template placeholder and every feature position.
    pub image_token_id: i32,
    pub patch_size: u32,
    /// Encoder tokens per image beyond the patches (1 for CLIP's CLS).
    pub num_additional_image_tokens: u32,
    pub vision_feature_select_strategy: FeatureSelect,
    /// HF `size.shortest_edge`.
    pub shortest_edge: u32,
    /// HF `crop_size` as `[height, width]`.
    pub crop_size: [u32; 2],
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    #[serde(default)]
    pub resample: Resampler,
}

/// `vision_feature_select_strategy`: `default` drops one token (the CLS).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FeatureSelect {
    Default,
    Full,
}

/// LLaVA-1.5 image processor: HF `LlavaProcessor` pixels and prompt layout.
///
/// ```
/// use dynamo_multimodal::{Result, registry, token_layout};
/// use dynamo_multimodal::processor::MediaMetadata;
/// # fn main() -> Result<()> {
/// // llava-hf/llava-1.5-7b-hf: config.json and preprocessor_config.json.
/// let family = registry::processor_from_spec(r#"{
///     "family": "llava", "image_token_id": 32000, "patch_size": 14,
///     "num_additional_image_tokens": 1, "vision_feature_select_strategy": "default",
///     "shortest_edge": 336, "crop_size": [336, 336],
///     "image_mean": [0.48145466, 0.4578275, 0.40821073],
///     "image_std": [0.26862954, 0.26130258, 0.27577711]
/// }"#)?;
/// // Every image is cropped to 336x336: 24 x 24 patches.
/// let media = [MediaMetadata::Image { width: 800, height: 600 }];
/// assert_eq!(family.num_media_tokens(&media[0])?, 576);
/// // USER: <image>\nDescribe. ASSISTANT:
/// let ids = [
///     1, 3148, 1001, 29901, 29871, 32000, 29871, 13, 4002, 29581, 29889, 319, 1799, 9047, 13566,
///     29901,
/// ];
/// let layout = family.layout_from_metadata(&ids, &media)?;
/// // 4096: the context length of the Vicuna-7B text model.
/// let expanded = token_layout::apply_layout(&ids, &layout, &[576], 4096)?;
/// assert_eq!(expanded.input_ids.len(), ids.len() + 575);
/// assert_eq!(expanded.offsets, [(5, 580)]);
/// # Ok(())
/// # }
/// ```
pub struct LlavaProcessor {
    spec: LlavaSpec,
    clip: ClipPipeline,
    count: usize,
}

impl LlavaProcessor {
    pub fn new(spec: LlavaSpec) -> Result<Self> {
        if spec.image_token_id < 0 || spec.patch_size == 0 {
            return Err(MmError::invalid_input(
                "llava spec: image_token_id must be nonnegative and patch_size positive",
            ));
        }
        let clip = ClipPipeline::new(
            spec.shortest_edge,
            spec.crop_size,
            spec.image_mean,
            spec.image_std,
            spec.resample,
        )?;
        let patch = spec.patch_size as usize;
        let [crop_h, crop_w] = clip.crop_size();
        let dropped = usize::from(spec.vision_feature_select_strategy == FeatureSelect::Default);
        let count = ((crop_h / patch) * (crop_w / patch))
            .checked_add(spec.num_additional_image_tokens as usize)
            .and_then(|n| n.checked_sub(dropped))
            .filter(|count| *count > 0)
            .ok_or_else(|| {
                MmError::invalid_input("llava spec: an image must have at least one feature token")
            })?;
        Ok(Self { spec, clip, count })
    }

    fn image_count(&self, media: &MediaMetadata) -> Result<usize> {
        match media {
            MediaMetadata::Image { .. } => Ok(self.count),
            _ => Err(MmError::unsupported("llava supports only images")),
        }
    }
}

impl MmFamilyProcessor for LlavaProcessor {
    fn engine_fields(&self, item: ProcessedItem) -> Result<Vec<EngineField>> {
        use crate::engine_fields::{batched, unbatch};
        Ok(vec![batched("pixel_values", false, unbatch(item.feature))])
    }

    /// `transformers.image_utils.load_image`: the EXIF orientation applied,
    /// then `convert("RGB")`.
    fn decode_image(&self, data: &[u8], limits: &DecodeLimits) -> Result<DecodedMedia> {
        let (rgb, height, width) = decode_rgb_exif_transposed(data, limits)?;
        Ok(DecodedMedia::Image { rgb, height, width })
    }

    fn num_media_tokens(&self, media: &MediaMetadata) -> Result<usize> {
        self.image_count(media)
    }

    fn layout_from_metadata(
        &self,
        input_ids: &[i32],
        media: &[MediaMetadata],
    ) -> Result<TokenLayout> {
        let counts = media
            .iter()
            .map(|item| self.image_count(item))
            .collect::<Result<Vec<_>>>()?;
        layout_by_placeholder(input_ids, self.spec.image_token_id, &counts)
    }

    fn process_item(&self, media: &DecodedMedia) -> Result<ProcessedItem> {
        let DecodedMedia::Image { rgb, height, width } = media else {
            return Err(MmError::unsupported(error_text(format_args!(
                "llava: expects an RGB image"
            ))));
        };
        let pixel_values = execution::on_caller_below(height * width, || {
            self.clip.pixel_values(rgb, *height, *width)
        })?;
        let [crop_h, crop_w] = self.clip.crop_size();
        Ok(ProcessedItem {
            modality: media.modality(),
            feature_token_count: self.count,
            feature: Tensor {
                shape: try_vec([1, 3, crop_h, crop_w])?,
                data: TensorData::F32(pixel_values),
            },
            aux: Vec::new(),
            geometry: None,
        })
    }

    fn layout(&self, input_ids: &[i32], items: &[ProcessedItem]) -> Result<TokenLayout> {
        let counts: Vec<usize> = items.iter().map(|item| item.feature_token_count).collect();
        layout_by_placeholder(input_ids, self.spec.image_token_id, &counts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// llava-hf/llava-1.5-7b-hf.
    fn spec() -> LlavaSpec {
        LlavaSpec {
            image_token_id: 32000,
            patch_size: 14,
            num_additional_image_tokens: 1,
            vision_feature_select_strategy: FeatureSelect::Default,
            shortest_edge: 336,
            crop_size: [336, 336],
            image_mean: [0.481_454_66, 0.457_827_5, 0.408_210_73],
            image_std: [0.268_629_54, 0.261_302_6, 0.275_777_1],
            resample: Resampler::AtenU8,
        }
    }

    #[test]
    fn counts_follow_the_crop_and_the_strategy() {
        let count = |edit: fn(&mut LlavaSpec)| {
            let mut spec = spec();
            edit(&mut spec);
            LlavaProcessor::new(spec).map(|processor| processor.count)
        };
        assert_eq!(
            count(|spec| spec.vision_feature_select_strategy = FeatureSelect::Full).unwrap(),
            577
        );
        assert_eq!(
            count(|spec| spec.num_additional_image_tokens = 0).unwrap(),
            575
        );
        assert!(
            count(|spec| {
                spec.crop_size = [13, 336];
                spec.num_additional_image_tokens = 0;
            })
            .is_err()
        );
        assert!(count(|spec| spec.patch_size = 0).is_err());
        assert!(count(|spec| spec.image_token_id = -1).is_err());
    }

    #[test]
    fn metadata_counts_match_hf_at_any_size() {
        // `LlavaProcessor._get_num_multimodal_tokens` gives 576 at every size.
        let processor = LlavaProcessor::new(spec()).unwrap();
        for (width, height) in [(1, 1), (1920, 1080), (6007, 1), (16384, 16384)] {
            let media = MediaMetadata::Image { width, height };
            assert_eq!(processor.num_media_tokens(&media).unwrap(), 576);
        }
    }
}
