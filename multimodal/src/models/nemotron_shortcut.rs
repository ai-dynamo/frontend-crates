// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Nemotron Shortcut images as its HF processor (`Nemotron4Processor`) runs
//! them, which is the training transform.
//!
//! Loading, as vLLM and SGLang (since sglang#46123) load images: the EXIF
//! orientation applied, then any transparency composited onto white, as the
//! HF processor also does.
//!
//! Preprocessing:
//! - the grid: the long side fit into `longest_edge` with round half to even,
//!   then each side rounded up to a multiple of `patch_size * spatial_merge_size`;
//! - `u8 / 255` in f32, then `cv2.resize(INTER_AREA)` on the f32 image to the grid;
//! - CLIP normalization, planar `[1, 3, H, W]`.
//!
//! The prompt layout is Pixtral's: each image placeholder becomes `rows` runs
//! of `cols` placeholders, each closed by the break id but the last, which the
//! end id closes. Only the placeholders take embeddings.

mod video;
pub use video::{FrameRule, NemotronShortcutVideoSpec, training_frames};

use crate::image::area::resize_area_rgb_f32;
use crate::image::decode::{DecodeLimits, decode_rgb_on_white};
use crate::image::resize::ALLOCATION_FAILED;
use crate::models::pixtral::{row_expansion, row_layout};
use crate::processor::{
    Capabilities, DecodedMedia, ExpansionPart, Geometry, MediaMetadata, MmFamilyProcessor,
    Modality, ProcessedItem, Segment, Tensor, TensorData, TextEncoder, TokenLayout,
};
use crate::{MmError, Result, execution};

/// Resolved processor params: ids from `tokenizer.json`, knobs from
/// `processor_config.json`.
#[derive(Clone, Debug, PartialEq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NemotronShortcutSpec {
    /// `<nemo:img>`: the chat-template placeholder and every feature position.
    pub image_token_id: i32,
    /// `<nemo:img_break>`: closes each grid row but the last.
    pub image_break_token_id: i32,
    /// `<nemo:/img>`: closes the last grid row.
    pub image_end_token_id: i32,
    pub patch_size: u32,
    pub spatial_merge_size: u32,
    /// Image processor `size.longest_edge`.
    pub longest_edge: u32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    #[serde(default)]
    pub video: Option<NemotronShortcutVideoSpec>,
}

/// One media item of a request, for [`NemotronShortcutProcessor::media_layout`].
#[derive(Clone, Copy, Debug)]
pub enum NemotronShortcutMedia<'a> {
    Image {
        width: u32,
        height: u32,
    },
    /// The time label, in seconds, of each sampled frame.
    Video {
        timestamps: &'a [f64],
    },
}

/// Nemotron Shortcut image and video processor.
///
/// ```
/// use dynamo_multimodal::{Result, registry, token_layout};
/// use dynamo_multimodal::processor::MediaMetadata;
/// # fn main() -> Result<()> {
/// let family = registry::processor_from_spec(r#"{
///     "family": "nemotron_shortcut", "image_token_id": 18, "image_break_token_id": 20,
///     "image_end_token_id": 19, "patch_size": 14, "spatial_merge_size": 2,
///     "longest_edge": 2048, "image_mean": [0.48145466, 0.4578275, 0.40821073],
///     "image_std": [0.26862954, 0.26130258, 0.27577711]
/// }"#)?;
/// // 100x60 pixels: 112x84 after rounding up to 28, so 3 rows of 4.
/// let media = [MediaMetadata::Image { width: 100, height: 60 }];
/// assert_eq!(family.num_media_tokens(&media[0])?, 15);
/// let ids = [1, 18, 7];
/// let layout = family.layout_from_metadata(&ids, &media)?;
/// let expanded = token_layout::apply_layout(&ids, &layout, &[12], 64)?;
/// assert_eq!(
///     expanded.input_ids,
///     [1, 18, 18, 18, 18, 20, 18, 18, 18, 18, 20, 18, 18, 18, 18, 19, 7]
/// );
/// # Ok(())
/// # }
/// ```
pub struct NemotronShortcutProcessor {
    spec: NemotronShortcutSpec,
    /// `patch_size * spatial_merge_size`: pixels per prompt token side.
    patch: u32,
}

impl NemotronShortcutProcessor {
    pub fn new(spec: NemotronShortcutSpec) -> Result<Self> {
        let invalid = |what: &str| {
            Err(MmError::invalid_input(format!(
                "nemotron_shortcut spec: {what}"
            )))
        };
        let Some(patch) = (spec.patch_size)
            .checked_mul(spec.spatial_merge_size)
            .filter(|patch| *patch > 0 && spec.longest_edge > 0)
        else {
            return invalid(
                "patch_size, spatial_merge_size and longest_edge must be positive, and \
                 patch_size * spatial_merge_size must fit u32",
            );
        };
        let [image, brk, end] = [
            spec.image_token_id,
            spec.image_break_token_id,
            spec.image_end_token_id,
        ];
        if image < 0 || brk < 0 || end < 0 || image == brk || image == end || brk == end {
            return invalid("the three image token ids must be nonnegative and distinct");
        }
        if (spec.image_std.iter()).any(|std| !std.is_finite() || *std <= 0.0) {
            return invalid("image_std values must be finite and positive");
        }
        if spec.image_mean.iter().any(|mean| !mean.is_finite()) {
            return invalid("image_mean values must be finite");
        }
        if let Some(video) = &spec.video
            && (video.video_token_id < 0
                || [image, brk, end].contains(&video.video_token_id)
                || video.temporal_patch_size == 0
                || video.frame_size == 0
                || video.frame_size % patch != 0
                || !(0.0..1.0).contains(&video.pruning_rate))
        {
            return invalid(
                "video needs a distinct nonnegative video_token_id, a positive \
                 temporal_patch_size, a positive frame_size that is a multiple of \
                 patch_size * spatial_merge_size, and a pruning_rate in [0, 1)",
            );
        }
        Ok(Self { spec, patch })
    }

    /// `(rows, cols)` of prompt tokens: HF's `get_resize_output_image_size`
    /// in units of `patch_size * spatial_merge_size` pixels.
    pub fn grid(&self, width: u32, height: u32) -> Result<(u32, u32)> {
        let longest = f64::from(self.spec.longest_edge);
        let (h, w) = (f64::from(height), f64::from(width));
        let ratio = (h / longest).max(w / longest).max(1.0);
        // Python's `round` on a float: half to even.
        let (h, w) = ((h / ratio).round_ties_even(), (w / ratio).round_ties_even());
        // HF plans a zero-sized resize here and cv2 raises.
        if h < 1.0 || w < 1.0 {
            return Err(MmError::invalid_input(format!(
                "nemotron_shortcut: a {width}x{height} image has a side of 0 pixels after \
                 fitting {} pixels",
                self.spec.longest_edge
            )));
        }
        Ok((
            (h as u32).div_ceil(self.patch),
            (w as u32).div_ceil(self.patch),
        ))
    }

    fn image_grid(&self, media: &MediaMetadata) -> Result<(u32, u32)> {
        let MediaMetadata::Image { width, height } = *media else {
            return Err(MmError::unsupported(
                "nemotron_shortcut supports only images",
            ));
        };
        self.grid(width, height)
    }

    fn expand(&self, input_ids: &[i32], grids: &[(u32, u32)]) -> Result<TokenLayout> {
        let spec = &self.spec;
        let ids = [
            spec.image_token_id,
            spec.image_break_token_id,
            spec.image_end_token_id,
        ];
        row_layout(input_ids, ids, grids)
    }

    fn modality_of(&self, id: i32) -> Option<Modality> {
        if id == self.spec.image_token_id {
            Some(Modality::Image)
        } else if self
            .spec
            .video
            .as_ref()
            .is_some_and(|v| v.video_token_id == id)
        {
            Some(Modality::Video)
        } else {
            None
        }
    }

    /// Each placeholder of `input_ids` replaced by its item's expansion, in order.
    fn expand_items(
        &self,
        input_ids: &[i32],
        mut items: Vec<(Modality, Vec<ExpansionPart>)>,
    ) -> Result<TokenLayout> {
        let modalities = self.placeholder_modalities(input_ids)?;
        if modalities.len() != items.len()
            || (modalities.iter().zip(&items)).any(|(placeholder, (item, _))| placeholder != item)
        {
            return Err(MmError::invalid_input(
                "nemotron_shortcut: the prompt placeholders do not match the media items",
            ));
        }
        let mut segments = Vec::new();
        let (mut start, mut item) = (0, 0);
        for (pos, &id) in input_ids.iter().enumerate() {
            if self.modality_of(id).is_some() {
                if start < pos {
                    segments.push(Segment::Text(start..pos));
                }
                let expansion = std::mem::take(&mut items[item].1);
                segments.push(Segment::Media {
                    item,
                    src: pos..pos + 1,
                    expansion,
                });
                (start, item) = (pos + 1, item + 1);
            }
        }
        if start < input_ids.len() {
            segments.push(Segment::Text(start..input_ids.len()));
        }
        Ok(TokenLayout { segments })
    }

    /// The layout of a request with videos, from metadata alone.
    pub fn media_layout(
        &self,
        input_ids: &[i32],
        media: &[NemotronShortcutMedia<'_>],
        text: &dyn TextEncoder,
    ) -> Result<TokenLayout> {
        let spec = &self.spec;
        let ids = [
            spec.image_token_id,
            spec.image_break_token_id,
            spec.image_end_token_id,
        ];
        let items = (media.iter())
            .map(|item| match *item {
                NemotronShortcutMedia::Image { width, height } => {
                    let (rows, cols) = self.grid(width, height)?;
                    Ok((Modality::Image, row_expansion(ids, rows, cols)))
                }
                NemotronShortcutMedia::Video { timestamps } => {
                    Ok((Modality::Video, self.video_expansion(timestamps, text)?))
                }
            })
            .collect::<Result<Vec<_>>>()?;
        self.expand_items(input_ids, items)
    }

    /// Resize and normalize HWC u8 RGB to planar f32 `[3, th, tw]`.
    fn pixels(&self, rgb: &[u8], h: usize, w: usize, th: usize, tw: usize) -> Result<Vec<f32>> {
        let plane = th
            .checked_mul(tw)
            .filter(|plane| plane.checked_mul(3).is_some())
            .ok_or_else(|| MmError::limit_exceeded("nemotron_shortcut: feature size overflows"))?;
        // ToTensor divides by 255 in f32; multiplying by the reciprocal can differ in the last bit.
        let mut scaled = Vec::new();
        scaled
            .try_reserve_exact(rgb.len())
            .map_err(|_| MmError::limit_exceeded(ALLOCATION_FAILED))?;
        scaled.extend(rgb.iter().map(|&v| f32::from(v) / 255.0));
        let resized = if (th, tw) == (h, w) {
            scaled
        } else {
            resize_area_rgb_f32(&scaled, h, w, th, tw)?
        };
        let mut out = Vec::new();
        out.try_reserve_exact(3 * plane)
            .map_err(|_| MmError::limit_exceeded("nemotron_shortcut: feature allocation failed"))?;
        out.resize(3 * plane, 0.0f32);
        let (mean, std) = (self.spec.image_mean, self.spec.image_std);
        execution::for_chunks_mut(&mut out, plane, |c, channel| {
            for (value, pixel) in channel.iter_mut().zip(resized.chunks_exact(3)) {
                *value = (pixel[c] - mean[c]) / std[c];
            }
        });
        Ok(out)
    }
}

impl MmFamilyProcessor for NemotronShortcutProcessor {
    fn capabilities(&self) -> Capabilities {
        Capabilities::new(true, self.spec.video.is_some(), false)
    }

    fn placeholder_modalities(&self, input_ids: &[i32]) -> Result<Vec<Modality>> {
        Ok(input_ids
            .iter()
            .filter_map(|&id| self.modality_of(id))
            .collect())
    }

    fn decode_image(&self, data: &[u8], limits: &DecodeLimits) -> Result<DecodedMedia> {
        let (rgb, height, width) = decode_rgb_on_white(data, limits)?;
        Ok(DecodedMedia::Image { rgb, height, width })
    }

    /// The prompt span `rows * (cols + 1)`; `rows * cols` of them take embeddings.
    fn num_media_tokens(&self, media: &MediaMetadata) -> Result<usize> {
        let (rows, cols) = self.image_grid(media)?;
        usize::try_from(u64::from(rows) * (u64::from(cols) + 1))
            .map_err(|_| MmError::limit_exceeded("nemotron_shortcut: token count exceeds usize"))
    }

    fn layout_from_metadata(
        &self,
        input_ids: &[i32],
        media: &[MediaMetadata],
    ) -> Result<TokenLayout> {
        let grids = (media.iter())
            .map(|item| self.image_grid(item))
            .collect::<Result<Vec<_>>>()?;
        self.expand(input_ids, &grids)
    }

    fn process_item(&self, media: &DecodedMedia) -> Result<ProcessedItem> {
        if let DecodedMedia::Video {
            rgb,
            height,
            width,
            frame_indices,
            fps,
        } = media
        {
            if !fps.is_finite() || *fps <= 0.0 {
                return Err(MmError::invalid_input(
                    "nemotron_shortcut: a video needs its source fps",
                ));
            }
            let timestamps: Vec<f64> = frame_indices.iter().map(|&i| i as f64 / fps).collect();
            return self.process_video(rgb, (*height, *width), &timestamps);
        }
        let DecodedMedia::Image { rgb, height, width } = media else {
            return Err(MmError::unsupported(
                "nemotron_shortcut: expects an RGB image",
            ));
        };
        let (h, w) = (*height, *width);
        if h.checked_mul(w).and_then(|n| n.checked_mul(3)) != Some(rgb.len()) || h == 0 || w == 0 {
            return Err(MmError::invalid_input(
                "nemotron_shortcut: rgb length does not match a nonempty height * width * 3",
            ));
        }
        let side = |n: usize| {
            u32::try_from(n)
                .map_err(|_| MmError::limit_exceeded("nemotron_shortcut: side exceeds u32"))
        };
        let (rows, cols) = self.grid(side(w)?, side(h)?)?;
        let patch = self.patch as usize;
        let (th, tw) = (rows as usize * patch, cols as usize * patch);
        let pixel_values = self.pixels(rgb, h, w, th, tw)?;
        Ok(ProcessedItem {
            modality: media.modality(),
            feature_token_count: rows as usize * cols as usize,
            feature: Tensor {
                shape: vec![1, 3, th, tw],
                data: TensorData::F32(pixel_values),
            },
            aux: vec![(
                "image_sizes".to_string(),
                Tensor {
                    shape: vec![1, 2],
                    data: TensorData::I64(vec![th as i64, tw as i64]),
                },
            )],
            geometry: Some(Geometry::Grid([1, rows, cols])),
        })
    }

    fn layout(&self, input_ids: &[i32], items: &[ProcessedItem]) -> Result<TokenLayout> {
        let grids = (items.iter())
            .map(|item| match item.geometry {
                Some(Geometry::Grid([_, rows, cols])) => Ok((rows, cols)),
                _ => Err(MmError::invalid_input(
                    "nemotron_shortcut: a video layout needs the host's text encoder; call \
                     layout_with_text",
                )),
            })
            .collect::<Result<Vec<_>>>()?;
        self.expand(input_ids, &grids)
    }

    fn layout_with_text(
        &self,
        input_ids: &[i32],
        items: &[ProcessedItem],
        text: &dyn TextEncoder,
    ) -> Result<TokenLayout> {
        let spec = &self.spec;
        let ids = [
            spec.image_token_id,
            spec.image_break_token_id,
            spec.image_end_token_id,
        ];
        let items = (items.iter())
            .map(|item| match &item.geometry {
                Some(Geometry::Grid([_, rows, cols])) => {
                    Ok((Modality::Image, row_expansion(ids, *rows, *cols)))
                }
                Some(Geometry::TimedGrid { timestamps, .. }) => {
                    Ok((Modality::Video, self.video_expansion(timestamps, text)?))
                }
                _ => Err(MmError::invalid_input(
                    "nemotron_shortcut: item is missing its geometry",
                )),
            })
            .collect::<Result<Vec<_>>>()?;
        self.expand_items(input_ids, items)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) fn spec() -> NemotronShortcutSpec {
        NemotronShortcutSpec {
            image_token_id: 18,
            image_break_token_id: 20,
            image_end_token_id: 19,
            patch_size: 14,
            spatial_merge_size: 2,
            longest_edge: 2048,
            image_mean: [0.481_454_66, 0.457_827_5, 0.408_210_73],
            image_std: [0.268_629_54, 0.261_302_6, 0.275_777_1],
            video: None,
        }
    }

    #[test]
    fn grid_rounds_half_to_even_then_up_to_the_patch() {
        let p = NemotronShortcutProcessor::new(spec()).unwrap();
        // No shrink: each side rounds up to 28.
        assert_eq!(p.grid(100, 60).unwrap(), (3, 4));
        assert_eq!(p.grid(28, 28).unwrap(), (1, 1));
        assert_eq!(p.grid(2048, 2048).unwrap(), (74, 74));
        // 6144x2186, ratio 3: 728.67 rounds to 729, 27 rows; Pixtral's floor gives 26.
        assert_eq!(p.grid(6144, 2186).unwrap(), (27, 74));
        // 4096x2129, ratio 2: the tie 1064.5 goes to the even 1064 = 38 * 28;
        // half away from zero would give 1065 and 39 rows.
        assert_eq!(p.grid(4096, 2129).unwrap(), (38, 74));
        assert!(p.grid(100_000, 10).is_err());
    }

    #[test]
    fn counts_layout_and_pixels_agree() {
        let p = NemotronShortcutProcessor::new(spec()).unwrap();
        let (h, w) = (60usize, 100usize);
        let rgb: Vec<u8> = (0..h * w * 3).map(|i| (i * 7 % 256) as u8).collect();
        let item = p
            .process_item(&DecodedMedia::Image {
                rgb,
                height: h,
                width: w,
            })
            .unwrap();
        assert_eq!(item.feature.shape, [1, 3, 84, 112]);
        assert_eq!(item.feature_token_count, 12);
        let media = MediaMetadata::Image {
            width: 100,
            height: 60,
        };
        assert_eq!(p.num_media_tokens(&media).unwrap(), 15);
        let from_items = p.layout(
            &[5, 18, 18],
            &[item, {
                let rgb = vec![255u8; 28 * 56 * 3];
                p.process_item(&DecodedMedia::Image {
                    rgb,
                    height: 28,
                    width: 56,
                })
                .unwrap()
            }],
        );
        let from_metadata = p.layout_from_metadata(
            &[5, 18, 18],
            &[
                media,
                MediaMetadata::Image {
                    width: 56,
                    height: 28,
                },
            ],
        );
        let ids = |layout: Result<TokenLayout>| {
            crate::token_layout::apply_layout(&[5, 18, 18], &layout.unwrap(), &[12, 2], 64)
                .unwrap()
                .input_ids
        };
        let expected = [
            5, 18, 18, 18, 18, 20, 18, 18, 18, 18, 20, 18, 18, 18, 18, 19, 18, 18, 19,
        ];
        assert_eq!(ids(from_items), expected);
        assert_eq!(ids(from_metadata), expected);
    }

    #[test]
    fn white_pixels_normalize_per_channel() {
        let p = NemotronShortcutProcessor::new(spec()).unwrap();
        let item = p
            .process_item(&DecodedMedia::Image {
                rgb: vec![255; 28 * 28 * 3],
                height: 28,
                width: 28,
            })
            .unwrap();
        let TensorData::F32(values) = item.feature.data else {
            panic!("f32 pixels")
        };
        for c in 0..3 {
            let expected = (1.0 - spec().image_mean[c]) / spec().image_std[c];
            assert!(
                values[c * 784..(c + 1) * 784]
                    .iter()
                    .all(|v| *v == expected)
            );
        }
    }

    #[test]
    fn rejects_invalid_specs() {
        let invalid = |edit: fn(&mut NemotronShortcutSpec)| {
            let mut spec = spec();
            edit(&mut spec);
            assert!(NemotronShortcutProcessor::new(spec).is_err());
        };
        invalid(|spec| spec.patch_size = 0);
        invalid(|spec| spec.longest_edge = 0);
        invalid(|spec| spec.image_break_token_id = 18);
        invalid(|spec| spec.image_end_token_id = -1);
        invalid(|spec| spec.image_std[0] = 0.0);
        invalid(|spec| spec.image_mean[2] = f32::NAN);
    }
}
