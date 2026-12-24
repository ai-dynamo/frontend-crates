// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! GLM-5.3-Flash video: one canvas for the clip, every frame fitted to it as
//! [`Glm5NextVideoFit`] says, then `Glm5NextVideoProcessor`'s normalize and
//! patch order, and `Glm5NextProcessor`'s expansion of each temporal group into
//! image tokens and a timestamp. Parity reference: SGLang 25c1c439 with
//! `resize_mode` "resize" by default, and transformers 5.19.0 through the
//! [`Glm5NextVideoSpec`] fields.

use super::image::pad_to_canvas;
use super::{Glm5NextVideoBudget, Glm5NextVideoFit, Glm5NextVideoSpec, plan_video_grid};
use crate::image::resize::{Resample, resize_rgb};
use crate::models::qwen_vl::patchify;
use crate::processor::{
    ExpansionPart, Geometry, Modality, ProcessedItem, Tensor, TensorData, TextEncoder,
};
use crate::{MmError, Result};

/// What the video path reads from the pixel processor.
pub(super) struct VideoStage<'a> {
    pub(super) video: &'a Glm5NextVideoSpec,
    pub(super) lut: &'a [[f32; 256]; 3],
    pub(super) image_token_id: i32,
}

/// `videos` is the request's video count, which [`Glm5NextVideoBudget::Split`]
/// divides `max_image_tokens` by.
pub(super) fn process(
    stage: &VideoStage<'_>,
    rgb: &[u8],
    (h, w): (usize, usize),
    frame_indices: &[u64],
    fps: f64,
    videos: usize,
) -> Result<ProcessedItem> {
    let (video, lut) = (stage.video, stage.lut);
    let num_frames = frame_indices.len();
    if num_frames == 0 {
        return Err(MmError::invalid_input(
            "glm5_next: video has no sampled frames",
        ));
    }
    let frame_len = h.checked_mul(w).and_then(|n| n.checked_mul(3));
    if h == 0 || w == 0 || frame_len.and_then(|n| n.checked_mul(num_frames)) != Some(rgb.len()) {
        return Err(MmError::invalid_input(
            "glm5_next: video rgb length does not match frames * height * width * 3",
        ));
    }
    if !(fps.is_finite() && fps > 0.0) {
        return Err(MmError::invalid_input(
            "glm5_next: video fps must be a positive finite number",
        ));
    }
    let side = |v: usize| {
        u32::try_from(v).map_err(|_| MmError::limit_exceeded("glm5_next: video side exceeds u32"))
    };
    let frames_u32 = u32::try_from(num_frames)
        .map_err(|_| MmError::limit_exceeded("glm5_next: frame count exceeds u32"))?;
    let mut geometry = video.geometry.clone();
    if videos > 1 && video.budget == Glm5NextVideoBudget::Split {
        let share = u32::try_from(videos).unwrap_or(u32::MAX);
        geometry.max_image_tokens = (geometry.max_image_tokens / share).max(1);
    }
    let plan = plan_video_grid(frames_u32, side(w)?, side(h)?, &geometry, video.fit)?;
    let (th, tw) = (plan.resized_height as usize, plan.resized_width as usize);
    let (ps, m, tps) = (
        geometry.patch_size as usize,
        geometry.merge_size as usize,
        geometry.temporal_patch_size as usize,
    );
    let frames: Vec<std::borrow::Cow<[u8]>> = match video.fit {
        Glm5NextVideoFit::Stretch => (rgb.chunks_exact(h * w * 3))
            .map(|frame| {
                if (th, tw) == (h, w) {
                    frame.into()
                } else {
                    resize_rgb(frame, h, w, th, tw, Resample::AtenF32Bicubic).into()
                }
            })
            .collect(),
        Glm5NextVideoFit::Pad | Glm5NextVideoFit::PadFloat => {
            let resample = if video.fit == Glm5NextVideoFit::Pad {
                Resample::AtenU8
            } else {
                Resample::AtenF32Bicubic
            };
            // `Glm5NextVideoProcessor.resize`: a clip above the token minimum is never upscaled.
            let pixels_per_token = u128::from(geometry.temporal_patch_size)
                * u128::from(geometry.patch_size).pow(2)
                * u128::from(geometry.merge_size).pow(2);
            let never_upscale = num_frames as u128 * h as u128 * w as u128
                >= pixels_per_token * u128::from(geometry.min_image_tokens);
            (rgb.chunks_exact(h * w * 3))
                .map(|frame| {
                    if (th, tw) == (h, w) {
                        return Ok(frame.into());
                    }
                    pad_to_canvas(frame, (h, w), (th, tw), never_upscale, resample).map(Into::into)
                })
                .collect::<Result<_>>()?
        }
    };
    let padded: Vec<&[u8]> = (0..num_frames.div_ceil(tps) * tps)
        .map(|t| &*frames[t.min(num_frames - 1)])
        .collect();
    let grid = [plan.grid_t, plan.grid_h, plan.grid_w];
    let num_patches = grid.iter().map(|&g| g as usize).product::<usize>();
    // `Glm5NextProcessor.replace_video_token`: every second frame's time,
    // whatever the temporal patch size, padded with the last.
    let mut timestamps: Vec<f64> = frame_indices
        .iter()
        .step_by(2)
        .take(plan.grid_t as usize)
        .map(|&index| index as f64 / fps)
        .collect();
    let last = timestamps[timestamps.len() - 1];
    timestamps.resize(plan.grid_t as usize, last);
    Ok(ProcessedItem {
        modality: Modality::Video,
        feature_token_count: plan.grid_t as usize * plan.tokens_per_group as usize,
        feature: Tensor {
            shape: vec![num_patches, 3 * tps * ps * ps],
            data: TensorData::F32(patchify(&padded, (th, tw), (ps, m, tps), lut)),
        },
        aux: vec![(
            "video_grid_thw".into(),
            Tensor {
                shape: vec![3],
                data: TensorData::I64(grid.iter().map(|&g| i64::from(g)).collect()),
            },
        )],
        geometry: Some(Geometry::TimedGrid { grid, timestamps }),
    })
}

/// `<|begin_of_image|>` + `<|image|>` x N + `<|end_of_image|>` +
/// `"{t:.1f} seconds"` per temporal group, for the `<|video|>` at `pos`. The
/// processor tokenizes the expanded prompt, in which an added token can span
/// two of these parts, or one of them and a video delimiter.
pub(super) fn expansion(
    stage: &VideoStage<'_>,
    (input_ids, pos): (&[i32], usize),
    grid: &[u32; 3],
    timestamps: &[f64],
    text: &dyn TextEncoder,
) -> Result<Vec<ExpansionPart>> {
    let video = stage.video;
    let (start, image, end) = (
        video.image_start_token_id,
        stage.image_token_id,
        video.image_end_token_id,
    );
    let m = video.geometry.merge_size as usize;
    let per_group = grid[1] as usize * grid[2] as usize / (m * m);
    let groups: String = (timestamps.iter())
        .map(|seconds| format!("<|begin_of_image|><|image|><|end_of_image|>{seconds:.1} seconds"))
        .collect();
    let ids = text.encode(&format!("<|begin_of_video|>{groups}<|end_of_video|>"))?;
    let groups: Vec<&[i32]> = (input_ids[..pos].last().zip(input_ids.get(pos + 1)))
        .and_then(|(&before, &after)| ids.strip_prefix(&[before, start])?.strip_suffix(&[after]))
        .unwrap_or_default()
        .split(|&id| id == start)
        .collect();
    if groups.len() != timestamps.len() || !groups.iter().all(|g| g.starts_with(&[image, end])) {
        return Err(MmError::unsupported(format!(
            "glm5_next: the tokenizer does not give a video the delimiters of the prompt and the image tokens {start}, {image} and {end}"
        )));
    }
    Ok((groups.iter())
        .flat_map(|group| {
            [
                ExpansionPart::Literal(vec![start]),
                ExpansionPart::Feature {
                    id: image,
                    n: per_group,
                },
                ExpansionPart::Literal(group[1..].to_vec()),
            ]
        })
        .collect())
}
