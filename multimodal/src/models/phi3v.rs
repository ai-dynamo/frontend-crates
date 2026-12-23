// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// HD transform, sizing and expansion adapted from the processing_phi3_v.py remote code of
// microsoft/Phi-3.5-vision-instruct (MIT).

//! Phi-3-Vision and Phi-3.5-Vision images as the checkpoints' remote-code
//! `Phi3VProcessor` runs them. The HD transform fits the image into at most
//! `num_crops` tiles of 336 pixels: a tall image is transposed, resized with
//! PIL's bilinear filter, padded with white to whole tiles, and transposed back.
//! The tiles follow a 336x336 global view, which torch's f32 bicubic
//! interpolate makes from the normalized image. The prompt tags image `k` as
//! the id `-k`, and the layout repeats that id once per feature.

use std::borrow::Cow;

use crate::buffers::zeroed;
use crate::engine_fields::EngineField;
use crate::image::decode::{DecodeLimits, decode_rgb_exif_transposed};
use crate::image::resize::{Filter, Resample, try_resize_rgb};
use crate::models::qwen_vl::{Resampler, normalize_lut};
use crate::processor::{
    DecodedMedia, ExpansionPart, MediaMetadata, MmFamilyProcessor, ProcessedItem, Segment, Tensor,
    TensorData, TokenLayout, try_name, try_vec,
};
use crate::{MmError, Result};

const TILE: usize = 336;
/// The remote code's literals: features per tile and per tile row.
const TILE_TOKENS: usize = 144;
const ROW_TOKENS: usize = 12;

/// Resolved processor params from `preprocessor_config.json`.
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct Phi3VSpec {
    /// `<|image|>` in tokenizer.json. The layout keeps `-k` at each feature
    /// position of image `k`, as HF's remote code writes it. A host that writes
    /// one id at every feature position writes this id.
    pub image_token_id: i32,
    /// The most tiles per image: 4 for Phi-3.5-Vision, 16 for Phi-3-Vision.
    pub num_crops: u32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
}

/// The HD transform of one image, in its landscape orientation.
struct Plan {
    transposed: bool,
    width: usize,
    height: usize,
    padded_height: usize,
}

impl Plan {
    /// `(height, width)` of the padded image in the source orientation.
    fn padded(&self) -> (usize, usize) {
        if self.transposed {
            (self.width, self.padded_height)
        } else {
            (self.padded_height, self.width)
        }
    }

    fn tokens(&self) -> usize {
        let (h, w) = self.padded();
        ((h / TILE) * (w / TILE) + 1) * TILE_TOKENS + 1 + (h / TILE + 1) * ROW_TOKENS
    }
}

pub struct Phi3VProcessor {
    spec: Phi3VSpec,
    lut: [[f32; 256]; 3],
}

impl Phi3VProcessor {
    pub fn new(spec: Phi3VSpec) -> Result<Self> {
        if spec.num_crops == 0 || spec.num_crops > 1024 {
            return Err(MmError::invalid_input(
                "phi3_v spec: num_crops must be between 1 and 1024",
            ));
        }
        if spec.image_mean.iter().any(|mean| !mean.is_finite())
            || spec
                .image_std
                .iter()
                .any(|std| !std.is_finite() || *std <= 0.0)
        {
            return Err(MmError::invalid_input(
                "phi3_v spec: image_mean must be finite and image_std finite and positive",
            ));
        }
        // ToTensor divides by 255, then Normalize subtracts and divides: the
        // rounding of the Pillow processors.
        let lut = core::array::from_fn(|c| {
            normalize_lut(Resampler::Pil, spec.image_mean[c], spec.image_std[c])
        });
        Ok(Self { spec, lut })
    }

    /// `HD_transform`'s sizes: the most whole tiles across that keep the tile
    /// count within `num_crops`, the height that keeps the aspect ratio
    /// (truncated), and that height padded up to whole tiles.
    fn plan(&self, width: usize, height: usize) -> Result<Plan> {
        if width == 0 || height == 0 {
            return Err(MmError::invalid_input(
                "phi3_v: image sides must be positive",
            ));
        }
        let transposed = width < height;
        let (w, h) = if transposed {
            (height, width)
        } else {
            (width, height)
        };
        let ratio = w as f64 / h as f64;
        let mut scale = 1u32;
        while f64::from(scale) * (f64::from(scale) / ratio).ceil() <= f64::from(self.spec.num_crops)
        {
            scale += 1;
        }
        let width = (scale - 1) as usize * TILE;
        let height = (width as f64 / ratio) as usize;
        if height == 0 {
            return Err(MmError::invalid_input(format!(
                "phi3_v: a {w}x{h} image resizes to a side of 0 pixels"
            )));
        }
        Ok(Plan {
            transposed,
            width,
            height,
            padded_height: height.div_ceil(TILE) * TILE,
        })
    }

    fn image_tokens(&self, media: &MediaMetadata) -> Result<usize> {
        match *media {
            MediaMetadata::Image { width, height } => {
                Ok(self.plan(width as usize, height as usize)?.tokens())
            }
            _ => Err(MmError::unsupported("phi3_v supports only images")),
        }
    }

    /// Each `-k` in `input_ids` becomes `counts[k - 1]` copies of itself. The
    /// tags must run `-1`, `-2`, ... once each, in prompt order.
    fn expand(&self, input_ids: &[i32], counts: &[usize]) -> Result<TokenLayout> {
        let mut segments = Vec::new();
        let (mut text_start, mut item) = (0, 0);
        for (pos, &id) in input_ids.iter().enumerate() {
            if id >= 0 {
                continue;
            }
            if i64::from(id) != -(item as i64 + 1) || item >= counts.len() {
                return Err(MmError::invalid_input(
                    "phi3_v: the prompt must tag images -1, -2, ... once each, in order, one per image",
                ));
            }
            if text_start < pos {
                segments.push(Segment::Text(text_start..pos));
            }
            segments.push(Segment::Media {
                item,
                src: pos..pos + 1,
                expansion: vec![ExpansionPart::Feature {
                    id,
                    n: counts[item],
                }],
            });
            (text_start, item) = (pos + 1, item + 1);
        }
        if item != counts.len() {
            return Err(MmError::invalid_input(format!(
                "phi3_v: the prompt tags {item} image(s) but {} were given",
                counts.len()
            )));
        }
        if text_start < input_ids.len() {
            segments.push(Segment::Text(text_start..input_ids.len()));
        }
        Ok(TokenLayout { segments })
    }
}

/// PIL's `Image.transpose(TRANSPOSE)` of an HWC RGB buffer.
fn transpose(rgb: &[u8], height: usize, width: usize) -> Result<Vec<u8>> {
    let mut out = zeroed(rgb.len()).map_err(|_| failed())?;
    for y in 0..height {
        for x in 0..width {
            let (src, dst) = ((y * width + x) * 3, (x * height + y) * 3);
            out[dst..dst + 3].copy_from_slice(&rgb[src..src + 3]);
        }
    }
    Ok(out)
}

fn failed() -> MmError {
    MmError::allocation_failed("phi3_v: cannot allocate the pixels")
}

/// Each output index's four taps and weights: torch's `HelperInterpCubic`
/// (A = -0.75, no antialias, clamped taps).
fn cubic_taps(in_size: usize, out_size: usize) -> Result<Vec<([usize; 4], [f32; 4])>> {
    const A: f32 = -0.75;
    let near = |x: f32| ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    let far = |x: f32| ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A;
    let scale = in_size as f32 / out_size as f32;
    try_vec((0..out_size).map(|i| {
        let real = scale * (i as f32 + 0.5) - 0.5;
        let index = (real.floor() as i64).min(in_size as i64 - 1);
        let t = (real - index as f32).clamp(0.0, 1.0);
        let taps =
            core::array::from_fn(|j| (index + j as i64 - 1).clamp(0, in_size as i64 - 1) as usize);
        (taps, [far(t + 1.0), near(t), near(1.0 - t), far(2.0 - t)])
    }))
}

/// Four taps summed as torch's AVX2 and AVX-512 CPU dispatch sums them: the
/// first product fused into the second, then the third and the fourth. The
/// DEFAULT dispatch fuses no multiply-add and can move a value by one ulp.
fn sum4(values: [f32; 4], weights: [f32; 4]) -> f32 {
    let sum = values[0].mul_add(weights[0], values[1] * weights[1]);
    let sum = values[2].mul_add(weights[2], sum);
    values[3].mul_add(weights[3], sum)
}

/// `torch.nn.functional.interpolate(mode="bicubic")` of a planar `[3, H, W]`
/// f32 image to `[3, TILE, TILE]`: rows weigh the columns' sums.
fn global_view(planar: &[f32], height: usize, width: usize, out: &mut [f32]) -> Result<()> {
    let (rows, cols) = (cubic_taps(height, TILE)?, cubic_taps(width, TILE)?);
    for (c, plane) in out.chunks_exact_mut(TILE * TILE).enumerate() {
        let src = &planar[c * height * width..(c + 1) * height * width];
        for (y, (row_taps, row_weights)) in rows.iter().enumerate() {
            for (x, (col_taps, col_weights)) in cols.iter().enumerate() {
                let line = |r: usize| sum4(col_taps.map(|i| src[r * width + i]), *col_weights);
                plane[y * TILE + x] = sum4(row_taps.map(line), *row_weights);
            }
        }
    }
    Ok(())
}

impl MmFamilyProcessor for Phi3VProcessor {
    fn engine_fields(&self, item: ProcessedItem) -> Result<Vec<EngineField>> {
        crate::engine_fields::sized_image(item)
    }

    /// `transformers.image_utils.load_image`: the EXIF orientation applied,
    /// then `convert("RGB")`.
    fn decode_image(&self, data: &[u8], limits: &DecodeLimits) -> Result<DecodedMedia> {
        let (rgb, height, width) = decode_rgb_exif_transposed(data, limits)?;
        Ok(DecodedMedia::Image { rgb, height, width })
    }

    fn num_media_tokens(&self, media: &MediaMetadata) -> Result<usize> {
        self.image_tokens(media)
    }

    fn layout_from_metadata(
        &self,
        input_ids: &[i32],
        media: &[MediaMetadata],
    ) -> Result<TokenLayout> {
        let counts = media
            .iter()
            .map(|item| self.image_tokens(item))
            .collect::<Result<Vec<_>>>()?;
        self.expand(input_ids, &counts)
    }

    fn process_item(&self, media: &DecodedMedia) -> Result<ProcessedItem> {
        let DecodedMedia::Image { rgb, height, width } = media else {
            return Err(MmError::unsupported("phi3_v: expects an RGB image"));
        };
        let (h, w) = (*height, *width);
        if h.checked_mul(w).and_then(|n| n.checked_mul(3)) != Some(rgb.len()) {
            return Err(MmError::invalid_input(
                "phi3_v: rgb length does not match height * width * 3",
            ));
        }
        let plan = self.plan(w, h)?;
        let (src, sh, sw) = if plan.transposed {
            (Cow::Owned(transpose(rgb, h, w)?), w, h)
        } else {
            (Cow::Borrowed(rgb.as_slice()), h, w)
        };
        let resized = if (plan.height, plan.width) == (sh, sw) {
            src
        } else {
            Cow::Owned(try_resize_rgb(
                &src,
                sh,
                sw,
                plan.height,
                plan.width,
                Resample::Pil(Filter::Bilinear),
            )?)
        };
        let row = plan.width * 3;
        let top = (plan.padded_height - plan.height) / 2;
        let mut padded = Vec::new();
        (padded.try_reserve_exact(plan.padded_height * row)).map_err(|_| failed())?;
        padded.resize(plan.padded_height * row, 255u8);
        padded[top * row..(top + plan.height) * row].copy_from_slice(&resized);
        let (hd, ph, pw) = if plan.transposed {
            (
                transpose(&padded, plan.padded_height, plan.width)?,
                plan.width,
                plan.padded_height,
            )
        } else {
            (padded, plan.padded_height, plan.width)
        };
        let mut planar = zeroed::<f32>(3 * ph * pw).map_err(|_| failed())?;
        for (c, plane) in planar.chunks_exact_mut(ph * pw).enumerate() {
            for (value, pixel) in plane.iter_mut().zip(hd.chunks_exact(3)) {
                *value = self.lut[c][pixel[c] as usize];
            }
        }
        let tile = 3 * TILE * TILE;
        let crops = self.spec.num_crops as usize + 1;
        let mut pixel_values = zeroed(crops * tile).map_err(|_| failed())?;
        global_view(&planar, ph, pw, &mut pixel_values[..tile])?;
        let cols = pw / TILE;
        for (t, out) in pixel_values[tile..]
            .chunks_exact_mut(tile)
            .take((ph / TILE) * cols)
            .enumerate()
        {
            let (y0, x0) = (t / cols * TILE, t % cols * TILE);
            for (c, plane) in out.chunks_exact_mut(TILE * TILE).enumerate() {
                for (y, line) in plane.chunks_exact_mut(TILE).enumerate() {
                    let start = c * ph * pw + (y0 + y) * pw + x0;
                    line.copy_from_slice(&planar[start..start + TILE]);
                }
            }
        }
        Ok(ProcessedItem {
            modality: media.modality(),
            feature_token_count: plan.tokens(),
            feature: Tensor {
                shape: try_vec([crops, 3, TILE, TILE])?,
                data: TensorData::F32(pixel_values),
            },
            aux: try_vec([(
                try_name("image_sizes")?,
                Tensor {
                    shape: try_vec([1, 2])?,
                    data: TensorData::I64(try_vec([ph as i64, pw as i64])?),
                },
            )])?,
            geometry: None,
        })
    }

    fn layout(&self, input_ids: &[i32], items: &[ProcessedItem]) -> Result<TokenLayout> {
        let counts: Vec<usize> = items.iter().map(|item| item.feature_token_count).collect();
        self.expand(input_ids, &counts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn processor(num_crops: u32) -> Phi3VProcessor {
        Phi3VProcessor::new(Phi3VSpec {
            image_token_id: 32044,
            num_crops,
            image_mean: [0.481_454_66, 0.457_827_5, 0.408_210_73],
            image_std: [0.268_629_54, 0.261_302_6, 0.275_777_1],
        })
        .unwrap()
    }

    #[test]
    fn plans_match_calc_num_image_tokens_from_image_size() {
        // `Phi3VImageProcessor.calc_num_image_tokens_from_image_size` of the remote code.
        let tokens = |crops, w, h| processor(crops).plan(w, h).map(|plan| plan.tokens());
        assert_eq!(tokens(4, 333, 251).unwrap(), 757);
        assert_eq!(tokens(4, 3, 5).unwrap(), 757);
        assert!(tokens(4, 3080, 1).is_err());
        assert!(
            Phi3VProcessor::new(Phi3VSpec {
                num_crops: 0,
                ..processor(4).spec
            })
            .is_err()
        );
    }

    #[test]
    fn metadata_counts_match_calc_num_image_tokens_from_image_size() {
        let count = |crops, width, height| {
            processor(crops).num_media_tokens(&MediaMetadata::Image { width, height })
        };
        for (crops, width, height, tokens) in [
            (4, 1, 1, 757),
            (4, 1920, 1080, 757),
            (4, 448, 4096, 781),
            (4, 4096, 448, 745),
            (16, 1, 1, 2509),
            (16, 1920, 1080, 2353),
            (16, 1080, 1920, 2377),
            (16, 448, 4096, 1561),
            (16, 4096, 448, 1465),
        ] {
            assert_eq!(count(crops, width, height).unwrap(), tokens);
        }
        // HF counts 157, but its pixel path fails: the height resizes to 0.
        assert!(count(4, 6007, 1).is_err());
    }
}
