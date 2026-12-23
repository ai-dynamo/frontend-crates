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

use crate::buffers;
use crate::engine_fields::EngineField;
use crate::image::decode::{DecodeLimits, decode_rgb_exif_transposed, orient};
use crate::image::resize::{Filter, Resample, try_resize_rgb};
use crate::image::transforms;
use crate::models::qwen_vl::{Resampler, normalize_lut};
use crate::processor::{
    DecodedMedia, ExpansionPart, MediaMetadata, MmFamilyProcessor, ProcessedItem, Segment, Tensor,
    TensorData, TokenLayout, try_name, try_vec,
};
use crate::{MmError, Result};
use image::metadata::Orientation;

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

/// PIL's `Image.transpose(TRANSPOSE)` of an HWC RGB buffer: EXIF's
/// `Rotate90FlipH`, the same pixel map.
fn transpose(rgb: &[u8], height: usize, width: usize) -> Result<Vec<u8>> {
    orient(rgb, (height, width), Orientation::Rotate90FlipH)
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

/// `torch.nn.functional.interpolate(mode="bicubic")` of an `H x W` f32
/// image, given as its row-major `[3, TILE, TILE]` tiles, to `[3, TILE, TILE]`: rows weigh the columns' sums. Each source
/// row's column sums are made once and read by every output row that takes it.
fn global_view(planar: &[f32], height: usize, width: usize, out: &mut [f32]) -> Result<()> {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: this CPU has AVX2 and FMA.
        return unsafe { global_view_avx2(planar, height, width, out) };
    }
    global_view_portable(planar, height, width, out, widths)
}

/// The column sums of one source row.
fn widths(row: &[f32], cols: &[([usize; 4], [f32; 4])], lines: &mut Vec<f32>) {
    lines.extend(
        cols.iter()
            .map(|(taps, weights)| sum4(taps.map(|i| row[i]), *weights)),
    );
}

/// [`global_view`] with `mul_add` as one instruction and the column sums of
/// eight outputs gathered at once, each lane summed as [`sum4`] sums it.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn global_view_avx2(planar: &[f32], height: usize, width: usize, out: &mut [f32]) -> Result<()> {
    use std::arch::x86_64::*;
    let lanes = |cols: &[([usize; 4], [f32; 4])]| -> ([[i32; 8]; 4], [[f32; 8]; 4]) {
        (
            std::array::from_fn(|j| std::array::from_fn(|k| cols[k].0[j] as i32)),
            std::array::from_fn(|j| std::array::from_fn(|k| cols[k].1[j])),
        )
    };
    let mut eights = Vec::new();
    eights.try_reserve_exact(TILE / 8).map_err(|_| failed())?;
    global_view_portable(planar, height, width, out, |row, cols, lines| {
        if eights.is_empty() {
            eights.extend(cols.chunks_exact(8).map(lanes));
        }
        for (taps, weights) in &eights {
            // SAFETY: `cubic_taps` clamps every tap into the row.
            let tap = |j: usize| unsafe {
                let at = _mm256_loadu_si256(taps[j].as_ptr().cast());
                let value = _mm256_i32gather_ps::<4>(row.as_ptr(), at);
                (value, _mm256_loadu_ps(weights[j].as_ptr()))
            };
            let [(v0, w0), (v1, w1), (v2, w2), (v3, w3)] = std::array::from_fn(tap);
            let sum = _mm256_fmadd_ps(v0, w0, _mm256_mul_ps(v1, w1));
            let sum = _mm256_fmadd_ps(v3, w3, _mm256_fmadd_ps(v2, w2, sum));
            let mut eight = [0.0f32; 8];
            // SAFETY: `eight` holds eight values.
            unsafe { _mm256_storeu_ps(eight.as_mut_ptr(), sum) };
            lines.extend_from_slice(&eight);
        }
        widths(row, cols.chunks_exact(8).remainder(), lines);
    })
}

#[inline(always)]
fn global_view_portable(
    tiles: &[f32],
    height: usize,
    width: usize,
    out: &mut [f32],
    mut widths: impl FnMut(&[f32], &[([usize; 4], [f32; 4])], &mut Vec<f32>),
) -> Result<()> {
    let (rows, cols) = (cubic_taps(height, TILE)?, cubic_taps(width, TILE)?);
    let mut lines = buffers::try_empty(height * TILE).map_err(|_| failed())?;
    let mut row = Vec::new();
    row.try_reserve_exact(width).map_err(|_| failed())?;
    row.resize(width, 0.0f32);
    for (c, plane) in out.chunks_exact_mut(TILE * TILE).enumerate() {
        lines.clear();
        for r in 0..height {
            for (j, piece) in row.chunks_exact_mut(TILE).enumerate() {
                let at = ((r / TILE * (width / TILE) + j) * 3 + c) * TILE * TILE + r % TILE * TILE;
                piece.copy_from_slice(&tiles[at..at + TILE]);
            }
            widths(&row, &cols, &mut lines);
        }
        for (line, (taps, weights)) in plane.chunks_exact_mut(TILE).zip(&rows) {
            let [r0, r1, r2, r3] = taps.map(|r| &lines[r * TILE..][..TILE]);
            for (x, value) in line.iter_mut().enumerate() {
                *value = sum4([r0[x], r1[x], r2[x], r3[x]], *weights);
            }
        }
    }
    buffers::give_back(lines);
    Ok(())
}

fn failed() -> MmError {
    MmError::allocation_failed("phi3_v: cannot allocate the pixels")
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
            let bilinear = Resample::Pil(Filter::Bilinear);
            let resized = try_resize_rgb(&src, sh, sw, plan.height, plan.width, bilinear)?;
            if let Cow::Owned(src) = src {
                buffers::give_back(src);
            }
            Cow::Owned(resized)
        };
        let (ph, pw) = plan.padded();
        let (cols, tile) = (pw / TILE, 3 * TILE * TILE);
        let tiles = ph / TILE * cols;
        let crops = self.spec.num_crops as usize + 1;
        let mut pixel_values = buffers::try_dirty(crops * tile).map_err(|_| failed())?;
        let (view, rest) = pixel_values.split_at_mut(tile);
        let (hd, rest) = rest.split_at_mut(tiles * tile);
        rest.fill(0.0);
        let [r, g, b] = &self.lut;
        let top = (plan.padded_height - plan.height) / 2;
        if plan.transposed {
            let row = plan.width * 3;
            let mut padded = buffers::try_dirty(plan.padded_height * row).map_err(|_| failed())?;
            let (above, rest) = padded.split_at_mut(top * row);
            let (image, below) = rest.split_at_mut(plan.height * row);
            above.fill(255);
            image.copy_from_slice(&resized);
            below.fill(255);
            let transposed = transpose(&padded, plan.padded_height, plan.width)?;
            buffers::give_back(padded);
            transforms::lut_patches(
                &transposed,
                (ph, pw),
                (0, 0),
                TILE,
                cols,
                [r, g, b],
                255,
                hd,
            );
            buffers::give_back(transposed);
        } else {
            let at = (plan.height, plan.width);
            transforms::lut_patches(&resized, at, (top, 0), TILE, cols, [r, g, b], 255, hd);
        }
        if let Cow::Owned(resized) = resized {
            buffers::give_back(resized);
        }
        global_view(hd, ph, pw, view)?;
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
