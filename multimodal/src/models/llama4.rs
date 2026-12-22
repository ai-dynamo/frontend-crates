// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Canvas search, tiling and expansion adapted from transformers' image_processing_llama4.py and
// processing_llama4.py (Apache-2.0), v5.19.0.

//! Llama 4 images as transformers' `Llama4Processor` runs them (torchvision
//! backend, the only one). The image gets the canvas of at most `max_patches`
//! tiles that scales it least, is resized into it with ATen's uint8
//! antialias bilinear, zero-padded right and bottom, normalized in bfloat16,
//! and cut into row-major tiles. With more than one tile, a whole-image tile
//! follows. Each `<|image|>` expands to the tiles' `<|patch|>` runs between
//! separators, then `<|image|>` and the global tile's run.

use crate::buffers;
use crate::engine_fields::EngineField;
use crate::image::decode::{DecodeLimits, decode_rgb_exif_transposed};
use crate::image::resize::resize_rgb_aten_u8_bilinear;
use crate::models::qwen_vl::bf16_bits;
use crate::processor::{
    DecodedMedia, ExpansionPart, Geometry, MediaMetadata, MmFamilyProcessor, ProcessedItem, Tensor,
    TensorData, TokenLayout,
};
use crate::token_layout::layout_by_placeholder_with;
use crate::{MmError, Result, execution};

/// Resolved processor params: token ids from `tokenizer.json`, knobs from
/// `preprocessor_config.json`.
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct Llama4Spec {
    pub image_start_id: i32,
    pub image_end_id: i32,
    /// `<|image|>`: the prompt's placeholder, and the marker before the global tile.
    pub image_id: i32,
    /// `<|patch|>`: every feature position.
    pub patch_id: i32,
    pub tile_x_separator_id: i32,
    pub tile_y_separator_id: i32,
    /// HF `size`: the side of a square tile.
    pub tile_size: u32,
    pub max_patches: u32,
    #[serde(default)]
    pub resize_to_max_canvas: bool,
    /// `<|patch|>` per tile: `(tile_size / patch_size)^2 / downsample_ratio`.
    pub tokens_per_tile: u32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
}

/// `bfloat16` round to nearest even, back as f32.
fn bf16(value: f32) -> f32 {
    f32::from_bits(u32::from(bf16_bits(value)) << 16)
}

pub struct Llama4Processor {
    spec: Llama4Spec,
    tile: usize,
    /// `(height, width)` in tiles, in `find_supported_resolutions`' order.
    resolutions: Vec<(usize, usize)>,
    /// u8 → bfloat16 bits: the rescale, the subtract and the divide each
    /// round to bfloat16, as `rescale_and_normalize` does.
    lut: [[u16; 256]; 3],
}

impl Llama4Processor {
    pub fn new(spec: Llama4Spec) -> Result<Self> {
        if spec.tile_size == 0 || spec.max_patches == 0 || spec.max_patches > 1024 {
            return Err(MmError::invalid_input(
                "llama4 spec: tile_size must be positive and max_patches between 1 and 1024",
            ));
        }
        if spec
            .image_std
            .iter()
            .any(|std| !std.is_finite() || bf16(*std) == 0.0)
            || spec.image_mean.iter().any(|mean| !mean.is_finite())
        {
            return Err(MmError::invalid_input(
                "llama4 spec: image_mean must be finite and image_std finite and nonzero",
            ));
        }
        let rescale = (1.0f64 / 255.0) as f32;
        let lut = core::array::from_fn(|c| {
            let (mean, std) = (bf16(spec.image_mean[c]), bf16(spec.image_std[c]));
            core::array::from_fn(|v| bf16_bits(bf16(bf16(v as f32 * rescale) - mean) / std))
        });
        Ok(Self {
            tile: spec.tile_size as usize,
            resolutions: resolutions(spec.max_patches as usize),
            spec,
            lut,
        })
    }

    /// `get_best_fit`: the canvas, in tiles, whose limiting scale is the
    /// smallest upscale (the largest with `resize_to_max_canvas`), else the
    /// largest downscale; the smallest area breaks a tie. Scales are f32, as
    /// torch divides an int64 tensor.
    fn canvas(&self, height: usize, width: usize) -> (usize, usize) {
        let tile = self.tile as f32;
        let scales: Vec<f32> = (self.resolutions.iter())
            .map(|&(rows, cols)| {
                let (sh, sw) = (
                    rows as f32 * tile / height as f32,
                    cols as f32 * tile / width as f32,
                );
                if sh > sw { sw } else { sh }
            })
            .collect();
        let up = scales.iter().copied().filter(|scale| *scale >= 1.0);
        let selected = if up.clone().next().is_some() {
            if self.spec.resize_to_max_canvas {
                up.fold(f32::MIN, f32::max)
            } else {
                up.fold(f32::MAX, f32::min)
            }
        } else {
            scales.iter().copied().fold(f32::MIN, f32::max)
        };
        let mut best: Option<(usize, usize)> = None;
        for (&(rows, cols), scale) in self.resolutions.iter().zip(&scales) {
            if *scale == selected && best.is_none_or(|(r, c)| rows * cols < r * c) {
                best = Some((rows, cols));
            }
        }
        best.expect("max_patches is positive, so a canvas exists")
    }

    /// `(rows, cols, resized height, resized width)`: the canvas in tiles and
    /// the size the image takes inside it.
    fn plan(&self, height: usize, width: usize) -> Result<(usize, usize, usize, usize)> {
        if height == 0 || width == 0 {
            return Err(MmError::invalid_input(
                "llama4: image sides must be positive",
            ));
        }
        let (rows, cols) = self.canvas(height, width);
        // `get_best_fit` returns tensor entries, and Python's `min` keeps its
        // first argument on a tie, so each bound is an int or an int64 tensor.
        // `get_max_res_without_distortion` then divides and multiplies a
        // tensor bound in f32 and an int bound in Python floats.
        let bound = |size: usize, canvas: usize| {
            let floor = size.max(self.tile);
            if self.spec.resize_to_max_canvas || canvas < floor {
                (canvas, true)
            } else {
                (floor, false)
            }
        };
        let ((th, h_tensor), (tw, w_tensor)) = (
            bound(height, rows * self.tile),
            bound(width, cols * self.tile),
        );
        let scale = |target: usize, tensor: bool, size: usize| {
            if tensor {
                Scale::F32(target as f32 / size as f32)
            } else {
                Scale::F64(target as f64 / size as f64)
            }
        };
        let (scale_w, scale_h) = (scale(tw, w_tensor, width), scale(th, h_tensor, height));
        let (h, w) = if scale_w.less(scale_h) {
            (scale_w.floor_mul(height).min(th), tw)
        } else {
            (th, scale_h.floor_mul(width).min(tw))
        };
        Ok((rows, cols, h.max(1), w.max(1)))
    }

    fn tiles(&self, rows: u32, cols: u32) -> usize {
        let tiles = (rows * cols) as usize;
        if tiles > 1 { tiles + 1 } else { 1 }
    }

    fn image_grid(&self, media: &MediaMetadata) -> Result<(u32, u32)> {
        let MediaMetadata::Image { width, height } = *media else {
            return Err(MmError::unsupported("llama4 supports only images"));
        };
        let (rows, cols, _, _) = self.plan(height as usize, width as usize)?;
        Ok((rows as u32, cols as u32))
    }

    fn expand(&self, input_ids: &[i32], grids: &[(u32, u32)]) -> Result<TokenLayout> {
        let spec = &self.spec;
        let patches = |n| ExpansionPart::Feature {
            id: spec.patch_id,
            n,
        };
        let n = spec.tokens_per_tile as usize;
        layout_by_placeholder_with(input_ids, spec.image_id, grids.len(), |item| {
            let (rows, cols) = grids[item];
            let mut parts = vec![ExpansionPart::Literal(vec![spec.image_start_id])];
            if rows * cols > 1 {
                for _ in 0..rows {
                    for col in 0..cols {
                        parts.push(patches(n));
                        if col + 1 < cols {
                            parts.push(ExpansionPart::Literal(vec![spec.tile_x_separator_id]));
                        }
                    }
                    parts.push(ExpansionPart::Literal(vec![spec.tile_y_separator_id]));
                }
            }
            parts.push(ExpansionPart::Literal(vec![spec.image_id]));
            parts.push(patches(n));
            parts.push(ExpansionPart::Literal(vec![spec.image_end_id]));
            Ok(parts)
        })
    }

    /// One planar `[3, tile, tile]` bfloat16 tile at `(y0, x0)` of an HWC
    /// image of `(height, width)`, zero past its right and bottom edges.
    fn normalize_tile(
        &self,
        rgb: &[u8],
        (height, width): (usize, usize),
        (y0, x0): (usize, usize),
        out: &mut [u16],
    ) {
        let tile = self.tile;
        let (red, rest) = out.split_at_mut(tile * tile);
        let (green, blue) = rest.split_at_mut(tile * tile);
        let [r, g, b] = &self.lut;
        let cols = width.saturating_sub(x0).min(tile);
        let rows = height.saturating_sub(y0).min(tile);
        let lines = (red.chunks_exact_mut(tile).zip(green.chunks_exact_mut(tile)))
            .zip(blue.chunks_exact_mut(tile));
        for (y, ((red, green), blue)) in lines.enumerate() {
            let inside = if y < rows { cols } else { 0 };
            if inside > 0 {
                let src = ((y0 + y) * width + x0) * 3;
                let pixels = rgb[src..src + inside * 3].chunks_exact(3);
                let planes = (red.iter_mut()).zip(green.iter_mut()).zip(blue.iter_mut());
                for (((red, green), blue), px) in planes.zip(pixels) {
                    (*red, *green, *blue) =
                        (r[px[0] as usize], g[px[1] as usize], b[px[2] as usize]);
                }
            }
            red[inside..].fill(r[0]);
            green[inside..].fill(g[0]);
            blue[inside..].fill(b[0]);
        }
    }
}

/// A scale of `get_max_res_without_distortion`: an f32 tensor or a Python float.
#[derive(Clone, Copy)]
enum Scale {
    F32(f32),
    F64(f64),
}

impl Scale {
    /// torch compares a tensor with a Python float in f32.
    fn less(self, other: Scale) -> bool {
        match (self, other) {
            (Scale::F64(a), Scale::F64(b)) => a < b,
            (a, b) => a.f32() < b.f32(),
        }
    }

    fn f32(self) -> f32 {
        match self {
            Scale::F32(scale) => scale,
            Scale::F64(scale) => scale as f32,
        }
    }

    fn floor_mul(self, size: usize) -> usize {
        match self {
            Scale::F32(scale) => (size as f32 * scale).floor() as usize,
            Scale::F64(scale) => (size as f64 * scale).floor() as usize,
        }
    }
}

/// `find_supported_resolutions`: `(rows, cols)` with `rows * cols` at most
/// `max_patches`, grouped by aspect ratio in first-seen order.
fn resolutions(max_patches: usize) -> Vec<(usize, usize)> {
    let mut groups: Vec<(f64, Vec<(usize, usize)>)> = Vec::new();
    for chunks in (1..=max_patches).rev() {
        for rows in (1..=chunks).filter(|rows| chunks % rows == 0) {
            let shape = (rows, chunks / rows);
            let ratio = rows as f64 / shape.1 as f64;
            match groups.iter_mut().find(|(key, _)| *key == ratio) {
                Some((_, shapes)) => shapes.push(shape),
                None => groups.push((ratio, vec![shape])),
            }
        }
    }
    groups.into_iter().flat_map(|(_, shapes)| shapes).collect()
}

impl MmFamilyProcessor for Llama4Processor {
    /// Flat tiles and the tile grid, rows by columns.
    fn engine_fields(&self, item: ProcessedItem) -> Result<Vec<EngineField>> {
        use crate::engine_fields::{batched, flat, ints, rows, scalar};
        let Some(Geometry::Grid([_, tile_rows, tile_cols])) = item.geometry else {
            return Err(MmError::internal("llama4 item has no tile grid"));
        };
        let grid = vec![i64::from(tile_rows), i64::from(tile_cols)];
        Ok(vec![
            batched("aspect_ratios", true, ints(grid)),
            batched("patches_per_image", true, scalar(rows(&item.feature))),
            flat("pixel_values", false, item.feature),
        ])
    }

    /// `transformers.image_utils.load_image`: the EXIF orientation applied,
    /// then `convert("RGB")`.
    fn decode_image(&self, data: &[u8], limits: &DecodeLimits) -> Result<DecodedMedia> {
        let (rgb, height, width) = decode_rgb_exif_transposed(data, limits)?;
        Ok(DecodedMedia::Image { rgb, height, width })
    }

    /// The prompt span: the markers, the separators and every `<|patch|>`.
    fn num_media_tokens(&self, media: &MediaMetadata) -> Result<usize> {
        let (rows, cols) = self.image_grid(media)?;
        let n = self.spec.tokens_per_tile as usize;
        let (rows, cols) = (rows as usize, cols as usize);
        let tiles = if rows * cols > 1 {
            rows * cols * n + rows * cols
        } else {
            0
        };
        Ok(tiles + 3 + n)
    }

    fn layout_from_metadata(
        &self,
        input_ids: &[i32],
        media: &[MediaMetadata],
    ) -> Result<TokenLayout> {
        let grids = media
            .iter()
            .map(|item| self.image_grid(item))
            .collect::<Result<Vec<_>>>()?;
        self.expand(input_ids, &grids)
    }

    fn process_item(&self, media: &DecodedMedia) -> Result<ProcessedItem> {
        let DecodedMedia::Image { rgb, height, width } = media else {
            return Err(MmError::unsupported("llama4: expects an RGB image"));
        };
        let (h, w) = (*height, *width);
        if h.checked_mul(w).and_then(|n| n.checked_mul(3)) != Some(rgb.len()) {
            return Err(MmError::invalid_input(
                "llama4: rgb length does not match height * width * 3",
            ));
        }
        let (rows, cols, nh, nw) = self.plan(h, w)?;
        let tile = self.tile;
        let resize = |out_h, out_w| {
            execution::on_caller_below(h * w, || {
                resize_rgb_aten_u8_bilinear(rgb, h, w, out_h, out_w)
            })
        };
        let resized = resize(nh, nw)?;
        let tiles = self.tiles(rows as u32, cols as u32);
        let size = 3 * tile * tile;
        let mut pixel_values = buffers::try_dirty::<u16>(tiles * size)
            .map_err(|_| MmError::allocation_failed("llama4: feature allocation failed"))?;
        for (t, out) in pixel_values
            .chunks_exact_mut(size)
            .take(rows * cols)
            .enumerate()
        {
            self.normalize_tile(&resized, (nh, nw), (t / cols * tile, t % cols * tile), out);
        }
        buffers::give_back(resized);
        if tiles > 1 {
            let global = resize(tile, tile)?;
            let out = &mut pixel_values[(tiles - 1) * size..];
            self.normalize_tile(&global, (tile, tile), (0, 0), out);
            buffers::give_back(global);
        }
        let n = self.spec.tokens_per_tile as usize;
        Ok(ProcessedItem {
            modality: media.modality(),
            feature_token_count: if tiles > 1 { tiles * n } else { n },
            feature: Tensor {
                shape: vec![tiles, 3, tile, tile],
                data: TensorData::Bf16(pixel_values),
            },
            aux: Vec::new(),
            geometry: Some(Geometry::Grid([1, rows as u32, cols as u32])),
        })
    }

    fn layout(&self, input_ids: &[i32], items: &[ProcessedItem]) -> Result<TokenLayout> {
        let grids = items
            .iter()
            .map(|item| match item.geometry {
                Some(Geometry::Grid([_, rows, cols])) => Ok((rows, cols)),
                _ => Err(MmError::invalid_input("llama4: item is missing its grid")),
            })
            .collect::<Result<Vec<_>>>()?;
        self.expand(input_ids, &grids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolutions_follow_find_supported_resolutions() {
        // transformers' docstring example, in tiles.
        assert_eq!(
            resolutions(4),
            [
                (1, 4),
                (2, 2),
                (1, 1),
                (4, 1),
                (1, 3),
                (3, 1),
                (1, 2),
                (2, 1)
            ]
        );
    }

    #[test]
    fn metadata_counts_match_prompt_split_image() {
        // meta-llama/Llama-4-Scout-17B-16E-Instruct.
        let processor = Llama4Processor::new(Llama4Spec {
            image_start_id: 200080,
            image_end_id: 200081,
            image_id: 200090,
            patch_id: 200092,
            tile_x_separator_id: 200084,
            tile_y_separator_id: 200085,
            tile_size: 336,
            max_patches: 16,
            resize_to_max_canvas: false,
            tokens_per_tile: 144,
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
        })
        .unwrap();
        // HF: the tokens of `Llama4Processor._prompt_split_image` at `get_best_fit`'s grid.
        for (width, height, tokens) in [
            (1, 1, 147),
            (1920, 1080, 2322),
            (1080, 1920, 2322),
            (448, 4096, 1597),
            (2049, 1, 1162),
            (6007, 1, 2467),
            (16384, 16384, 2467),
        ] {
            let media = MediaMetadata::Image { width, height };
            assert_eq!(processor.num_media_tokens(&media).unwrap(), tokens);
        }
    }
}
