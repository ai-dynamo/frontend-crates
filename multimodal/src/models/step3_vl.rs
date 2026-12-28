// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Window plan and expansion adapted from the processing_step3.py remote code of
// stepfun-ai/step3 (Apache-2.0).

//! Step3-VL images as the checkpoints' remote-code `Step3VLProcessor`
//! (`processing_step3.py`) runs them. An image narrower than 32 pixels with
//! an aspect ratio above 4 is padded with black to a square, and an image
//! longer than 3024 pixels shrinks with PIL's bilinear filter to a long side
//! of 3024, or 3023 when the scaled side truncates. A sliding window then
//! cuts patches from the image, which PIL's bilinear filter first stretches
//! to whole windows along each side longer than a window. Each patch, and
//! the whole image as the global view, is divided by 255 and normalized, then
//! resized on its floats with torch's antialias bilinear interpolate: patches
//! to 504 pixels, the global view to 728. Each `<im_patch>` expands to the patches' spans,
//! then the global view's span. `sizing = vllm` follows vLLM's port instead:
//! a long side of exactly 728 takes the rule of the longer sides, and
//! `enable_patch = false` cuts no patches.

use std::borrow::Cow;

use crate::buffers;
use crate::engine_fields::EngineField;
use crate::image::decode::{DecodeLimits, decode_rgb_exif_transposed};
use crate::image::resize::{Filter, Resample, resize_rgb_planes_f32_bilinear, try_resize_rgb};
use crate::image::try_filled;
use crate::models::clip::MAX_RESIZED_PIXELS;
use crate::models::qwen_vl::{Resampler, normalize_lut};
use crate::processor::{
    DecodedMedia, ExpansionPart, Geometry, MediaMetadata, MmFamilyProcessor, ProcessedItem, Tensor,
    TensorData, TokenLayout, try_name, try_vec,
};
use crate::token_layout::layout_by_placeholder_with;
use crate::{MmError, Result, error_text};

/// The remote code's literals: the side of the global view and of a patch,
/// the features of each, and the longest side before the window plan.
const GLOBAL: usize = 728;
const PATCH: usize = 504;
const GLOBAL_TOKENS: usize = 169;
const PATCH_TOKENS: usize = 81;
const MAX_SIDE: usize = 3024;
const MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
const STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];
const FAILED: &str = "step3_vl: cannot allocate the pixels";

fn failed() -> MmError {
    MmError::allocation_failed(FAILED)
}

/// The token ids of the expansion, from the checkpoint's tokenizer.
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct Step3VlSpec {
    /// `<im_patch>`: the chat-template placeholder and every feature position.
    pub image_token_id: i32,
    /// `<im_start>` and `<im_end>` around the global view.
    pub image_start_token_id: i32,
    pub image_end_token_id: i32,
    /// `<patch_start>` and `<patch_end>` around each patch.
    pub patch_start_token_id: i32,
    pub patch_end_token_id: i32,
    /// `<patch_newline>` after each row of patches but the last.
    pub patch_newline_token_id: i32,
    /// The window rule; `hf` when absent.
    #[serde(default)]
    pub sizing: Step3VlSizing,
    /// vLLM's `vision_config.enable_patch`: `false` cuts no patches. Only
    /// `vllm` sizing reads it.
    #[serde(default = "enabled")]
    pub enable_patch: bool,
}

fn enabled() -> bool {
    true
}

/// The engine whose `determine_window_size` the processor follows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Step3VlSizing {
    /// The checkpoint's remote code, which SGLang shares: a long side of at
    /// most 728 gets a window only above an aspect ratio of 1.5.
    #[default]
    Hf,
    /// vLLM's port: the same for a long side below 728 only.
    Vllm,
}

/// The sizes of one image through `ImagePatcher`.
struct Plan {
    /// The side of the black square, when the image is padded.
    pad: Option<usize>,
    /// `(width, height)` after the pad and the 3024 cap: the global view's source.
    size: (usize, usize),
    /// The window side; 0 for no patches.
    window: usize,
    /// `(width, height)` that the image stretches to before the cut.
    crop: (usize, usize),
    /// Windows across and down; `(0, 0)` for no patches.
    grid: (usize, usize),
}

impl Plan {
    fn patches(&self) -> usize {
        self.grid.0 * self.grid.1
    }

    /// `get_num_image_tokens`: each patch and the global view with their two
    /// markers, and a `<patch_newline>` after each row of patches but the last.
    fn tokens(&self) -> usize {
        self.patches() * (PATCH_TOKENS + 2) + GLOBAL_TOKENS + 2 + self.grid.1.saturating_sub(1)
    }
}

/// `determine_window_size`.
fn window(long: usize, short: usize, sizing: Step3VlSizing) -> usize {
    let ratio = long as f64 / short as f64;
    let small = match sizing {
        Step3VlSizing::Hf => long <= GLOBAL,
        Step3VlSizing::Vllm => long < GLOBAL,
    };
    if small {
        if ratio > 1.5 { short } else { 0 }
    } else if ratio > 4.0 {
        short.min(PATCH)
    } else {
        PATCH
    }
}

/// One side of `get_image_size_for_crop`: whole windows, one more when the
/// remainder is above a fifth of a window in f64, as in Python (220 / 100 gives 3).
fn crop_side(side: usize, window: usize) -> usize {
    let ratio = side as f64 / window as f64;
    if ratio < 1.0 {
        return side;
    }
    let windows = ratio as usize + usize::from(ratio - (side / window) as f64 > 0.2);
    window * windows
}

/// PIL's `crop` of the `(out_w, out_h)` box at `(x, y)`: black past the image.
fn crop(
    rgb: &[u8],
    (w, h): (usize, usize),
    (x, y): (usize, usize),
    (out_w, out_h): (usize, usize),
) -> Result<Vec<u8>> {
    let mut out = try_filled(Some(out_w * out_h * 3), 0u8, FAILED)?;
    let cols = w.saturating_sub(x).min(out_w) * 3;
    for row in 0..h.saturating_sub(y).min(out_h) {
        let src = ((y + row) * w + x) * 3;
        out[row * out_w * 3..][..cols].copy_from_slice(&rgb[src..][..cols]);
    }
    Ok(out)
}

fn plan(width: usize, height: usize, spec: &Step3VlSpec) -> Result<Plan> {
    if width == 0 || height == 0 {
        return Err(MmError::invalid_input(error_text(format_args!(
            "step3_vl: image sides must be positive"
        ))));
    }
    let ratio = width as f64 / height as f64;
    let (mut w, mut h) = (width, height);
    let mut pad = None;
    if width.min(height) < 32 && !(0.25..=4.0).contains(&ratio) {
        let side = width.max(height);
        if side
            .checked_mul(side)
            .is_none_or(|n| n > MAX_RESIZED_PIXELS)
        {
            return Err(MmError::limit_exceeded(error_text(format_args!(
                "step3_vl: a {width}x{height} image pads to more than {MAX_RESIZED_PIXELS} pixels"
            ))));
        }
        (w, h, pad) = (side, side, Some(side));
    }
    let long = w.max(h);
    if long > MAX_SIDE {
        let scale = MAX_SIDE as f64 / long as f64;
        (w, h) = ((w as f64 * scale) as usize, (h as f64 * scale) as usize);
        if w == 0 || h == 0 {
            return Err(MmError::invalid_input(error_text(format_args!(
                "step3_vl: a {width}x{height} image resizes to a side of 0 pixels"
            ))));
        }
    }
    let window = match spec.enable_patch {
        true => window(w.max(h), w.min(h), spec.sizing),
        false => 0,
    };
    // `crop_side` gives whole windows, so `slide_window` never moves one back.
    let (crop, grid) = match window {
        0 => ((w, h), (0, 0)),
        _ => {
            let crop = (crop_side(w, window), crop_side(h, window));
            (crop, (crop.0.div_ceil(window), crop.1.div_ceil(window)))
        }
    };
    let plan = Plan {
        pad,
        size: (w, h),
        window,
        crop,
        grid,
    };
    if plan.patches().saturating_mul(PATCH * PATCH) > MAX_RESIZED_PIXELS {
        return Err(MmError::limit_exceeded(error_text(format_args!(
            "step3_vl: a {width}x{height} image cuts {} patches, more than {MAX_RESIZED_PIXELS} pixels",
            plan.patches()
        ))));
    }
    Ok(plan)
}

/// Step3-VL image processor: the remote-code `Step3VLProcessor` pixels and
/// prompt layout.
///
/// ```
/// use dynamo_multimodal::{Result, registry, token_layout};
/// use dynamo_multimodal::processor::MediaMetadata;
/// # fn main() -> Result<()> {
/// // stepfun-ai/step3: the ids of tokenizer.json.
/// let family = registry::processor_from_spec(r#"{
///     "family": "step3_vl", "image_token_id": 128001, "image_start_token_id": 128000,
///     "image_end_token_id": 128002, "patch_start_token_id": 128003,
///     "patch_end_token_id": 128005, "patch_newline_token_id": 128004
/// }"#)?;
/// // 800x600 stretches to 1008x504: two 504-pixel patches of 81 features and
/// // their markers, then the global view's 169 features and its markers.
/// let media = [MediaMetadata::Image { width: 800, height: 600 }];
/// assert_eq!(family.num_media_tokens(&media[0])?, 2 * 83 + 171);
/// let ids = [0, 128001, 6366];
/// let layout = family.layout_from_metadata(&ids, &media)?;
/// let expanded = token_layout::apply_layout(&ids, &layout, &[2 * 81 + 169], 65536)?;
/// assert_eq!(expanded.input_ids.len(), ids.len() - 1 + 337);
/// assert_eq!(expanded.feature_ranges[0], [2..83, 85..166, 168..337]);
/// # Ok(())
/// # }
/// ```
pub struct Step3VlProcessor {
    spec: Step3VlSpec,
    lut: [[f32; 256]; 3],
}

impl Step3VlProcessor {
    pub fn new(spec: Step3VlSpec) -> Result<Self> {
        let ids = [
            spec.image_token_id,
            spec.image_start_token_id,
            spec.image_end_token_id,
            spec.patch_start_token_id,
            spec.patch_end_token_id,
            spec.patch_newline_token_id,
        ];
        let mut sorted = ids;
        sorted.sort_unstable();
        if ids.iter().any(|id| *id < 0) || sorted.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(MmError::invalid_input(
                "step3_vl spec: token ids must be nonnegative and distinct",
            ));
        }
        if !spec.enable_patch && spec.sizing == Step3VlSizing::Hf {
            return Err(MmError::invalid_input(
                "step3_vl spec: enable_patch = false needs sizing = vllm",
            ));
        }
        // ToTensor divides by 255, then Normalize subtracts and divides.
        let lut = core::array::from_fn(|c| normalize_lut(Resampler::Pil, MEAN[c], STD[c]));
        Ok(Self { spec, lut })
    }

    fn image_plan(&self, media: &MediaMetadata) -> Result<Plan> {
        match *media {
            MediaMetadata::Image { width, height } => {
                plan(width as usize, height as usize, &self.spec)
            }
            _ => Err(MmError::unsupported("step3_vl supports only images")),
        }
    }

    fn expansion(&self, rows: usize, columns: usize) -> Vec<ExpansionPart> {
        let spec = &self.spec;
        let feature = |n| ExpansionPart::Feature {
            id: spec.image_token_id,
            n,
        };
        let mut parts = Vec::with_capacity(rows * columns * 3 + 3);
        for row in 0..rows {
            for column in 0..columns {
                let mut end = vec![spec.patch_end_token_id];
                if column + 1 == columns && row + 1 < rows {
                    end.push(spec.patch_newline_token_id);
                }
                parts.push(ExpansionPart::Literal(vec![spec.patch_start_token_id]));
                parts.push(feature(PATCH_TOKENS));
                parts.push(ExpansionPart::Literal(end));
            }
        }
        parts.push(ExpansionPart::Literal(vec![spec.image_start_token_id]));
        parts.push(feature(GLOBAL_TOKENS));
        parts.push(ExpansionPart::Literal(vec![spec.image_end_token_id]));
        parts
    }

    fn layout_grids(&self, input_ids: &[i32], grids: &[(usize, usize)]) -> Result<TokenLayout> {
        layout_by_placeholder_with(input_ids, self.spec.image_token_id, grids.len(), |item| {
            let (rows, columns) = grids[item];
            Ok(self.expansion(rows, columns))
        })
    }

    /// Normalized planar `[3, PATCH, PATCH]` values of the `PATCH`-pixel window
    /// at `(x, y)` of an HWC RGB image `w` pixels wide.
    fn window_planes(&self, rgb: &[u8], w: usize, (x, y): (usize, usize), out: &mut [f32]) {
        let (r, rest) = out.split_at_mut(PATCH * PATCH);
        let (g, b) = rest.split_at_mut(PATCH * PATCH);
        let lines = (r.chunks_exact_mut(PATCH))
            .zip(g.chunks_exact_mut(PATCH))
            .zip(b.chunks_exact_mut(PATCH));
        for (((r, g), b), row) in lines.zip(y..) {
            self.pixels(&rgb[(row * w + x) * 3..][..PATCH * 3], [r, g, b]);
        }
    }

    /// The HWC pixels of `rgb` through the table into the planar `out`.
    fn planes(&self, rgb: &[u8], out: &mut [f32]) {
        let (r, rest) = out.split_at_mut(out.len() / 3);
        let (g, b) = rest.split_at_mut(r.len());
        self.pixels(rgb, [r, g, b]);
    }

    fn pixels(&self, rgb: &[u8], [r, g, b]: [&mut [f32]; 3]) {
        let [lr, lg, lb] = &self.lut;
        for (((r, g), b), pixel) in r.iter_mut().zip(g).zip(b).zip(rgb.chunks_exact(3)) {
            *r = lr[usize::from(pixel[0])];
            *g = lg[usize::from(pixel[1])];
            *b = lb[usize::from(pixel[2])];
        }
    }

    /// Normalized planar `[3, side, side]` values of an HWC RGB image, resized
    /// on its floats.
    fn view(&self, rgb: &[u8], (w, h): (usize, usize), side: usize, out: &mut [f32]) -> Result<()> {
        if (w, h) == (side, side) {
            self.planes(rgb, out);
            return Ok(());
        }
        resize_rgb_planes_f32_bilinear(rgb, (h, w), (side, side), &self.lut, out)
    }
}

impl MmFamilyProcessor for Step3VlProcessor {
    /// The global view, then each crop with its newline flag.
    fn engine_fields(&self, mut item: ProcessedItem) -> Result<Vec<EngineField>> {
        use crate::engine_fields::{batched, flat, take_aux, unbatch};
        let num_patches = unbatch(take_aux(&mut item, "num_patches")?);
        let newlines = take_aux(&mut item, "patch_newline_mask")?;
        let crops = take_aux(&mut item, "patch_pixel_values")?;
        Ok(vec![
            batched("num_patches", true, num_patches),
            flat("patch_newline_mask", true, newlines),
            flat("patch_pixel_values", false, crops),
            batched("pixel_values", false, unbatch(item.feature)),
        ])
    }

    /// `transformers.image_utils.load_image`: the EXIF orientation applied,
    /// then `convert("RGB")`.
    fn decode_image(&self, data: &[u8], limits: &DecodeLimits) -> Result<DecodedMedia> {
        let (rgb, height, width) = decode_rgb_exif_transposed(data, limits)?;
        Ok(DecodedMedia::Image { rgb, height, width })
    }

    fn num_media_tokens(&self, media: &MediaMetadata) -> Result<usize> {
        Ok(self.image_plan(media)?.tokens())
    }

    fn layout_from_metadata(
        &self,
        input_ids: &[i32],
        media: &[MediaMetadata],
    ) -> Result<TokenLayout> {
        let grids = (media.iter())
            .map(|item| {
                let (columns, rows) = self.image_plan(item)?.grid;
                Ok((rows, columns))
            })
            .collect::<Result<Vec<_>>>()?;
        self.layout_grids(input_ids, &grids)
    }

    fn process_item(&self, media: &DecodedMedia) -> Result<ProcessedItem> {
        let DecodedMedia::Image { rgb, height, width } = media else {
            return Err(MmError::unsupported(error_text(format_args!(
                "step3_vl: expects an RGB image"
            ))));
        };
        let (height, width) = (*height, *width);
        if height.checked_mul(width).and_then(|n| n.checked_mul(3)) != Some(rgb.len()) {
            return Err(MmError::invalid_input(error_text(format_args!(
                "step3_vl: rgb length does not match height * width * 3"
            ))));
        }
        let plan = plan(width, height, &self.spec)?;
        let (source, side) = match plan.pad {
            Some(side) => {
                let canvas = crop(rgb, (width, height), (0, 0), (side, side))?;
                (Cow::Owned(canvas), (side, side))
            }
            None => (Cow::Borrowed(rgb.as_slice()), (width, height)),
        };
        let stretch = |rgb: &[u8], (w, h): (usize, usize), (out_w, out_h): (usize, usize)| {
            try_resize_rgb(rgb, h, w, out_h, out_w, Resample::Pil(Filter::Bilinear)).map(Cow::Owned)
        };
        let image = if plan.size == side {
            source
        } else {
            stretch(&source, side, plan.size)?
        };
        let mut pixel_values = buffers::try_dirty(3 * GLOBAL * GLOBAL).map_err(|_| failed())?;
        self.view(&image, plan.size, GLOBAL, &mut pixel_values)?;

        let ((columns, rows), window, patches) = (plan.grid, plan.window, plan.patches());
        let cut = if plan.crop == plan.size {
            image
        } else {
            let cut = stretch(&image, plan.size, plan.crop)?;
            if let Cow::Owned(image) = image {
                buffers::give_back(image);
            }
            cut
        };
        let mut patch_values =
            buffers::try_dirty(patches * 3 * PATCH * PATCH).map_err(|_| failed())?;
        let corners = (0..rows).flat_map(|row| (0..columns).map(move |column| (column, row)));
        for ((column, row), out) in corners.zip(patch_values.chunks_exact_mut(3 * PATCH * PATCH)) {
            let (x, y) = (column * window, row * window);
            if window == PATCH && x + window <= plan.crop.0 && y + window <= plan.crop.1 {
                self.window_planes(&cut, plan.crop.0, (x, y), out);
                continue;
            }
            let tile = crop(&cut, plan.crop, (x, y), (window, window))?;
            self.view(&tile, (window, window), PATCH, out)?;
        }
        if let Cow::Owned(cut) = cut {
            buffers::give_back(cut);
        }
        let newlines = (0..patches).map(|n| i64::from((n + 1) % columns == 0 && n + 1 < patches));
        Ok(ProcessedItem {
            modality: media.modality(),
            feature_token_count: plan.patches() * PATCH_TOKENS + GLOBAL_TOKENS,
            feature: Tensor {
                shape: try_vec([1, 3, GLOBAL, GLOBAL])?,
                data: TensorData::F32(pixel_values),
            },
            aux: try_vec([
                (
                    try_name("patch_pixel_values")?,
                    Tensor {
                        shape: try_vec([patches, 3, PATCH, PATCH])?,
                        data: TensorData::F32(patch_values),
                    },
                ),
                (
                    try_name("num_patches")?,
                    Tensor {
                        shape: try_vec([1])?,
                        data: TensorData::I64(try_vec([patches as i64])?),
                    },
                ),
                (
                    try_name("patch_newline_mask")?,
                    Tensor {
                        shape: try_vec([patches])?,
                        data: TensorData::I64(try_vec(newlines)?),
                    },
                ),
            ])?,
            geometry: Some(Geometry::Grid([1, rows as u32, columns as u32])),
        })
    }

    fn layout(&self, input_ids: &[i32], items: &[ProcessedItem]) -> Result<TokenLayout> {
        let grids = (items.iter())
            .map(|item| match item.geometry {
                Some(Geometry::Grid([_, rows, columns])) => Ok((rows as usize, columns as usize)),
                _ => Err(MmError::invalid_input(
                    "step3_vl: an item lacks its window grid",
                )),
            })
            .collect::<Result<Vec<_>>>()?;
        self.layout_grids(input_ids, &grids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(sizing: Step3VlSizing, enable_patch: bool) -> Step3VlSpec {
        Step3VlSpec {
            image_token_id: 1,
            image_start_token_id: 2,
            image_end_token_id: 3,
            patch_start_token_id: 4,
            patch_end_token_id: 5,
            patch_newline_token_id: 6,
            sizing,
            enable_patch,
        }
    }

    #[test]
    fn plans_follow_the_window_rules() {
        let hf = spec(Step3VlSizing::Hf, true);
        let grid = |w, h| {
            let plan = plan(w, h, &hf).unwrap();
            (plan.window, plan.crop, plan.grid)
        };
        // A long side of at most 728 gets the short side as window above a ratio of 1.5.
        assert_eq!(grid(300, 200), (0, (300, 200), (0, 0)));
        assert_eq!(grid(3, 5), (3, (3, 6), (1, 2)));
        assert_eq!(grid(728, 400), (400, (800, 400), (2, 1)));
        assert_eq!(grid(728, 728), (0, (728, 728), (0, 0)));
        // Beyond 728: 504, or the short side above a ratio of 4.
        assert_eq!(grid(800, 600), (504, (1008, 504), (2, 1)));
        assert_eq!(grid(1000, 300), (504, (1008, 300), (2, 1)));
        assert_eq!(grid(1000, 200), (200, (1000, 200), (5, 1)));
        assert_eq!(grid(2048, 1536), (504, (2016, 1512), (4, 3)));
        // A thin image pads to a square; above 3024 it shrinks.
        assert_eq!(plan(10, 1100, &hf).unwrap().pad, Some(1100));
        assert_eq!(grid(10, 1100), (504, (1008, 1008), (2, 2)));
        assert_eq!(plan(3080, 1, &hf).unwrap().size, (3024, 3024));
        assert_eq!(grid(3080, 1), (504, (3024, 3024), (6, 6)));
        assert!(plan(0, 5, &hf).is_err());
        // Not padded (the short side is 32), so the cap shrinks it to 0 columns.
        assert!(matches!(
            plan(32, 200_000, &hf),
            Err(MmError::InvalidInput { .. })
        ));
        assert!(matches!(
            plan(20_000, 1, &hf),
            Err(MmError::LimitExceeded { .. })
        ));
        // The cap shrinks 50000x32 to 3024x1: 3024 one-pixel windows.
        assert!(matches!(
            plan(50_000, 32, &hf),
            Err(MmError::LimitExceeded { .. })
        ));
        // vLLM: a long side of exactly 728 takes the rule of the longer sides.
        let vllm = |w, h, enable_patch| {
            let plan = plan(w, h, &spec(Step3VlSizing::Vllm, enable_patch)).unwrap();
            (plan.window, plan.crop, plan.grid)
        };
        assert_eq!(vllm(728, 728, true), (504, (1008, 1008), (2, 2)));
        assert_eq!(vllm(728, 400, true), (504, (1008, 400), (2, 1)));
        assert_eq!(vllm(727, 400, true), (400, (800, 400), (2, 1)));
        assert_eq!(vllm(800, 600, false), (0, (800, 600), (0, 0)));
    }

    #[test]
    fn rejects_specs_it_cannot_honor() {
        let repeated = Step3VlSpec {
            image_start_token_id: 1,
            ..spec(Step3VlSizing::Hf, true)
        };
        for bad in [repeated, spec(Step3VlSizing::Hf, false)] {
            assert!(matches!(
                Step3VlProcessor::new(bad),
                Err(MmError::InvalidInput { .. })
            ));
        }
    }

    #[test]
    fn process_item_gives_the_reference_shapes() {
        let processor = Step3VlProcessor::new(spec(Step3VlSizing::Hf, true)).unwrap();
        let (width, height) = (800, 600);
        let media = DecodedMedia::Image {
            rgb: vec![0; width * height * 3],
            height,
            width,
        };
        let item = processor.process_item(&media).unwrap();
        let shapes: Vec<_> = (item.aux.iter())
            .map(|(name, tensor)| (name.as_str(), tensor.shape.clone()))
            .collect();
        assert_eq!(
            shapes,
            [
                ("patch_pixel_values", vec![2, 3, 504, 504]),
                ("num_patches", vec![1]),
                ("patch_newline_mask", vec![2]),
            ]
        );
    }
}
