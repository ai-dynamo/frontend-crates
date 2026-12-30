// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Qwen VL family (Qwen2-VL / 2.5-VL / 3-VL / 3.5) image processor.
//!
//! Pure-Rust equivalent of the HF `Qwen2VLImageProcessor` pipeline:
//! `smart_resize` → bicubic resize → rescale + normalize → patchify into
//! `[grid_h*grid_w, C*tps*ps*ps]` in HF flatten order (patches ordered
//! `(gh/m, gw/m, m, m)`, features `(C, tps, ps, ps)`, temporal copies
//! duplicated for stills) — plus the image-only M-RoPE fast path. All
//! parameters come from the runtime spec.
//!
//! Video sizing is separate: [`Qwen3VlVideo`] mirrors HF's
//! `Qwen3VLVideoProcessor` and reads the model's
//! `video_preprocessor_config.json`, not the image spec. With a
//! [`QwenVlVideoSpec`], the processor also takes Qwen3-VL video.

use std::borrow::Cow;
use std::mem::MaybeUninit;

use crate::buffers;
use crate::engine_fields::EngineField;
use crate::image::decode::DecodeLimits;
use crate::image::resize;
use crate::processor::{
    Capabilities, DecodedMedia, ExpansionPart, Geometry, MediaMetadata, MmFamilyProcessor,
    Modality, PositionOutput, ProcessedItem, Segment, Tensor, TensorData, TextEncoder, TokenLayout,
    decode_rgb_image, grid_tensor, try_vec,
};
use crate::{MmError, Result, error_text, execution};

mod pre_resize;
mod video;

pub use pre_resize::VideoPreResize;
#[cfg(feature = "video-decode")]
pub use video::Qwen3VlVideoFit;
pub use video::{QWEN3_VL_FRAMES, Qwen3VlVideo, smart_video_resize};

const MAX_RATIO: f64 = 200.0;

/// One media item's placement for M-RoPE: inclusive token range + patch grid.
pub struct MropeItem {
    pub start: u32,
    pub end: u32,
    pub grid: [u32; 3],
}

/// Resolved processor params, deserialized from the consumer-side spec JSON
/// (unknown fields like `family` are ignored here).
#[derive(Clone, Debug, serde::Deserialize, serde::Serialize)]
pub struct QwenVlSpec {
    pub image_token_id: i32,
    pub patch_size: usize,
    pub merge_size: usize,
    pub temporal_patch_size: usize,
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    #[serde(default)]
    pub resample: Resampler,
    /// `<|vision_start|>` and `<|vision_end|>`, which the chat template puts
    /// around each image placeholder, when the checkpoint names them.
    #[serde(default)]
    pub vision_start_token_id: Option<i32>,
    #[serde(default)]
    pub vision_end_token_id: Option<i32>,
    /// Video input (Qwen3-VL); `None` serves images only.
    #[serde(default)]
    pub video: Option<QwenVlVideoSpec>,
    /// Apply the EXIF orientation before `convert("RGB")`.
    #[serde(default)]
    pub exif_transpose: bool,
}

/// Video parameters of HF's `Qwen3VLProcessor`: the token ids its prompt
/// expansion inserts, and its `Qwen3VLVideoProcessor`.
#[derive(Clone, Debug, serde::Deserialize, serde::Serialize)]
pub struct QwenVlVideoSpec {
    pub video_token_id: i32,
    pub vision_start_token_id: i32,
    pub vision_end_token_id: i32,
    /// The model's `video_preprocessor_config.json`.
    pub processor: Qwen3VlVideo,
    /// The host sized the frames already, for example with
    /// `Qwen3VlVideoFit` under a request budget, so `process_item` takes
    /// them as they are, as HF does with `do_resize=False`. Each side must be
    /// a multiple of `patch_size * merge_size`.
    #[serde(default)]
    pub pre_resized: bool,
    /// The host samples the frames, as HF does with `do_sample_frames=False`,
    /// so the spec has no frame rule.
    #[serde(default)]
    pub pre_sampled: bool,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
}

impl QwenVlSpec {
    /// Whether no media id is also a vision start or end id. The layout finds
    /// media by id alone, so it would count that wrapper as an item.
    pub(crate) fn media_ids_are_distinct(&self) -> bool {
        let video = self.video.as_ref();
        let wraps = |id| {
            [self.vision_start_token_id, self.vision_end_token_id].contains(&Some(id))
                || video.is_some_and(|video| {
                    [video.vision_start_token_id, video.vision_end_token_id].contains(&id)
                })
        };
        !wraps(self.image_token_id) && !video.is_some_and(|video| wraps(video.video_token_id))
    }
}

/// One media item of a request, for [`QwenVlProcessor::video_layout`]: what
/// `process_item` reads of it, without the pixels.
#[derive(Clone, Copy, Debug)]
pub enum QwenVlMedia<'a> {
    Image {
        width: u32,
        height: u32,
    },
    /// The decoded frame size, each sampled frame's index in the source
    /// video, and the source frame rate.
    Video {
        width: u32,
        height: u32,
        frame_indices: &'a [u64],
        fps: f64,
    },
}

/// What a prompt layout reads of one item: a video's grid and timestamps, or
/// an image's feature count.
enum ItemExpansion<'a> {
    Count(usize),
    Timed([u32; 3], Cow<'a, [f64]>),
}

/// The HF image processor the pipeline must match bit-exactly. Defaults to
/// the one a default server runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Resampler {
    /// `Qwen2VLImageProcessor` / `…Fast` — torchvision on a uint8 tensor.
    #[default]
    AtenU8,
    /// `Qwen2VLImageProcessorPil`, behind `--disable-fast-image-processor`.
    Pil,
}

impl From<Resampler> for resize::Resample {
    fn from(r: Resampler) -> Self {
        match r {
            Resampler::AtenU8 => resize::Resample::AtenU8,
            Resampler::Pil => resize::Resample::Pil(resize::Filter::Bicubic),
        }
    }
}

pub struct QwenVlProcessor {
    spec: QwenVlSpec,
    /// Per-channel u8 → normalized-f32 lookup; see [`Normalize`].
    lut: Normalize,
    /// The video processor's lookup, when the spec takes video. HF video
    /// processors are torchvision-backed, so it is always the fused one.
    video_lut: Option<Normalize>,
}

/// `1 / rescale_factor`; the consumer's spec resolution must reject any
/// other factor.
const INV_RESCALE: f32 = 255.0;

/// u8 → normalized f32, rounded as the mirrored processor rounds. The slow one
/// rescales then normalizes; the fast one folds the rescale into mean/std first
/// (`_fuse_mean_std_and_rescale_factor`), which differs on 128 of the 256 inputs.
pub(crate) fn normalize_lut(resample: Resampler, mean: f32, std: f32) -> [f32; 256] {
    match resample {
        Resampler::Pil => core::array::from_fn(|v| (v as f32 / INV_RESCALE - mean) / std),
        Resampler::AtenU8 => {
            let (mean, std) = (mean * INV_RESCALE, std * INV_RESCALE);
            core::array::from_fn(|v| (v as f32 - mean) / std)
        }
    }
}

/// The three channels' [`normalize_lut`] tables, and the per-channel
/// `(offset, divisor)` of `(v - offset) / divisor` in f32 when the CPU has AVX2
/// and that formula gives every table value bit for bit.
pub(crate) struct Normalize {
    tables: [[f32; 256]; 3],
    affine: Option<[(f32, f32); 3]>,
}

impl Normalize {
    pub(crate) fn new(resample: Resampler, mean: &[f32; 3], std: &[f32; 3]) -> Self {
        let tables = core::array::from_fn(|c| normalize_lut(resample, mean[c], std[c]));
        let affine: [(f32, f32); 3] =
            core::array::from_fn(|c| (mean[c] * INV_RESCALE, std[c] * INV_RESCALE));
        let exact = (tables.iter().zip(&affine)).all(|(table, &(offset, divisor))| {
            (table.iter().enumerate())
                .all(|(v, x)| ((v as f32 - offset) / divisor).to_bits() == x.to_bits())
        });
        Self {
            tables,
            affine: (has_avx2() && exact).then_some(affine),
        }
    }

    pub(crate) fn patchify(
        &self,
        frames: &[&[u8]],
        hw: (usize, usize),
        dims: (usize, usize, usize),
    ) -> Result<Vec<f32>> {
        patchify_with(frames, hw, dims, &self.tables, self.affine.as_ref())
    }
}

pub(crate) fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    return std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// `torch.Tensor.to(torch.bfloat16)` on a non-NaN f32: round to nearest even.
pub(crate) fn bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) as u16
}

impl QwenVlProcessor {
    pub fn new(spec: QwenVlSpec) -> Result<Self> {
        if spec.patch_size == 0 || spec.merge_size == 0 || spec.temporal_patch_size == 0 {
            return Err(MmError::invalid_input(
                "qwen_vl spec: sizes must be positive",
            ));
        }
        // These products are used by header-only accounting and patchification.
        // Reject malformed runtime specs here rather than panicking (or wrapping
        // in release builds) when their first image is processed.
        if spec.patch_size.checked_mul(spec.merge_size).is_none()
            || spec.merge_size.checked_mul(spec.merge_size).is_none()
            || 3usize
                .checked_mul(spec.temporal_patch_size)
                .and_then(|n| n.checked_mul(spec.patch_size))
                .and_then(|n| n.checked_mul(spec.patch_size))
                .is_none()
        {
            return Err(MmError::invalid_input(
                "qwen_vl spec: resize factor, merge area and patch feature dimension must fit in usize",
            ));
        }
        if spec.min_pixels == 0 || spec.min_pixels > spec.max_pixels {
            return Err(MmError::invalid_input(
                "qwen_vl spec: min_pixels must be positive and no greater than max_pixels",
            ));
        }
        if !spec.media_ids_are_distinct() {
            return Err(MmError::invalid_input(
                "qwen_vl spec: the image and video ids must differ from the vision start and end ids",
            ));
        }
        check_mean_std(&spec.image_mean, &spec.image_std)?;
        let lut = Normalize::new(spec.resample, &spec.image_mean, &spec.image_std);
        let video_lut = match &spec.video {
            Some(video) => {
                // `get_rope_index` merges image and video grids with one size.
                if video.processor.merge_size != spec.merge_size {
                    return Err(MmError::unsupported(
                        "qwen_vl spec: video merge_size must equal the image merge_size",
                    ));
                }
                check_mean_std(&video.image_mean, &video.image_std)?;
                Some(Normalize::new(
                    Resampler::AtenU8,
                    &video.image_mean,
                    &video.image_std,
                ))
            }
            None => None,
        };
        Ok(Self {
            spec,
            lut,
            video_lut,
        })
    }

    pub fn from_spec_json(json: &str) -> Result<Self> {
        let spec: QwenVlSpec = serde_json::from_str(json)
            .map_err(|error| MmError::invalid_input_with_source("invalid qwen_vl spec", error))?;
        Self::new(spec)
    }

    /// The prompt layout from each item's size and, for a video, its sampled
    /// frames, without the pixels. It equals what `layout_with_text` gives for
    /// the items `process_item` makes of the same decoded media, so a router
    /// can expand a video prompt as the engine will.
    pub fn video_layout(
        &self,
        input_ids: &[i32],
        media: &[QwenVlMedia<'_>],
        text: &dyn TextEncoder,
    ) -> Result<TokenLayout> {
        self.media_layout(input_ids, None, media, text)
    }

    /// [`Self::video_layout`] at the placeholders that the host names: item
    /// `i` replaces the ids at `placeholders[i]`, with the expansion that
    /// `video_layout` gives it. A range can hold several ids, for an engine
    /// that replaces template ids next to the placeholder id with the item,
    /// such as `<|vision_start|><|video_pad|><|vision_end|>` for a video.
    /// Every id outside the ranges is text and is copied, an image id or a
    /// video id too. The ids inside a range are not read.
    /// [`placeholder_positions`](crate::token_layout::placeholder_positions)
    /// gives the ranges from each item's id sequence.
    ///
    /// With the position of every image id and video id of the prompt, the
    /// layout is the one of `video_layout`.
    ///
    /// `InvalidInput` when the ranges and the items differ in count, or when
    /// a range is empty, ends past the prompt, or starts before the end of
    /// the range before it. The ranges are checked before any item is
    /// planned.
    pub fn video_layout_at(
        &self,
        input_ids: &[i32],
        placeholders: &[std::ops::Range<usize>],
        media: &[QwenVlMedia<'_>],
        text: &dyn TextEncoder,
    ) -> Result<TokenLayout> {
        self.media_layout(input_ids, Some(placeholders), media, text)
    }

    /// `placeholders`: `None` takes every image id and video id of the prompt.
    fn media_layout(
        &self,
        input_ids: &[i32],
        placeholders: Option<&[std::ops::Range<usize>]>,
        media: &[QwenVlMedia<'_>],
        text: &dyn TextEncoder,
    ) -> Result<TokenLayout> {
        let items = media.iter().map(|item| {
            let modality = match item {
                QwenVlMedia::Image { .. } => Modality::Image,
                QwenVlMedia::Video { .. } => Modality::Video,
            };
            let expansion = move || match *item {
                QwenVlMedia::Image { width, height } => Ok(ItemExpansion::Count(
                    self.num_media_tokens(&MediaMetadata::Image { width, height })?,
                )),
                QwenVlMedia::Video {
                    width,
                    height,
                    frame_indices,
                    fps,
                } => {
                    let plan =
                        self.plan_video((height as usize, width as usize), frame_indices, fps)?;
                    Ok(ItemExpansion::Timed(plan.grid, Cow::Owned(plan.timestamps)))
                }
            };
            (modality, expansion)
        });
        let Some(placeholders) = placeholders else {
            return self.layout_items(input_ids, items, text);
        };
        if placeholders.len() != media.len() {
            return Err(MmError::invalid_input(format!(
                "prompt has {} media placeholder(s) but {} media item(s)",
                placeholders.len(),
                media.len()
            )));
        }
        let mut text_start = 0;
        for (item, range) in placeholders.iter().enumerate() {
            if range.start < text_start || range.is_empty() || range.end > input_ids.len() {
                return Err(MmError::invalid_input(format!(
                    "media placeholder {item} at {range:?} is empty, ends past the prompt, or \
                     starts before the end of the one before it"
                )));
            }
            text_start = range.end;
        }
        self.layout_at(input_ids, placeholders.iter().cloned(), items, text)
    }

    /// Each item gives its modality and a closure for its expansion, so every
    /// placeholder kind is checked before any video is planned.
    fn layout_items<'a, F>(
        &self,
        input_ids: &[i32],
        items: impl ExactSizeIterator<Item = (Modality, F)> + Clone,
        text: &dyn TextEncoder,
    ) -> Result<TokenLayout>
    where
        F: FnOnce() -> Result<ItemExpansion<'a>>,
    {
        let modality_of = |id: i32| self.placeholder_modality(id);
        let placeholders = input_ids.iter().filter_map(|&id| modality_of(id));
        let found = placeholders.clone().count();
        if found != items.len() {
            return Err(MmError::invalid_input(format!(
                "prompt has {found} media placeholder(s) but {} media item(s)",
                items.len()
            )));
        }
        if let Some((next, (modality, (item_modality, _)))) = (placeholders.zip(items.clone()))
            .enumerate()
            .find(|(_, (modality, (item_modality, _)))| modality != item_modality)
        {
            return Err(MmError::invalid_input(format!(
                "media placeholder {next} is {modality:?} but its item is {item_modality:?}"
            )));
        }
        let sources = (input_ids.iter().enumerate())
            .filter(|&(_, &id)| modality_of(id).is_some())
            .map(|(pos, _)| pos..pos + 1);
        self.layout_at(input_ids, sources, items, text)
    }

    /// Item `i` replaces the ids at the `i`-th range of `sources`. The ranges
    /// are in prompt order and do not overlap.
    fn layout_at<'a, F>(
        &self,
        input_ids: &[i32],
        sources: impl Iterator<Item = std::ops::Range<usize>>,
        items: impl Iterator<Item = (Modality, F)>,
        text: &dyn TextEncoder,
    ) -> Result<TokenLayout>
    where
        F: FnOnce() -> Result<ItemExpansion<'a>>,
    {
        let mut segments = Vec::new();
        let mut text_start = 0;
        for (item, (src, (modality, expansion))) in sources.zip(items).enumerate() {
            if text_start < src.start {
                segments.push(Segment::Text(text_start..src.start));
            }
            let expansion = match expansion()? {
                ItemExpansion::Timed(grid, timestamps) => {
                    self.video_expansion(&grid, &timestamps, text)?
                }
                ItemExpansion::Count(n) => {
                    // The placeholder id of the item's modality.
                    let id = match (modality, &self.spec.video) {
                        (Modality::Video, Some(video)) => video.video_token_id,
                        _ => self.spec.image_token_id,
                    };
                    vec![ExpansionPart::Feature { id, n }]
                }
            };
            text_start = src.end;
            segments.push(Segment::Media {
                item,
                src,
                expansion,
            });
        }
        if text_start < input_ids.len() {
            segments.push(Segment::Text(text_start..input_ids.len()));
        }
        Ok(TokenLayout { segments })
    }

    fn factor(&self) -> usize {
        self.spec.patch_size * self.spec.merge_size
    }

    /// Patch grid of the resized image, `[t, h, w]` with `t = 1` for a still.
    fn grid(&self, resized_h: usize, resized_w: usize) -> Result<[u32; 3]> {
        let side = |pixels: usize| {
            u32::try_from(pixels / self.spec.patch_size)
                .map_err(|_| MmError::invalid_input("qwen_vl: image patch grid exceeds u32"))
        };
        Ok([1, side(resized_h)?, side(resized_w)?])
    }

    /// The ViT merges `merge_size²` patches per token.
    fn tokens_per_image(&self, grid: &[u32; 3]) -> Result<usize> {
        let patches = u64::from(grid[0]) * u64::from(grid[1]) * u64::from(grid[2]);
        usize::try_from(patches / (self.spec.merge_size as u64).pow(2))
            .map_err(|_| MmError::limit_exceeded("qwen_vl: token count exceeds usize"))
    }

    /// Floats per flattened patch: `C * tps * ps * ps`.
    fn patch_dim(&self) -> usize {
        3 * self.spec.temporal_patch_size * self.spec.patch_size * self.spec.patch_size
    }

    fn process_image(&self, rgb: &[u8], h: usize, w: usize) -> Result<ProcessedItem> {
        if h.checked_mul(w).and_then(|n| n.checked_mul(3)) != Some(rgb.len()) {
            return Err(MmError::invalid_input(
                "qwen_vl: rgb length does not match height * width * 3",
            ));
        }
        let (th, tw) = smart_resize(
            h,
            w,
            self.factor(),
            self.spec.min_pixels,
            self.spec.max_pixels,
        )?;
        let grid = self.grid(th, tw)?;
        let feature_token_count = self.tokens_per_image(&grid)?;
        let resized = if (th, tw) != (h, w) {
            Some(resize::try_resize_rgb(
                rgb,
                h,
                w,
                th,
                tw,
                self.spec.resample.into(),
            )?)
        } else {
            None
        };
        let data = resized.as_deref().unwrap_or(rgb);
        let num_patches = grid[1] as usize * grid[2] as usize;
        let (ps, m, tps) = (
            self.spec.patch_size,
            self.spec.merge_size,
            self.spec.temporal_patch_size,
        );
        let copies = try_vec(std::iter::repeat_n(data, tps))?;
        let feature = self.lut.patchify(&copies, (th, tw), (ps, m, tps))?;
        if let Some(resized) = resized {
            buffers::give_back(resized);
        }
        Ok(ProcessedItem {
            modality: Modality::Image,
            feature_token_count,
            feature: Tensor {
                shape: try_vec([num_patches, self.patch_dim()])?,
                data: TensorData::F32(feature),
            },
            aux: try_vec([grid_tensor("image_grid_thw", grid)?])?,
            geometry: Some(Geometry::Grid(grid)),
        })
    }

    fn placeholder_modality(&self, id: i32) -> Option<Modality> {
        if id == self.spec.image_token_id {
            Some(Modality::Image)
        } else if self.spec.video.as_ref().map(|video| video.video_token_id) == Some(id) {
            Some(Modality::Video)
        } else {
            None
        }
    }
}

fn check_mean_std(mean: &[f32; 3], std: &[f32; 3]) -> Result<()> {
    if std.iter().any(|std| !std.is_finite() || *std <= 0.0) {
        return Err(MmError::invalid_input(
            "qwen_vl spec: image_std values must be finite and positive",
        ));
    }
    if mean.iter().any(|mean| !mean.is_finite()) {
        return Err(MmError::invalid_input(
            "qwen_vl spec: image_mean values must be finite",
        ));
    }
    Ok(())
}

/// HF flatten of `frames` (`tps` per temporal patch, each HWC u8 RGB `h` x
/// `w`): patches ordered `(t, gh/m, gw/m, m, m)`, features `(C, tps, ps,
/// ps)`; parallel over merged-block rows. A frame repeated within a patch
/// (a still's temporal copies) is normalized once and copied.
pub(crate) fn patchify(
    frames: &[&[u8]],
    hw: (usize, usize),
    dims: (usize, usize, usize),
    lut: &[[f32; 256]; 3],
) -> Result<Vec<f32>> {
    patchify_with(frames, hw, dims, lut, None)
}

/// [`patchify`] that computes each value as `(v - offset) / divisor` with AVX2
/// when `affine` is set; see [`Normalize`].
fn patchify_with(
    frames: &[&[u8]],
    (h, w): (usize, usize),
    (ps, m, tps): (usize, usize, usize),
    lut: &[[f32; 256]; 3],
    affine: Option<&[(f32, f32); 3]>,
) -> Result<Vec<f32>> {
    let (gh, gw) = (h / ps, w / ps);
    let dim = 3 * tps * ps * ps;
    let block_row = gw * m * dim; // one merged-block row of patches
    let block_rows = gh / m; // per temporal patch
    assert!(
        gh % m == 0 && gw % m == 0,
        "patchify: grid not a multiple of merge size"
    );
    let len = frames.len() / tps * gh * gw * dim;
    let mut out = buffers::try_empty(len)
        .map_err(|_| MmError::allocation_failed("patchify: feature allocation failed"))?;

    // Every value is written below, so the output skips calloc's serial zero fill.
    execution::for_chunks_mut(
        &mut out.spare_capacity_mut()[..len],
        block_row,
        |i, chunk| {
            let (t, i) = (i / block_rows, i % block_rows);
            let group = &frames[t * tps..(t + 1) * tps];
            let mut p = 0;
            for j in 0..gw / m {
                for mh in 0..m {
                    for mw in 0..m {
                        let y0 = (i * m + mh) * ps;
                        let x0 = (j * m + mw) * ps;
                        let patch = &mut chunk[p * dim..(p + 1) * dim];
                        let n = ps * ps;
                        let (r, gb) = patch.split_at_mut(tps * n);
                        let (g, b) = gb.split_at_mut(tps * n);
                        for (k, frame) in group.iter().enumerate() {
                            if k > 0 && std::ptr::eq(frame.as_ptr(), group[0].as_ptr()) {
                                for ch in [&mut *r, &mut *g, &mut *b] {
                                    ch.copy_within(..n, k * n);
                                }
                                continue;
                            }
                            let span = k * n..(k + 1) * n;
                            let planes = [&mut r[span.clone()], &mut g[span.clone()], &mut b[span]];
                            let src = &frame[(y0 * w + x0) * 3..];
                            normalize_patch(src, w * 3, ps, planes, lut, affine);
                        }
                        p += 1;
                    }
                }
            }
        },
    );
    // SAFETY: the block rows tile all `len` values and each patch writes all `dim` of its own.
    unsafe { out.set_len(len) };
    Ok(out)
}

/// Writes the `ps` x `ps` pixels of `src`, whose rows lie `stride` bytes
/// apart, into the `[ps, ps]` planes of the three channels.
fn normalize_patch(
    src: &[u8],
    stride: usize,
    ps: usize,
    planes: [&mut [MaybeUninit<f32>]; 3],
    lut: &[[f32; 256]; 3],
    affine: Option<&[(f32, f32); 3]>,
) {
    #[cfg(target_arch = "x86_64")]
    if let Some(affine) = affine
        && ps >= 8
    {
        // SAFETY: `Normalize::new` sets `affine` only on a CPU with AVX2.
        return unsafe { avx2::normalize_patch(src, stride, ps, planes, affine) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = affine;
    let [r, g, b] = planes;
    let rows = (r.chunks_exact_mut(ps))
        .zip(g.chunks_exact_mut(ps))
        .zip(b.chunks_exact_mut(ps));
    for (py, ((r, g), b)) in rows.enumerate() {
        let src = &src[py * stride..][..ps * 3];
        for (((px, r), g), b) in src.chunks_exact(3).zip(r).zip(g).zip(b) {
            r.write(lut[0][px[0] as usize]);
            g.write(lut[1][px[1] as usize]);
            b.write(lut[2][px[2] as usize]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod avx2 {
    use std::arch::x86_64::*;
    use std::mem::MaybeUninit;

    /// `GATHER[c]` holds the `_mm_shuffle_epi8` masks that move channel `c` of
    /// eight interleaved RGB pixels from bytes `0..16` and from bytes `16..24`
    /// to bytes `0..8`.
    const GATHER: [[[u8; 16]; 2]; 3] = {
        let mut masks = [[[0x80; 16]; 2]; 3];
        let mut c = 0;
        while c < 3 {
            let mut p = 0;
            while p < 8 {
                let byte = 3 * p + c;
                masks[c][byte / 16][p] = (byte % 16) as u8;
                p += 1;
            }
            c += 1;
        }
        masks
    };

    /// [`super::normalize_patch`] for `ps >= 8`, eight pixels per step. A row
    /// width that is not a multiple of 8 ends with a step that overlaps the step
    /// before it and writes the same values again.
    #[target_feature(enable = "avx2")]
    pub(super) fn normalize_patch(
        src: &[u8],
        stride: usize,
        ps: usize,
        mut planes: [&mut [MaybeUninit<f32>]; 3],
        affine: &[(f32, f32); 3],
    ) {
        for py in 0..ps {
            let row = &src[py * stride..][..ps * 3];
            for x in (0..ps).step_by(8).map(|x| x.min(ps - 8)) {
                let (lo, hi) = load8(&row[x * 3..]);
                for (c, plane) in planes.iter_mut().enumerate() {
                    let values = normalized(lo, hi, c, affine[c]);
                    let dst = &mut plane[py * ps + x..][..8];
                    // SAFETY: `dst` holds eight values.
                    unsafe { _mm256_storeu_ps(dst.as_mut_ptr().cast(), values) };
                }
            }
        }
    }

    /// [`normalize_patch`] into one `[3, ps, ps]` bfloat16 patch with one
    /// `affine` for the three channels, each value rounded as
    /// [`super::bf16_bits`] rounds it.
    #[target_feature(enable = "avx2")]
    pub(crate) fn bf16_patch(
        src: &[u8],
        stride: usize,
        ps: usize,
        patch: &mut [u16],
        affine: (f32, f32),
    ) {
        for py in 0..ps {
            let row = &src[py * stride..][..ps * 3];
            for x in (0..ps).step_by(8).map(|x| x.min(ps - 8)) {
                let (lo, hi) = load8(&row[x * 3..]);
                for (c, plane) in patch.chunks_exact_mut(ps * ps).enumerate() {
                    let bits = _mm256_castps_si256(normalized(lo, hi, c, affine));
                    let odd = _mm256_and_si256(_mm256_srli_epi32::<16>(bits), _mm256_set1_epi32(1));
                    let rounded =
                        _mm256_add_epi32(_mm256_add_epi32(bits, _mm256_set1_epi32(0x7FFF)), odd);
                    let wide = _mm256_srli_epi32::<16>(rounded);
                    let narrow = _mm_packus_epi32(
                        _mm256_castsi256_si128(wide),
                        _mm256_extracti128_si256::<1>(wide),
                    );
                    let dst = &mut plane[py * ps + x..][..8];
                    // SAFETY: `dst` holds eight values.
                    unsafe { _mm_storeu_si128(dst.as_mut_ptr().cast(), narrow) };
                }
            }
        }
    }

    /// Bytes `0..16` and `16..24` of `px`: eight interleaved RGB pixels.
    #[target_feature(enable = "avx2")]
    fn load8(px: &[u8]) -> (__m128i, __m128i) {
        let px = &px[..24];
        // SAFETY: `px` holds 24 bytes.
        unsafe {
            (
                _mm_loadu_si128(px.as_ptr().cast()),
                _mm_loadl_epi64(px[16..].as_ptr().cast()),
            )
        }
    }

    /// Channel `c` of the pixels [`load8`] loaded, as `(v - offset) / divisor`.
    #[target_feature(enable = "avx2")]
    fn normalized(lo: __m128i, hi: __m128i, c: usize, (offset, divisor): (f32, f32)) -> __m256 {
        let [lo_mask, hi_mask] = &GATHER[c];
        // SAFETY: each mask holds 16 bytes.
        let (lo_mask, hi_mask) = unsafe {
            (
                _mm_loadu_si128(lo_mask.as_ptr().cast()),
                _mm_loadu_si128(hi_mask.as_ptr().cast()),
            )
        };
        let bytes = _mm_or_si128(_mm_shuffle_epi8(lo, lo_mask), _mm_shuffle_epi8(hi, hi_mask));
        _mm256_div_ps(
            _mm256_sub_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes)),
                _mm256_set1_ps(offset),
            ),
            _mm256_set1_ps(divisor),
        )
    }
}

impl MmFamilyProcessor for QwenVlProcessor {
    fn engine_fields(&self, item: ProcessedItem) -> Result<Vec<EngineField>> {
        crate::engine_fields::grid_patches(item)
    }

    fn decode_image(&self, data: &[u8], limits: &DecodeLimits) -> Result<DecodedMedia> {
        decode_rgb_image(data, limits, self.spec.exif_transpose)
    }

    fn num_media_tokens(&self, media: &MediaMetadata) -> Result<usize> {
        match media {
            MediaMetadata::Image { width, height } => {
                let (th, tw) = smart_resize(
                    *height as usize,
                    *width as usize,
                    self.factor(),
                    self.spec.min_pixels,
                    self.spec.max_pixels,
                )?;
                self.tokens_per_image(&self.grid(th, tw)?)
            }
            _ => Err(MmError::unsupported(
                "qwen_vl: only image token accounting is supported",
            )),
        }
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities::new(true, self.spec.video.is_some(), false)
    }

    /// Images only: a video's layout needs its sampled frames, its fps and a
    /// text encoder, which [`QwenVlProcessor::video_layout`] takes.
    fn layout_from_metadata(
        &self,
        input_ids: &[i32],
        media: &[MediaMetadata],
    ) -> Result<TokenLayout> {
        if media
            .iter()
            .any(|item| !matches!(item, MediaMetadata::Image { .. }))
        {
            return Err(MmError::unsupported("qwen_vl: metadata covers images only"));
        }
        let items = media.iter().map(|item| {
            let expansion = move || Ok(ItemExpansion::Count(self.num_media_tokens(item)?));
            (Modality::Image, expansion)
        });
        self.layout_items(input_ids, items, &NoTextEncoder)
    }

    fn process_item(&self, media: &DecodedMedia) -> Result<ProcessedItem> {
        match media {
            DecodedMedia::Image { rgb, height, width } => self.process_image(rgb, *height, *width),
            DecodedMedia::Video {
                rgb,
                height,
                width,
                frame_indices,
                fps,
            } => self.process_video(rgb, (*height, *width), frame_indices, *fps),
            DecodedMedia::ImageRgba { .. } | DecodedMedia::Audio { .. } => Err(
                MmError::unsupported("qwen_vl: expects an RGB image or video"),
            ),
        }
    }

    fn layout(&self, input_ids: &[i32], items: &[ProcessedItem]) -> Result<TokenLayout> {
        self.layout_with_text(input_ids, items, &NoTextEncoder)
    }

    fn placeholder_modalities(&self, input_ids: &[i32]) -> Result<Vec<Modality>> {
        Ok(input_ids
            .iter()
            .filter_map(|&id| self.placeholder_modality(id))
            .collect())
    }

    /// HF replaces a video placeholder in the prompt text, so text glued to
    /// it can tokenize together with the first timestamp; Rust encodes each
    /// timestamp alone. The two agree when a special token precedes the
    /// placeholder, as `<|vision_start|>` does in Qwen's chat template.
    fn layout_with_text(
        &self,
        input_ids: &[i32],
        items: &[ProcessedItem],
        text: &dyn TextEncoder,
    ) -> Result<TokenLayout> {
        let items = items.iter().map(|item| {
            let expansion = move || {
                Ok(match &item.geometry {
                    Some(Geometry::TimedGrid { grid, timestamps }) => {
                        ItemExpansion::Timed(*grid, Cow::Borrowed(timestamps))
                    }
                    _ => ItemExpansion::Count(item.feature_token_count),
                })
            };
            (item.modality, expansion)
        });
        self.layout_items(input_ids, items, text)
    }

    /// Each feature range is its own M-RoPE item: an image's one range, or one
    /// per temporal patch of a video, which `get_rope_index` splits into
    /// `t = 1` grids (`video_grid_thw[:, 0] = 1`) with the timestamps between
    /// them as text.
    fn positions_with_features(
        &self,
        input_len: usize,
        _offsets: &[(u32, u32)],
        feature_ranges: &[Vec<std::ops::Range<u32>>],
        items: &[ProcessedItem],
    ) -> Result<PositionOutput> {
        if feature_ranges.len() != items.len() {
            return Err(MmError::invalid_input(
                "qwen_vl: feature range and item counts differ",
            ));
        }
        let mut mrope_items = Vec::new();
        for (ranges, item) in feature_ranges.iter().zip(items) {
            let (grid, runs) = match &item.geometry {
                Some(Geometry::Grid(grid)) => (*grid, 1),
                Some(Geometry::TimedGrid { grid, .. }) => ([1, grid[1], grid[2]], grid[0] as usize),
                _ => return Err(MmError::invalid_input("qwen_vl: item is missing its grid")),
            };
            if ranges.len() != runs || ranges.iter().any(|range| range.is_empty()) {
                return Err(MmError::invalid_input(format!(
                    "qwen_vl: an item needs {runs} nonempty feature range(s), got {ranges:?}"
                )));
            }
            for range in ranges {
                mrope_items.push(MropeItem {
                    start: range.start,
                    end: range.end - 1,
                    grid,
                });
            }
        }
        let (positions, delta) = mrope_image_only(input_len, &mrope_items, self.spec.merge_size)?;
        Ok(PositionOutput::MRope { positions, delta })
    }

    fn positions(
        &self,
        input_len: usize,
        offsets: &[(u32, u32)],
        items: &[ProcessedItem],
    ) -> Result<PositionOutput> {
        let ranges: Vec<_> = offsets
            .iter()
            .map(|&(start, end)| std::iter::once(start..end.saturating_add(1)).collect())
            .collect();
        self.positions_with_features(input_len, offsets, &ranges, items)
    }
}

/// The encoder behind a `layout` that has none to give: only a video's
/// expansion needs one.
pub(crate) struct NoTextEncoder;

impl TextEncoder for NoTextEncoder {
    fn encode(&self, _text: &str) -> Result<Vec<i32>> {
        Err(MmError::invalid_input(
            "video layout needs a text encoder (layout_with_text)",
        ))
    }
}

/// HF's `smart_resize`: round to multiples of `factor`, then adjust toward
/// the pixel budget. Clamping thin images can exceed `max_pixels`.
pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize)> {
    if factor == 0 || min_pixels == 0 || min_pixels > max_pixels {
        return Err(MmError::invalid_input(
            "smart_resize: invalid factor or pixel bounds",
        ));
    }
    let (h, w) = (height as f64, width as f64);
    if height == 0 || width == 0 {
        return Err(MmError::invalid_input("empty image"));
    }
    let ratio = h.max(w) / h.min(w);
    if ratio > MAX_RATIO {
        return Err(MmError::invalid_input(error_text(format_args!(
            "absolute aspect ratio must be smaller than {MAX_RATIO}, got {ratio}"
        ))));
    }
    let f = factor as f64;
    // HF multiplies by the integer factor; f64 cannot hold one past 2^53.
    let by_factor = |k: f64| (k as usize).saturating_mul(factor);
    let mut h_bar = by_factor((h / f).round_ties_even());
    let mut w_bar = by_factor((w / f).round_ties_even());
    // Rounded metadata dimensions can have an area larger than usize::MAX.
    let pixels = h_bar as u128 * w_bar as u128;
    if pixels > max_pixels as u128 {
        let beta = (h * w / max_pixels as f64).sqrt();
        h_bar = by_factor((h / beta / f).floor()).max(factor);
        w_bar = by_factor((w / beta / f).floor()).max(factor);
    } else if pixels < min_pixels as u128 {
        let beta = (min_pixels as f64 / (h * w)).sqrt();
        h_bar = by_factor((h * beta / f).ceil());
        w_bar = by_factor((w * beta / f).ceil());
    }
    Ok((h_bar, w_bar))
}

/// Image-only M-RoPE (the image branch of `MRotaryEmbedding.get_rope_index`):
/// text runs sequentially on all three rows, each image spans `(t, h/m, w/m)`
/// index grids, and positions advance by the grid's max past an image.
/// Returns row-major `[3, input_len]` positions and the delta
/// (`max + 1 - input_len`). `items` must be in prompt order.
pub fn mrope_image_only(
    input_len: usize,
    items: &[MropeItem],
    merge_size: usize,
) -> Result<(Vec<i64>, i64)> {
    if merge_size == 0 {
        return Err(MmError::invalid_input("mrope: merge_size must be positive"));
    }
    let len = input_len;
    let mut pos = vec![0i64; 3 * len];
    let fill_text = |st: usize, n: usize, base: i64, pos: &mut [i64]| {
        for k in 0..n {
            let v = base + k as i64;
            pos[st + k] = v;
            pos[len + st + k] = v;
            pos[2 * len + st + k] = v;
        }
    };
    let mut st = 0usize;
    let mut next_pos = 0i64;
    for item in items {
        let (start, end) = (item.start as usize, item.end as usize);
        if start < st || end < start || end >= len {
            return Err(MmError::invalid_input(format!(
                "mrope: item range ({start},{end}) out of order/bounds"
            )));
        }
        fill_text(st, start - st, next_pos, &mut pos);
        next_pos += (start - st) as i64;

        if item.grid[0] != 1
            || !(item.grid[1] as usize).is_multiple_of(merge_size)
            || !(item.grid[2] as usize).is_multiple_of(merge_size)
        {
            return Err(MmError::invalid_input("mrope: invalid image grid"));
        }
        let gh = item.grid[1] as usize / merge_size;
        let gw = item.grid[2] as usize / merge_size;
        if gh * gw != end - start + 1 {
            return Err(MmError::invalid_input(
                "mrope: token span does not match grid",
            ));
        }
        for hi in 0..gh {
            for wi in 0..gw {
                let idx = start + hi * gw + wi;
                pos[idx] = next_pos;
                pos[len + idx] = next_pos + hi as i64;
                pos[2 * len + idx] = next_pos + wi as i64;
            }
        }
        next_pos += gh.max(gw) as i64;
        st = end + 1;
    }
    if st < len {
        fill_text(st, len - st, next_pos, &mut pos);
    }
    let max = pos.iter().copied().max().unwrap_or(-1);
    Ok((pos, max + 1 - len as i64))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_spec() -> QwenVlSpec {
        QwenVlSpec {
            image_token_id: 0,
            patch_size: 14,
            merge_size: 2,
            temporal_patch_size: 2,
            min_pixels: 56 * 56,
            max_pixels: 28 * 28 * 1280,
            image_mean: [0.481_454_66, 0.457_827_5, 0.408_210_73],
            image_std: [0.268_629_54, 0.261_302_6, 0.275_777_1],
            resample: Resampler::AtenU8,
            vision_start_token_id: None,
            vision_end_token_id: None,
            video: None,
            exif_transpose: false,
        }
    }

    pub(super) fn tiny_spec() -> QwenVlSpec {
        QwenVlSpec {
            image_token_id: 1,
            patch_size: 2,
            merge_size: 2,
            temporal_patch_size: 2,
            min_pixels: 4,
            max_pixels: 1 << 30,
            image_mean: [0.0; 3],
            image_std: [1.0; 3],
            resample: Resampler::default(),
            vision_start_token_id: None,
            vision_end_token_id: None,
            video: None,
            exif_transpose: false,
        }
    }

    #[test]
    fn rejects_overflowing_spec_dimensions() {
        for (patch_size, merge_size, temporal_patch_size) in [
            (usize::MAX, 2, 1),         // Resize factor overflows.
            (1, usize::MAX, 1),         // Merge area overflows.
            (1, 1, usize::MAX / 3 + 1), // Flattened patch dimension overflows.
        ] {
            let mut spec = valid_spec();
            spec.patch_size = patch_size;
            spec.merge_size = merge_size;
            spec.temporal_patch_size = temporal_patch_size;

            assert!(matches!(
                QwenVlProcessor::new(spec),
                Err(MmError::InvalidInput { .. })
            ));
        }
    }

    #[test]
    fn rejects_invalid_pixel_bounds() {
        for (min_pixels, max_pixels) in [(0, 1), (2, 1)] {
            let mut spec = valid_spec();
            spec.min_pixels = min_pixels;
            spec.max_pixels = max_pixels;

            assert!(matches!(
                QwenVlProcessor::new(spec),
                Err(MmError::InvalidInput { .. })
            ));
        }
    }

    #[test]
    fn rejects_invalid_image_std() {
        for invalid_std in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            let mut spec = valid_spec();
            spec.image_std[1] = invalid_std;

            assert!(matches!(
                QwenVlProcessor::new(spec),
                Err(MmError::InvalidInput { .. })
            ));
        }
    }

    #[test]
    fn rejects_non_finite_image_mean() {
        for invalid_mean in [f32::NAN, f32::INFINITY] {
            let mut spec = valid_spec();
            spec.image_mean[1] = invalid_mean;

            assert!(matches!(
                QwenVlProcessor::new(spec),
                Err(MmError::InvalidInput { .. })
            ));
        }
    }

    /// The fused and unfused normalize forms are not interchangeable: with
    /// mean = std = 0.5 they disagree on 128 of the 256 u8 inputs, so picking
    /// the wrong one silently costs bit-exactness with the HF processor.
    #[test]
    fn normalize_lut_differs_per_resampler() {
        let pil = normalize_lut(Resampler::Pil, 0.5, 0.5);
        let aten = normalize_lut(Resampler::AtenU8, 0.5, 0.5);
        assert_eq!(pil.iter().zip(aten).filter(|(p, a)| *p != a).count(), 128);
        // Both still span [-1, 1] — this is rounding, not a scale error.
        for lut in [pil, aten] {
            assert_eq!(lut[0], -1.0);
            assert_eq!(lut[255], 1.0);
        }
    }

    #[test]
    fn smart_resize_matches_python_reference() {
        // Values from the Python `smart_resize` (qwen_vl.py) run offline.
        assert_eq!(
            smart_resize(1365, 2048, 28, 3136, 12845056).unwrap(),
            (1372, 2044)
        );
        assert_eq!(
            smart_resize(100, 100, 28, 3136, 12845056).unwrap(),
            (112, 112)
        );
        // Downscale branch: 4000x3000 exceeds 1280*28*28 → floor_by_factor.
        assert_eq!(
            smart_resize(3000, 4000, 28, 3136, 1003520).unwrap(),
            (840, 1148)
        );
        // Upscale branch: tiny image below min_pixels → ceil_by_factor.
        assert_eq!(smart_resize(20, 20, 28, 3136, 12845056).unwrap(), (56, 56));
        // Qwen3.5 factors (patch 16 * merge 2, min 65536, max 16777216).
        assert_eq!(
            smart_resize(1365, 2048, 32, 65536, 16777216).unwrap(),
            (1376, 2048)
        );
        // Banker's rounding tie: 48/32 = 1.5 rounds to 2 (even), not 1.
        assert_eq!(smart_resize(4000, 48, 32, 4, 1 << 30).unwrap(), (4000, 64));
        // Extreme aspect ratio rejected.
        assert!(smart_resize(10000, 10, 28, 3136, 12845056).is_err());
    }

    #[test]
    fn smart_resize_thin_images_match_hf() {
        assert_eq!(smart_resize(10, 2000, 28, 3136, 3136).unwrap(), (28, 812));
        assert_eq!(smart_resize(28, 5600, 28, 3136, 3136).unwrap(), (28, 784));
    }

    /// Patch 1 and merge 2^24 resize a 1x200 image to a 5_368_709_120 x
    /// 33_554_432 grid, whose height does not fit in u32.
    #[cfg(target_pointer_width = "64")]
    #[test]
    fn num_media_tokens_refuses_a_grid_over_u32() {
        let proc = QwenVlProcessor::new(QwenVlSpec {
            patch_size: 1,
            merge_size: 1 << 24,
            min_pixels: 1 << 57,
            max_pixels: 1 << 57,
            ..valid_spec()
        })
        .unwrap();
        let image = MediaMetadata::Image {
            width: 1,
            height: 200,
        };
        let is_overflow = |error: Option<MmError>| {
            matches!(error, Some(MmError::InvalidInput { message, .. })
                if message == "qwen_vl: image patch grid exceeds u32")
        };
        assert!(is_overflow(proc.num_media_tokens(&image).err()));
        assert!(is_overflow(proc.layout_from_metadata(&[0], &[image]).err()));
        let decoded = DecodedMedia::Image {
            rgb: vec![0u8; 200 * 3],
            height: 200,
            width: 1,
        };
        assert!(is_overflow(proc.process_item(&decoded).err()));
    }

    #[test]
    fn smart_resize_downscales_when_the_first_rounding_overflows() {
        assert_eq!(
            smart_resize(usize::MAX, usize::MAX, 2, 4, 4).unwrap(),
            (2, 2)
        );
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn a_resize_factor_past_f64_precision_keeps_one_token() {
        // f64 rounds 134_217_729² down by one and 134_217_729 * 134_217_731 up by one.
        for merge_size in [134_217_729, 134_217_731] {
            let factor = 134_217_729 * merge_size;
            assert_eq!(smart_resize(1, 1, factor, 1, 1).unwrap(), (factor, factor));
            let proc = QwenVlProcessor::new(QwenVlSpec {
                patch_size: 134_217_729,
                merge_size,
                temporal_patch_size: 1,
                min_pixels: 1,
                max_pixels: 1,
                ..valid_spec()
            })
            .unwrap();
            let image = MediaMetadata::Image {
                width: 1,
                height: 1,
            };
            assert_eq!(proc.num_media_tokens(&image).unwrap(), 1);
            let layout = proc.layout_from_metadata(&[0], &[image]).unwrap();
            let expanded =
                crate::token_layout::apply_layout(&[0], &layout, &[1], usize::MAX).unwrap();
            assert_eq!(expanded.input_ids, [0]);
        }
    }

    #[test]
    fn num_media_tokens_handles_large_dimensions() {
        let proc = QwenVlProcessor::new(QwenVlSpec {
            patch_size: 16,
            min_pixels: 65536,
            max_pixels: 16777216,
            ..valid_spec()
        })
        .unwrap();
        // Rounding these dimensions to factor 32 gives an area of 2^64.
        // HF downsizes to 4096x4096, producing 16384 merged image tokens.
        assert_eq!(
            proc.num_media_tokens(&MediaMetadata::Image {
                width: u32::MAX,
                height: u32::MAX,
            })
            .unwrap(),
            16384
        );
    }

    /// The consumer's message layer gates modalities on what a family
    /// declares, so a family gaining video/audio support must not silently
    /// inherit the images-only default.
    #[test]
    fn qwen_declares_images_only() {
        let caps = QwenVlProcessor::new(tiny_spec()).unwrap().capabilities();
        assert!(caps.supports(Modality::Image));
        assert!(!caps.supports(Modality::Video) && !caps.supports(Modality::Audio));
    }

    /// Routers must get the exact expanded token count from header metadata
    /// alone — the §2.3 example: 100×76 → 112×84 → 6×8 grid → 12 tokens.
    #[test]
    fn num_media_tokens_matches_process_item() {
        let proc = QwenVlProcessor::new(valid_spec()).unwrap();
        let counted = proc
            .num_media_tokens(&MediaMetadata::Image {
                width: 100,
                height: 76,
            })
            .unwrap();
        assert_eq!(counted, 12);

        let item = proc
            .process_item(&DecodedMedia::Image {
                rgb: vec![7u8; 76 * 100 * 3],
                height: 76,
                width: 100,
            })
            .unwrap();
        assert_eq!(item.feature_token_count, counted);
        assert_eq!(item.feature.shape, vec![48, 1176]);
    }

    /// One image under `min_pixels`, two inside the bounds and one over
    /// `max_pixels`, with the counts of HF's `smart_resize`.
    #[test]
    fn layout_from_metadata_is_the_video_layout_image_path() {
        let proc = QwenVlProcessor::new(valid_spec()).unwrap();
        let sizes = [(30, 20), (100, 76), (1280, 720), (4000, 3000)];
        let counts = [6, 12, 1196, 1230];
        let ids = [7, 0, 8, 0, 0, 9, 0];
        let metadata = sizes.map(|(width, height)| MediaMetadata::Image { width, height });
        let items = sizes.map(|(width, height)| QwenVlMedia::Image { width, height });
        let expand = |layout: TokenLayout| {
            let expanded =
                crate::token_layout::apply_layout(&ids, &layout, &counts, usize::MAX).unwrap();
            (expanded.input_ids, expanded.offsets)
        };
        let from_metadata = expand(proc.layout_from_metadata(&ids, &metadata).unwrap());
        let from_video_layout = expand(proc.video_layout(&ids, &items, &NoTextEncoder).unwrap());

        let want = [
            vec![7],
            vec![0; 6],
            vec![8],
            vec![0; 1208],
            vec![9],
            vec![0; 1230],
        ]
        .concat();
        assert_eq!(from_metadata.0, want);
        assert_eq!(from_metadata.1, [(1, 6), (8, 19), (20, 1215), (1217, 2446)]);
        assert_eq!(from_metadata, from_video_layout);
    }

    #[test]
    fn process_item_rejects_mismatched_rgb_length() {
        let proc = QwenVlProcessor::new(valid_spec()).unwrap();
        // 112x84 needs no resize, so a short buffer would reach patchify.
        for len in [112 * 84 * 3 - 1, 112 * 84 * 3 + 3] {
            assert!(matches!(
                proc.process_item(&DecodedMedia::Image {
                    rgb: vec![7u8; len],
                    height: 112,
                    width: 84,
                }),
                Err(MmError::InvalidInput { .. })
            ));
        }
    }

    #[test]
    fn process_item_refuses_rgba() {
        let proc = QwenVlProcessor::new(valid_spec()).unwrap();
        assert!(matches!(
            proc.process_item(&DecodedMedia::ImageRgba {
                rgba: vec![7u8; 112 * 84 * 4],
                height: 112,
                width: 84,
            }),
            Err(MmError::Unsupported { .. })
        ));
    }

    #[test]
    fn positions_reject_unpaired_items() {
        let proc = QwenVlProcessor::new(valid_spec()).unwrap();
        let item = proc
            .process_item(&DecodedMedia::Image {
                rgb: vec![7u8; 76 * 100 * 3],
                height: 76,
                width: 100,
            })
            .unwrap();
        assert!(matches!(
            proc.positions(16, &[], &[item]),
            Err(MmError::InvalidInput { .. })
        ));
    }

    #[test]
    fn patchify_layout_matches_hf_order() {
        // 4x8 image, ps=2, m=2, tps=2 → gh=2, gw=4, dim=3*2*2*2=24.
        // Pixel value encodes its (y, x): v = y*16 + x*2 (fits u8).
        let (h, w) = (4usize, 8usize);
        let mut rgb = vec![0u8; h * w * 3];
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    rgb[(y * w + x) * 3 + c] = (y * 16 + x * 2 + c) as u8;
                }
            }
        }
        let proc = QwenVlProcessor::new(tiny_spec()).unwrap();
        let pv = patchify(&[&rgb, &rgb], (h, w), (2, 2, 2), &proc.lut.tables).unwrap();
        let dim = 24; // 3 * tps * ps * ps
        assert_eq!(pv.len(), 2 * 4 * dim);

        // Patch order (gh/m=1, gw/m=2, m, m): patch 0 = block(0,0) offset (0,0),
        // patch 1 = (0,0)+(0,1) → x0=2, patch 2 = (0,0)+(1,0) → y0=2,
        // patch 4 = block(0,1) → x0=4.
        let lut = |y: usize, x: usize, c: usize| ((y * 16 + x * 2 + c) as f32) / 255.0;
        // patch 1, channel 0, t=0, (py=0, px=0) → pixel (0, 2).
        assert_eq!(pv[dim], lut(0, 2, 0));
        // patch 2, channel 0, t=0, (0,0) → pixel (2, 0).
        assert_eq!(pv[2 * dim], lut(2, 0, 0));
        // patch 4, channel 0 → pixel (0, 4).
        assert_eq!(pv[4 * dim], lut(0, 4, 0));
        // Temporal duplicate: t=1 block equals t=0 block.
        let ps2 = 4; // ps*ps
        assert_eq!(pv[dim + ps2], pv[dim]);
        // Channel 1 block of patch 0 → same pixel, c=1.
        assert_eq!(pv[2 * ps2], lut(0, 0, 1)); // c stride = tps*ps*ps = 8
    }

    /// The AVX2 formula writes the values the table writes, for a patch width
    /// that is a multiple of 8 and one that is not.
    #[test]
    fn patchify_formula_matches_table() {
        let norm = Normalize::new(Resampler::AtenU8, &[0.5; 3], &[0.5; 3]);
        #[cfg(target_arch = "x86_64")]
        assert_eq!(
            norm.affine.is_some(),
            std::arch::is_x86_feature_detected!("avx2")
        );
        let pil = Normalize::new(Resampler::Pil, &[0.5; 3], &[0.5; 3]);
        assert!(pil.affine.is_none());
        let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        for ps in [14, 16] {
            let (h, w) = (2 * ps, 4 * ps);
            let rgb: Vec<u8> = (0..h * w * 3).map(|i| (i * 7) as u8).collect();
            let formula = norm.patchify(&[&rgb], (h, w), (ps, 2, 1)).unwrap();
            let table = patchify(&[&rgb], (h, w), (ps, 2, 1), &norm.tables).unwrap();
            assert_eq!(bits(formula), bits(table));
        }
    }

    #[test]
    fn mrope_image_only_matches_reference() {
        // 3 text tokens, image of grid [1, 4, 6] (m=2 → 2x3 = 6 tokens), 2 text.
        // input: [T T T I I I I I I T T], len 11.
        let items = [MropeItem {
            start: 3,
            end: 8,
            grid: [1, 4, 6],
        }];
        let (pos, delta) = mrope_image_only(11, &items, 2).unwrap();
        let len = 11;
        // Text prefix 0..3: all rows 0,1,2.
        for k in 0..3 {
            assert_eq!(
                (pos[k], pos[len + k], pos[2 * len + k]),
                (k as i64, k as i64, k as i64)
            );
        }
        // Image tokens: t=0, h in 0..2, w in 0..3, +3 offset.
        assert_eq!((pos[3], pos[len + 3], pos[2 * len + 3]), (3, 3, 3));
        assert_eq!((pos[4], pos[len + 4], pos[2 * len + 4]), (3, 3, 4));
        assert_eq!((pos[6], pos[len + 6], pos[2 * len + 6]), (3, 4, 3));
        // Text tail resumes at 3 + max(1,2,3) = 6.
        assert_eq!((pos[9], pos[len + 9], pos[2 * len + 9]), (6, 6, 6));
        assert_eq!((pos[10], pos[len + 10], pos[2 * len + 10]), (7, 7, 7));
        // delta = max + 1 - len = 7 + 1 - 11.
        assert_eq!(delta, -3);
    }

    #[test]
    fn mrope_rejects_invalid_geometry() {
        for (start, end, grid, merge) in [
            (2, 1, [1, 2, 2], 2),
            (0, 0, [1, 2, 2], 0),
            (0, 0, [1, 3, 2], 2),
            (0, 1, [2, 2, 2], 2),
        ] {
            assert!(mrope_image_only(3, &[MropeItem { start, end, grid }], merge).is_err());
        }
    }

    #[test]
    fn bf16_rounds_to_nearest_even() {
        for (f32_bits, expected) in [
            (0x3F80_8000, 0x3F80),
            (0x3F81_8000, 0x3F82),
            (0x3F80_8001, 0x3F81),
            (0x3F80_7FFF, 0x3F80),
            (0xBF80_8000, 0xBF80),
            (0xBF81_8000, 0xBF82),
            (0x0000_0000, 0x0000),
            (0x8000_0000, 0x8000),
            (0x3EAA_AAAB, 0x3EAB),
            (0x7F7F_FFFF, 0x7F80),
        ] {
            assert_eq!(
                bf16_bits(f32::from_bits(f32_bits)),
                expected,
                "{f32_bits:#x}"
            );
        }
    }
}
