// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The model-family seam: the interface a family implements and the data
//! carriers it exchanges with the engine's driver.
//!
//! Design rule: **families produce data, the driver owns control flow.** A
//! family never sees the thread pool or failure protocol — it
//! turns decoded media into named tensors and describes its prompt geometry
//! as a [`TokenLayout`], which the driver applies mechanically
//! ([`crate::token_layout::apply_layout`]).
//!
//! The carriers are `#[non_exhaustive]` so new families, modalities, and
//! position schemes are semver-minor additions; README §5 has the growth
//! plan.

/// Typed tensor payload. Grows a variant per dtype actually produced by a
/// family — not speculatively.
#[non_exhaustive]
pub enum TensorData {
    F32(Vec<f32>),
    I64(Vec<i64>),
    /// bfloat16 bit patterns.
    Bf16(Vec<u16>),
}

pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: TensorData,
}

/// A `Vec` of a few values, such as a tensor's shape. `vec!` and `collect`
/// abort when the heap cannot hold them.
pub(crate) fn try_vec<T>(
    values: impl IntoIterator<Item = T, IntoIter: ExactSizeIterator>,
) -> crate::Result<Vec<T>> {
    let values = values.into_iter();
    let mut out = Vec::new();
    out.try_reserve_exact(values.len())
        .map_err(|_| crate::MmError::allocation_failed(METADATA_FAILED))?;
    out.extend(values);
    Ok(out)
}

/// [`try_vec`] of values that can fail.
pub(crate) fn try_collect<T>(
    values: impl Iterator<Item = crate::Result<T>>,
) -> crate::Result<Vec<T>> {
    let mut out = Vec::new();
    for value in values {
        let value = value?;
        // Grows as `collect` does: a full reservation up front leaves the values less heap.
        out.try_reserve(1)
            .map_err(|_| crate::MmError::allocation_failed(METADATA_FAILED))?;
        out.push(value);
    }
    Ok(out)
}

/// The name of an auxiliary tensor.
pub(crate) fn try_name(name: &str) -> crate::Result<String> {
    let mut out = String::new();
    out.try_reserve_exact(name.len())
        .map_err(|_| crate::MmError::allocation_failed(METADATA_FAILED))?;
    out.push_str(name);
    Ok(out)
}

/// The auxiliary tensor of an int vector.
pub(crate) fn int_tensor(
    name: &str,
    values: impl IntoIterator<Item = i64, IntoIter: ExactSizeIterator>,
) -> crate::Result<(String, Tensor)> {
    let values = try_vec(values)?;
    let tensor = Tensor {
        shape: try_vec([values.len()])?,
        data: TensorData::I64(values),
    };
    Ok((try_name(name)?, tensor))
}

/// The auxiliary tensor of a `[t, h, w]` patch grid.
pub(crate) fn grid_tensor(name: &str, grid: [u32; 3]) -> crate::Result<(String, Tensor)> {
    int_tensor(name, grid.map(i64::from))
}

const METADATA_FAILED: &str = "item metadata: allocation failed";

/// Named auxiliary tensors that reach the model runner as kwargs — e.g.
/// qwen's `image_grid_thw`.
pub type NamedTensors = Vec<(String, Tensor)>;

/// A media modality understood by processor capability and metadata APIs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Modality {
    Image,
    Video,
    Audio,
}

/// One decoded media item handed to [`MmFamilyProcessor::process_item`].
/// Grows a variant per modality as families that need it are ported.
#[non_exhaustive]
pub enum DecodedMedia {
    /// Owned, interleaved f32 PCM, in frame/channel order. `samples.len()`
    /// must be divisible by `channels`; sample count metadata counts frames,
    /// not scalar channel samples. No resampling or channel mixing is implied.
    Audio {
        samples: Vec<f32>,
        sample_rate: u32,
        channels: u16,
    },
    /// HWC u8 RGB.
    Image {
        rgb: Vec<u8>,
        height: usize,
        width: usize,
    },
    /// HWC u8 RGBA, straight alpha, for families that composite transparency
    /// themselves.
    ImageRgba {
        rgba: Vec<u8>,
        height: usize,
        width: usize,
    },
    /// Sampled frames, each HWC u8 RGB of one size, concatenated in sample
    /// order. `frame_indices` (each frame's index in the source video, one
    /// per frame) and `fps` (the source frame rate) are HF's
    /// `video_metadata.frames_indices` and `.fps`, from which a family
    /// derives frame timestamps.
    Video {
        rgb: Vec<u8>,
        height: usize,
        width: usize,
        frame_indices: Vec<u64>,
        fps: f64,
    },
}

impl DecodedMedia {
    pub fn modality(&self) -> Modality {
        match self {
            Self::Image { .. } | Self::ImageRgba { .. } => Modality::Image,
            Self::Video { .. } => Modality::Video,
            Self::Audio { .. } => Modality::Audio,
        }
    }
}

/// Lightweight media metadata for pixel-free token accounting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MediaMetadata {
    Image {
        width: u32,
        height: u32,
    },
    Video {
        width: u32,
        height: u32,
        num_frames: u32,
    },
    Audio {
        /// Source sample frames, before resampling, truncation or padding.
        num_samples: u64,
        sample_rate: u32,
    },
}

/// A request item without its pixels. `frame_indices` and `fps` are as in
/// [`DecodedMedia::Video`]; other modalities leave them empty and 0.
#[derive(Clone, Copy, Debug)]
pub struct ItemMetadata<'a> {
    pub modality: Modality,
    pub width: u32,
    pub height: u32,
    pub frame_indices: &'a [u64],
    pub fps: f64,
}

/// Family-internal geometry of one processed item, consumed by
/// [`MmFamilyProcessor::layout`] / [`MmFamilyProcessor::positions`]. Grows a
/// variant per family style; the driver never interprets it.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum Geometry {
    /// `[t, h, w]` patch grid (`t` = 1 for still images).
    Grid([u32; 3]),
    /// The source `width` and `height` before any resize, for expansions
    /// that print the source size.
    SourceSize { width: u32, height: u32 },
    /// A video's `[t, h, w]` patch grid and the timestamp, in seconds, of
    /// each of its `t` temporal patches.
    TimedGrid {
        grid: [u32; 3],
        timestamps: Vec<f64>,
    },
    /// A video whose prompt labels each group of frames: the placeholder
    /// count of each group as the prompt holds it, and the timestamp, in
    /// seconds, of each frame. With token pruning, the engine moves the
    /// counts between groups after it prunes the features.
    FrameGroups {
        tokens: Vec<u32>,
        timestamps: Vec<f64>,
    },
}

/// One processed media item and the metadata needed for prompt preparation.
pub struct ProcessedItem {
    pub modality: Modality,
    /// Number of model feature tokens this item contributes.
    pub feature_token_count: usize,

    pub feature: Tensor,
    pub aux: NamedTensors,

    pub geometry: Option<Geometry>,
}

/// One part of a media item's expansion. The two variants tell the engine
/// which positions receive feature embeddings, so it never has to recognize
/// special ids itself.
#[non_exhaustive]
pub enum ExpansionPart {
    /// `n` copies of the placeholder `id`. These are the positions the
    /// engine fills with the item's feature embeddings (for a Qwen image:
    /// `<|image_pad|>` repeated once per feature token).
    Feature { id: i32, n: usize },
    /// Fixed ids inserted as-is; the model reads them as normal text.
    /// Examples: `<|vision_start|>` / `<|vision_end|>` markers, video
    /// timestamps, tile separators.
    Literal(Vec<i32>),
    /// Fixed ids inserted as-is, at positions that take the item's embeddings:
    /// the model embeds this text itself, with the item's features. They are
    /// not feature tokens. Example: the frame labels and markers of a Nemotron
    /// VL video that vLLM prunes with EVS.
    Embedded(Vec<i32>),
}

/// One span of the expanded prompt.
pub enum Segment {
    /// Copy this range of the original ids unchanged.
    Text(std::ops::Range<usize>),
    /// Replace the original tokens at `src` (the item's placeholder) with
    /// `expansion`. An image is a single `Feature` part; a video can mix
    /// both kinds, e.g. `[<vision_start>, timestamp, feature × N,
    /// <vision_end>]`.
    Media {
        item: usize,
        src: std::ops::Range<usize>,
        expansion: Vec<ExpansionPart>,
    },
}

/// Prompt geometry as data: the family describes the expansion,
/// [`crate::token_layout::apply_layout`] derives final input ids and
/// per-item offsets and feature ranges from it.
pub struct TokenLayout {
    pub segments: Vec<Segment>,
}

/// Modalities a family accepts, and whether it makes the model's input tensors.
#[derive(Clone, Copy, Debug)]
pub struct Capabilities {
    image: bool,
    video: bool,
    audio: bool,
    tensors: bool,
}

impl Capabilities {
    pub const fn new(image: bool, video: bool, audio: bool) -> Self {
        Self {
            image,
            video,
            audio,
            tensors: true,
        }
    }

    pub const fn counts_only(self) -> Self {
        Self {
            tensors: false,
            ..self
        }
    }

    /// True when [`MmFamilyProcessor::process_items`] makes the model's input
    /// tensors (resized, normalized and patchified pixels, or audio features).
    /// False: token counts and layout only, and `process_items` returns
    /// `Unsupported` for any media item.
    pub const fn tensors(&self) -> bool {
        self.tensors
    }

    pub const fn supports(&self, modality: Modality) -> bool {
        match modality {
            Modality::Image => self.image,
            Modality::Video => self.video,
            Modality::Audio => self.audio,
        }
    }
}

impl Default for Capabilities {
    fn default() -> Self {
        Self::new(true, false, false)
    }
}

/// Position scheme of the expanded prompt.
#[non_exhaustive]
pub enum PositionOutput {
    /// Plain sequential positions — the consumer needs nothing extra.
    Rope1D,
    /// M-RoPE: flattened row-major `[3, input_len]` positions + the position
    /// delta (`max + 1 - input_len`).
    MRope { positions: Vec<i64>, delta: i64 },
}

/// Token ids for literal text, without special tokens added: text a layout
/// inserts, such as video timestamps, or the spans of a rewritten prompt. A
/// control token in the text, such as `<|media_begin|>`, encodes to its id.
/// The host supplies its tokenizer; a family never tokenizes on its own.
pub trait TextEncoder {
    fn encode(&self, text: &str) -> crate::Result<Vec<i32>>;

    /// The text of `ids`, special tokens kept. Only a family that rewrites the
    /// prompt text ([`MmFamilyProcessor::rewrite_prompt`]) and a GLM video layout
    /// for an engine that tokenizes the prompt again call it.
    fn decode(&self, ids: &[i32]) -> crate::Result<String> {
        let _ = ids;
        Err(crate::MmError::unsupported(
            "this text encoder cannot decode",
        ))
    }
}

/// PIL's `convert("RGB")`, after `ImageOps.exif_transpose` when `exif_transpose`.
pub(crate) fn decode_rgb_image(
    data: &[u8],
    limits: &crate::image::decode::DecodeLimits,
    exif_transpose: bool,
) -> crate::Result<DecodedMedia> {
    use crate::image::decode::{decode_rgb, decode_rgb_exif_transposed};
    let (rgb, height, width) = if exif_transpose {
        decode_rgb_exif_transposed(data, limits)?
    } else {
        decode_rgb(data, limits)?
    };
    Ok(DecodedMedia::Image { rgb, height, width })
}

/// The per-model-family hooks: implement in `src/models/<model>.rs` and add a
/// `family` arm to [`crate::registry::ProcessorSpec`]. All parameters come
/// from the runtime spec; nothing is hardcoded per model.
pub trait MmFamilyProcessor: Send + Sync {
    /// Modalities this family accepts. Default: images only.
    fn capabilities(&self) -> Capabilities {
        Capabilities::default()
    }

    /// Decode encoded image bytes using the family's loading policy. The
    /// default matches PIL's `convert("RGB")`; a family may apply EXIF and
    /// alpha compositing. Limits are checked before pixel decoding.
    fn decode_image(
        &self,
        data: &[u8],
        limits: &crate::image::decode::DecodeLimits,
    ) -> crate::Result<DecodedMedia> {
        decode_rgb_image(data, limits, false)
    }

    /// Tokens one media item will occupy in the expanded prompt, from
    /// lightweight metadata alone — no pixel or feature-extraction work (HF's
    /// `_get_num_multimodal_tokens`). Lets routers account prompt length after
    /// probing only the modality-specific header. Literal ids of the
    /// expansion count; the positions that take embeddings are the `Feature`
    /// parts of the layout and [`ProcessedItem::feature_token_count`]. A family
    /// that sizes media against the whole request returns `Unsupported`; there
    /// [`Self::layout_from_metadata`] is the exact call.
    fn num_media_tokens(&self, media: &MediaMetadata) -> crate::Result<usize>;

    /// Describe a prompt expansion from metadata alone, without constructing
    /// tensors. Planning-only families can implement this independently of
    /// `process_item`; families requiring decoded data keep the default error.
    /// Counts passed to `apply_layout` must match the expansion's feature spans
    /// (including model-generated boundary/separator embeddings when applicable).
    fn layout_from_metadata(
        &self,
        input_ids: &[i32],
        media: &[MediaMetadata],
    ) -> crate::Result<TokenLayout> {
        let _ = (input_ids, media);
        Err(crate::MmError::unsupported(
            "this family does not support metadata-only prompt layout",
        ))
    }

    /// [`Self::layout_from_metadata`] for families whose expansion contains
    /// text, such as an image's size, which `text` encodes. Hosts call this one.
    fn layout_from_metadata_with_text(
        &self,
        input_ids: &[i32],
        media: &[MediaMetadata],
        text: &dyn TextEncoder,
    ) -> crate::Result<TokenLayout> {
        let _ = text;
        self.layout_from_metadata(input_ids, media)
    }

    /// Preprocess one decoded media item — the model's HF processor
    /// equivalent (resize/tile/normalize/patchify) — into tensors plus the
    /// geometry `layout`/`positions` will need.
    fn process_item(&self, media: &DecodedMedia) -> crate::Result<ProcessedItem>;

    /// The prompt ids to expand, when the family's processor rewrites the prompt
    /// text before it splices media; `None` keeps `input_ids`. `modalities` are
    /// the request's items. A host calls this or [`Self::rewrite_prompt_with_media`]
    /// first and passes the result to every later call.
    fn rewrite_prompt(
        &self,
        input_ids: &[i32],
        modalities: &[Modality],
        text: &dyn TextEncoder,
    ) -> crate::Result<Option<Vec<i32>>> {
        let _ = (input_ids, modalities, text);
        Ok(None)
    }

    /// [`Self::rewrite_prompt`] from each item's metadata, for a family whose
    /// rewrite reads each item's size or sampled frames.
    fn rewrite_prompt_with_media(
        &self,
        input_ids: &[i32],
        media: &[ItemMetadata<'_>],
        text: &dyn TextEncoder,
    ) -> crate::Result<Option<Vec<i32>>> {
        let modalities: Vec<Modality> = media.iter().map(|item| item.modality).collect();
        self.rewrite_prompt(input_ids, &modalities, text)
    }

    /// Preprocess every media item of one request, in prompt order, given the
    /// unexpanded prompt. A family whose geometry depends on the whole request
    /// (the prompt length, the other items) overrides this and refuses
    /// `process_item`, so a driver serves every family through this method.
    fn process_items(
        &self,
        input_ids: &[i32],
        media: &[DecodedMedia],
    ) -> crate::Result<Vec<ProcessedItem>> {
        let _ = input_ids;
        try_collect(media.iter().map(|item| self.process_item(item)))
    }

    /// The engine fields of one processed item, as [`Self::process_items`]
    /// returns it: its inputs, named as the model reads them. They depend on
    /// this item alone, so a host may bind and cache each item apart. A family
    /// binds each modality that has a [`crate::registry::ProcessorSpec::entry`];
    /// the default binds none.
    fn engine_fields(
        &self,
        item: ProcessedItem,
    ) -> crate::Result<Vec<crate::engine_fields::EngineField>> {
        let _ = item;
        Err(crate::MmError::unsupported(
            "this family binds no engine fields",
        ))
    }

    /// Describe how the prompt expands around the processed items (in prompt
    /// order). Sees the full prompt and all items, so structured schemes
    /// (tile markers, separators) are expressible.
    fn layout(&self, input_ids: &[i32], items: &[ProcessedItem]) -> crate::Result<TokenLayout>;

    /// The modality of each media placeholder in `input_ids`, in prompt order:
    /// the order [`Self::layout`] takes items in when a prompt mixes
    /// modalities. Families that take only images need not implement it.
    fn placeholder_modalities(&self, input_ids: &[i32]) -> crate::Result<Vec<Modality>> {
        let _ = input_ids;
        Err(crate::MmError::unsupported(
            "this family does not take mixed-modality prompts",
        ))
    }

    /// [`Self::layout`] for families whose expansion contains text, such as
    /// a video's timestamps, which `text` encodes. Hosts call this one.
    fn layout_with_text(
        &self,
        input_ids: &[i32],
        items: &[ProcessedItem],
        text: &dyn TextEncoder,
    ) -> crate::Result<TokenLayout> {
        let _ = text;
        self.layout(input_ids, items)
    }

    /// [`Self::positions`] given each item's feature ranges as well
    /// ([`crate::token_layout::ExpandedPrompt::feature_ranges`]), for schemes
    /// that place features apart from literals, such as a video's frames
    /// between timestamps. Hosts call this one.
    fn positions_with_features(
        &self,
        input_len: usize,
        offsets: &[(u32, u32)],
        feature_ranges: &[Vec<std::ops::Range<u32>>],
        items: &[ProcessedItem],
    ) -> crate::Result<PositionOutput> {
        let _ = feature_ranges;
        self.positions(input_len, offsets, items)
    }

    /// Positions for the expanded prompt. Families without a custom scheme
    /// keep the default.
    fn positions(
        &self,
        input_len: usize,
        offsets: &[(u32, u32)],
        items: &[ProcessedItem],
    ) -> crate::Result<PositionOutput> {
        let _ = (input_len, offsets, items);
        Ok(PositionOutput::Rope1D)
    }
}
