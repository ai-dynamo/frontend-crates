// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Composite code adapted from sgl-project/sglang PR
// #34188 (`rust/sglang-mm/src/kimi_k3/mod.rs` at bd09a3d36c, Apache-2.0), by Kan Wu.

//! Kimi-K3 and K3.1 (MoonViT) images, as the checkpoint's
//! `kimi_k3_vision_processing.py` and `media_utils.py` give them on Pillow
//! 12.3, the path SGLang runs on CPU: PIL decode in the native mode, NaViT
//! sizing, PIL bicubic resize (RGBA premultiplied, as Pillow does), the
//! chessboard composite after the resize, zero pad, numpy's f64-through
//! normalize, and patchify to `(n_patches, 3, ps, ps)`.
//!
//! Every stage after the decode is bit-exact. The decode is bit-exact for
//! JPEG and WebP, where both sides run libjpeg-turbo and libwebp. PNG, BMP and
//! GIF decode with Rust crates that are second implementations of what Pillow
//! links:
//! the forms known to differ are `Unsupported`, and a form that is not known
//! would decode with other pixels and no error. See README section 7.
//!
//! The expansion prints each image's source size as text
//! (`<|media_begin|>image {w}x{h}<|media_content|>`, the pad run,
//! `<|media_end|>`), which the host's [`TextEncoder`] encodes on each layout
//! call.

use std::borrow::Cow;

use crate::buffers::zeroed;
use crate::engine_fields::EngineField;
use crate::image::decode::{DecodeLimits, decode_native_image};
use crate::image::resize::{self, Filter, Resample};
use crate::models::moonvit::Navit;
use crate::processor::{
    DecodedMedia, ExpansionPart, Geometry, MediaMetadata, MmFamilyProcessor, ProcessedItem,
    TextEncoder, TokenLayout,
};
use crate::{MmError, Result, buffers, execution, token_layout};

pub use crate::models::moonvit::NavitPlan;

/// The only `transparent_bg_config.pattern` the pipeline mirrors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BgPattern {
    Chessboard,
}

/// The only `transparent_bg_fill_stage` the pipeline mirrors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FillStage {
    AfterResize,
}

/// `media_utils.TransparentBgConfig`.
#[derive(Clone, Copy, Debug, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct TransparentBgConfig {
    pub pattern: BgPattern,
    pub chessboard_square_size: usize,
    pub chessboard_square_on_top_left: bool,
    pub chessboard_white_value: u8,
    pub chessboard_gray_value: u8,
}

impl TransparentBgConfig {
    /// Whether chessboard cell `row + column` (in squares) is gray.
    fn gray(&self, cell: usize) -> bool {
        cell % 2 == usize::from(self.chessboard_square_on_top_left)
    }
}

/// The text encoder of the layout calls that take none.
struct NoText;

impl TextEncoder for NoText {
    fn encode(&self, _text: &str) -> Result<Vec<i32>> {
        Err(needs_text())
    }
}

fn needs_text() -> MmError {
    MmError::unsupported(
        "kimi_k3: the prompt expansion prints the image size and needs the tokenizer; \
         call layout_with_text or layout_from_metadata_with_text",
    )
}

/// The `media_proc_cfg` image knobs, plus the pad token id.
#[derive(Clone, Debug, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct KimiK3Spec {
    pub image_token_id: i32,
    pub patch_size: u32,
    pub merge_kernel_size: u32,
    pub in_patch_limit: u64,
    pub patch_limit_on_one_side: u32,
    pub image_mean: [f64; 3],
    pub image_std: [f64; 3],
    pub transparent_bg_config: TransparentBgConfig,
    /// Required: the checkpoint composites before the resize when it is absent.
    pub transparent_bg_fill_stage: FillStage,
    /// Must be null: a fixed token count is not mirrored.
    #[serde(default)]
    pub fixed_output_tokens: Option<u64>,
    /// Apply the EXIF orientation before the alpha composite.
    #[serde(default)]
    pub exif_transpose: bool,
}

impl KimiK3Spec {
    pub(crate) fn validate(&self) -> Result<()> {
        self.navit().map(drop)
    }

    fn navit(&self) -> Result<Navit> {
        if self.fixed_output_tokens.is_some() {
            return Err(MmError::unsupported(
                "kimi_k3 spec: fixed_output_tokens is not mirrored",
            ));
        }
        let navit = Navit::new(
            "kimi_k3",
            self.patch_size,
            self.merge_kernel_size,
            self.in_patch_limit,
            self.patch_limit_on_one_side,
            self.image_mean,
            self.image_std,
        )?;
        if self.transparent_bg_config.chessboard_square_size == 0 {
            return Err(MmError::invalid_input(
                "kimi_k3 spec: chessboard square size must be positive",
            ));
        }
        Ok(navit)
    }
}

/// [`composite`]'s blend of each `(background, alpha, channel)` byte triple,
/// the gray background first.
struct Blend(Vec<[u8; 256]>);

impl Blend {
    fn new(bg: &TransparentBgConfig) -> Result<Self> {
        let mut table = Vec::new();
        table
            .try_reserve_exact(2 * 256)
            .map_err(|_| MmError::limit_exceeded("kimi_k3: blend table allocation failed"))?;
        for back in [bg.chessboard_gray_value, bg.chessboard_white_value] {
            let back = f32::from(back);
            table.extend((0..256).map(|a| {
                let alpha = a as f32 / 255.0;
                core::array::from_fn(|c| (alpha * c as f32 + (1.0 - alpha) * back) as u8)
            }));
        }
        Ok(Self(table))
    }
}

/// `fill_transparent_bg_with` on HWC RGBA: an f32 blend truncated to u8.
fn composite(
    rgba: &[u8],
    h: usize,
    w: usize,
    bg: TransparentBgConfig,
    blend: &Blend,
) -> Result<Vec<u8>> {
    let mut out = buffers::try_dirty(h * w * 3)
        .map_err(|_| MmError::limit_exceeded("kimi_k3: composite allocation failed"))?;
    let s = bg.chessboard_square_size;
    // A square wider than the image covers the row; min keeps 4 * s from wrapping.
    let run = s.min(w);
    execution::for_chunks_mut(&mut out, w * 3, |y, row| {
        let src = &rgba[y * w * 4..(y + 1) * w * 4];
        for (x, (square, src)) in row.chunks_mut(3 * run).zip(src.chunks(4 * run)).enumerate() {
            let back = usize::from(!bg.gray(y / s + x)) * 256;
            let table = &blend.0[back..back + 256];
            for (o, p) in square.chunks_exact_mut(3).zip(src.chunks_exact(4)) {
                let t = &table[usize::from(p[3])];
                o[0] = t[usize::from(p[0])];
                o[1] = t[usize::from(p[1])];
                o[2] = t[usize::from(p[2])];
            }
        }
    });
    Ok(out)
}

pub struct KimiK3Processor {
    spec: KimiK3Spec,
    navit: Navit,
    blend: Blend,
}

impl KimiK3Processor {
    pub fn new(spec: KimiK3Spec) -> Result<Self> {
        let navit = spec.navit()?;
        let blend = Blend::new(&spec.transparent_bg_config)?;
        Ok(Self { spec, navit, blend })
    }

    /// `navit_resize_image` from the source size alone.
    pub fn plan(&self, width: u32, height: u32) -> Result<NavitPlan> {
        self.navit.plan(width, height)
    }

    /// An image's feature tokens, source width and height.
    fn image(&self, media: &MediaMetadata) -> Result<(usize, u32, u32)> {
        let MediaMetadata::Image { width, height } = *media else {
            return Err(MmError::unsupported("kimi_k3 supports only images"));
        };
        Ok((self.plan(width, height)?.num_tokens, width, height))
    }

    /// `items` hold each image's feature tokens, source width and height.
    /// `text` encodes each whole header: a token of the tokenizer can span the
    /// size text, but not a control token.
    fn expand(
        &self,
        input_ids: &[i32],
        items: &[(usize, u32, u32)],
        text: &dyn TextEncoder,
    ) -> Result<TokenLayout> {
        let image = self.spec.image_token_id;
        let mut markers = None;
        token_layout::layout_by_placeholder_with(input_ids, image, items.len(), |item| {
            let (begin, content, end) = match markers {
                Some(found) => found,
                None => *markers.insert((
                    control_id(text, "<|media_begin|>")?,
                    control_id(text, "<|media_content|>")?,
                    control_id(text, "<|media_end|>")?,
                )),
            };
            let (n, width, height) = items[item];
            let header = format!("<|media_begin|>image {width}x{height}<|media_content|>");
            let ids = text.encode(&header)?;
            if ids.first() != Some(&begin) || ids.last() != Some(&content) {
                return Err(MmError::invalid_input(format!(
                    "kimi_k3: the TextEncoder joins a control token of `{header}` with other text"
                )));
            }
            Ok(vec![
                ExpansionPart::Literal(ids),
                ExpansionPart::Feature { id: image, n },
                ExpansionPart::Literal(vec![end]),
            ])
        })
    }
}

/// The id of a control token. An encoder that reads control tokens as plain
/// text gives other ids and no error.
fn control_id(text: &dyn TextEncoder, token: &str) -> Result<i32> {
    match text.encode(token)?.as_slice() {
        [id] => Ok(*id),
        ids => Err(MmError::invalid_input(format!(
            "kimi_k3: the TextEncoder encodes `{token}` to {} ids, not one",
            ids.len()
        ))),
    }
}

impl MmFamilyProcessor for KimiK3Processor {
    fn engine_fields(&self, item: ProcessedItem) -> Result<Vec<EngineField>> {
        super::moonvit::engine_fields(item, "image_grid_thw")
    }

    fn decode_image(&self, data: &[u8], limits: &DecodeLimits) -> Result<DecodedMedia> {
        let image = decode_native_image(data, limits, self.spec.exif_transpose)?;
        let (height, width) = (image.height, image.width);
        if !image.exact_resize {
            let plan = self.plan(self.navit.side(width)?, self.navit.side(height)?)?;
            if (plan.new_width, plan.new_height) != (width as u64, height as u64) {
                return Err(MmError::unsupported(
                    "kimi_k3: a palette, 1-bit, L with tRNS, 16-bit gray or CMYK source that \
                     needs a resize is not mirrored",
                ));
            }
        }
        Ok(if image.alpha {
            DecodedMedia::ImageRgba {
                rgba: image.pixels,
                height,
                width,
            }
        } else {
            DecodedMedia::Image {
                rgb: image.pixels,
                height,
                width,
            }
        })
    }

    /// The span includes the size header, which only
    /// `layout_from_metadata_with_text` can encode.
    fn num_media_tokens(&self, media: &MediaMetadata) -> Result<usize> {
        self.image(media)?;
        Err(needs_text())
    }

    fn layout_from_metadata(
        &self,
        input_ids: &[i32],
        media: &[MediaMetadata],
    ) -> Result<TokenLayout> {
        self.layout_from_metadata_with_text(input_ids, media, &NoText)
    }

    fn layout_from_metadata_with_text(
        &self,
        input_ids: &[i32],
        media: &[MediaMetadata],
        text: &dyn TextEncoder,
    ) -> Result<TokenLayout> {
        let items = media
            .iter()
            .map(|item| self.image(item))
            .collect::<Result<Vec<_>>>()?;
        self.expand(input_ids, &items, text)
    }

    fn process_item(&self, media: &DecodedMedia) -> Result<ProcessedItem> {
        let (pixels, channels, h, w) = match media {
            DecodedMedia::Image { rgb, height, width } => (rgb, 3, *height, *width),
            DecodedMedia::ImageRgba {
                rgba,
                height,
                width,
            } => (rgba, 4, *height, *width),
            DecodedMedia::Video { .. } | DecodedMedia::Audio { .. } => {
                return Err(MmError::unsupported("kimi_k3 supports only images"));
            }
        };
        if h.checked_mul(w).and_then(|n| n.checked_mul(channels)) != Some(pixels.len()) {
            return Err(MmError::invalid_input(
                "kimi_k3: pixel length does not match height * width * channels",
            ));
        }
        let (width, height) = (self.navit.side(w)?, self.navit.side(h)?);
        let plan = self.plan(width, height)?;
        let (nh, nw) = (plan.new_height as usize, plan.new_width as usize);
        let bg = self.spec.transparent_bg_config;
        let rgb = match (channels, (nh, nw) == (h, w)) {
            (4, true) => Cow::Owned(composite(pixels, nh, nw, bg, &self.blend)?),
            (4, false) => {
                let resized = resize::try_resize_rgba(pixels, h, w, nh, nw)?;
                let rgb = composite(&resized, nh, nw, bg, &self.blend)?;
                buffers::give_back(resized);
                Cow::Owned(rgb)
            }
            (_, true) => Cow::Borrowed(pixels.as_slice()),
            (_, false) => Cow::Owned(resize::try_resize_rgb(
                pixels,
                h,
                w,
                nh,
                nw,
                Resample::Pil(Filter::Bicubic),
            )?),
        };
        let item = self
            .navit
            .item(&rgb, &plan, width, height, "image_grid_thw");
        if let Cow::Owned(buf) = rgb {
            buffers::give_back(buf);
        }
        item
    }

    fn layout(&self, input_ids: &[i32], items: &[ProcessedItem]) -> Result<TokenLayout> {
        self.layout_with_text(input_ids, items, &NoText)
    }

    fn layout_with_text(
        &self,
        input_ids: &[i32],
        items: &[ProcessedItem],
        text: &dyn TextEncoder,
    ) -> Result<TokenLayout> {
        let items = items
            .iter()
            .map(|item| match item.geometry {
                Some(Geometry::SourceSize { width, height }) => {
                    Ok((item.feature_token_count, width, height))
                }
                _ => Err(MmError::invalid_input(
                    "kimi_k3: item is missing its source size",
                )),
            })
            .collect::<Result<Vec<_>>>()?;
        self.expand(input_ids, &items, text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::moonvit::normalize_lut;

    fn spec(patch_limit_on_one_side: u32) -> KimiK3Spec {
        KimiK3Spec {
            image_token_id: 163605,
            patch_size: 14,
            merge_kernel_size: 2,
            in_patch_limit: 65536,
            patch_limit_on_one_side,
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
            transparent_bg_config: TransparentBgConfig {
                pattern: BgPattern::Chessboard,
                chessboard_square_size: 8,
                chessboard_square_on_top_left: true,
                chessboard_white_value: 255,
                chessboard_gray_value: 180,
            },
            transparent_bg_fill_stage: FillStage::AfterResize,
            fixed_output_tokens: None,
            exif_transpose: false,
        }
    }

    /// `media_utils.navit_resize_image` of the checkpoint, as
    /// `(new_width, new_height, pad_width, pad_height, num_tokens)`.
    #[test]
    fn plan_matches_navit_resize_image() {
        for (side, width, height, expected) in [
            (512, 1, 1, (1, 1, 27, 27, 1)),
            (512, 3, 5, (3, 5, 25, 23, 1)),
            (512, 300, 200, (300, 200, 8, 24, 88)),
            (512, 1023, 767, (1023, 767, 13, 17, 1036)),
            (512, 3584, 3584, (3584, 3584, 0, 0, 16384)),
            // One patch column over the budget stays: floor(3585 / 14) = 256.
            (512, 3585, 3584, (3585, 3584, 27, 0, 16512)),
            (512, 7168, 7168, (3584, 3584, 0, 0, 16384)),
            (512, 65535, 65535, (3584, 3584, 0, 0, 16384)),
            (512, 9000, 4000, (5386, 2393, 18, 15, 16598)),
            // The side cap, and `int()` truncation to 62 and 47.
            (512, 7300, 64, (7168, 62, 0, 22, 768)),
            (512, 60, 9000, (47, 7168, 9, 0, 512)),
            (512, 100000, 7, (7167, 1, 1, 27, 256)),
            (8, 300, 24, (112, 8, 0, 20, 4)),
            (16, 2, 1000, (1, 224, 27, 0, 8)),
        ] {
            let plan = KimiK3Processor::new(spec(side))
                .unwrap()
                .plan(width, height)
                .unwrap();
            assert_eq!(
                (
                    plan.new_width,
                    plan.new_height,
                    plan.pad_width,
                    plan.pad_height,
                    plan.num_tokens
                ),
                expected,
                "{width}x{height}, side limit {side}"
            );
        }
    }

    /// The checkpoint asserts here: 98 px pads to 4 tokens of 2 patches, over 7.
    #[test]
    fn plan_refuses_what_the_checkpoint_asserts_against_or_cannot_be_exact() {
        let odd = KimiK3Processor::new(spec(7)).unwrap();
        assert!(matches!(
            odd.plan(300, 24),
            Err(MmError::InvalidInput { .. })
        ));
        let shipped = KimiK3Processor::new(spec(512)).unwrap();
        assert!(matches!(
            shipped.plan(0, 1),
            Err(MmError::InvalidInput { .. })
        ));
        assert!(matches!(
            shipped.plan(u32::MAX, u32::MAX),
            Err(MmError::LimitExceeded { .. })
        ));
    }

    /// 300x200 expands to the encoder's ids of the whole header, 88 pads and
    /// the end token.
    #[test]
    fn layout_encodes_each_whole_header_with_the_host_tokenizer() {
        /// Encodes `split` to two ids, as an encoder that reads it as plain
        /// text does, the 300x200 header to `header`, and counts the control
        /// tokens it encodes.
        struct Kimi {
            split: &'static str,
            header: &'static [i32],
            controls: std::cell::Cell<usize>,
        }
        impl Default for Kimi {
            fn default() -> Self {
                Self {
                    split: "",
                    // One id for `300x200`, as from a tokenizer with that token.
                    header: &[0, 3, 9, 1],
                    controls: Default::default(),
                }
            }
        }
        impl TextEncoder for Kimi {
            fn encode(&self, text: &str) -> Result<Vec<i32>> {
                let ids = match text {
                    "<|media_begin|>image 300x200<|media_content|>" => {
                        return Ok(self.header.to_vec());
                    }
                    "<|media_begin|>" => vec![0],
                    "<|media_content|>" => vec![1],
                    "<|media_end|>" => vec![2],
                    _ => panic!("unexpected text {text:?}"),
                };
                self.controls.set(self.controls.get() + 1);
                Ok(if text == self.split {
                    vec![60, 124]
                } else {
                    ids
                })
            }
        }
        let image = MediaMetadata::Image {
            width: 300,
            height: 200,
        };
        let family = KimiK3Processor::new(spec(512)).unwrap();
        let prompt = [7, 163605, 8, 163605];
        let kimi = Kimi::default();
        let layout = family
            .layout_from_metadata_with_text(&prompt, &[image, image], &kimi)
            .unwrap();
        let expanded = token_layout::apply_layout(&prompt, &layout, &[88, 88], usize::MAX).unwrap();
        let image_ids = [&[0, 3, 9, 1][..], &[163605; 88], &[2]].concat();
        assert_eq!(
            expanded.input_ids,
            [&[7][..], &image_ids, &[8], &image_ids].concat()
        );
        assert_eq!(expanded.feature_ranges, vec![vec![5..93], vec![99..187]]);
        assert_eq!(kimi.controls.get(), 3, "once per layout call");
        for split in ["<|media_begin|>", "<|media_content|>", "<|media_end|>"] {
            assert!(matches!(
                family.layout_from_metadata_with_text(
                    &[163605],
                    &[image],
                    &Kimi {
                        split,
                        ..Kimi::default()
                    }
                ),
                Err(MmError::InvalidInput { message, .. })
                    if message == format!("kimi_k3: the TextEncoder encodes `{split}` to 2 ids, not one")
            ));
        }
        // Id 5 joins `<|media_begin|>image`; id 6 joins `300x200<|media_content|>`.
        let joined: [&'static [i32]; 2] = [&[5, 9, 1], &[0, 3, 6]];
        for header in joined {
            assert!(matches!(
                family.layout_from_metadata_with_text(
                    &[163605],
                    &[image],
                    &Kimi {
                        header,
                        ..Kimi::default()
                    }
                ),
                Err(MmError::InvalidInput { message, .. })
                    if message == "kimi_k3: the TextEncoder joins a control token of `<|media_begin|>image 300x200<|media_content|>` with other text"
            ));
        }
        // A prompt with no image encodes no text.
        family
            .layout_from_metadata_with_text(&[7, 8], &[], &NoText)
            .unwrap();

        for media in [
            MediaMetadata::Video {
                width: 28,
                height: 28,
                num_frames: 4,
            },
            MediaMetadata::Audio {
                num_samples: 16000,
                sample_rate: 16000,
            },
        ] {
            assert!(matches!(
                family.num_media_tokens(&media),
                Err(MmError::Unsupported { .. })
            ));
        }
    }

    /// Bit patterns of `media_utils.normalize` on u8 0, 1, 127, 128, 254, 255.
    #[test]
    fn normalize_goes_through_f64_as_numpy_does() {
        let bits = |mean, std| {
            let lut = normalize_lut(mean, std);
            [0, 1, 127, 128, 254, 255].map(|v: usize| lut[v].to_bits())
        };
        assert_eq!(
            bits(0.5, 0.5),
            [
                3212836864, 3212705278, 3145760896, 998277376, 1065221630, 1065353216
            ]
        );
        assert_eq!(
            bits(0.48145466, 0.26862954),
            [
                3219482844, 3219360384, 1031594142, 1033655846, 1073034981, 1073157442
            ]
        );
    }

    /// `fill_transparent_bg_with` on a 16x2 image of (200, 13, 255) over the
    /// shipped chessboard, one alpha per pixel.
    #[test]
    fn composite_matches_fill_transparent_bg_with() {
        let alpha = [
            0, 1, 2, 64, 127, 128, 129, 254, 255, 3, 77, 100, 150, 200, 250, 253,
        ];
        let rgba: Vec<u8> = (alpha.iter().chain(alpha.iter().rev()))
            .flat_map(|&a| [200, 13, 255, a])
            .collect();
        let expected = [
            255, 255, 255, 254, 254, 255, 254, 253, 255, 241, 194, 255, 227, 134, 255, 227, 133,
            255, 227, 132, 255, 200, 13, 255, 200, 13, 255, 180, 178, 180, 186, 129, 202, 187, 114,
            209, 191, 81, 224, 195, 49, 238, 199, 16, 253, 199, 14, 254, 200, 14, 255, 201, 17,
            255, 211, 65, 255, 222, 112, 255, 233, 160, 255, 238, 181, 254, 254, 252, 255, 200, 13,
            255, 199, 13, 254, 190, 95, 217, 190, 96, 217, 189, 96, 217, 185, 138, 198, 180, 178,
            180, 180, 179, 180, 180, 180, 180,
        ];
        let bg = spec(512).transparent_bg_config;
        assert_eq!(
            composite(&rgba, 2, 16, bg, &Blend::new(&bg).unwrap()).unwrap(),
            expected
        );
    }

    #[test]
    fn a_square_wider_than_the_row_writes_every_pixel() {
        let rgba: Vec<u8> = (0..32u8).flat_map(|i| [200, 13, 255, i * 8]).collect();
        let mut bg = spec(512).transparent_bg_config;
        bg.chessboard_square_size = 16;
        let one_square = composite(&rgba, 2, 16, bg, &Blend::new(&bg).unwrap()).unwrap();
        bg.chessboard_square_size = usize::MAX / 4 + 1;
        assert_eq!(
            composite(&rgba, 2, 16, bg, &Blend::new(&bg).unwrap()).unwrap(),
            one_square
        );
    }

    #[test]
    fn invalid_specs_are_refused() {
        let invalid: [fn(&mut KimiK3Spec); 9] = [
            |spec| spec.patch_size = 0,
            |spec| spec.merge_kernel_size = 0,
            |spec| spec.patch_limit_on_one_side = 0,
            |spec| spec.in_patch_limit = 0,
            |spec| spec.in_patch_limit = (1 << 53) + 1,
            |spec| spec.image_std[1] = 0.0,
            |spec| spec.image_std[2] = f64::NAN,
            |spec| spec.image_mean[0] = f64::INFINITY,
            |spec| spec.transparent_bg_config.chessboard_square_size = 0,
        ];
        for change in invalid {
            let mut spec = spec(512);
            change(&mut spec);
            assert!(matches!(
                KimiK3Processor::new(spec),
                Err(MmError::InvalidInput { .. })
            ));
        }
        let mut fixed = spec(512);
        fixed.fixed_output_tokens = Some(64);
        assert!(matches!(
            KimiK3Processor::new(fixed),
            Err(MmError::Unsupported { .. })
        ));
    }

    /// A spec JSON carries the checkpoint's knobs; the ones the pipeline does
    /// not mirror are an error, not ignored.
    #[test]
    fn spec_json_refuses_the_knobs_the_pipeline_does_not_mirror() {
        let shipped = serde_json::json!({
            "image_token_id": 163605, "patch_size": 14, "merge_kernel_size": 2,
            "in_patch_limit": 65536, "patch_limit_on_one_side": 512,
            "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
            "transparent_bg_config": {
                "pattern": "chessboard", "chessboard_square_size": 8,
                "chessboard_square_on_top_left": true,
                "chessboard_white_value": 255, "chessboard_gray_value": 180
            },
            "transparent_bg_fill_stage": "after_resize",
            "fixed_output_tokens": null
        });
        let build = |mut spec: serde_json::Value| {
            spec["family"] = "kimi_k3".into();
            crate::registry::processor_from_spec(&spec.to_string()).map(|_| ())
        };
        assert!(build(shipped.clone()).is_ok());

        let mut before_resize = shipped.clone();
        before_resize["transparent_bg_fill_stage"] = "before_resize".into();
        let mut no_stage = shipped.clone();
        no_stage
            .as_object_mut()
            .unwrap()
            .remove("transparent_bg_fill_stage");
        let mut white = shipped.clone();
        white["transparent_bg_config"]["pattern"] = "white".into();
        let mut unknown = shipped.clone();
        unknown["resample"] = "nearest".into();
        for spec in [before_resize, no_stage, white, unknown] {
            assert!(matches!(build(spec), Err(MmError::InvalidInput { .. })));
        }
        let mut fixed = shipped;
        fixed["fixed_output_tokens"] = 64.into();
        assert!(matches!(build(fixed), Err(MmError::Unsupported { .. })));
    }

    /// `patch_size` 2^31 passes the spec limits; its feature size does not fit.
    #[test]
    fn process_item_refuses_a_feature_size_that_overflows() {
        let mut huge = spec(512);
        huge.patch_size = 1 << 31;
        let family = KimiK3Processor::new(huge).unwrap();
        let pixel = DecodedMedia::Image {
            rgb: vec![0; 3],
            height: 1,
            width: 1,
        };
        assert!(matches!(
            family.process_item(&pixel),
            Err(MmError::LimitExceeded { .. })
        ));
    }

    #[test]
    fn process_item_refuses_a_wrong_buffer_length() {
        let family = KimiK3Processor::new(spec(512)).unwrap();
        for media in [
            DecodedMedia::Image {
                rgb: vec![0; 11],
                height: 2,
                width: 2,
            },
            DecodedMedia::ImageRgba {
                rgba: vec![0; 12],
                height: 2,
                width: 2,
            },
        ] {
            assert!(matches!(
                family.process_item(&media),
                Err(MmError::InvalidInput { .. })
            ));
        }
    }
}
