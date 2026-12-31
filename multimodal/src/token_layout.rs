// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Token-layout mechanics for the preprocessing pipeline.
//!
//! Families describe their prompt geometry as a [`TokenLayout`] value
//! (`processor.rs`); [`apply_layout`] applies it mechanically. Expanding the
//! already-tokenized prompt means non-media tokens can never drift from a
//! retokenize.

use crate::processor::{ExpansionPart, Segment, TokenLayout};
use crate::{MmError, Result};

/// The expanded prompt. `offsets` and `feature_ranges` are indexed by media
/// item, in layout order:
/// * `offsets` — inclusive `(start, end)` of the item's whole expansion;
/// * `feature_ranges` — where the engine puts the item's feature embeddings
///   (the `Feature` and `Embedded` parts), with adjacent parts in one range.
///   For a plain image placeholder this is the whole expansion; when the
///   expansion also has `Literal` tokens (markers, timestamps), those are skipped.
pub struct ExpandedPrompt {
    pub input_ids: Vec<i32>,
    pub offsets: Vec<(u32, u32)>,
    pub feature_ranges: Vec<Vec<std::ops::Range<u32>>>,
}

/// Positions contributed by one media item in a planned prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct MediaTokenCounts {
    /// Positions filled with feature embeddings, across all runs of this item.
    pub feature_tokens: usize,
    /// Fixed positions such as image delimiters and video timestamps.
    pub literal_tokens: usize,
}

/// Inspect an existing request layout without expanding IDs or reading pixels.
/// Returns one entry per media item in prompt order. The caller knows each
/// item's modality. The layout already reflects any shared request budget.
///
/// Checks source coverage, item order, item count and the expanded prompt limit.
/// Callers using this as a hint can keep their item counts on error. A successful
/// plan describes prompt positions only. It cannot verify an encoder's output
/// or predict a cache hit. Pass the independently produced feature counts to
/// [`apply_layout`] when applying the layout.
pub fn media_token_counts(
    src: &[i32],
    layout: &TokenLayout,
    num_items: usize,
    max_tokens: usize,
) -> Result<Vec<MediaTokenCounts>> {
    let mut counts = Vec::new();
    validate_layout(src, layout, num_items, max_tokens, |_, item| {
        counts.push(item);
        Ok(())
    })?;
    Ok(counts)
}

/// Apply a family's [`TokenLayout`] to the original prompt. The i-th entry in
/// `feature_token_counts` is the number of embeddings produced by media item
/// i. The layout is validated in full before anything is allocated:
/// * the `Text` and `Media::src` ranges cover the original ids exactly once,
///   in order — nothing dropped, nothing duplicated;
/// * each media item appears exactly once, in prompt order;
/// * each item's `Feature` parts contain exactly its expected number of
///   feature tokens;
/// * the expanded prompt holds at most `max_tokens` tokens
///   ([`MmError::LimitExceeded`] otherwise) and fits `u32` positions.
pub fn apply_layout(
    src: &[i32],
    layout: &TokenLayout,
    feature_token_counts: &[usize],
    max_tokens: usize,
) -> Result<ExpandedPrompt> {
    let output_len = validate_layout(
        src,
        layout,
        feature_token_counts.len(),
        max_tokens,
        |item, counts| {
            let expected = feature_token_counts[item];
            let features = counts.feature_tokens;
            if features != expected {
                return Err(MmError::internal(format!(
                    "layout: media item {item} expands to {features} feature token(s), \
                     expected {expected}"
                )));
            }
            Ok(())
        },
    )?;
    let mut out = Vec::new();
    out.try_reserve_exact(output_len).map_err(|error| {
        MmError::internal(format!("layout: cannot allocate expanded prompt: {error}"))
    })?;
    let mut offsets = Vec::with_capacity(feature_token_counts.len());
    let mut feature_ranges = Vec::with_capacity(feature_token_counts.len());
    for segment in &layout.segments {
        match segment {
            Segment::Text(range) => out.extend_from_slice(&src[range.clone()]),
            Segment::Media { expansion, .. } => {
                let start = out.len() as u32;
                let mut ranges: Vec<std::ops::Range<u32>> = Vec::new();
                for part in expansion {
                    let part_start = out.len() as u32;
                    match part {
                        ExpansionPart::Feature { id, n } => out.resize(out.len() + n, *id),
                        ExpansionPart::Embedded(ids) => out.extend_from_slice(ids),
                        ExpansionPart::Literal(ids) => {
                            out.extend_from_slice(ids);
                            continue;
                        }
                    }
                    let part_end = out.len() as u32;
                    match ranges.last_mut() {
                        _ if part_end == part_start => {}
                        Some(last) if last.end == part_start => last.end = part_end,
                        _ => ranges.push(part_start..part_end),
                    }
                }
                offsets.push((start, out.len() as u32 - 1));
                feature_ranges.push(ranges);
            }
        }
    }
    Ok(ExpandedPrompt {
        input_ids: out,
        offsets,
        feature_ranges,
    })
}

/// Validate the layout and report each item's counts in the same pass.
/// The engine checks its tensors here before allocating the expanded prompt.
fn validate_layout(
    src: &[i32],
    layout: &TokenLayout,
    num_items: usize,
    max_tokens: usize,
    mut visit: impl FnMut(usize, MediaTokenCounts) -> Result<()>,
) -> Result<usize> {
    let length_error = || MmError::internal("layout: expanded prompt exceeds u32 token limit");
    let mut output_len = 0usize;
    let mut add_tokens = |n: usize| -> Result<()> {
        output_len = output_len.checked_add(n).ok_or_else(length_error)?;
        Ok(())
    };
    let mut consumed = 0usize;
    let mut placed = 0usize;
    for segment in &layout.segments {
        match segment {
            Segment::Text(range) => {
                let text = src.get(range.clone()).ok_or_else(|| {
                    MmError::internal(format!("layout: text range {range:?} out of bounds"))
                })?;
                if range.start != consumed {
                    return Err(MmError::internal(format!(
                        "layout: text range {range:?} does not resume at source index {consumed}"
                    )));
                }
                consumed = range.end;
                add_tokens(text.len())?;
            }
            Segment::Media {
                item,
                src: replaced,
                expansion,
            } => {
                if *item != placed {
                    return Err(MmError::internal(format!(
                        "layout: media item {item} out of prompt order, expected {placed}"
                    )));
                }
                if *item >= num_items {
                    return Err(MmError::internal(format!(
                        "layout: media item {item} out of range"
                    )));
                }
                if replaced.start != consumed || replaced.end < replaced.start {
                    return Err(MmError::internal(format!(
                        "layout: media item {item} src range {replaced:?} does not resume at \
                         source index {consumed}"
                    )));
                }
                if replaced.end > src.len() {
                    return Err(MmError::internal(format!(
                        "layout: media item {item} src range {replaced:?} out of bounds"
                    )));
                }
                consumed = replaced.end;
                placed += 1;

                let mut features = 0usize;
                let mut tokens = 0usize;
                for part in expansion {
                    let n = match part {
                        ExpansionPart::Feature { n, .. } => {
                            features = features.checked_add(*n).ok_or_else(length_error)?;
                            *n
                        }
                        ExpansionPart::Literal(ids) | ExpansionPart::Embedded(ids) => ids.len(),
                    };
                    tokens = tokens.checked_add(n).ok_or_else(length_error)?;
                }
                if tokens == 0 {
                    return Err(MmError::internal(format!(
                        "layout: media item {item} expands to zero tokens"
                    )));
                }
                visit(
                    *item,
                    MediaTokenCounts {
                        feature_tokens: features,
                        literal_tokens: tokens - features,
                    },
                )?;
                add_tokens(tokens)?;
            }
        }
    }
    if consumed != src.len() {
        return Err(MmError::internal(format!(
            "layout: covers {consumed} of {} source token(s)",
            src.len()
        )));
    }
    if placed != num_items {
        return Err(MmError::internal(format!(
            "layout: places {placed} of {num_items} media item(s)"
        )));
    }
    if output_len > max_tokens {
        return Err(MmError::limit_exceeded(format!(
            "expanded prompt has {output_len} tokens, limit {max_tokens}"
        )));
    }
    u32::try_from(output_len).map_err(|_| length_error())?;
    Ok(output_len)
}

/// Build the simplest layout: the i-th occurrence of `placeholder_id` in
/// `ids` becomes media item i, expanded to `counts[i]` copies of the
/// placeholder (a single `Feature` part). Errs if the number of occurrences
/// differs from `counts.len()`.
pub fn layout_by_placeholder(
    ids: &[i32],
    placeholder_id: i32,
    counts: &[usize],
) -> Result<TokenLayout> {
    layout_by_placeholder_with(ids, placeholder_id, counts.len(), |item| {
        Ok(vec![ExpansionPart::Feature {
            id: placeholder_id,
            n: counts[item],
        }])
    })
}

/// [`layout_by_placeholder`] with the expansion of media item i from
/// `expansion(i)`, which runs only once the placeholder count matches.
pub fn layout_by_placeholder_with(
    ids: &[i32],
    placeholder_id: i32,
    items: usize,
    expansion: impl FnMut(usize) -> Result<Vec<ExpansionPart>>,
) -> Result<TokenLayout> {
    layout_by_placeholder_reserving(ids, placeholder_id, placeholder_id, items, expansion)
}

/// [`layout_by_placeholder_with`] that also refuses `reserved_id` when it is
/// not `placeholder_id`.
pub(crate) fn layout_by_placeholder_reserving(
    ids: &[i32],
    placeholder_id: i32,
    reserved_id: i32,
    items: usize,
    mut expansion: impl FnMut(usize) -> Result<Vec<ExpansionPart>>,
) -> Result<TokenLayout> {
    // Per-chunk u32 counts let the compiler count several ids per vector op; one
    // pass gives both counts.
    let (mut found, mut reserved) = (0usize, 0usize);
    for chunk in ids.chunks(1 << 16) {
        let (mut hits, mut held) = (0u32, 0u32);
        for &id in chunk {
            hits += u32::from(id == placeholder_id);
            held += u32::from(id == reserved_id);
        }
        found += hits as usize;
        reserved += held as usize;
    }
    if reserved_id != placeholder_id && reserved > 0 {
        return Err(MmError::invalid_input(
            "prompt holds a reserved id that is not its media placeholder",
        ));
    }
    if found != items {
        return Err(MmError::invalid_input(format!(
            "prompt has {found} media placeholder(s) but {items} media item(s)"
        )));
    }
    let mut segments = Vec::new();
    let mut text_start = 0;
    let mut item = 0;
    for (pos, &id) in ids.iter().enumerate() {
        if id == placeholder_id {
            if text_start < pos {
                segments.push(Segment::Text(text_start..pos));
            }
            segments.push(Segment::Media {
                item,
                src: pos..pos + 1,
                expansion: expansion(item)?,
            });
            item += 1;
            text_start = pos + 1;
        }
    }
    if text_start < ids.len() {
        segments.push(Segment::Text(text_start..ids.len()));
    }
    Ok(TokenLayout { segments })
}

/// The range of `ids` that each media item replaces, when the host names
/// each item's placeholder. `placeholders[i]` is the id sequence that marks
/// item `i` in the unexpanded prompt: the family's one placeholder id, or
/// several ids when the host's engine also replaces template ids next to it.
/// The ranges come in prompt order, one per item, for a layout that takes
/// them, such as
/// [`QwenVlProcessor::video_layout_at`](crate::models::qwen_vl::QwenVlProcessor::video_layout_at).
///
/// The scan goes left to right. Where the next item's sequence starts, that
/// is its placeholder, and the scan resumes after it. Every other id is
/// text, also when it only looks like a placeholder: a part of a sequence,
/// or the placeholder id of a modality that the host names no item for.
///
/// `InvalidInput` when:
/// * a sequence is empty;
/// * the sequence of another item starts where the next item's does not: the
///   prompt and the items differ in order, or the prompt holds more
///   placeholders than items;
/// * the prompt ends before every item has its placeholder.
pub fn placeholder_positions(
    ids: &[i32],
    placeholders: &[&[i32]],
) -> Result<Vec<std::ops::Range<usize>>> {
    if placeholders
        .iter()
        .any(|placeholder| placeholder.is_empty())
    {
        return Err(MmError::invalid_input("a media placeholder holds no id"));
    }
    // Items of one modality share a sequence, so each scan step compares the
    // few distinct ones.
    let mut distinct: Vec<&[i32]> = Vec::new();
    for &placeholder in placeholders {
        if !distinct.contains(&placeholder) {
            distinct.push(placeholder);
        }
    }
    let mut positions = Vec::with_capacity(placeholders.len());
    let mut pos = 0;
    while pos < ids.len() {
        let rest = &ids[pos..];
        if let Some(next) = placeholders.get(positions.len())
            && rest.starts_with(next)
        {
            positions.push(pos..pos + next.len());
            pos += next.len();
        } else if distinct.iter().any(|other| rest.starts_with(other)) {
            return Err(MmError::invalid_input(format!(
                "prompt index {pos} starts a media placeholder that is not the next media \
                 item's ({} of {} found)",
                positions.len(),
                placeholders.len()
            )));
        } else {
            pos += 1;
        }
    }
    if positions.len() != placeholders.len() {
        return Err(MmError::invalid_input(format!(
            "prompt has {} media placeholder(s) but {} media item(s)",
            positions.len(),
            placeholders.len()
        )));
    }
    Ok(positions)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expand(ids: &[i32], placeholder: i32, counts: &[usize]) -> Result<ExpandedPrompt> {
        apply_layout(
            ids,
            &layout_by_placeholder(ids, placeholder, counts)?,
            counts,
            usize::MAX,
        )
    }

    #[test]
    fn expands_in_order_with_inclusive_offsets() {
        let e = expand(&[7, 1, 8, 1, 9], 1, &[2, 3]).unwrap();
        assert_eq!(e.input_ids, vec![7, 1, 1, 8, 1, 1, 1, 9]);
        assert_eq!(e.offsets, vec![(1, 2), (4, 6)]);
        assert_eq!(e.feature_ranges, vec![vec![1..3], vec![4..7]]);
    }

    #[test]
    fn count_mismatch_errs() {
        assert!(expand(&[7, 1, 9], 1, &[2, 3]).is_err());
        assert!(expand(&[7, 1, 1, 9], 1, &[2]).is_err());
    }

    #[test]
    fn reserved_id_errs_unless_it_is_the_placeholder() {
        let e = expand(&[7, -2, 1, 9], 1, &[2]).unwrap();
        assert_eq!(e.input_ids, vec![7, -2, 1, 1, 9]);
        let reserving = |ids: &[i32], reserved| {
            layout_by_placeholder_reserving(ids, 1, reserved, 1, |_| {
                Ok(vec![ExpansionPart::Feature { id: 1, n: 2 }])
            })
        };
        assert!(matches!(
            reserving(&[7, -2, 1], -2),
            Err(MmError::InvalidInput { .. })
        ));
        assert!(reserving(&[7, -2, 1], 1).is_ok());
        let mut ids = vec![7; (1 << 16) + 2];
        ids[0] = 1;
        assert!(reserving(&ids, -2).is_ok());
        ids[1 << 16] = -2;
        assert!(matches!(
            reserving(&ids, -2),
            Err(MmError::InvalidInput { .. })
        ));
    }

    #[test]
    fn zero_count_errs() {
        assert!(expand(&[7, 1, 9], 1, &[0]).is_err());
    }

    #[test]
    fn overflowing_expansion_returns_error() {
        assert!(matches!(
            expand(&[7, 1], 1, &[usize::MAX]),
            Err(MmError::Internal { .. })
        ));
    }

    #[test]
    fn cumulative_expansion_must_fit_u32_before_allocation() {
        let layout = TokenLayout {
            segments: vec![Segment::Media {
                item: 0,
                src: 0..1,
                expansion: vec![
                    ExpansionPart::Feature {
                        id: 1,
                        n: u32::MAX as usize,
                    },
                    ExpansionPart::Literal(vec![90]),
                ],
            }],
        };
        assert!(media_token_counts(&[1], &layout, 1, usize::MAX).is_err());
        assert!(matches!(
            apply_layout(&[1], &layout, &[u32::MAX as usize], usize::MAX),
            Err(MmError::Internal { .. })
        ));
        let layout = layout_by_placeholder(&[1, 7], 1, &[u32::MAX as usize]).unwrap();
        assert!(matches!(
            apply_layout(&[1, 7], &layout, &[u32::MAX as usize], usize::MAX),
            Err(MmError::Internal { .. })
        ));
    }

    #[test]
    fn no_placeholders_no_items_ok() {
        let e = expand(&[7, 8], 1, &[]).unwrap();
        assert_eq!(e.input_ids, vec![7, 8]);
        assert!(e.offsets.is_empty());
    }

    #[test]
    fn literal_parts_are_skipped_by_feature_ranges() {
        let layout = TokenLayout {
            segments: vec![
                Segment::Text(0..1),
                Segment::Media {
                    item: 0,
                    src: 1..2,
                    expansion: vec![
                        ExpansionPart::Literal(vec![90]),
                        ExpansionPart::Feature { id: 5, n: 2 },
                        ExpansionPart::Literal(vec![91]),
                    ],
                },
                Segment::Text(2..3),
            ],
        };
        let ids = [7, 1, 9];
        assert_eq!(
            media_token_counts(&ids, &layout, 1, 6).unwrap(),
            [MediaTokenCounts {
                feature_tokens: 2,
                literal_tokens: 2
            }]
        );
        assert!(matches!(
            media_token_counts(&ids, &layout, 1, 5),
            Err(MmError::LimitExceeded { .. })
        ));
        assert!(media_token_counts(&ids, &layout, 0, 6).is_err());
        assert!(media_token_counts(&ids, &layout, 2, 6).is_err());
        let e = apply_layout(&ids, &layout, &[2], usize::MAX).unwrap();
        assert_eq!(e.input_ids, vec![7, 90, 5, 5, 91, 9]);
        assert_eq!(e.offsets, vec![(1, 4)]);
        assert_eq!(e.feature_ranges, vec![vec![2..4]]);
    }

    #[test]
    fn feature_count_mismatch_and_missing_placement_err() {
        let media = |n| Segment::Media {
            item: 0,
            src: 1..2,
            expansion: vec![ExpansionPart::Feature { id: 5, n }],
        };
        let wrong = TokenLayout {
            segments: vec![Segment::Text(0..1), media(3), Segment::Text(2..3)],
        };
        assert!(apply_layout(&[7, 1, 9], &wrong, &[2], usize::MAX).is_err());
        let missing = TokenLayout {
            segments: vec![Segment::Text(0..3)],
        };
        assert!(apply_layout(&[7, 1, 9], &missing, &[2], usize::MAX).is_err());
        let out_of_bounds = TokenLayout {
            segments: vec![Segment::Text(0..4)],
        };
        assert!(apply_layout(&[7, 1, 9], &out_of_bounds, &[], usize::MAX).is_err());
    }

    /// The count mismatch is caught in the prepass, so a hostile expansion
    /// never reserves memory: a `u32::MAX` feature run errs instantly.
    #[test]
    fn oversized_expansion_is_rejected_before_allocation() {
        let huge = TokenLayout {
            segments: vec![
                Segment::Text(0..1),
                Segment::Media {
                    item: 0,
                    src: 1..2,
                    expansion: vec![ExpansionPart::Feature {
                        id: 5,
                        n: u32::MAX as usize,
                    }],
                },
                Segment::Text(2..3),
            ],
        };
        assert!(apply_layout(&[7, 1, 9], &huge, &[1], usize::MAX).is_err());
    }

    #[test]
    fn expansion_over_max_tokens_is_a_limit_error() {
        let ids = [7, 1, 9];
        let layout = layout_by_placeholder(&ids, 1, &[4]).unwrap();
        assert!(apply_layout(&ids, &layout, &[4], 6).is_ok());
        assert!(matches!(
            apply_layout(&ids, &layout, &[4], 5),
            Err(MmError::LimitExceeded { .. })
        ));
    }

    /// `offsets` and `feature_ranges` are indexed by item and read as prompt
    /// order downstream, so a layout placing item 1 before item 0 is rejected.
    #[test]
    fn items_out_of_prompt_order_err() {
        let media = |item, src: std::ops::Range<usize>| Segment::Media {
            item,
            src,
            expansion: vec![ExpansionPart::Feature { id: 5, n: 1 }],
        };
        let swapped = TokenLayout {
            segments: vec![media(1, 0..1), Segment::Text(1..2), media(0, 2..3)],
        };
        assert!(media_token_counts(&[1, 7, 1], &swapped, 2, usize::MAX).is_err());
        assert!(apply_layout(&[1, 7, 1], &swapped, &[1, 1], usize::MAX).is_err());
    }

    /// A family that skips, repeats, or reorders source tokens would silently
    /// serve a truncated or scrambled prompt; the layout must reject it instead.
    #[test]
    fn incomplete_or_disordered_coverage_errs() {
        let media = || Segment::Media {
            item: 0,
            src: 1..2,
            expansion: vec![ExpansionPart::Feature { id: 5, n: 2 }],
        };
        let cases = [
            // Dropped tail: [7, PAD, 9] expanded without the trailing 9.
            vec![Segment::Text(0..1), media()],
            // Dropped head.
            vec![media(), Segment::Text(2..3)],
            // Gap in the middle (source index 1 never consumed).
            vec![Segment::Text(0..1), Segment::Text(2..3)],
            // Duplicated source span.
            vec![
                Segment::Text(0..1),
                Segment::Text(0..1),
                media(),
                Segment::Text(2..3),
            ],
            // Out of order.
            vec![Segment::Text(2..3), media(), Segment::Text(0..1)],
        ];
        for (i, segments) in cases.into_iter().enumerate() {
            let layout = TokenLayout { segments };
            assert!(
                apply_layout(&[7, 1, 9], &layout, &[2], usize::MAX).is_err(),
                "case {i} should be rejected"
            );
        }
    }

    /// One id or several: an item's range covers its whole sequence.
    #[test]
    fn placeholder_positions_cover_each_items_sequence() {
        let (image, video): (&[i32], &[i32]) = (&[1], &[3, 2, 4]);
        let ids = [7, 1, 8, 3, 2, 4, 9, 1];
        assert_eq!(
            placeholder_positions(&ids, &[image, video, image]).unwrap(),
            [1..2, 3..6, 7..8]
        );
        // Back to back, and at both ends of the prompt.
        assert_eq!(
            placeholder_positions(&[3, 2, 4, 3, 2, 4, 1], &[video, video, image]).unwrap(),
            [0..3, 3..6, 6..7]
        );
        assert!(placeholder_positions(&[7, 8], &[]).unwrap().is_empty());
    }

    /// With one id per item, the positions are the placeholders that
    /// `layout_by_placeholder` replaces.
    #[test]
    fn one_id_positions_are_the_sources_of_layout_by_placeholder() {
        let image: &[i32] = &[1];
        let ids = [7, 1, 1, 8, 1];
        let layout = layout_by_placeholder(&ids, 1, &[2, 3, 4]).unwrap();
        let sources: Vec<_> = (layout.segments.iter())
            .filter_map(|segment| match segment {
                Segment::Media { src, .. } => Some(src.clone()),
                Segment::Text(_) => None,
            })
            .collect();
        assert_eq!(
            placeholder_positions(&ids, &[image, image, image]).unwrap(),
            sources
        );
    }

    /// The host names the sequences of its items only, so the scan reads
    /// nothing else as a placeholder.
    #[test]
    fn ids_that_only_look_like_a_placeholder_are_text() {
        let (image, video): (&[i32], &[i32]) = (&[1], &[3, 2, 4]);
        // A lone 2, a 3 2 that no 4 closes, and the image id 1.
        let ids = [2, 7, 3, 2, 8, 1, 3, 2, 4, 2, 3, 2, 4];
        assert_eq!(
            placeholder_positions(&ids, &[video, video]).unwrap(),
            [6..9, 10..13]
        );
        // With an image item, the same 1 is that item's placeholder.
        assert_eq!(
            placeholder_positions(&ids, &[image, video, video]).unwrap(),
            [5..6, 6..9, 10..13]
        );
    }

    #[test]
    fn placeholder_positions_refuse_another_order_or_count() {
        let (image, video, empty): (&[i32], &[i32], &[i32]) = (&[1], &[3, 2, 4], &[]);
        let message =
            |ids: &[i32], placeholders: &[&[i32]]| match placeholder_positions(ids, placeholders) {
                Err(MmError::InvalidInput { message, .. }) => message,
                other => panic!("expected InvalidInput, got {other:?}"),
            };
        // The prompt has the video first, the items have the image first.
        assert_eq!(
            message(&[3, 2, 4, 7, 1], &[image, video]),
            "prompt index 0 starts a media placeholder that is not the next media item's \
             (0 of 2 found)"
        );
        // One placeholder more than items.
        assert_eq!(
            message(&[1, 7, 1], &[image]),
            "prompt index 2 starts a media placeholder that is not the next media item's \
             (1 of 1 found)"
        );
        // One less.
        assert_eq!(
            message(&[1, 7, 3, 2], &[image, video]),
            "prompt has 1 media placeholder(s) but 2 media item(s)"
        );
        assert_eq!(
            message(&[1, 7], &[image, empty]),
            "a media placeholder holds no id"
        );
    }
}
