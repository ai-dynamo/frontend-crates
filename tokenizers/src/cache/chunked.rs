// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Prefix-chunked caching of long ordinary-text segments.
//!
//! The segment cache in [`super::CachedTokenizer::encode_segments`] keys a whole segment
//! by its exact text. A prompt whose user message grows every turn (one message holding
//! the whole conversation) never repeats a segment, so it re-encodes everything on every
//! request. This module splits a long ordinary segment (`allow_special == false`) into
//! chunks at boundaries where the tokenization is provably separable, keys each chunk by
//! the digest of the segment prefix that ends at it, and stores the chunk's tokens. A
//! growing message then reuses every chunk that lies inside the previous turn's text and
//! encodes only the chunk that straddles the old end plus the new text.
//!
//! # Exactness
//!
//! For the Kimi tokenizer ([`OrdinaryChunking::KimiReference`]) an ordinary segment is
//! encoded as the reference does (`tokenization_kimi.py`): the text is cut into pieces of
//! at most 400,000 characters, each split before a whitespace or non-whitespace run would
//! exceed 25,000 characters, and each piece is passed to BPE alone. BPE in turn encodes
//! each regex pre-token of the piece alone. So the ids of a segment are the concatenation
//! over pre-tokens of each pre-token's ids, and splitting a piece at position `q` is exact
//! when `q` is a pre-token boundary that the regex scan finds whatever follows `q`
//! (another character or the end of the text). [`is_split_point`] accepts two such
//! positions for the Kimi pattern:
//!
//! - **A space after a non-space** (`text[q] == ' '`, `text[q-1]` not whitespace). The
//!   pre-token holding `text[q-1]` contains a non-whitespace character, and in every
//!   alternative of the pattern a space can only be the first character of a match or
//!   part of an all-whitespace match. So that pre-token ends at `q`. Every alternative
//!   that reads `text[q]` while matching it sees either a space or the end of the text,
//!   and the two behave alike for every class it can be compared against there (letters,
//!   marks, digits, `'`, `[\r\n]`); the only constructs that tell them apart (`\s`, the
//!   optional leading `[^\r\n\p{L}\p{N}]` or ` `, and `(?!\S)`) apply at the first
//!   character of a match or after a whitespace run, never after `text[q-1]`.
//! - **A non-space after a newline** (`text[q-1] == '\n'`, `text[q]` not whitespace). The
//!   pre-token holding the newline is `\s*[\r\n]+` (or the trailing `[\r\n]*` of a
//!   punctuation match), which ends at the last newline of the run because `text[q]` is
//!   not whitespace; the end of the text stops it in the same place.
//!
//! The scan restarts at `q` in both cases, and the pattern has no anchors or lookbehind, so
//! the pre-tokens after `q` do not depend on the text before it. The reference cuts are
//! tracked with [`ReferenceCutState`] across chunks, so each chunk is passed to the inner
//! tokenizer as slices of a single reference piece, which the inner encodes without any
//! cut of its own. The property tests in this module and `tests/kimi_chunked_exactness.rs`
//! check the result against a full encode on random text built from the classes above and
//! on synthetic growing-message prompts with the real Kimi K3.1 tokenizer.

use crate::tiktoken::is_python_space;

/// Bytes after a chunk's start at which the search for its end begins.
pub(crate) const CHUNK_TARGET_BYTES: usize = 8 * 1024;

/// Smallest ordinary segment, in bytes, that is cached in chunks. Shorter segments use the
/// whole-segment cache: the per-chunk lookups cost more than they save.
pub(crate) const MIN_CHUNKED_SEGMENT_BYTES: usize = 32 * 1024;

/// Longest text, in characters, the reference Kimi tokenizer passes to tiktoken at once.
const MAX_ENCODE_CHARS: u32 = 400_000;

/// Longest whitespace or non-whitespace run, in characters, the reference Kimi tokenizer
/// encodes in one piece.
const MAX_RUN_CHARS: u32 = 25_000;

/// How a tokenizer encodes ordinary (`allow_special == false`) segment text. A tokenizer
/// that returns one from [`crate::traits::Tokenizer::ordinary_segment_chunking`] lets the
/// cache split long ordinary segments into separately encoded chunks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrdinaryChunking {
    /// The Kimi BPE pattern with the reference 400,000-character and 25,000-character run
    /// cuts, whitespace classified like Python's `str.isspace`.
    KimiReference,
}

impl OrdinaryChunking {
    /// Distinguishes chunk keys of different rules or chunk sizes.
    pub(crate) fn key_tag(self) -> [u8; 2] {
        match self {
            OrdinaryChunking::KimiReference => [1, (CHUNK_TARGET_BYTES >> 10) as u8],
        }
    }
}

/// Position of the reference cut scanner (`for_each_reference_piece` in `tiktoken.rs`)
/// after some prefix of a segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ReferenceCutState {
    /// Characters since the start of the current 400,000-character piece.
    chars: u32,
    /// Class of the current run.
    run_is_space: bool,
    /// Length of the current run within the current piece, in characters.
    run_len: u32,
}

impl ReferenceCutState {
    /// Advance over `c`; true when the reference cuts the text just before `c`.
    #[inline]
    fn step(&mut self, c: char) -> bool {
        let is_space = is_python_space(c);
        let mut cut = false;
        if self.chars == MAX_ENCODE_CHARS {
            cut = true;
            self.chars = 0;
        }
        if self.chars == 0 || is_space != self.run_is_space {
            self.run_is_space = is_space;
            self.run_len = 1;
        } else {
            self.run_len += 1;
            if self.run_len > MAX_RUN_CHARS {
                cut = true;
                self.run_len = 1;
            }
        }
        self.chars += 1;
        cut
    }

    /// Split `chunk` at the reference cuts that fall inside it, starting from `self`,
    /// and call `f` on each slice in order. Leaves `self` at the end of `chunk`.
    pub(crate) fn split<'a>(&mut self, chunk: &'a str, mut f: impl FnMut(&'a str)) {
        let mut start = 0;
        for (index, c) in chunk.char_indices() {
            if self.step(c) && index > start {
                f(&chunk[start..index]);
                start = index;
            }
        }
        if start < chunk.len() {
            f(&chunk[start..]);
        }
    }
}

/// Whether the ids of `text` are those of `text[..q]` followed by those of `text[q..]`
/// for the Kimi pattern; see the module documentation. `q` must be inside `text`.
#[inline]
fn is_split_point(text: &str, q: usize) -> bool {
    let bytes = text.as_bytes();
    if q == 0 || q >= bytes.len() || !text.is_char_boundary(q) {
        return false;
    }
    if bytes[q] == b' ' {
        // `q` is a char boundary, so `text[..q]` has a last char.
        let prev = text[..q].chars().next_back().expect("q > 0");
        return !is_python_space(prev);
    }
    if bytes[q - 1] == b'\n' {
        let next = text[q..].chars().next().expect("q < len");
        return !is_python_space(next);
    }
    false
}

/// End of the chunk that starts at `from`: the first split point at least
/// [`CHUNK_TARGET_BYTES`] after `from`, or the end of `text`. A function of `text` up to
/// one character past the returned end, so a longer text that shares that prefix has the
/// same chunks up to there.
pub(crate) fn next_chunk_end(text: &str, from: usize) -> usize {
    let len = text.len();
    let mut q = from.saturating_add(CHUNK_TARGET_BYTES);
    while q < len {
        if is_split_point(text, q) {
            return q;
        }
        q += 1;
    }
    len
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cut_state_matches_reference_cuts() {
        let piece_chars = |text: &str| -> Vec<usize> {
            let mut out = Vec::new();
            let mut state = ReferenceCutState::default();
            state.split(text, |piece| out.push(piece.chars().count()));
            out
        };
        // Same cases as `test_reference_pieces_match_kimi_reference_split` in tiktoken.rs,
        // whose expected lengths come from the Python reference.
        assert_eq!(piece_chars("hello world"), vec![11]);
        assert_eq!(
            piece_chars(&"a".repeat(60_000)),
            vec![25_000, 25_000, 10_000]
        );
        assert_eq!(
            piece_chars(&("a".repeat(30_000) + &" ".repeat(30_000))),
            vec![25_000, 30_000, 5_000]
        );
        assert_eq!(
            piece_chars(&("x".repeat(25_000) + " " + &"y".repeat(25_001))),
            vec![50_001, 1]
        );
        assert_eq!(
            piece_chars(&("a".repeat(20_000) + &"\u{1c}".repeat(10_000))),
            vec![30_000]
        );
        assert_eq!(piece_chars(&"é".repeat(26_000)), vec![25_000, 1_000]);
        let chunked: String = "ab ".repeat(136_667).chars().take(410_000).collect();
        assert_eq!(piece_chars(&chunked), vec![400_000, 10_000]);
    }

    #[test]
    fn cut_state_resumes_across_chunks() {
        let text = "a".repeat(30_000) + &" ".repeat(26_000) + &"b c".repeat(140_000);
        // Start offsets of the slices `split` yields, with one state threaded through `parts`.
        let slice_starts = |parts: &[&str]| -> Vec<usize> {
            let mut state = ReferenceCutState::default();
            let mut starts = Vec::new();
            let mut rebuilt = String::new();
            let mut offset = 0;
            for part in parts {
                state.split(part, |slice| {
                    starts.push(offset + (slice.as_ptr() as usize - part.as_ptr() as usize));
                    rebuilt.push_str(slice);
                });
                offset += part.len();
            }
            assert_eq!(rebuilt, text);
            starts
        };
        let whole = slice_starts(&[&text]);
        assert!(whole.len() >= 4, "the text must exercise both cut kinds");
        for split in [1, 7_000, 25_000, 25_001, 30_000, 55_999, 300_000, 430_000] {
            let mut expected = whole.clone();
            if !expected.contains(&split) {
                expected.push(split);
                expected.sort_unstable();
            }
            assert_eq!(
                slice_starts(&[&text[..split], &text[split..]]),
                expected,
                "split {split}"
            );
        }
    }

    #[test]
    fn split_points() {
        assert!(is_split_point("ab cd", 2));
        assert!(!is_split_point("ab  cd", 3), "space after space");
        assert!(is_split_point("ab\ncd", 3));
        assert!(!is_split_point("ab\n cd", 3), "space after newline");
        assert!(!is_split_point("ab\n\ncd", 3), "newline after newline");
        assert!(is_split_point("ab\r\ncd", 4));
        assert!(!is_split_point("ab\r\ncd", 3), "inside CRLF");
        assert!(
            !is_split_point("ab\n\u{1c}cd", 3),
            "Python space after newline"
        );
        assert!(is_split_point("é d", 2));
        assert!(!is_split_point("é d", 1), "inside a character");
        assert!(!is_split_point("ab", 0));
        assert!(!is_split_point("ab", 2));
    }

    #[test]
    fn chunk_ends_are_prefix_stable() {
        let text: String = (0..20_000).map(|i| format!("w{i} ")).collect();
        let mut from = 0;
        while from < text.len() {
            let end = next_chunk_end(&text, from);
            assert!(end > from);
            if end < text.len() {
                assert_eq!(next_chunk_end(&text[..end + 1], from), end);
                assert_eq!(next_chunk_end(&(text.clone() + "tail"), from), end);
            }
            from = end;
        }
    }
}
