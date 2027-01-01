// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Byte-pair encoding of ordinary text, shared by the tokenizers that keep
//! tiktoken ranks.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use anyhow::Context as _;
use fancy_regex::Regex;
use rustc_hash::FxHashMap;
use tiktoken_rs::byte_pair_split;

use super::{Result, TokenIdType};

/// Number of independent split-regex copies the tokenizer keeps. A
/// `fancy_regex::Regex` keeps one search-cache pool; threads other than its
/// owner contend on it, so a shared copy stops scaling past a few concurrent
/// encodes. Same scheme as tiktoken's `regex_tls`.
const SPLIT_REGEX_COPY_COUNT: usize = 128;

/// `byte_pair_split` was faster up to 64 bytes and the heap from 256; between
/// them it depended on the text.
const HEAP_MERGE_MIN_BYTES: usize = 256;

/// The splits of `byte_pair_split`, for a non-empty piece and unique ranks, in
/// O(n log n) heap steps that each look up at most two adjacent tokens. Merges
/// the lowest rank first, and the leftmost on a tie.
pub(crate) fn heap_byte_pair_split<'a>(
    piece: &'a [u8],
    ranks: &FxHashMap<Vec<u8>, TokenIdType>,
) -> Vec<&'a [u8]> {
    let len = piece.len();
    // Parts form a linked list keyed by start byte. `next[i]` is where part `i`
    // ends, and `pair_rank[i]` ranks part `i` joined with the part after it.
    let mut next: Vec<usize> = (1..=len).collect();
    let mut prev: Vec<usize> = (0..len).map(|i| i.saturating_sub(1)).collect();
    let rank_at = |next: &[usize], i: usize| {
        let end = *next.get(next[i])?;
        // `byte_pair_split` reads the maximum rank as "no merge".
        let rank = ranks.get(&piece[i..end]).copied();
        rank.filter(|&rank| rank != TokenIdType::MAX)
    };
    let mut pair_rank: Vec<_> = (0..len).map(|i| rank_at(&next, i)).collect();
    let mut heap: BinaryHeap<_> = (0..len)
        .filter_map(|i| Some(Reverse((pair_rank[i]?, i))))
        .collect();
    while let Some(Reverse((rank, i))) = heap.pop() {
        // A merge leaves the entries of the pairs it replaced in the heap.
        if pair_rank[i] != Some(rank) {
            continue;
        }
        let merged = next[i];
        pair_rank[merged] = None;
        next[i] = next[merged];
        if let Some(prev) = prev.get_mut(next[i]) {
            *prev = i;
        }
        for start in [prev[i], i] {
            pair_rank[start] = rank_at(&next, start);
            heap.extend(pair_rank[start].map(|rank| Reverse((rank, start))));
        }
    }
    std::iter::successors(Some(0), |&start| Some(next[start]).filter(|&end| end < len))
        .map(|start| &piece[start..next[start]])
        .collect()
}

/// The split pattern of Mistral Large 4. It splits a run of digits into groups of three,
/// counted from its end. Each match looks ahead over the rest of the run, so a long run
/// takes quadratic time.
const DIGIT_GROUPS_PATTERN: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|",
    r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}|",
    r" ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
);

fn thread_slot() -> usize {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    thread_local! {
        static SLOT: usize = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    SLOT.with(|slot| *slot)
}

/// Encodes ordinary text to the ids of `CoreBPE::encode_ordinary`, which keeps
/// its ranks private, takes quadratic time on a long piece and panics when the
/// split regex fails.
pub(crate) struct OrdinaryEncoder {
    split_regexes: Box<[Regex]>,
    /// Matches a run of digits, for [`DIGIT_GROUPS_PATTERN`] only. With it, the groups after
    /// the first are taken without the split regex.
    digit_run: Option<Regex>,
    pub(crate) token_ids: FxHashMap<Vec<u8>, TokenIdType>,
}

impl OrdinaryEncoder {
    pub(crate) fn new(pattern: Regex, token_ids: FxHashMap<Vec<u8>, TokenIdType>) -> Self {
        Self {
            digit_run: (pattern.as_str() == DIGIT_GROUPS_PATTERN)
                .then(|| Regex::new(r"^\p{N}+").expect("valid regex")),
            split_regexes: vec![pattern; SPLIT_REGEX_COPY_COUNT].into(),
            token_ids,
        }
    }

    pub(crate) fn encode_into(&self, input: &str, token_ids: &mut Vec<TokenIdType>) -> Result<()> {
        let split_regex = &self.split_regexes[thread_slot() % self.split_regexes.len()];
        let mut matches = split_regex.find_iter(input);
        let mut groups = "";
        loop {
            let bytes = if groups.is_empty() {
                let Some(piece) = matches.next() else { break };
                let piece = piece.context("Failed to match the split regex")?;
                let rest = &matches.text()[piece.start()..];
                if let Some(digit_run) = &self.digit_run
                    && piece.as_str().starts_with(char::is_numeric)
                    && let Some(run) = digit_run.find(rest)?
                {
                    // The match left a multiple of three digits, so they are groups of three.
                    // The pattern never looks behind, so matching can restart after them.
                    groups = &run.as_str()[piece.as_str().len()..];
                    matches = split_regex.find_iter(&rest[run.end()..]);
                }
                piece.as_str().as_bytes()
            } else {
                let end = groups.chars().take(3).map(char::len_utf8).sum();
                let (group, rest) = groups.split_at(end);
                groups = rest;
                group.as_bytes()
            };
            if let Some(&id) = self.token_ids.get(bytes) {
                token_ids.push(id);
                continue;
            }
            anyhow::ensure!(
                bytes.len() > 1,
                "the split regex matched {bytes:?}, which has no token"
            );
            let parts = if bytes.len() < HEAP_MERGE_MIN_BYTES {
                byte_pair_split(bytes, &self.token_ids)
            } else {
                heap_byte_pair_split(bytes, &self.token_ids)
            };
            for part in parts {
                let id = self.token_ids.get(part);
                token_ids.push(*id.with_context(|| format!("no token for bytes {part:?}"))?);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encoder(pattern: &str) -> OrdinaryEncoder {
        let tokens = (0..=255u8).map(|byte| vec![byte]);
        let tokens =
            tokens.chain(["77", "777", "٣٣", "٣٣٣"].map(|token| token.as_bytes().to_vec()));
        OrdinaryEncoder::new(Regex::new(pattern).unwrap(), tokens.zip(0..).collect())
    }

    fn encode(encoder: &OrdinaryEncoder, text: &str) -> Vec<TokenIdType> {
        let mut ids = Vec::new();
        encoder.encode_into(text, &mut ids).unwrap();
        ids
    }

    #[test]
    fn digit_groups_match_the_split_regex() {
        let fast = encoder(DIGIT_GROUPS_PATTERN);
        let mut plain = encoder(DIGIT_GROUPS_PATTERN);
        plain.digit_run = None;
        for len in 1..40 {
            let run = "7".repeat(len);
            for text in [
                format!("a{run} {run}b"),
                format!("{run}٣{run}\u{16FF4}{run}"),
            ] {
                let text = text.replace('7', "٣") + &text;
                assert_eq!(encode(&fast, &text), encode(&plain, &text), "{text}");
            }
        }
        // Matching every group with the regex takes minutes here.
        let start = std::time::Instant::now();
        assert_eq!(encode(&fast, &"7".repeat(300_000)), vec![257; 100_000]);
        assert_eq!(encode(&fast, &"٣".repeat(300_000)), vec![259; 100_000]);
        assert!(start.elapsed().as_secs() < 30, "{:?}", start.elapsed());

        // In another pattern the digits after a match need not be groups of three.
        let other = encoder(&format!("7|{DIGIT_GROUPS_PATTERN}"));
        assert_eq!(encode(&other, "7777"), [55; 4]);
    }
}
