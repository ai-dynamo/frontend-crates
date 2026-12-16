// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// SPDX-FileCopyrightText: Copyright (c) 2024 Simo Lin, Chang Su, Keyang Ru (llm-tokenizer authors)
//
// Portions adapted from sgl-project/llm-tokenizer v1.3.2 (Apache-2.0).
// Upstream: https://github.com/lightseekorg/smg
// Modifications: removed L0 layer, removed `add_special_tokens` plumbing (Dynamo's
// `Encoder::encode` has no such flag), dropped fingerprinting, retargeted onto
// `crate::traits::Tokenizer`.

//! Tokenizer caching layer (L1: prefix matching at special-token boundaries).
//!
//! Wraps a cache-compatible [`Tokenizer`] in a cache that records prefix
//! tokenizations at every special-token boundary. On a hit, the cached prefix
//! tokens are merged with a fresh encode of the trailing suffix only — turning
//! O(N) tokenization work into O(suffix_len) when prompts share a system prefix.
//! With [`CachedTokenizer::with_extend`] the cache records the spans of text between
//! boundaries instead (see Configuration), and `encode_segments` caches segments.
//!
//! # Correctness
//!
//! Boundaries are taken **only** at positions immediately following a registered
//! special token (e.g. `<|im_start|>`, `<|im_end|>`, `<s>`, `</s>`), and for span
//! entries also following an added token the tokenizer reports as an equally safe cut
//! ([`PrefixSplitRules::extra_cut_tokens`]). Special tokens
//! are atomic in BPE (`special: true, normalized: false`), so splitting there
//! preserves the invariant `tokenize(prefix) + tokenize(suffix) == tokenize(prefix + suffix)`.
//! No fallback to whitespace or punctuation — better to miss than to corrupt.
//! Callers must supply actual atomic special tokens recognized by the inner tokenizer;
//! adding arbitrary strings to the boundary list is unsafe.
//!
//! Atomicity alone is insufficient when registered special-token strings can overlap.
//! [`CachedTokenizer::new`] disables L1 for such sets because the boundary scanner could
//! otherwise split inside the token selected by the underlying tokenizer.
//!
//! Where the tokenizer reports its whole added vocabulary
//! ([`crate::traits::PrefixSplitRules::match_vocabulary`]) the cache keeps L1 for such
//! a set: it finds boundaries with the same leftmost-longest scan over that vocabulary
//! the tokenizer runs, so a boundary is always the end of a match the tokenizer made.
//! It scans the same way when a registered token can overlap an added token it was not
//! given.
//!
//! Tokenizers whose specials change the text around them report how through
//! [`Tokenizer::prefix_split_rules`]; the cache moves or skips boundaries to match.
//! Through the same rules a tokenizer names added tokens that are not `special: true`
//! but are matched atomically and cannot be overlapped by another added token
//! ([`crate::traits::PrefixSplitRules::extra_cut_tokens`], e.g. `<tool_call>`); span
//! entries are cut after those too.
//!
//! # Storage normalization
//!
//! When L1 is enabled, **every** `encode` returns [`Encoding::Sp`] (token-ids only) —
//! hits merge cached prefix ids with a fresh suffix encode, and misses assemble the ids
//! from the per-boundary segment encodes (see [`L1Cache::populate_and_encode`]) — even
//! when the inner tokenizer would have produced [`Encoding::Hf`] (rich offsets/attention/
//! etc). All current downstream consumers in Dynamo only call [`Encoding::token_ids`], so
//! this lossy normalization is safe; revisit if a caller starts reading offsets or
//! attention masks from encodings produced through the cache.
//!
//! # Configuration
//!
//! - `special_tokens: Vec<String>` — must be supplied at construction (the
//!   [`Tokenizer`] trait is intentionally minimal and does not expose them).
//!   An empty list disables L1: `encode`/`encode_batch` short-circuit straight
//!   to the inner tokenizer with no lookup, no miss-counter bump, and no
//!   insert attempt. A list whose members can overlap disables L1 identically,
//!   unless the tokenizer reports its whole added vocabulary (see Correctness).
//! - `encode_segments` caches whole segments instead of prefixes: each segment of at
//!   least 128 bytes is keyed by its exact text and `allow_special` flag (a key space
//!   disjoint from prefix keys), so every turn of a multi-turn conversation re-encodes
//!   only its new segments. Flattening segments for prefix matching would discard their
//!   special-token trust boundaries, and segment caching never needs to: backends
//!   encode segments independently. Shorter segments (control markers, and the short
//!   texts a native formatter puts between them) are encoded in contiguous runs; a run
//!   is packed into groups of at least 512 bytes and each group is cached under its
//!   segments' texts and flags. The last group of a run can be smaller: before a longer
//!   segment it is cached as it is, at the end of the prompt it still grows and is not
//!   cached. For a tokenizer that takes the prefix cache, segments are cached only
//!   while L1 is active (a non-empty special-token set without unresolved overlaps), so
//!   an empty set still disables all caching.
//! - A tokenizer that cannot take the prefix cache but encodes segments independently
//!   ([`Tokenizer::validate_segment_cache`], e.g. tekken) gets the segment cache alone,
//!   whatever the special-token set: `encode` passes through, `encode_segments` caches
//!   as above.
//! - A segment that allows special tokens also shares `encode`'s prefix entries, where
//!   the backend encodes it as `encode` does its text
//!   ([`Tokenizer::validate_segment_prefix_cache`]). A prompt's last such segment grows
//!   with the conversation, so it is looked up by prefix only; an earlier one that misses
//!   by its exact text continues from its longest cached prefix.
//! - With [`CachedTokenizer::with_extend`], `encode` and those segments keep one entry
//!   per span of text between boundaries (at least 128 bytes each) instead of one entry
//!   per prefix. A later turn of the conversation finds every earlier span and stores
//!   only its new ones, so the stored ids grow with the conversation's length, not with
//!   its square. The text after the last cut grows with the conversation and is encoded
//!   without an entry (in a segment that is not the prompt's last it is complete, and
//!   cached from 128 bytes), so a text with no cut after its first 128 bytes is not
//!   cached at all.
//! - Long ordinary segments (`allow_special == false`, at least 32 KiB) are cached in
//!   chunks instead of whole when the inner tokenizer declares an
//!   [`OrdinaryChunking`] rule: each chunk is keyed by the digest of the segment prefix
//!   that ends at it, so a message that grows every turn reuses all chunks of the
//!   previous turn's text and encodes only the junction chunk and the new text. See
//!   `chunked.rs` for the split points and why they are exact. [`CachedTokenizer::with_chunking`]
//!   turns this off.
//! - `max_memory_bytes` — token-ID payload byte budget, excluding keys and metadata.
//!   An entry counts as at least 128 bytes, so the budget also bounds their number.
//!   Moka shares admission and eviction via W-TinyLFU. Deferred maintenance makes the
//!   capacity approximate; it is not a limit on total process memory.
//! - [`CachedTokenizer::new`] owns a private cache. [`CachedTokenizer::new_with_cache`]
//!   shares storage across wrappers; entries survive a wrapper being dropped while
//!   shared storage remains alive. Equal namespaces must identify identical tokenizer
//!   behavior, including tokenizer files, backend, and options that affect token IDs.
//!
//! # Provenance
//!
//! Adapted from `llm-tokenizer` v1.3.2 (`cache/l1.rs`, `cache/mod.rs`). L0 and
//! upstream fingerprinting were dropped; L1 covers the multi-turn-chat workload.
//! Shared caches use caller-supplied namespaces to separate tokenizer identities.

pub(crate) mod chunked;
mod l1;

use std::{collections::HashSet, sync::Arc};

pub use chunked::OrdinaryChunking;
use chunked::{MIN_CHUNKED_SEGMENT_BYTES, ReferenceCutState, next_chunk_end};
pub(crate) use l1::{AddedTokenInfo, added_token_rules};
use l1::{Blake3Hash, PrefixLookup};
pub use l1::{
    CacheEventFn, L1Cache, L1CacheStats, SharedTokenizerCache, SharedTokenizerCacheStats,
};

use crate::{
    EncodeSegment, Encoding, Result, TokenIdType,
    traits::{DecodeResult, Decoder, Encoder, PrefixSplitRules, Tokenizer},
};

/// Smallest segment (in bytes) that [`CachedTokenizer::encode_segments`] caches by
/// itself, and smallest span of text between boundaries that gets an entry. Shorter
/// segments, such as control markers, are cached in packed runs.
const MIN_CACHED_SEGMENT_BYTES: usize = 128;

/// Runs of shorter segments are packed into groups of at least this many bytes, and
/// each group is cached. Large enough that a group costs more to encode than to look up.
/// The last group of a run between two longer segments can be smaller.
const PACKED_GROUP_BYTES: usize = 512;

/// Whether `token` may end in a word character as a `single_word` added token sees one.
/// Only ASCII punctuation and whitespace are taken as certainly not one.
fn ends_like_a_word(token: &str) -> bool {
    token
        .chars()
        .next_back()
        .is_some_and(|last| !last.is_ascii() || last.is_ascii_alphanumeric() || last == '_')
}

/// What one encode has taken from the cache so far.
#[derive(Default)]
struct CacheUse {
    cached_tokens: usize,
    looked_up: bool,
    hit: bool,
}

/// Token-level cache usage for one successful encode.
///
/// A partial cache hit reports both tokens taken from entries and freshly encoded ones.
/// Their sum always equals the number of tokens returned by the encode operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheTokenUsage {
    /// Tokens returned from cache entries.
    pub cached_tokens: usize,
    /// Tokens freshly encoded.
    pub uncached_tokens: usize,
}

/// Optional observer for token-level cache usage.
pub type CacheTokenUsageFn = Arc<dyn Fn(CacheTokenUsage) + Send + Sync>;

/// Caching wrapper around an inner tokenizer.
///
/// Implements [`Encoder`], [`Decoder`], and [`Tokenizer`]; decode calls pass
/// through to the inner tokenizer (decoding is fast and rarely repeated).
pub struct CachedTokenizer {
    inner: Arc<dyn Tokenizer>,
    l1: L1Cache,
    l1_enabled: bool,
    /// Segments that allow special tokens share `encode`'s prefix entries.
    segment_prefixes: bool,
    /// Rule for caching long ordinary segments in chunks; `None` caches them whole.
    chunking: Option<OrdinaryChunking>,
    /// `encode_segments` caches: L1 is active, or the inner tokenizer takes the segment
    /// cache alone.
    segments_enabled: bool,
    /// [`Self::with_extend`]: one entry per span of text between boundaries instead of
    /// one entry per prefix.
    span_entries: bool,
    /// Called once after every successful encode that went through the cache.
    token_observer: Option<CacheTokenUsageFn>,
}

impl CachedTokenizer {
    /// Construct a cached tokenizer.
    ///
    /// `special_tokens` is the list of atomic special-token strings the inner
    /// tokenizer recognizes (typically extracted via the HuggingFace tokenizer's
    /// `get_added_tokens_decoder()` filtering by `special == true`). An empty list
    /// disables L1 — `encode`/`encode_batch` short-circuit to the inner tokenizer
    /// without touching the cache or its counters. An overlapping token set also disables
    /// L1, with a warning, because its boundaries are ambiguous, unless the inner tokenizer
    /// reports its whole added vocabulary for the cache to scan.
    ///
    /// `max_memory_bytes` is the private token-ID payload byte budget. Moka defers
    /// eviction, so the budget is approximate and excludes keys and metadata.
    ///
    /// # Errors
    ///
    /// Returns the inner tokenizer's [`Tokenizer::validate_segment_cache`] error when it
    /// takes neither the prefix cache nor the segment cache alone.
    pub fn new(
        inner: Arc<dyn Tokenizer>,
        special_tokens: Vec<String>,
        max_memory_bytes: usize,
    ) -> Result<Self> {
        Self::build(inner, special_tokens, || {
            L1Cache::new(max_memory_bytes, Vec::new())
        })
    }

    /// Construct a tokenizer using shared storage and a caller-supplied namespace.
    ///
    /// Equal namespaces share entries and must describe identical tokenizer behavior,
    /// including tokenizer files, backend, and encoding options. Different namespaces
    /// compete for the same byte budget but cannot reuse each other's token IDs.
    /// Entries survive this wrapper being dropped while the shared cache remains alive.
    /// The eligibility checks are the same as [`Self::new`].
    ///
    /// # Errors
    ///
    /// As [`Self::new`].
    pub fn new_with_cache(
        inner: Arc<dyn Tokenizer>,
        special_tokens: Vec<String>,
        shared_cache: SharedTokenizerCache,
        namespace: &[u8],
    ) -> Result<Self> {
        Self::build(inner, special_tokens, || {
            L1Cache::new_with_cache(shared_cache, Vec::new(), namespace)
        })
    }

    fn build(
        inner: Arc<dyn Tokenizer>,
        mut special_tokens: Vec<String>,
        make_cache: impl FnOnce() -> L1Cache,
    ) -> Result<Self> {
        // A tokenizer that cannot take the prefix cache may still report segment caching
        // as exact; `encode_segments` alone is cached then, whatever the special tokens.
        let prefix_cache = inner.validate_prefix_cache().is_ok();
        let segment_cache = match inner.validate_segment_cache() {
            Ok(()) => true,
            Err(error) if !prefix_cache => return Err(error),
            Err(_) => false,
        };
        if !prefix_cache {
            special_tokens.clear();
        }
        special_tokens.retain(|token| !token.is_empty());
        let rules = inner.prefix_split_rules();

        // Overlapping matches can create a cache boundary inside a token selected by the
        // inner tokenizer: two of the given tokens can overlap, or one of them (or the
        // whitespace it takes) and an added token the cache was not given. If the tokenizer reports its whole added
        // vocabulary and every special token is part of it, the cache finds boundaries
        // with the tokenizer's own leftmost-longest scan, which cannot. Otherwise
        // preserve correctness by bypassing this optional optimization where the given
        // tokens overlap each other.
        let overlap = l1::first_unsafe_overlap(&special_tokens);
        let reported = rules.match_vocabulary.as_ref().filter(|vocabulary| {
            let vocabulary: HashSet<&str> = vocabulary.iter().map(String::as_str).collect();
            special_tokens
                .iter()
                .all(|token| vocabulary.contains(token.as_str()))
        });
        let scan = reported.filter(|vocabulary| {
            overlap.is_some() || {
                let given: HashSet<&str> = special_tokens.iter().map(String::as_str).collect();
                let extra: HashSet<&str> =
                    rules.extra_cut_tokens.iter().map(String::as_str).collect();
                let ungiven = || {
                    vocabulary
                        .iter()
                        .map(String::as_str)
                        .filter(|token| !given.contains(token))
                };
                // An `rstrip` token takes the whitespace an added token after it starts
                // with. The tokenizer has checked its extra cut tokens for overlaps.
                let takes_whitespace = special_tokens
                    .iter()
                    .any(|token| rules.rstrip.contains(token));
                let others: Vec<&str> = ungiven().filter(|token| !extra.contains(token)).collect();
                (takes_whitespace && ungiven().any(|token| token.starts_with(char::is_whitespace)))
                    || l1::any_can_overlap(&special_tokens, &others)
            }
        });
        let overlapping_specials = match overlap {
            Some(_) if scan.is_some() => false,
            Some((first, second)) => {
                tracing::warn!(
                    target: "tokenizer",
                    first_token = first,
                    second_token = second,
                    special_token_count = special_tokens.len(),
                    "special tokens can overlap; tokenizer prefix cache disabled"
                );
                true
            }
            None => false,
        };

        // A `single_word` token next to a word character is not a special token, so it is
        // never a safe split point. Drop it only after the overlap check above. The start
        // of a text counts as a word boundary, so a cut right after a word character
        // would let a `single_word` token match in the suffix that the whole text rules
        // out: no cut after such a token either.
        let is_cut = |token: &String| {
            !rules.single_word.contains(token)
                && (rules.single_word.is_empty() || !ends_like_a_word(token))
        };
        // The others are still matched, so that no cut is made into one of them.
        let (special_tokens, uncut_tokens): (Vec<String>, Vec<String>) =
            special_tokens.into_iter().partition(is_cut);

        let l1_enabled = !special_tokens.is_empty() && !overlapping_specials;
        let mut l1 = make_cache();
        if l1_enabled {
            // Span entries are also cut after added tokens that are not special tokens.
            // Prefix entries are not: every further cut is one more copy of the prefix.
            let mut span_cuts = special_tokens.clone();
            if let Some(vocabulary) = scan {
                // The scan ends every match where the tokenizer does, so a cut after any
                // added token is exact. `rstrip` tokens and whitespace runs are not
                // worth one.
                span_cuts.extend(
                    vocabulary
                        .iter()
                        .filter(|token| {
                            is_cut(token)
                                && !rules.rstrip.contains(token)
                                && !token.trim().is_empty()
                        })
                        .cloned(),
                );
                l1.scan_vocabulary(vocabulary, &special_tokens, &span_cuts);
            } else {
                // The boundary search skips ahead to the bytes a token can start with.
                // An extra token that starts with another byte (GLM's `/nothink`) would
                // make it stop at every such byte of the prompt, so it is left out.
                let first_bytes: HashSet<u8> = special_tokens
                    .iter()
                    .filter_map(|token| token.as_bytes().first().copied())
                    .collect();
                // The tokenizer has checked an extra token against its vocabulary. Given
                // tokens that are not known to be part of it are checked here. Before a
                // first word a cut also needs the next token to be matched right there,
                // which is known only of reported tokens: no extra cuts otherwise.
                let unreported: Vec<&str> = match reported {
                    Some(_) => Vec::new(),
                    None => special_tokens
                        .iter()
                        .chain(&uncut_tokens)
                        .map(String::as_str)
                        .collect(),
                };
                let extra_cuts = reported.is_some() || rules.first_word_marker.is_none();
                span_cuts.extend(
                    rules
                        .extra_cut_tokens
                        .iter()
                        .filter(|_| extra_cuts)
                        .filter(|token| {
                            let starts_like_special = token
                                .as_bytes()
                                .first()
                                .is_some_and(|byte| first_bytes.contains(byte));
                            starts_like_special
                                && is_cut(token)
                                && !special_tokens.contains(token)
                                && l1::cannot_overlap(token, &unreported)
                        })
                        .cloned(),
                );
                l1.cut_after(&special_tokens, &span_cuts, &uncut_tokens);
            }
        }
        let segment_prefixes = l1_enabled && inner.validate_segment_prefix_cache().is_ok();
        let chunking = if l1_enabled {
            inner.ordinary_segment_chunking()
        } else {
            None
        };
        // The cache keeps the rules it cuts by; the token lists were only for this setup.
        l1.split_rules = PrefixSplitRules {
            single_word: Vec::new(),
            extra_cut_tokens: Vec::new(),
            match_vocabulary: None,
            ..rules
        };
        Ok(Self {
            inner,
            l1,
            l1_enabled,
            segment_prefixes,
            chunking,
            segments_enabled: segment_cache && (l1_enabled || !prefix_cache),
            span_entries: false,
            token_observer: None,
        })
    }

    /// Reuse across the turns of a growing conversation. When on, the cache keeps one
    /// entry per span of text between boundaries instead of one entry per prefix, so
    /// each turn finds every span an earlier turn stored and adds only its new ones:
    /// per-turn tokenization cost stops growing with conversation length, and so does
    /// what a turn adds to the cache. A span is at least 128 bytes: a boundary closer
    /// than that to the previous cut is passed over. The text after the last cut is
    /// encoded without an entry, except in a segment that is not the prompt's last.
    /// Default off: prefixes are stored on a full miss only.
    pub fn with_extend(mut self, enabled: bool) -> Self {
        self.span_entries = enabled;
        self
    }

    /// Allow or forbid caching long ordinary segments in chunks. Default on when the inner
    /// tokenizer declares an [`OrdinaryChunking`] rule; turning it on never adds a rule.
    pub fn with_chunking(mut self, enabled: bool) -> Self {
        if !enabled {
            self.chunking = None;
        }
        self
    }

    /// The chunking rule in force, if any.
    pub fn chunking(&self) -> Option<OrdinaryChunking> {
        self.chunking
    }

    /// Encode one long ordinary segment through the chunk cache, appending its ids to
    /// `ids`. Returns the number of ids that came from the cache and whether any did.
    fn encode_chunked(
        &self,
        rule: OrdinaryChunking,
        text: &str,
        ids: &mut Vec<TokenIdType>,
    ) -> Result<(usize, bool)> {
        // Kimi averages about four bytes per token on prose; reserve once so the cached
        // chunks are copied into the output a single time.
        ids.reserve(text.len() / 3);
        let mut hasher = self.l1.chunk_hasher(rule);
        let mut state = ReferenceCutState::default();
        let mut cached_tokens = 0;
        let mut hit = false;
        let mut from = 0;
        while from < text.len() {
            let end = next_chunk_end(text, from);
            let chunk = &text[from..end];
            hasher.update(chunk.as_bytes());
            let key = *hasher.finalize().as_bytes();
            if let Some((tokens, next_state)) = self.l1.get_chunk(&key) {
                ids.extend_from_slice(&tokens);
                cached_tokens += tokens.len();
                hit = true;
                state = next_state;
            } else {
                let start = ids.len();
                let mut error = None;
                // Each slice lies inside one reference piece, so the inner tokenizer
                // encodes it without cuts of its own.
                state.split(chunk, |piece| {
                    if error.is_some() {
                        return;
                    }
                    match self
                        .inner
                        .encode_segments(&[EncodeSegment::new(piece, false)])
                    {
                        Ok(encoding) => ids.extend_from_slice(encoding.token_ids()),
                        Err(err) => error = Some(err),
                    }
                });
                if let Some(err) = error {
                    return Err(err);
                }
                self.l1.insert_chunk(key, ids[start..].into(), state);
            }
            from = end;
        }
        Ok((cached_tokens, hit))
    }

    /// Install hit/miss callbacks so each L1 lookup pushes an event into the
    /// supplied closures (e.g. `Prometheus::Counter::inc`). Replaces any
    /// previously-set observer.
    pub fn with_observer(mut self, on_hit: CacheEventFn, on_miss: CacheEventFn) -> Self {
        self.l1.set_observer(on_hit, on_miss);
        self
    }

    /// Install a callback that receives exact cached and uncached token counts after each
    /// successful encode that went through the cache. A partial hit reports both
    /// categories, which lets consumers maintain token-level cache totals and derive a
    /// reuse ratio. Replaces any previously-set token observer.
    ///
    /// This observer is not called for an encode that passes straight through (`encode`
    /// with L1 disabled, e.g. by an empty special-token set; `encode_segments` when
    /// segments are not cached either) or when encoding returns an error.
    pub fn with_token_observer(mut self, observer: CacheTokenUsageFn) -> Self {
        self.token_observer = Some(observer);
        self
    }

    fn observe_token_usage(&self, cached_tokens: usize, total_tokens: usize) {
        if let Some(observer) = &self.token_observer {
            let uncached_tokens = total_tokens
                .checked_sub(cached_tokens)
                .expect("cached token count cannot exceed total token count");
            observer(CacheTokenUsage {
                cached_tokens,
                uncached_tokens,
            });
        }
    }

    /// The tokens of `input` after `lookup`, which must be this input's, and how many
    /// of them the cache held.
    fn encode_after_lookup(
        &self,
        input: &str,
        lookup: PrefixLookup,
    ) -> Result<(Vec<TokenIdType>, usize)> {
        let matched = match lookup {
            PrefixLookup::Hit(matched) => matched,
            PrefixLookup::Miss(prefix_hashes) => {
                let ids = self.l1.populate_and_encode_with_hashes(
                    input,
                    prefix_hashes.into_iter(),
                    self.inner.as_ref(),
                )?;
                return Ok((ids, 0));
            }
        };

        let cached_tokens = matched.tokens.len();
        let suffix_enc = self.inner.encode(&input[matched.prefix_len..])?;
        // Reserve once to avoid copying the cached prefix during vector growth.
        let mut ids: Vec<TokenIdType> =
            Vec::with_capacity(matched.tokens.len() + suffix_enc.token_ids().len());
        ids.extend_from_slice(&matched.tokens);
        ids.extend_from_slice(suffix_enc.token_ids());
        Ok((ids, cached_tokens))
    }

    /// Append the tokens stored under `key`, or else those `encode` returns, which are
    /// then stored.
    fn entry_or_encode(
        &self,
        key: Blake3Hash,
        ids: &mut Vec<TokenIdType>,
        cache_use: &mut CacheUse,
        encode: impl FnOnce(&mut CacheUse) -> Result<Arc<[TokenIdType]>>,
    ) -> Result<()> {
        cache_use.looked_up = true;
        if let Some(tokens) = self.l1.get(&key) {
            cache_use.hit = true;
            cache_use.cached_tokens += tokens.len();
            ids.extend_from_slice(&tokens);
        } else {
            let tokens = encode(cache_use)?;
            ids.extend_from_slice(&tokens);
            self.l1.insert(key, tokens);
        }
        Ok(())
    }

    /// Append the ids the inner `encode` gives `text`, from one cache entry per span
    /// between boundaries. A boundary less than [`MIN_CACHED_SEGMENT_BYTES`] after the
    /// previous cut is passed over. `may_grow`: the text after the last cut is the part
    /// that grows with the conversation, and gets no entry.
    fn span_ids(
        &self,
        text: &str,
        may_grow: bool,
        ids: &mut Vec<TokenIdType>,
        cache_use: &mut CacheUse,
    ) -> Result<()> {
        let mut cached = |span: &str, ids: &mut Vec<TokenIdType>| {
            self.entry_or_encode(self.l1.span_key(span), ids, cache_use, |_| {
                Ok(self.inner.encode(span)?.token_ids().into())
            })
        };
        let mut start = 0;
        for boundary in self.l1.span_boundaries(text) {
            if boundary - start < MIN_CACHED_SEGMENT_BYTES {
                continue;
            }
            cached(&text[start..boundary], ids)?;
            start = boundary;
        }
        // Never empty after a cut: a boundary is before the end of the text.
        let tail = &text[start..];
        if !may_grow && tail.len() >= MIN_CACHED_SEGMENT_BYTES {
            cached(tail, ids)?;
        } else {
            ids.extend_from_slice(self.inner.encode(tail)?.token_ids());
        }
        Ok(())
    }

    /// Append the ids of a run of segments shorter than [`MIN_CACHED_SEGMENT_BYTES`].
    /// The run is packed into groups of consecutive segments of at least
    /// [`PACKED_GROUP_BYTES`] and each group is cached. `may_grow`: the run ends the
    /// prompt, so its last, incomplete group grows next turn and gets no entry. A run
    /// between two longer segments is complete, and its last group is cached at any
    /// size: it is mostly the same few control markers in every prompt.
    fn encode_short_run(
        &self,
        run: &[EncodeSegment<'_>],
        may_grow: bool,
        ids: &mut Vec<TokenIdType>,
        cache_use: &mut CacheUse,
    ) -> Result<()> {
        let mut start = 0;
        let mut bytes = 0;
        for (index, segment) in run.iter().enumerate() {
            bytes += segment.text.len();
            let full = bytes >= PACKED_GROUP_BYTES;
            if !full && index + 1 < run.len() {
                continue;
            }
            let group = &run[start..=index];
            start = index + 1;
            bytes = 0;
            if !full && may_grow {
                ids.extend_from_slice(self.inner.encode_segments(group)?.token_ids());
                continue;
            }
            self.entry_or_encode(self.l1.packed_key(group), ids, cache_use, |_| {
                Ok(self.inner.encode_segments(group)?.token_ids().into())
            })?;
        }
        Ok(())
    }

    /// Wrapper-local hits/misses and namespace-wide entries and the bytes they count
    /// against the budget (token ids, at least 128 bytes an entry).
    /// Shared storage statistics scan the namespace; private caches use Moka's totals.
    /// Results can change under concurrent writes. Disabled wrappers report zeroes.
    pub fn cache_stats(&self) -> L1CacheStats {
        if self.l1_enabled || self.segments_enabled {
            self.l1.stats()
        } else {
            L1CacheStats::default()
        }
    }

    /// Access the underlying tokenizer (e.g. for downcasting to a concrete type).
    pub fn inner(&self) -> &Arc<dyn Tokenizer> {
        &self.inner
    }
}

impl Encoder for CachedTokenizer {
    fn encode(&self, input: &str) -> Result<Encoding> {
        if !self.l1_enabled {
            return self.inner.encode(input);
        }

        if self.span_entries {
            let mut ids: Vec<TokenIdType> = Vec::with_capacity(input.len() / 4);
            let mut cache_use = CacheUse::default();
            self.span_ids(input, true, &mut ids, &mut cache_use)?;
            self.l1.record_lookup(cache_use.hit);
            self.observe_token_usage(cache_use.cached_tokens, ids.len());
            return Ok(Encoding::Sp(ids));
        }

        let (ids, cached_tokens) = self.encode_after_lookup(input, self.l1.lookup_prefix(input))?;
        self.observe_token_usage(cached_tokens, ids.len());
        Ok(Encoding::Sp(ids))
    }

    fn encode_batch(&self, inputs: &[&str]) -> Result<Vec<Encoding>> {
        // True passthrough when L1 is disabled — delegate to the inner's native
        // batch path (which may be rayon-parallel for HF) instead of falling
        // through per-item.
        if !self.l1_enabled {
            return self.inner.encode_batch(inputs);
        }

        // Per-item cache lookup — do NOT delegate to inner.encode_batch, which would
        // bypass the cache. Sequential iteration is fine; if rayon is added later it
        // belongs here, not inside `encode`.
        inputs.iter().map(|&i| self.encode(i)).collect()
    }

    fn encode_segments(&self, segments: &[EncodeSegment<'_>]) -> Result<Encoding> {
        if !self.segments_enabled {
            return self.inner.encode_segments(segments);
        }

        // Exactness assumes the inner tokenizer applies no truncation or padding to
        // the joined ids (HF `post_process` and fastokens `encode_segments` do,
        // whatever `add_special_tokens` says). Prefix caching relies on the same
        // assumption: HF rejects caching when either is set, and `FastTokenizer`
        // drops both at load.
        let bytes: usize = segments.iter().map(|segment| segment.text.len()).sum();
        let mut ids: Vec<TokenIdType> = Vec::with_capacity(bytes / 4);
        let mut cache_use = CacheUse::default();
        let mut run_start = 0;
        for (index, segment) in segments.iter().enumerate() {
            if segment.text.len() < MIN_CACHED_SEGMENT_BYTES {
                continue;
            }
            if run_start < index {
                self.encode_short_run(
                    &segments[run_start..index],
                    false,
                    &mut ids,
                    &mut cache_use,
                )?;
            }
            run_start = index + 1;
            cache_use.looked_up = true;
            let by_prefix = self.segment_prefixes && segment.allow_special;
            if let Some(rule) = self.chunking
                && !segment.allow_special
                && segment.text.len() >= MIN_CHUNKED_SEGMENT_BYTES
            {
                let (chunk_cached, chunk_hit) =
                    self.encode_chunked(rule, segment.text, &mut ids)?;
                cache_use.cached_tokens += chunk_cached;
                cache_use.hit |= chunk_hit;
                continue;
            }
            let last = index + 1 == segments.len();
            if by_prefix && self.span_entries {
                // The span entries `encode` keeps, so a conversation that changes
                // between one text and segments does not start over. Only the prompt's
                // last segment grows; an earlier one is complete.
                self.span_ids(segment.text, last, &mut ids, &mut cache_use)?;
                continue;
            }
            if by_prefix && last {
                // The prompt's last segment grows with the conversation: only a
                // prefix of it repeats, and the whole is not worth an entry.
                let lookup = self.l1.find_prefix(segment.text);
                let (tokens, cached) = self.encode_after_lookup(segment.text, lookup)?;
                cache_use.hit |= cached > 0;
                cache_use.cached_tokens += cached;
                ids.extend_from_slice(&tokens);
                continue;
            }
            let key = self.l1.segment_key(segment.text, segment.allow_special);
            self.entry_or_encode(key, &mut ids, &mut cache_use, |cache_use| {
                if !by_prefix {
                    let encoding = self.inner.encode_segments(std::slice::from_ref(segment))?;
                    return Ok(encoding.token_ids().into());
                }
                // It may have grown as the last segment of earlier prompts.
                let lookup = self.l1.find_prefix(segment.text);
                let (tokens, cached) = self.encode_after_lookup(segment.text, lookup)?;
                cache_use.hit |= cached > 0;
                cache_use.cached_tokens += cached;
                Ok(tokens.into())
            })?;
        }
        if run_start < segments.len() {
            self.encode_short_run(&segments[run_start..], true, &mut ids, &mut cache_use)?;
        }
        if cache_use.looked_up {
            self.l1.record_lookup(cache_use.hit);
        }
        self.observe_token_usage(cache_use.cached_tokens, ids.len());
        Ok(Encoding::Sp(ids))
    }
}

impl Decoder for CachedTokenizer {
    fn has_unstable_suffix(&self, token_ids: &[TokenIdType], skip_special_tokens: bool) -> bool {
        self.inner
            .has_unstable_suffix(token_ids, skip_special_tokens)
    }

    fn decode(&self, token_ids: &[TokenIdType], skip_special_tokens: bool) -> Result<DecodeResult> {
        // Decode is not cached — passthrough to inner.
        self.inner.decode(token_ids, skip_special_tokens)
    }
}

impl Tokenizer for CachedTokenizer {
    fn vocab_size(&self) -> Option<usize> {
        self.inner.vocab_size()
    }

    fn token_to_id(&self, token: &str) -> Result<Option<TokenIdType>> {
        self.inner.token_to_id(token)
    }

    fn special_token_ids(&self) -> Result<Vec<TokenIdType>> {
        self.inner.special_token_ids()
    }

    fn num_special_tokens_added(&self) -> Result<usize> {
        Ok(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "hf")]
    use crate::HuggingFaceTokenizer;
    use std::sync::Mutex;
    #[cfg(feature = "hf")]
    use std::sync::atomic::{AtomicU64, Ordering};
    #[cfg(feature = "hf")]
    use tokenizers::Tokenizer as HfTokenizer;

    struct FailingTokenizer;

    struct SegmentTokenizer;

    impl Encoder for SegmentTokenizer {
        fn encode(&self, input: &str) -> Result<Encoding> {
            Ok(Encoding::Sp(vec![input.len() as u32]))
        }

        fn encode_batch(&self, inputs: &[&str]) -> Result<Vec<Encoding>> {
            inputs.iter().map(|input| self.encode(input)).collect()
        }

        fn encode_segments(&self, segments: &[EncodeSegment<'_>]) -> Result<Encoding> {
            let ids = segments
                .iter()
                .flat_map(|segment| [segment.allow_special as u32, segment.text.len() as u32])
                .collect();
            Ok(Encoding::Sp(ids))
        }
    }

    impl Decoder for SegmentTokenizer {
        fn decode(
            &self,
            _token_ids: &[TokenIdType],
            _skip_special_tokens: bool,
        ) -> Result<DecodeResult> {
            Ok(DecodeResult::Complete(String::new()))
        }
    }

    impl Tokenizer for SegmentTokenizer {
        fn validate_prefix_cache(&self) -> Result<()> {
            Ok(())
        }
    }

    /// [`SegmentTokenizer`] for a backend that reports which caches it takes.
    struct Validating {
        prefix: bool,
        segments: bool,
    }

    impl Encoder for Validating {
        fn encode(&self, input: &str) -> Result<Encoding> {
            SegmentTokenizer.encode(input)
        }

        fn encode_batch(&self, inputs: &[&str]) -> Result<Vec<Encoding>> {
            SegmentTokenizer.encode_batch(inputs)
        }

        fn encode_segments(&self, segments: &[EncodeSegment<'_>]) -> Result<Encoding> {
            SegmentTokenizer.encode_segments(segments)
        }
    }

    impl Decoder for Validating {
        fn decode(
            &self,
            token_ids: &[TokenIdType],
            skip_special_tokens: bool,
        ) -> Result<DecodeResult> {
            SegmentTokenizer.decode(token_ids, skip_special_tokens)
        }
    }

    impl Tokenizer for Validating {
        fn validate_prefix_cache(&self) -> Result<()> {
            anyhow::ensure!(self.prefix, "no prefix cache");
            Ok(())
        }

        fn validate_segment_cache(&self) -> Result<()> {
            anyhow::ensure!(self.segments, "no segment cache");
            Ok(())
        }
    }

    impl Encoder for FailingTokenizer {
        fn encode(&self, _input: &str) -> Result<Encoding> {
            Err(anyhow::anyhow!("intentional encode failure"))
        }

        fn encode_batch(&self, _inputs: &[&str]) -> Result<Vec<Encoding>> {
            Err(anyhow::anyhow!("intentional encode failure"))
        }

        fn encode_segments(&self, _segments: &[EncodeSegment<'_>]) -> Result<Encoding> {
            Err(anyhow::anyhow!("intentional encode failure"))
        }
    }

    impl Decoder for FailingTokenizer {
        fn decode(
            &self,
            _token_ids: &[TokenIdType],
            _skip_special_tokens: bool,
        ) -> Result<DecodeResult> {
            Err(anyhow::anyhow!("intentional decode failure"))
        }
    }

    impl Tokenizer for FailingTokenizer {
        fn validate_prefix_cache(&self) -> Result<()> {
            Ok(())
        }

        fn vocab_size(&self) -> Option<usize> {
            None
        }
    }

    #[cfg(feature = "hf")]
    const TINYLLAMA_PATH: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/sample-models/TinyLlama_v1.1/tokenizer.json"
    );

    #[cfg(feature = "hf")]
    fn inner() -> Arc<dyn Tokenizer> {
        Arc::new(HuggingFaceTokenizer::from_file(TINYLLAMA_PATH).expect("load TinyLlama"))
    }

    fn specials() -> Vec<String> {
        vec!["<s>".into(), "</s>".into()]
    }

    fn collect_token_usage(
        tokenizer: CachedTokenizer,
    ) -> (CachedTokenizer, Arc<Mutex<Vec<CacheTokenUsage>>>) {
        let events = Arc::new(Mutex::new(Vec::new()));
        let observed = events.clone();
        let tokenizer = tokenizer.with_token_observer(Arc::new(move |usage| {
            observed.lock().unwrap().push(usage);
        }));
        (tokenizer, events)
    }

    #[cfg(feature = "hf")]
    #[test]
    fn rejects_hf_tokenizer_that_adds_special_tokens() {
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(
            HuggingFaceTokenizer::from_file(TINYLLAMA_PATH)
                .expect("load TinyLlama")
                .with_options(crate::TokenizerOptions {
                    add_special_tokens: true,
                }),
        );

        let result = CachedTokenizer::new(tokenizer, specials(), 4096);
        let Err(error) = result else {
            panic!("add_special_tokens=true must be rejected");
        };
        assert_eq!(
            error.to_string(),
            "HuggingFace tokenizers configured with add_special_tokens=true must remain uncached"
        );
    }

    #[cfg(feature = "hf")]
    #[test]
    fn empty_specials_passes_through_correctly() {
        // Empty token strings carry no boundary information and must not make L1 active.
        let tok = inner();
        let (cached, events) = collect_token_usage(
            CachedTokenizer::new(tok.clone(), vec![String::new()], 4096)
                .expect("TinyLlama must support prefix caching"),
        );
        let s = "<s>hello world</s>";
        let a = cached.encode(s).unwrap();
        let b = tok.encode(s).unwrap();
        assert_eq!(a.token_ids(), b.token_ids());
        let stats = cached.cache_stats();
        assert_eq!(stats.entries, 0);
        assert_eq!(stats.misses, 0, "empty specials must not increment misses");
        assert_eq!(stats.hits, 0);
        assert!(
            events.lock().unwrap().is_empty(),
            "empty specials must not emit token usage"
        );
    }

    /// `text` repeated past the segment-caching threshold.
    fn long_text(text: &str) -> String {
        text.repeat(MIN_CACHED_SEGMENT_BYTES / text.len() + 1)
    }

    /// A WordLevel tokenizer from its added tokens `(content, flags)`, `flags` naming
    /// the settings that are on (`special`, `lstrip`, `rstrip`, `single_word`,
    /// `normalized`); ids follow `<unk>` in list order. Text between added tokens is
    /// one word.
    fn word_level_tokenizer(added: &[(&str, &str)]) -> Arc<dyn Tokenizer> {
        let mut vocab = serde_json::json!({"<unk>": 0, "tail": 1});
        let mut added_tokens = vec![serde_json::json!({
            "id": 0, "content": "<unk>", "special": true, "single_word": false,
            "lstrip": false, "rstrip": false, "normalized": false
        })];
        for (index, (content, flags)) in added.iter().enumerate() {
            let on = |flag| flags.split(' ').any(|name| name == flag);
            vocab[*content] = (index + 2).into();
            added_tokens.push(serde_json::json!({
                "id": index + 2, "content": content, "special": on("special"),
                "single_word": on("single_word"), "lstrip": on("lstrip"),
                "rstrip": on("rstrip"), "normalized": on("normalized")
            }));
        }
        let hf: HfTokenizer = serde_json::from_value(serde_json::json!({
            "version": "1.0", "truncation": null, "padding": null,
            "added_tokens": added_tokens,
            "normalizer": null, "pre_tokenizer": null, "post_processor": null, "decoder": null,
            "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<unk>"}
        }))
        .expect("load test tokenizer");
        Arc::new(HuggingFaceTokenizer::from_tokenizer(hf))
    }

    /// With either kind of entry, cold and warm, the cache returns the tokenizer's ids.
    fn assert_exact(tok: &Arc<dyn Tokenizer>, specials: &[&str], text: &str) {
        for extend in [false, true] {
            let specials = specials.iter().map(|token| token.to_string()).collect();
            let cached = CachedTokenizer::new(tok.clone(), specials, 1 << 20)
                .expect("HuggingFace tokenizer must support prefix caching")
                .with_extend(extend);
            for _ in 0..2 {
                assert_eq!(
                    cached.encode(text).unwrap().token_ids(),
                    tok.encode(text).unwrap().token_ids(),
                    "extend {extend}: {text:?}"
                );
            }
        }
    }

    #[test]
    fn laguna_overlapping_specials_are_scanned_like_the_tokenizer() {
        // `〈|` and `|〉` also occur inside `〈|EOS|〉`, as in Laguna's tokenizer. A cut
        // after that inner `〈|` would change the ids; the tokenizer reports its added
        // vocabulary, so the cache cuts only where the tokenizer's own matches end.
        let tok = word_level_tokenizer(&[
            ("〈|EOS|〉", "special"),
            ("〈|", "special"),
            ("|〉", "special"),
        ]);
        let overlapping: Vec<String> = vec!["〈|EOS|〉".into(), "〈|".into(), "|〉".into()];
        assert_eq!(tok.encode("〈|EOS|〉").unwrap().token_ids(), &[2]);
        let turn = format!(
            "{}〈|EOS|〉{}〈|tail|〉",
            long_text("tail"),
            long_text("tail")
        );
        for extend in [false, true] {
            let (cached, events) = collect_token_usage(
                CachedTokenizer::new(tok.clone(), overlapping.clone(), 1 << 20)
                    .expect("HuggingFace tokenizer must support prefix caching")
                    .with_extend(extend),
            );
            let mut text = String::new();
            for _ in 0..3 {
                text.push_str(&turn);
                assert_eq!(
                    cached.encode(&text).unwrap().token_ids(),
                    tok.encode(&text).unwrap().token_ids(),
                    "extend {extend}"
                );
            }
            assert_eq!(cached.encode("〈|EOS|〉").unwrap().token_ids(), &[2]);
            let events = events.lock().unwrap();
            assert_eq!(events[0].cached_tokens, 0);
            assert!(
                events[1..3].iter().all(|usage| usage.cached_tokens > 0),
                "extend {extend}: {events:?}"
            );
        }
    }

    #[test]
    fn scanned_boundaries_move_past_the_whitespace_an_rstrip_token_takes() {
        // `<a>` takes the whitespace after it, and is also the start of `<a><b>`.
        let tok = word_level_tokenizer(&[("<a>", "special rstrip"), ("<a><b>", "special")]);
        let long = long_text("tail");
        let text = format!("{long}<a>  {long}<a><b>{long}<a> <a><b>tail");
        assert_exact(&tok, &["<a>", "<a><b>"], &text);

        let (cached, events) = collect_token_usage(
            CachedTokenizer::new(tok, vec!["<a>".into(), "<a><b>".into()], 1 << 20)
                .expect("HuggingFace tokenizer must support prefix caching")
                .with_extend(true),
        );
        for _ in 0..2 {
            cached.encode(&text).unwrap();
        }
        // Spans end after `<a>  `, after the first `<a><b>` and after `<a> `, where the
        // last `<a><b>` starts.
        assert_eq!(cached.cache_stats().entries, 3);
        assert_eq!(events.lock().unwrap()[1].uncached_tokens, 2);

        // The cache is not given ` sop`, which starts with the space `<r>` takes: no
        // cut after `<r> `.
        let tok = word_level_tokenizer(&[("<r>", "special rstrip"), (" sop", "")]);
        assert_exact(&tok, &["<r>"], &format!("{long}<r> sop tail"));
    }

    #[test]
    fn a_special_that_another_added_token_overlaps_is_scanned_like_the_tokenizer() {
        // The cache is not given `<s>x`, which the tokenizer matches where the text has
        // it: a cut after that `<s>` would change the ids.
        let tok = word_level_tokenizer(&[("<s>", "special"), ("<s>x", "")]);
        let long = long_text("tail");
        let text = format!("{long}<s>xtail{long}<s>tail");
        assert_eq!(tok.encode(&text).unwrap().token_ids(), &[0, 3, 0, 2, 1]);
        assert_exact(&tok, &["<s>"], &text);

        // Prefix entries are cut after the given token only, span entries after both.
        for (extend, entries) in [(false, 1), (true, 2)] {
            let cached = CachedTokenizer::new(tok.clone(), vec!["<s>".to_string()], 1 << 20)
                .expect("HuggingFace tokenizer must support prefix caching")
                .with_extend(extend);
            cached.encode(&text).unwrap();
            assert_eq!(cached.cache_stats().entries, entries, "extend {extend}");
        }
    }

    #[test]
    fn no_cut_after_a_normalized_token_whose_whitespace_a_stripping_token_takes() {
        let long = long_text("tail");
        // `<s>` takes the space that ends `<t> `, which is then not matched.
        let tok = word_level_tokenizer(&[("<s>", "special lstrip"), ("<t> ", "normalized")]);
        let text = format!("{long}<t> <s>tail");
        assert_eq!(tok.encode(&text).unwrap().token_ids(), &[0, 2, 1]);
        assert_exact(&tok, &["<s>"], &text);

        // `<x>` takes the space that starts ` <n>`. The given tokens overlap, and one
        // scan of the text would not match like the tokenizer.
        let tok = word_level_tokenizer(&[
            ("<x>", "special rstrip"),
            ("<x><y>", "special"),
            (" <n>", "special normalized"),
        ]);
        let text = format!("{long}<x> <n>tail");
        assert_eq!(tok.encode(&text).unwrap().token_ids(), &[0, 2, 0]);
        assert_exact(&tok, &["<x>", "<x><y>", " <n>"], &text);
    }

    #[test]
    fn no_cut_after_a_word_character_before_a_single_word_token() {
        let long = long_text("tail");
        // `<w>` is matched only between non-word characters. The start of a text
        // counts as one, the `n` of `<fn` in the whole text does not.
        let tok = word_level_tokenizer(&[
            ("<s>", "special"),
            ("<fn", ""),
            ("<w>", "special single_word"),
        ]);
        let text = format!("{long}<fn<w> tail");
        assert_eq!(tok.encode(&text).unwrap().token_ids(), &[0, 3, 0]);
        assert_exact(&tok, &["<s>", "<w>"], &text);

        // The same after a given special token that ends in a word character.
        let tok = word_level_tokenizer(&[("sop", "special"), ("<w>", "special single_word")]);
        assert_exact(&tok, &["sop", "<w>"], &format!("{long}sop<w> tail"));
        assert!(ends_like_a_word("sop") && ends_like_a_word("<fn") && ends_like_a_word("〈|c|〉"));
        assert!(!ends_like_a_word("<s>") && !ends_like_a_word("") && !ends_like_a_word("<t> "));
    }

    #[test]
    fn no_cut_into_a_given_token_that_is_not_a_cut() {
        let long = long_text("tail");
        // `<r>` takes the space that starts ` <w>` or ` sop`. Neither is a cut token (a
        // `single_word` token, and a token that ends in a word character next to
        // one), and both are still matched: no cut after `<r> `.
        let tok = word_level_tokenizer(&[
            ("<r>", "special rstrip"),
            (" <w>", "special single_word"),
            (" sop", "special"),
        ]);
        for text in [format!("{long}<r> <w> tail"), format!("{long}<r> sop tail")] {
            assert_exact(&tok, &["<r>", " <w>", " sop"], &text);
        }
    }

    #[test]
    fn no_extra_cut_before_a_first_word_without_a_reported_vocabulary() {
        // The first word of a text gets a marker. `<s>` is normalized and `s` is not, so
        // the tokenizer finds `s` first and never `<s>`, and reports no vocabulary. A cut
        // after `<t>` would leave `<` as the first word of the rest.
        let added = |id: u32, content: &str, special: bool, normalized: bool| {
            serde_json::json!({
                "id": id, "content": content, "special": special, "single_word": false,
                "lstrip": false, "rstrip": false, "normalized": normalized
            })
        };
        let json = serde_json::json!({
            "version": "1.0", "truncation": null, "padding": null,
            "added_tokens": [
                added(0, "<unk>", true, false), added(3, "<s>", true, true),
                added(4, "s", false, false), added(5, "<t>", false, false)
            ],
            "normalizer": null, "post_processor": null, "decoder": null,
            "pre_tokenizer": {
                "type": "Metaspace", "replacement": "▁", "prepend_scheme": "first", "split": true
            },
            "model": {
                "type": "WordLevel", "unk_token": "<unk>",
                "vocab": {"<unk>": 0, "<": 1, ">x": 2, "<s>": 3, "s": 4, "<t>": 5, "x": 6}
            }
        });
        let hf: HfTokenizer = serde_json::from_value(json.clone()).expect("load test tokenizer");
        let tok: Arc<dyn Tokenizer> = Arc::new(HuggingFaceTokenizer::from_tokenizer(hf));
        let text = format!("{}<t><s>x", long_text("tail"));
        assert_eq!(tok.encode(&text).unwrap().token_ids(), &[0, 5, 1, 4, 2]);
        assert_exact(&tok, &["<s>"], &text);

        // Without `s`, and `<s>` not normalized, the vocabulary is reported: `<s>` is
        // matched after `<t>`, and the span is cut there.
        let mut json = json;
        json["added_tokens"] = serde_json::json!([
            added(0, "<unk>", true, false),
            added(3, "<s>", true, false),
            added(5, "<t>", false, false)
        ]);
        let hf: HfTokenizer = serde_json::from_value(json).expect("load test tokenizer");
        let tok: Arc<dyn Tokenizer> = Arc::new(HuggingFaceTokenizer::from_tokenizer(hf));
        assert_eq!(tok.encode(&text).unwrap().token_ids(), &[0, 5, 3, 6]);
        assert_exact(&tok, &["<s>"], &text);
        let cached = CachedTokenizer::new(tok, vec!["<s>".to_string()], 1 << 20)
            .expect("HuggingFace tokenizer must support prefix caching")
            .with_extend(true);
        cached.encode(&text).unwrap();
        assert_eq!(cached.cache_stats().entries, 1);
    }

    #[test]
    fn overlapping_specials_bypass_cache_without_a_reported_vocabulary() {
        // The mock keeps the default split rules: the cache cannot scan as it matches.
        let inner: Arc<dyn Tokenizer> = Arc::new(SegmentTokenizer);
        let overlapping = vec!["<ctl>".to_string(), "<ctl><end>".to_string()];
        let (cached, events) = collect_token_usage(
            CachedTokenizer::new(inner.clone(), overlapping, 4096)
                .expect("test tokenizer supports prefix caching"),
        );

        let text = "text <ctl><end> more";
        assert_eq!(
            cached.encode(text).unwrap().token_ids(),
            inner.encode(text).unwrap().token_ids()
        );
        let stats = cached.cache_stats();
        assert_eq!(stats.entries, 0);
        assert_eq!(
            stats.misses, 0,
            "overlapping specials must not increment misses"
        );
        assert_eq!(stats.hits, 0);
        assert!(
            events.lock().unwrap().is_empty(),
            "overlapping specials must not emit token usage"
        );

        // Nor can it for a tokenizer with a `single_word` token, or for one that does
        // not have one of the given tokens.
        let text = format!("{}〈|EOS|〉tail", long_text("tail"));
        for (last_added, last_given) in [
            (("<w>", "special single_word"), "|〉"),
            (("<x>", ""), "<y>"),
        ] {
            let tok = word_level_tokenizer(&[
                ("〈|EOS|〉", "special"),
                ("〈|", "special"),
                ("|〉", "special"),
                last_added,
            ]);
            let overlapping = vec!["〈|EOS|〉".into(), "〈|".into(), last_given.into()];
            let cached = CachedTokenizer::new(tok, overlapping, 4096)
                .expect("HuggingFace tokenizer must support prefix caching")
                .with_extend(true);
            assert_eq!(cached.encode(&text).unwrap().token_ids(), &[0, 2, 1]);
            let stats = cached.cache_stats();
            assert_eq!(
                (stats.entries, stats.hits, stats.misses),
                (0, 0, 0),
                "{last_given}"
            );
        }
    }

    #[test]
    fn extra_cut_tokens_are_used_unless_they_widen_the_search() {
        // `<tool>` and `/nothink` are added tokens without `special: true`. Both are safe
        // cuts, but only `<tool>` starts with a byte the special token starts with.
        let tok = word_level_tokenizer(&[("<s>", "special"), ("<tool>", ""), ("/nothink", "")]);
        let long = long_text("tail");
        let text = format!("{long}<tool>{long}/nothink{long}<s>tail");
        assert_exact(&tok, &["<s>"], &text);
        // One span ends after `<tool>`, the next after `<s>`; none after `/nothink`.
        // Prefix entries are cut after the special token only.
        for (extend, entries) in [(false, 1), (true, 2)] {
            let cached = CachedTokenizer::new(tok.clone(), vec!["<s>".to_string()], 1 << 20)
                .expect("HuggingFace tokenizer must support prefix caching")
                .with_extend(extend);
            cached.encode(&text).unwrap();
            assert_eq!(cached.cache_stats().entries, entries, "extend {extend}");
        }

        // The tokenizer checked `<tool>` against its own added tokens. `<tool>x` is not
        // one of them and starts like `<tool>`, so there is no cut after `<tool>`.
        let given = vec!["<s>".to_string(), "<tool>x".to_string()];
        let cached = CachedTokenizer::new(tok.clone(), given, 1 << 20)
            .expect("HuggingFace tokenizer must support prefix caching")
            .with_extend(true);
        assert_eq!(
            cached.encode(&text).unwrap().token_ids(),
            tok.encode(&text).unwrap().token_ids()
        );
        assert_eq!(cached.cache_stats().entries, 1);
    }

    #[test]
    fn scanned_spans_are_not_cut_after_rstrip_or_whitespace_tokens() {
        // `<s>x` makes the cache scan like the tokenizer. Of the added tokens it was not
        // given, `<s>x` ends a span; `<r>` and the two spaces do not.
        let tok = word_level_tokenizer(&[
            ("<s>", "special"),
            ("<s>x", ""),
            ("<r>", "rstrip"),
            ("  ", ""),
        ]);
        let long = long_text("tail");
        let text = format!("{long}<s>xtail{long}<r>{long}  {long}<s>tail");
        assert_exact(&tok, &["<s>"], &text);
        let cached = CachedTokenizer::new(tok, vec!["<s>".to_string()], 1 << 20)
            .expect("HuggingFace tokenizer must support prefix caching")
            .with_extend(true);
        cached.encode(&text).unwrap();
        assert_eq!(cached.cache_stats().entries, 2);
    }

    #[test]
    fn short_or_empty_text_gets_no_span_entry() {
        let tok = inner();
        let (cached, events) = collect_token_usage(
            CachedTokenizer::new(tok.clone(), specials(), 1 << 20)
                .expect("TinyLlama must support prefix caching")
                .with_extend(true),
        );
        for text in ["", "<s>hi</s>", "<s>hi</s>"] {
            assert_eq!(
                cached.encode(text).unwrap().token_ids(),
                tok.encode(text).unwrap().token_ids()
            );
        }
        let stats = cached.cache_stats();
        assert_eq!((stats.entries, stats.hits, stats.misses), (0, 0, 3));
        let events = events.lock().unwrap();
        assert_eq!(events.len(), 3);
        assert!(events.iter().all(|usage| usage.cached_tokens == 0));
    }

    #[test]
    fn spans_and_packed_runs_are_cached_from_their_minimum_size() {
        let tok = inner();
        for (bytes, entries) in [
            (MIN_CACHED_SEGMENT_BYTES - 1, 0),
            (MIN_CACHED_SEGMENT_BYTES, 1),
        ] {
            let cached = CachedTokenizer::new(tok.clone(), specials(), 1 << 20)
                .expect("TinyLlama must support prefix caching")
                .with_extend(true);
            // The text up to the cut after `</s>` is `bytes` long.
            let text = format!("{}</s>tail", "a".repeat(bytes - "</s>".len()));
            for _ in 0..2 {
                assert_eq!(
                    cached.encode(&text).unwrap().token_ids(),
                    tok.encode(&text).unwrap().token_ids()
                );
            }
            assert_eq!(cached.cache_stats().entries, entries, "{bytes} bytes");
        }

        let inner: Arc<dyn Tokenizer> = Arc::new(SegmentTokenizer);
        for (bytes, entries) in [(PACKED_GROUP_BYTES - 1, 0), (PACKED_GROUP_BYTES, 1)] {
            let cached = CachedTokenizer::new(inner.clone(), vec!["<ctl>".to_string()], 4096)
                .expect("test tokenizer supports prefix caching");
            // A run of short segments that ends the prompt, `bytes` long in all.
            let short = "a".repeat(MIN_CACHED_SEGMENT_BYTES - 1);
            let last = "a".repeat(bytes - 4 * short.len());
            let segments: Vec<_> = [short.as_str(); 4]
                .into_iter()
                .chain([last.as_str()])
                .map(EncodeSegment::ordinary)
                .collect();
            for _ in 0..2 {
                assert_eq!(
                    cached.encode_segments(&segments).unwrap().token_ids(),
                    inner.encode_segments(&segments).unwrap().token_ids()
                );
            }
            assert_eq!(cached.cache_stats().entries, entries, "{bytes} bytes");
        }
    }

    #[test]
    fn segmented_encoding_without_specials_passes_through() {
        let inner: Arc<dyn Tokenizer> = Arc::new(SegmentTokenizer);
        let user = long_text("user content ");
        let segments = [
            EncodeSegment::new("<ctl>", true),
            EncodeSegment::new(&user, false),
        ];
        let expected = inner.encode_segments(&segments).unwrap();
        let (cached, events) = collect_token_usage(
            CachedTokenizer::new(inner, Vec::new(), 4096)
                .expect("test tokenizer supports prefix caching"),
        );

        for _ in 0..2 {
            let actual = cached.encode_segments(&segments).unwrap();
            assert_eq!(actual.token_ids(), expected.token_ids());
        }
        let stats = cached.cache_stats();
        assert_eq!((stats.entries, stats.hits, stats.misses), (0, 0, 0));
        assert!(events.lock().unwrap().is_empty());
    }

    #[test]
    fn segmented_encoding_caches_long_segments_and_matches_inner() {
        let inner: Arc<dyn Tokenizer> = Arc::new(SegmentTokenizer);
        let user = long_text("user content ");
        let tool = long_text("<ctl> tool output ");
        // The same text with and without allow_special encodes differently, so the
        // flag must be part of the key. The short segments between long ones are cached
        // as packed runs; the run that ends the prompt is not.
        let segments = [
            EncodeSegment::new("<ctl>", true),
            EncodeSegment::new(&user, false),
            EncodeSegment::new("<ctl>", true),
            EncodeSegment::new("short", false),
            EncodeSegment::new(&tool, false),
            EncodeSegment::new(&tool, true),
            EncodeSegment::new("<ctl>", true),
        ];
        let expected = inner.encode_segments(&segments).unwrap();
        let (cached, events) = collect_token_usage(
            CachedTokenizer::new(inner.clone(), vec!["<ctl>".to_string()], 4096)
                .expect("test tokenizer supports prefix caching"),
        );

        let first = cached.encode_segments(&segments).unwrap();
        let second = cached.encode_segments(&segments).unwrap();
        assert_eq!(first.token_ids(), expected.token_ids());
        assert_eq!(second.token_ids(), expected.token_ids());

        let stats = cached.cache_stats();
        assert_eq!(stats.entries, 5);
        assert_eq!((stats.hits, stats.misses), (1, 1));
        // The mock encodes each segment as two ids: six for the three long segments and
        // six for the runs `<ctl>` and `<ctl>`, `short`.
        let total = expected.token_ids().len();
        assert_eq!(
            events.lock().unwrap().as_slice(),
            &[
                CacheTokenUsage {
                    cached_tokens: 0,
                    uncached_tokens: total,
                },
                CacheTokenUsage {
                    cached_tokens: 12,
                    uncached_tokens: total - 12,
                },
            ]
        );
    }

    #[test]
    fn short_segments_are_packed_into_cached_groups() {
        let inner: Arc<dyn Tokenizer> = Arc::new(SegmentTokenizer);
        let (cached, events) = collect_token_usage(
            CachedTokenizer::new(inner.clone(), vec!["<ctl>".to_string()], 1 << 20)
                .expect("test tokenizer supports prefix caching"),
        );
        // Segments of 64 bytes: eight fill a group.
        let texts: Vec<String> = (0..24).map(|index| format!("{index:064}")).collect();
        let segments: Vec<EncodeSegment<'_>> = texts
            .iter()
            .enumerate()
            .map(|(index, text)| EncodeSegment::new(text, index % 2 == 0))
            .collect();
        // Twenty segments are two groups and four that still grow; with four more
        // segments those complete the third group.
        for count in [20, 20, 24] {
            assert_eq!(
                cached
                    .encode_segments(&segments[..count])
                    .unwrap()
                    .token_ids(),
                inner
                    .encode_segments(&segments[..count])
                    .unwrap()
                    .token_ids()
            );
        }
        assert_eq!(cached.cache_stats().entries, 3);
        // Two ids a segment: nothing, then both groups, again both and the third stored.
        assert_eq!(
            events.lock().unwrap().as_slice(),
            &[
                CacheTokenUsage {
                    cached_tokens: 0,
                    uncached_tokens: 40,
                },
                CacheTokenUsage {
                    cached_tokens: 32,
                    uncached_tokens: 8,
                },
                CacheTokenUsage {
                    cached_tokens: 32,
                    uncached_tokens: 16,
                },
            ]
        );
    }

    #[test]
    fn a_run_before_a_long_segment_is_cached_to_its_end() {
        let inner: Arc<dyn Tokenizer> = Arc::new(SegmentTokenizer);
        let cached = CachedTokenizer::new(inner.clone(), vec!["<ctl>".to_string()], 1 << 20)
            .expect("test tokenizer supports prefix caching");
        // Five short segments fill a group. The sixth is the run's last group, far
        // below the group size, and complete because a long segment follows.
        let short = "a".repeat(MIN_CACHED_SEGMENT_BYTES - 1);
        let long = long_text("user content ");
        let segments: Vec<_> = [short.as_str(); 5]
            .into_iter()
            .map(EncodeSegment::ordinary)
            .chain([
                EncodeSegment::control("<ctl>"),
                EncodeSegment::ordinary(&long),
            ])
            .collect();
        for _ in 0..2 {
            assert_eq!(
                cached.encode_segments(&segments).unwrap().token_ids(),
                inner.encode_segments(&segments).unwrap().token_ids()
            );
        }
        // Two groups of the run, and the long segment.
        let stats = cached.cache_stats();
        assert_eq!((stats.entries, stats.hits, stats.misses), (3, 1, 1));
    }

    #[test]
    fn tokenizer_without_prefix_caching_gets_the_segment_cache_alone() {
        let inner: Arc<dyn Tokenizer> = Arc::new(Validating {
            prefix: false,
            segments: true,
        });
        let (cached, events) = collect_token_usage(
            CachedTokenizer::new(inner.clone(), vec!["<ctl>".to_string()], 4096)
                .expect("test tokenizer takes the segment cache"),
        );

        // `encode` passes through: no entries, counters or token usage.
        let text = long_text("text <ctl> ");
        for _ in 0..2 {
            assert_eq!(
                cached.encode(&text).unwrap().token_ids(),
                inner.encode(&text).unwrap().token_ids()
            );
        }
        assert_eq!(cached.cache_stats().entries, 0);
        assert!(events.lock().unwrap().is_empty());

        let user = long_text("user content ");
        let segments = [
            EncodeSegment::new("<ctl>", true),
            EncodeSegment::new(&user, false),
            EncodeSegment::new(&text, true),
        ];
        let expected = inner.encode_segments(&segments).unwrap();
        for _ in 0..2 {
            assert_eq!(
                cached.encode_segments(&segments).unwrap().token_ids(),
                expected.token_ids()
            );
        }
        let stats = cached.cache_stats();
        assert_eq!((stats.entries, stats.hits, stats.misses), (3, 1, 1));
        assert_eq!(
            events.lock().unwrap().as_slice(),
            &[
                CacheTokenUsage {
                    cached_tokens: 0,
                    uncached_tokens: 6,
                },
                CacheTokenUsage {
                    cached_tokens: 6,
                    uncached_tokens: 0,
                },
            ]
        );
    }

    #[test]
    fn tokenizer_without_segment_caching_gets_the_prefix_cache_alone() {
        let inner: Arc<dyn Tokenizer> = Arc::new(Validating {
            prefix: true,
            segments: false,
        });
        let (cached, events) = collect_token_usage(
            CachedTokenizer::new(inner.clone(), vec!["<ctl>".to_string()], 4096)
                .expect("test tokenizer takes the prefix cache"),
        );

        // `encode_segments` passes through: no entries, counters or token usage.
        let user = long_text("user content ");
        let segments = [
            EncodeSegment::new("<ctl>", true),
            EncodeSegment::new(&user, false),
        ];
        for _ in 0..2 {
            assert_eq!(
                cached.encode_segments(&segments).unwrap().token_ids(),
                inner.encode_segments(&segments).unwrap().token_ids()
            );
        }
        assert_eq!(cached.cache_stats().entries, 0);
        assert!(events.lock().unwrap().is_empty());

        cached.encode("text <ctl> more").unwrap();
        assert_eq!(cached.cache_stats().entries, 1);
        assert_eq!(events.lock().unwrap().len(), 1);
    }

    #[test]
    fn rejects_tokenizer_without_prefix_or_segment_caching() {
        let uncacheable = Arc::new(Validating {
            prefix: false,
            segments: false,
        });
        let Err(error) = CachedTokenizer::new(uncacheable, specials(), 4096) else {
            panic!("a tokenizer that validates neither cache must be rejected");
        };
        assert_eq!(error.to_string(), "no segment cache");
    }

    #[test]
    fn segment_entries_do_not_collide_with_prefix_entries() {
        let inner: Arc<dyn Tokenizer> = Arc::new(SegmentTokenizer);
        let cached = CachedTokenizer::new(inner.clone(), vec!["<ctl>".to_string()], 4096)
            .expect("test tokenizer supports prefix caching");
        // `encode` caches the prefix ending at "<ctl>"; a segment with the same text must
        // still get the segment encoding, not the prefix entry's tokens.
        let text = long_text("prefix text ") + "<ctl>";
        cached.encode(&(text.clone() + " suffix")).unwrap();
        for allow_special in [false, true] {
            let segment = [EncodeSegment::new(&text, allow_special)];
            for _ in 0..2 {
                assert_eq!(
                    cached.encode_segments(&segment).unwrap().token_ids(),
                    inner.encode_segments(&segment).unwrap().token_ids()
                );
            }
        }
    }

    #[cfg(feature = "hf")]
    fn prefix_backends() -> Vec<Arc<dyn Tokenizer>> {
        vec![
            inner(),
            #[cfg(feature = "fastokens")]
            Arc::new(crate::FastTokenizer::from_file(TINYLLAMA_PATH).expect("load TinyLlama")),
        ]
    }

    #[cfg(feature = "hf")]
    #[test]
    fn backends_that_share_prefixes_encode_a_special_segment_like_plain_text() {
        for tokenizer in prefix_backends() {
            tokenizer
                .validate_segment_prefix_cache()
                .expect("backend shares prefix entries with segments");
            for text in [
                "<s>system\nYou are helpful.</s><s>user\nHi there</s>",
                "no special tokens here",
                " leading space</s>",
                "</s><s>",
            ] {
                assert_eq!(
                    tokenizer
                        .encode_segments(&[EncodeSegment::control(text)])
                        .unwrap()
                        .token_ids(),
                    tokenizer.encode(text).unwrap().token_ids(),
                    "{text:?}"
                );
            }
        }
    }

    #[cfg(feature = "hf")]
    #[test]
    fn growing_last_segment_reuses_its_prefix_and_matches_inner() {
        for tokenizer in prefix_backends() {
            for extend_on_hit in [false, true] {
                let (cached, events) = collect_token_usage(
                    CachedTokenizer::new(tokenizer.clone(), specials(), 1 << 20)
                        .expect("TinyLlama must support prefix caching")
                        .with_extend(extend_on_hit),
                );
                // A conversation whose first user message typed `</s>`: the text
                // before it, the typed marker as ordinary text, and all that follows.
                // Every repeat differs, so no span of one prompt is found twice.
                let before: String = (0..8)
                    .map(|n| format!("<s>system\nYou are helpful, {n}.</s><s>user\nWhat does "))
                    .collect();
                let mut after: String = (0..8)
                    .map(|n| {
                        format!(" mean in a chat template?</s><s>assistant\nIt ends turn {n}.</s>")
                    })
                    .collect();
                for turn in 0..3 {
                    after.push_str(&format!(
                        "<s>user\nQuestion {turn}, a little longer than the last?</s><s>assistant\n"
                    ));
                    let segments = [
                        EncodeSegment::control(&before),
                        EncodeSegment::ordinary("</s>"),
                        EncodeSegment::control(&after),
                    ];
                    assert_eq!(
                        cached.encode_segments(&segments).unwrap().token_ids(),
                        tokenizer.encode_segments(&segments).unwrap().token_ids(),
                        "turn {turn}"
                    );
                    after.push_str("An answer.</s>");
                }

                let events = events.lock().unwrap();
                assert_eq!(events[0].cached_tokens, 0);
                // Later turns encode the new exchanges, not the conversation again.
                for usage in &events[1..] {
                    assert!(
                        usage.uncached_tokens * 2 < usage.cached_tokens,
                        "extend {extend_on_hit}: {usage:?}"
                    );
                }
                let stats = cached.cache_stats();
                assert_eq!((stats.hits, stats.misses), (2, 1));
            }
        }
    }

    #[cfg(feature = "hf")]
    #[test]
    fn extension_keeps_one_entry_per_span_and_matches_inner() {
        for tokenizer in prefix_backends() {
            let (cached, events) = collect_token_usage(
                CachedTokenizer::new(tokenizer.clone(), specials(), 1 << 20)
                    .expect("TinyLlama must support prefix caching")
                    .with_extend(true),
            );
            // Every message is longer than a span's minimum and ends with `</s>`, so
            // each is one span. The open assistant turn after the last cut is not.
            let mut prompt = String::new();
            for turn in 0..4 {
                let question = long_text(&format!("question {turn} "));
                prompt.push_str(&format!("<s>user\n{question}</s><s>assistant\n"));
                assert_eq!(
                    cached.encode(&prompt).unwrap().token_ids(),
                    tokenizer.encode(&prompt).unwrap().token_ids(),
                    "turn {turn}"
                );
                // The questions so far and the answers before this one.
                assert_eq!(cached.cache_stats().entries, 2 * turn + 1, "turn {turn}");
                let answer = long_text(&format!("answer {turn} "));
                prompt.push_str(&format!("{answer}</s>"));
            }

            let events = events.lock().unwrap();
            assert_eq!(events[0].cached_tokens, 0);
            // The last turn encodes its two new messages, not the five before them.
            assert!(
                events[3].cached_tokens > events[3].uncached_tokens,
                "{:?}",
                events[3]
            );
            let stats = cached.cache_stats();
            assert_eq!((stats.hits, stats.misses), (3, 1));
        }
    }

    #[test]
    fn segment_continues_from_a_prefix_that_encode_cached() {
        for tokenizer in prefix_backends() {
            let (cached, events) = collect_token_usage(
                CachedTokenizer::new(tokenizer.clone(), specials(), 1 << 20)
                    .expect("TinyLlama must support prefix caching"),
            );
            // Earlier turns were encoded whole; the new message then types `</s>`.
            let history = "<s>system\nYou are helpful.</s><s>user\nA first question?</s>\
                           <s>assistant\nA first answer.</s>"
                .repeat(4);
            cached.encode(&history).unwrap();
            let before = format!("{history}<s>user\nWhat does ");
            let segments = [
                EncodeSegment::control(&before),
                EncodeSegment::ordinary("</s>"),
                EncodeSegment::control(" mean?</s><s>assistant\n"),
            ];
            assert_eq!(
                cached.encode_segments(&segments).unwrap().token_ids(),
                tokenizer.encode_segments(&segments).unwrap().token_ids()
            );
            let events = events.lock().unwrap();
            assert!(
                events[1].cached_tokens > events[1].uncached_tokens,
                "{:?}",
                events[1]
            );
        }
    }

    #[test]
    fn segments_reuse_prefixes_only_where_the_backend_opts_in() {
        // The mock encodes a segment and plain text differently, and has not opted in.
        let inner: Arc<dyn Tokenizer> = Arc::new(SegmentTokenizer);
        let (cached, events) = collect_token_usage(
            CachedTokenizer::new(inner.clone(), vec!["<ctl>".to_string()], 4096)
                .expect("test tokenizer supports prefix caching"),
        );
        let mut text = long_text("turn one <ctl> ");
        for _ in 0..2 {
            let segment = [EncodeSegment::control(&text)];
            assert_eq!(
                cached.encode_segments(&segment).unwrap().token_ids(),
                inner.encode_segments(&segment).unwrap().token_ids()
            );
            text.push_str("turn two <ctl> more");
        }
        assert!(
            events
                .lock()
                .unwrap()
                .iter()
                .all(|usage| usage.cached_tokens == 0)
        );
    }

    #[cfg(feature = "hf")]
    #[test]
    fn token_observer_reports_full_miss_and_partial_hit_with_and_without_extension() {
        for extend_on_hit in [false, true] {
            let tok = inner();
            let hits = Arc::new(AtomicU64::new(0));
            let misses = Arc::new(AtomicU64::new(0));
            let hit_counter = hits.clone();
            let miss_counter = misses.clone();
            let cached = CachedTokenizer::new(tok, specials(), 64 * 1024)
                .expect("TinyLlama must support prefix caching")
                .with_extend(extend_on_hit)
                .with_observer(
                    Arc::new(move || {
                        hit_counter.fetch_add(1, Ordering::Relaxed);
                    }),
                    Arc::new(move || {
                        miss_counter.fetch_add(1, Ordering::Relaxed);
                    }),
                );
            let (cached, events) = collect_token_usage(cached);

            // Long enough for a span entry of its own.
            let shared = format!("<s>system\n{}</s><s>user\n", long_text("You are helpful. "));
            let first = format!("{shared}First question?</s>");
            let second = format!("{shared}Second different prompt entirely.</s>");

            let first_encoding = cached.encode(&first).unwrap();
            let second_encoding = cached.encode(&second).unwrap();

            let events = events.lock().unwrap();
            assert_eq!(events.len(), 2);
            assert_eq!(
                events[0],
                CacheTokenUsage {
                    cached_tokens: 0,
                    uncached_tokens: first_encoding.token_ids().len(),
                }
            );
            assert!(events[1].cached_tokens > 0);
            assert!(events[1].uncached_tokens > 0);
            assert_eq!(
                events[1].cached_tokens + events[1].uncached_tokens,
                second_encoding.token_ids().len()
            );
            assert_eq!(hits.load(Ordering::Relaxed), 1);
            assert_eq!(misses.load(Ordering::Relaxed), 1);
        }
    }

    #[test]
    fn token_observer_does_not_report_failed_encodes() {
        for extend in [false, true] {
            let tokenizer: Arc<dyn Tokenizer> = Arc::new(FailingTokenizer);
            let (cached, events) = collect_token_usage(
                CachedTokenizer::new(tokenizer, specials(), 4096)
                    .expect("test tokenizer explicitly supports prefix caching")
                    .with_extend(extend),
            );

            assert!(cached.encode("<s>this fails</s>").is_err());
            let long = long_text("this fails ");
            assert!(cached.encode(&format!("<s>{long}</s>tail")).is_err());
            // A long segment first, then a packed run of short ones before a long
            // segment, then one that ends the prompt.
            let (long_segment, short) = (
                EncodeSegment::ordinary(&long),
                EncodeSegment::control("</s>"),
            );
            for segments in [
                [long_segment, short, long_segment].as_slice(),
                &[short, long_segment],
                &[short],
            ] {
                assert!(cached.encode_segments(segments).is_err());
            }
            assert!(events.lock().unwrap().is_empty());
            assert_eq!(cached.cache_stats().entries, 0);
        }
    }

    #[test]
    fn an_earlier_special_segment_is_cached_to_its_end() {
        let tok = inner();
        let cached = CachedTokenizer::new(tok.clone(), specials(), 1 << 20)
            .expect("TinyLlama must support prefix caching")
            .with_extend(true);
        // No special token in it: all of it is the text after the last cut. It will
        // not grow, because another segment follows.
        let system = long_text("You are helpful. ");
        let segments = [
            EncodeSegment::control(&system),
            EncodeSegment::ordinary("a question"),
        ];
        for _ in 0..2 {
            assert_eq!(
                cached.encode_segments(&segments).unwrap().token_ids(),
                tok.encode_segments(&segments).unwrap().token_ids()
            );
        }
        let stats = cached.cache_stats();
        assert_eq!((stats.entries, stats.hits, stats.misses), (1, 1, 1));

        // As the prompt's last segment it may still grow: no entry of its own.
        let grown = format!("{system}and more");
        let segments = [EncodeSegment::control(&grown)];
        assert_eq!(
            cached.encode_segments(&segments).unwrap().token_ids(),
            tok.encode_segments(&segments).unwrap().token_ids()
        );
        assert_eq!(cached.cache_stats().entries, 1);

        // With a boundary in it, an earlier segment is one span up to its last cut
        // and one for the text after it.
        let system = format!("<s>system\n{system}</s>{}", long_text("Be brief. "));
        let segments = [
            EncodeSegment::control(&system),
            EncodeSegment::ordinary("a question"),
        ];
        for _ in 0..2 {
            assert_eq!(
                cached.encode_segments(&segments).unwrap().token_ids(),
                tok.encode_segments(&segments).unwrap().token_ids()
            );
        }
        assert_eq!(cached.cache_stats().entries, 3);

        // Text shorter than a span after the last cut gets no entry.
        let system = format!("{system}</s>Be brief.");
        let segments = [
            EncodeSegment::control(&system),
            EncodeSegment::ordinary("a question"),
        ];
        assert_eq!(
            cached.encode_segments(&segments).unwrap().token_ids(),
            tok.encode_segments(&segments).unwrap().token_ids()
        );
        assert_eq!(cached.cache_stats().entries, 4);
    }

    #[test]
    fn prefix_and_span_entries_share_one_namespace() {
        let tok = inner();
        let storage = SharedTokenizerCache::new(1 << 20);
        let wrappers = [false, true].map(|extend| {
            CachedTokenizer::new_with_cache(tok.clone(), specials(), storage.clone(), b"model")
                .expect("TinyLlama must support prefix caching")
                .with_extend(extend)
        });
        let mut prompt = String::new();
        for turn in 0..4 {
            let question = long_text(&format!("question {turn} "));
            prompt.push_str(&format!("<s>user\n{question}</s><s>assistant\n"));
            let expected = tok.encode(&prompt).unwrap();
            for cached in &wrappers {
                assert_eq!(
                    cached.encode(&prompt).unwrap().token_ids(),
                    expected.token_ids(),
                    "turn {turn}"
                );
                let segments = [EncodeSegment::control(&prompt)];
                assert_eq!(
                    cached.encode_segments(&segments).unwrap().token_ids(),
                    expected.token_ids(),
                    "turn {turn}"
                );
            }
            prompt.push_str(&format!("{}</s>", long_text(&format!("answer {turn} "))));
        }
    }

    #[test]
    fn concurrent_conversations_with_span_entries_match_inner() {
        let tok = inner();
        let cached = CachedTokenizer::new(tok.clone(), specials(), 1 << 20)
            .expect("TinyLlama must support prefix caching")
            .with_extend(true);
        let shared = format!("<s>system\n{}</s>", long_text("Shared persona. "));
        std::thread::scope(|scope| {
            for thread in 0..4 {
                let (tok, cached, shared) = (&tok, &cached, &shared);
                scope.spawn(move || {
                    let mut prompt = shared.clone();
                    for turn in 0..8 {
                        let message = long_text(&format!("thread {thread} turn {turn} "));
                        prompt.push_str(&format!("<s>user\n{message}</s>"));
                        assert_eq!(
                            cached.encode(&prompt).unwrap().token_ids(),
                            tok.encode(&prompt).unwrap().token_ids()
                        );
                    }
                });
            }
        });
        let stats = cached.cache_stats();
        // The shared system message once, and every thread's messages but its last,
        // which ends the prompt.
        assert_eq!(stats.entries, 1 + 4 * 7);
        assert_eq!(stats.hits + stats.misses, 4 * 8);
    }

    #[cfg(feature = "hf")]
    #[test]
    fn split_rules_keep_cached_ids_exact() {
        let source: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(TINYLLAMA_PATH).unwrap()).unwrap();
        let with_flag = |flag: &str| {
            let mut json = source.clone();
            for token in json["added_tokens"].as_array_mut().unwrap() {
                if token["content"] == "</s>" {
                    token[flag] = true.into();
                }
            }
            json
        };
        let mut metaspace_first = source.clone();
        metaspace_first["normalizer"] = serde_json::Value::Null;
        metaspace_first["pre_tokenizer"] = serde_json::json!({
            "type": "Metaspace", "replacement": "▁", "prepend_scheme": "first", "split": false
        });
        // (tokenizer.json, input, also run fastokens). Every input keeps the split after
        // `<s>`, so the cache must still hit. fastokens does not load Metaspace tokenizers.
        let cases = [
            (
                with_flag("rstrip"),
                "<s>user\nHi there</s>\n<s>assistant\n",
                true,
            ),
            (with_flag("single_word"), "<s>abc </s>def", true),
            (metaspace_first, "<s> Hello</s>Bye", false),
        ];

        let temp = tempfile::tempdir().unwrap();
        for (i, (json, input, _fastokens)) in cases.into_iter().enumerate() {
            let path = temp.path().join(format!("{i}.json"));
            std::fs::write(&path, serde_json::to_vec(&json).unwrap()).unwrap();
            let path = path.to_str().unwrap();
            let check = |inner: Arc<dyn Tokenizer>| {
                let expected = inner.encode(input).unwrap();
                let cached = CachedTokenizer::new(inner, specials(), 64 * 1024).unwrap();
                // Cold, then warm.
                for _ in 0..2 {
                    let ids = cached.encode(input).unwrap();
                    assert_eq!(ids.token_ids(), expected.token_ids(), "{input:?}");
                }
                assert!(cached.cache_stats().hits > 0, "{input:?}");
            };
            check(Arc::new(HuggingFaceTokenizer::from_file(path).unwrap()));
            #[cfg(feature = "fastokens")]
            if _fastokens {
                check(Arc::new(crate::FastTokenizer::from_file(path).unwrap()));
            }
        }
    }

    #[cfg(feature = "hf")]
    #[test]
    fn two_turn_chat_correctness_and_hit() {
        let tok = inner();
        let cached = CachedTokenizer::new(tok.clone(), specials(), 64 * 1024)
            .expect("TinyLlama must support prefix caching");

        let template = "<s>system\nYou are helpful.</s><s>user\n";
        let first = format!("{template}First question?</s>");
        let second = format!("{template}Second different prompt entirely.</s>");

        // Warm the cache.
        let _ = cached.encode(&first).unwrap();

        // Second request: shared prefix → L1 hit, suffix-only fresh encode.
        let cached_second = cached.encode(&second).unwrap();
        let plain_second = tok.encode(&second).unwrap();
        assert_eq!(
            cached_second.token_ids(),
            plain_second.token_ids(),
            "cached encode must equal plain encode for second turn"
        );

        let stats = cached.cache_stats();
        assert!(stats.hits >= 1, "expected L1 hit on second request");
    }

    #[cfg(feature = "hf")]
    #[test]
    fn decode_passes_through() {
        let tok = inner();
        let cached = CachedTokenizer::new(tok.clone(), specials(), 4096)
            .expect("TinyLlama must support prefix caching");
        let enc = cached.encode("<s>hello</s>").unwrap();
        let direct = tok.decode(enc.token_ids(), false).unwrap();
        let through = cached.decode(enc.token_ids(), false).unwrap();
        assert_eq!(direct, through);
    }

    #[cfg(feature = "hf")]
    #[test]
    fn encode_batch_uses_cache() {
        for extend in [false, true] {
            encode_batch_uses_cache_with(extend);
        }
    }

    fn encode_batch_uses_cache_with(extend: bool) {
        let tok = inner();
        let (cached, events) = collect_token_usage(
            CachedTokenizer::new(tok.clone(), specials(), 64 * 1024)
                .expect("TinyLlama must support prefix caching")
                .with_extend(extend),
        );
        let shared = format!("<s>system\n{}</s><s>user\n", long_text("Shared persona. "));
        let inputs = [
            format!("{shared}q1</s>"),
            format!("{shared}q2</s>"),
            format!("{shared}q3</s>"),
        ];
        let refs: Vec<&str> = inputs.iter().map(String::as_str).collect();
        let outs = cached.encode_batch(&refs).unwrap();
        assert_eq!(outs.len(), 3);
        for (input, output) in refs.iter().zip(&outs) {
            assert_eq!(output.token_ids(), tok.encode(input).unwrap().token_ids());
        }
        let events = events.lock().unwrap();
        assert_eq!(events.len(), outs.len());
        for (event, output) in events.iter().zip(&outs) {
            assert_eq!(
                event.cached_tokens + event.uncached_tokens,
                output.token_ids().len()
            );
        }
        assert_eq!(events[0].cached_tokens, 0);
        assert!(events[1..].iter().all(|event| event.cached_tokens > 0));
        // First call populates, second/third hit.
        assert!(cached.cache_stats().hits >= 2, "expected hits on q2 and q3");
    }

    #[cfg(feature = "hf")]
    #[test]
    fn vocab_introspection_forwards_to_inner() {
        let tok = inner();
        let cached = CachedTokenizer::new(tok.clone(), specials(), 4096)
            .expect("TinyLlama must support prefix caching");
        assert_eq!(cached.vocab_size(), tok.vocab_size());
        assert_eq!(
            cached.token_to_id("<s>").unwrap(),
            tok.token_to_id("<s>").unwrap()
        );
        assert_eq!(
            cached.special_token_ids().unwrap(),
            tok.special_token_ids().unwrap()
        );
    }

    #[cfg(feature = "hf")]
    #[test]
    fn special_token_accounting_matches_cached_encoder_behavior() {
        let cached = CachedTokenizer::new(inner(), specials(), 4096)
            .expect("TinyLlama must support prefix caching")
            .with_options(crate::TokenizerOptions {
                add_special_tokens: true,
            });
        let cached_ids = cached.encode("hello").unwrap();
        let hf_ids = HuggingFaceTokenizer::from_file(TINYLLAMA_PATH)
            .expect("load TinyLlama")
            .with_options(crate::TokenizerOptions {
                add_special_tokens: true,
            })
            .encode("hello")
            .unwrap();

        assert_eq!(cached.num_special_tokens_added().unwrap(), 0);
        assert_eq!(hf_ids.token_ids().len(), cached_ids.token_ids().len() + 1);
        assert_eq!(&hf_ids.token_ids()[1..], cached_ids.token_ids());
    }

    /// Kimi-pattern tiktoken over a byte vocabulary plus every two-character merge of a
    /// small ASCII alphabet, and a special token. Any split inside a pre-token changes
    /// the ids of such text, so exactness failures show.
    fn kimi_pattern_tokenizer(dir: &std::path::Path) -> Arc<dyn Tokenizer> {
        use base64::Engine as _;
        let engine = base64::engine::general_purpose::STANDARD;
        let mut content = String::new();
        let mut rank = 0u32;
        for byte in 0u16..256 {
            content.push_str(&format!("{} {rank}\n", engine.encode([byte as u8])));
            rank += 1;
        }
        let alphabet = b" \n\r\taBz's.1-";
        for &a in alphabet {
            for &b in alphabet {
                content.push_str(&format!("{} {rank}\n", engine.encode([a, b])));
                rank += 1;
            }
        }
        for merge in [
            &b" aa"[..],
            b"aaa",
            b"\n\n\n",
            b"  a",
            b". B",
            b"zz ",
            b"\naB",
        ] {
            content.push_str(&format!("{} {rank}\n", engine.encode(merge)));
            rank += 1;
        }
        let path = dir.join("tiktoken.model");
        std::fs::write(&path, content).unwrap();
        let mut specials = rustc_hash::FxHashMap::default();
        specials.insert("<|ctl|>".to_string(), rank);
        Arc::new(
            crate::TikTokenTokenizer::from_file(
                path.to_str().unwrap(),
                crate::tiktoken::KIMI_PATTERN,
                specials,
            )
            .unwrap(),
        )
    }

    /// Deterministic xorshift for property tests.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    /// Characters from every class the Kimi pattern distinguishes, including Unicode and
    /// Python-only whitespace, marks, Han, digits and contractions.
    const PROPERTY_ALPHABET: &[&str] = &[
        " ", " ", " ", "\n", "\n", "\r", "\t", "\u{a0}", "\u{1c}", "\u{2028}", "\u{3000}", "a",
        "a", "a", "B", "z", "é", "\u{301}", "ǅ", "ʰ", "中", "文", "1", "٣", "Ⅻ", "'", "'s", "'T",
        "s", ".", "!", "-", "😀", "<|ctl|>", "aB", "zz", "\n\n",
    ];

    fn random_text(rng: &mut Rng, min_bytes: usize) -> String {
        let mut text = String::new();
        while text.len() < min_bytes {
            match rng.below(400) {
                // Occasional long runs exercise the reference 25,000-character cuts.
                0 => text.push_str(&"a".repeat(25_000 + rng.below(3_000))),
                1 => text.push_str(&" ".repeat(25_000 + rng.below(3_000))),
                2 => text.push_str(&"\n".repeat(rng.below(9_000))),
                _ => text.push_str(PROPERTY_ALPHABET[rng.below(PROPERTY_ALPHABET.len())]),
            }
        }
        text
    }

    fn ordinary(text: &str) -> [EncodeSegment<'_>; 1] {
        [EncodeSegment::new(text, false)]
    }

    #[test]
    fn kimi_tiktoken_declares_chunking_rule() {
        let dir = tempfile::tempdir().unwrap();
        let inner = kimi_pattern_tokenizer(dir.path());
        assert_eq!(
            inner.ordinary_segment_chunking(),
            Some(OrdinaryChunking::KimiReference)
        );
        let cached = CachedTokenizer::new(inner.clone(), vec!["<|ctl|>".into()], 1 << 26).unwrap();
        assert_eq!(cached.chunking(), Some(OrdinaryChunking::KimiReference));
        assert_eq!(cached.with_chunking(false).chunking(), None);
        // No special tokens: L1 is off, and so is chunking.
        let disabled = CachedTokenizer::new(inner, Vec::new(), 1 << 26).unwrap();
        assert_eq!(disabled.chunking(), None);
    }

    #[test]
    fn chunked_segments_match_inner_on_random_growing_text() {
        let dir = tempfile::tempdir().unwrap();
        let inner = kimi_pattern_tokenizer(dir.path());
        for seed in 1..=6u64 {
            let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let (cached, events) = collect_token_usage(
                CachedTokenizer::new(inner.clone(), vec!["<|ctl|>".into()], 1 << 28).unwrap(),
            );
            let mut text = random_text(&mut rng, MIN_CHUNKED_SEGMENT_BYTES);
            for turn in 0..8 {
                let expected = inner.encode_segments(&ordinary(&text)).unwrap();
                for repeat in 0..2 {
                    let actual = cached.encode_segments(&ordinary(&text)).unwrap();
                    assert_eq!(
                        actual.token_ids(),
                        expected.token_ids(),
                        "seed {seed} turn {turn} repeat {repeat} len {}",
                        text.len()
                    );
                }
                // Grow like a conversation held in one message: append a random tail,
                // sometimes after cutting a few bytes off the end (a junction that
                // differs from the previous text).
                if rng.below(3) == 0 {
                    let mut cut = text.len() - rng.below(64).min(text.len());
                    while !text.is_char_boundary(cut) {
                        cut -= 1;
                    }
                    text.truncate(cut);
                }
                let grow = 1 + rng.below(40_000);
                text.push_str(&random_text(&mut rng, grow));
            }
            let events = events.lock().unwrap();
            let cached_total: usize = events.iter().map(|e| e.cached_tokens).sum();
            let all: usize = events
                .iter()
                .map(|e| e.cached_tokens + e.uncached_tokens)
                .sum();
            assert!(
                cached_total * 2 > all,
                "seed {seed}: growing text must mostly hit ({cached_total} of {all})"
            );
        }
    }

    #[test]
    fn chunked_segments_match_inner_past_400k_characters() {
        let dir = tempfile::tempdir().unwrap();
        let inner = kimi_pattern_tokenizer(dir.path());
        let cached = CachedTokenizer::new(inner.clone(), vec!["<|ctl|>".into()], 1 << 28).unwrap();
        let mut rng = Rng(42);
        // More than 400,000 characters, so the reference's character cut applies.
        let mut text = String::new();
        while text.chars().count() < 420_000 {
            text.push_str(["ab ", "B.\n", "中文 ", "z", "\n\n", "1-1 "][rng.below(6)]);
        }
        for end in [text.len() - 50_000, text.len()] {
            let mut end = end;
            while !text.is_char_boundary(end) {
                end -= 1;
            }
            let prefix = &text[..end];
            let expected = inner.encode_segments(&ordinary(prefix)).unwrap();
            for _ in 0..2 {
                let actual = cached.encode_segments(&ordinary(prefix)).unwrap();
                assert_eq!(actual.token_ids(), expected.token_ids(), "len {end}");
            }
        }
        // Character 400,000 is the second "a" of " aa", so the reference cut splits a
        // pre-token whose bytes merge: missing that cut changes the ids.
        let text = "aa ".repeat(140_000);
        for end in [300_000, text.len()] {
            let expected = inner.encode_segments(&ordinary(&text[..end])).unwrap();
            for _ in 0..2 {
                let actual = cached.encode_segments(&ordinary(&text[..end])).unwrap();
                assert_eq!(actual.token_ids(), expected.token_ids(), "aa len {end}");
            }
        }
    }

    #[test]
    fn chunked_segments_in_a_conversation_with_specials_match_inner() {
        let dir = tempfile::tempdir().unwrap();
        let inner = kimi_pattern_tokenizer(dir.path());
        let (cached, events) = collect_token_usage(
            CachedTokenizer::new(inner.clone(), vec!["<|ctl|>".into()], 1 << 28).unwrap(),
        );
        let mut rng = Rng(7);
        let system = random_text(&mut rng, 500);
        let mut body = random_text(&mut rng, 40_000);
        let mut previous_total = 0;
        for turn in 0..4 {
            // A trusted control segment, a long untrusted body (chunked), and the same
            // body text as a trusted segment (cached whole, never chunked).
            let segments = [
                EncodeSegment::new("<|ctl|>", true),
                EncodeSegment::new(&system, false),
                EncodeSegment::new("<|ctl|>", true),
                EncodeSegment::new(&body, false),
                EncodeSegment::new(&body, true),
                EncodeSegment::new("<|ctl|>", true),
            ];
            let expected = inner.encode_segments(&segments).unwrap();
            let actual = cached.encode_segments(&segments).unwrap();
            assert_eq!(actual.token_ids(), expected.token_ids(), "turn {turn}");
            previous_total = expected.token_ids().len();
            body.push_str(&random_text(&mut rng, 3_000));
        }
        assert!(previous_total > 0);
        let stats = cached.cache_stats();
        // The control segment before the body repeats the one before the system text,
        // so the first turn already takes that token from the cache.
        assert_eq!((stats.hits, stats.misses), (4, 0));
        let events = events.lock().unwrap();
        assert_eq!(events[0].cached_tokens, 1);
        assert!(events[1..].iter().all(|event| event.cached_tokens > 0));
    }

    #[test]
    fn chunking_off_and_short_segments_match_inner() {
        let dir = tempfile::tempdir().unwrap();
        let inner = kimi_pattern_tokenizer(dir.path());
        let mut rng = Rng(99);
        let long = random_text(&mut rng, 3 * MIN_CHUNKED_SEGMENT_BYTES);
        let short = random_text(&mut rng, MIN_CHUNKED_SEGMENT_BYTES / 2);
        let cached = CachedTokenizer::new(inner.clone(), vec!["<|ctl|>".into()], 1 << 28)
            .unwrap()
            .with_chunking(false);
        for text in [&long, &short] {
            let expected = inner.encode_segments(&ordinary(text)).unwrap();
            for _ in 0..2 {
                let actual = cached.encode_segments(&ordinary(text)).unwrap();
                assert_eq!(actual.token_ids(), expected.token_ids());
            }
        }
        assert_eq!(cached.cache_stats().entries, 2);
    }

    #[test]
    fn unoverridden_introspection_methods_use_defaults() {
        let tokenizer = SegmentTokenizer;
        assert_eq!(tokenizer.vocab_size(), None);
        assert!(tokenizer.token_to_id("anything").is_err());
        assert!(tokenizer.special_token_ids().is_err());
        assert!(tokenizer.num_special_tokens_added().is_err());
    }
}
