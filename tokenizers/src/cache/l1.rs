// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// SPDX-FileCopyrightText: Copyright (c) 2024 Simo Lin, Chang Su, Keyang Ru (llm-tokenizer authors)
//
// Portions adapted from sgl-project/llm-tokenizer v1.3.2 (Apache-2.0).
// Upstream: https://github.com/lightseekorg/smg
// Modifications: removed `add_special_tokens` plumbing (Dynamo's Encoder has no such
// flag), bound `insert_at_boundaries` on `Encoder` rather than `Tokenizer`, retargeted
// imports onto `crate::traits`.

//! L1 Cache: Special-token boundary prefix cache
//!
//! Caches tokenization results at ALL special token boundaries.
//! Special tokens (like `<|im_start|>`, `<|im_end|>`) are atomic in BPE tokenizers
//! (`special: true, normalized: false`), making them the ONLY safe split points that
//! guarantee correctness: `tokenize(prefix) + tokenize(suffix) == tokenize(prefix + suffix)`
//! (span entries are also cut after the added tokens a tokenizer reports as equally
//! safe, see [`super::PrefixSplitRules`]).
//!
//! No fallback to whitespace/punctuation — better to not cache than risk corruption.
//!
//! Storage and eviction are delegated to a weighted [`moka`] `sync::Cache` (W-TinyLFU):
//! entries are keyed by the blake3 digest of a namespace and `input[0..boundary]`,
//! weighed by their resident token-vector bytes (at least 128 per entry), so the byte
//! budget is enforced — and recency/frequency tracked — by moka rather than by hand.
//!
//! [`super::CachedTokenizer`] stores three more kinds of entry in the same storage, each
//! under a key that starts with a byte no UTF-8 text holds: whole renderer segments,
//! packed runs of short segments, and spans of text between two boundaries.

use std::{
    collections::HashSet,
    hash::BuildHasherDefault,
    mem::size_of_val,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use aho_corasick::{AhoCorasick, Match, MatchKind};
use moka::sync::Cache;
use rustc_hash::FxHasher;

use super::chunked::{OrdinaryChunking, ReferenceCutState};
use crate::{
    EncodeSegment, TokenIdType,
    traits::{Encoder, PrefixSplitRules},
};

/// Hash type for cache keys
pub(super) type Blake3Hash = [u8; 32];

/// First byte hashed for a segment key (see [`L1Cache::segment_key`]).
const SEGMENT_KEY_TAG: u8 = 0xFF;

/// First byte hashed for a chunk key (see [`L1Cache::chunk_hasher`]).
const CHUNK_KEY_TAG: u8 = 0xFE;

/// First byte hashed for the key of a packed run of segments (see
/// [`L1Cache::packed_key`]). Like `0xFF`, the byte never occurs in UTF-8 text.
const PACKED_KEY_TAG: u8 = 0xFD;

/// First byte hashed for a span key (see [`L1Cache::span_key`]).
const SPAN_KEY_TAG: u8 = 0xFC;

/// Keys are blake3 digests (already uniformly distributed), so a fast non-DoS-resistant
/// hasher suffices — no need for the default SipHash.
type PrefixHasher = BuildHasherDefault<FxHasher>;

/// Weighted W-TinyLFU cache mapping a prefix's blake3 digest to its cumulative tokens.
type PrefixCache = Cache<Blake3Hash, CachedPrefix, PrefixHasher>;

/// Fewest bytes one entry counts against the budget. An entry of a few tokens still
/// costs its key and bookkeeping, so the budget also bounds how many entries there are.
const MIN_ENTRY_WEIGHT: usize = 128;

#[derive(Clone)]
struct CachedPrefix {
    namespace: Blake3Hash,
    tokens: Arc<[TokenIdType]>,
    /// Reference cut scanner state at the end of a chunk entry; `None` for other entries.
    chunk_state: Option<ReferenceCutState>,
}

impl CachedPrefix {
    fn weight(&self) -> u32 {
        size_of_val(self.tokens.as_ref())
            .max(MIN_ENTRY_WEIGHT)
            .min(u32::MAX as usize) as u32
    }
}

/// Shared storage and eviction budget for any number of cached tokenizers.
///
/// Clones share the same entries and capacity. The budget counts token-ID payloads (at
/// least 128 bytes per entry), excluding keys, metadata, and tokenizer objects. Moka
/// enforces it on a best-effort basis through deferred maintenance; it is not a
/// process-memory limit.
#[derive(Clone)]
pub struct SharedTokenizerCache {
    cache: PrefixCache,
}

/// Storage statistics after pending maintenance. Concurrent writes can change them.
/// `memory_bytes` is what the entries count against the budget: their token ids, at
/// least 128 bytes an entry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SharedTokenizerCacheStats {
    pub entries: usize,
    pub memory_bytes: usize,
}

impl SharedTokenizerCache {
    pub fn new(max_memory_bytes: usize) -> Self {
        Self {
            cache: Cache::builder()
                .max_capacity(max_memory_bytes as u64)
                .weigher(|_key: &Blake3Hash, entry: &CachedPrefix| entry.weight())
                .build_with_hasher(PrefixHasher::default()),
        }
    }

    /// Combined token-ID byte budget for all namespaces.
    pub fn max_memory_bytes(&self) -> usize {
        self.cache.policy().max_capacity().expect("capacity is set") as usize
    }

    /// Combined storage usage for all namespaces.
    pub fn stats(&self) -> SharedTokenizerCacheStats {
        self.cache.run_pending_tasks();
        SharedTokenizerCacheStats {
            entries: self.cache.entry_count() as usize,
            memory_bytes: self.cache.weighted_size() as usize,
        }
    }

    fn namespace_stats(&self, namespace: &Blake3Hash) -> SharedTokenizerCacheStats {
        self.cache.run_pending_tasks();
        let mut stats = SharedTokenizerCacheStats::default();
        for (_, entry) in &self.cache {
            if &entry.namespace == namespace {
                stats.entries += 1;
                stats.memory_bytes += entry.weight() as usize;
            }
        }
        stats
    }
}

fn namespace_hasher(namespace: &[u8]) -> blake3::Hasher {
    let mut hasher = blake3::Hasher::new();
    // Frame the namespace so its end cannot be confused with the prefix's start.
    hasher.update(&(namespace.len() as u64).to_le_bytes());
    hasher.update(namespace);
    hasher
}

/// Request-local lookup result. The deepest digest can differ from the matched key.
pub(super) struct PrefixMatch {
    pub(super) tokens: Arc<[TokenIdType]>,
    pub(super) prefix_len: usize,
    deepest_boundary: usize,
    deepest_hash: Option<Blake3Hash>,
}

/// A miss retains lookup's boundary hashes for population without another input scan.
pub(super) enum PrefixLookup {
    Hit(PrefixMatch),
    Miss(Vec<(usize, Blake3Hash)>),
}

/// Hash sorted boundary prefixes incrementally.
fn hash_prefixes<'a>(
    mut hasher: blake3::Hasher,
    input: &'a str,
    boundaries: &'a [usize],
) -> impl Iterator<Item = (usize, Blake3Hash)> + 'a {
    let mut last_pos = 0;
    boundaries.iter().map(move |&boundary_pos| {
        hasher.update(&input.as_bytes()[last_pos..boundary_pos]);
        last_pos = boundary_pos;
        (boundary_pos, *hasher.finalize().as_bytes())
    })
}

/// Positions immediately after each special-token occurrence in `text`: after those of
/// `matches` that `is_cut` accepts.
///
/// Callers supply token strings that the inner tokenizer treats as atomic, so a boundary
/// immediately after a selected occurrence is a safe split point:
/// `tokenize(prefix) + tokenize(suffix) == tokenize(prefix + suffix)`. The overlapping scan
/// is safe only when registered special-token occurrences cannot overlap; construction
/// screens out other sets with [`first_unsafe_overlap`]. A boundary at the end of the input
/// is omitted because there is no suffix to encode.
///
/// `rules` keep that invariant for tokenizers whose specials are not plain literals:
/// - an `rstrip` token's boundary moves past the whitespace it consumes, and is skipped if
///   that whitespace runs into the next special token;
/// - with a first-word marker, a boundary is kept only before a space, the marker, or the
///   next special token, so the suffix never gains a marker the full input lacks.
///
/// `matches` are all the matcher's matches in `text`, in order: one that is not a cut
/// still bounds the whitespace an `rstrip` token before it can take. `exact`: every match
/// is one the tokenizer makes, so any of them counts as the next special token;
/// otherwise only a cut does.
fn boundaries_after(
    text: &str,
    matches: impl Iterator<Item = Match>,
    is_cut: impl Fn(&Match) -> bool,
    exact: bool,
    rules: &PrefixSplitRules,
) -> Vec<usize> {
    let mut boundaries = Vec::new();
    let mut matches = matches.peekable();
    while let Some(m) = matches.next() {
        if !is_cut(&m) {
            continue;
        }
        let next = matches.peek();
        let mut end = m.end();
        if rules.rstrip.iter().any(|token| *token == text[m.range()]) {
            let rest = &text[end..];
            end += rest.len() - rest.trim_start().len();
            if next.is_some_and(|next| end > next.start()) {
                continue;
            }
        }
        let suffix_ok = rules.first_word_marker.is_none_or(|marker| {
            next.is_some_and(|next| end == next.start() && (exact || is_cut(next)))
                || text[end..].starts_with([' ', marker])
        });
        if end < text.len() && suffix_ok {
            boundaries.push(end);
        }
    }
    boundaries.sort_unstable();
    boundaries.dedup();
    boundaries
}

/// Finds the boundaries of one kind of entry: after each match of a pattern marked in
/// `is_cut`.
struct BoundaryMatcher {
    automaton: AhoCorasick,
    is_cut: Vec<bool>,
    /// `automaton` matches the tokenizer's whole added vocabulary the way the tokenizer
    /// does (leftmost-longest, no overlaps), so its matches are the tokenizer's own.
    /// Otherwise every occurrence of every pattern is a match.
    scan: bool,
}

impl BoundaryMatcher {
    /// A boundary after every occurrence of `cut_tokens`; an occurrence of
    /// `other_tokens` is a match without one. `None` when there are no cut tokens.
    fn after_each(cut_tokens: &[String], other_tokens: &[String]) -> Option<Self> {
        (!cut_tokens.is_empty()).then(|| Self {
            automaton: AhoCorasick::new(cut_tokens.iter().chain(other_tokens))
                .expect("special tokens form a valid Aho-Corasick automaton"),
            is_cut: (0..cut_tokens.len() + other_tokens.len())
                .map(|pattern| pattern < cut_tokens.len())
                .collect(),
            scan: false,
        })
    }

    /// `automaton` matches `vocabulary` like the tokenizer; cut after `cut_tokens` only.
    fn scan(automaton: AhoCorasick, vocabulary: &[String], cut_tokens: &[String]) -> Self {
        let cuts: HashSet<&str> = cut_tokens.iter().map(String::as_str).collect();
        Self {
            automaton,
            is_cut: vocabulary
                .iter()
                .map(|token| cuts.contains(token.as_str()))
                .collect(),
            scan: true,
        }
    }

    fn boundaries(&self, text: &str, rules: &PrefixSplitRules) -> Vec<usize> {
        let is_cut = |m: &Match| self.is_cut[m.pattern().as_usize()];
        if self.scan {
            boundaries_after(text, self.automaton.find_iter(text), is_cut, true, rules)
        } else {
            let matches = self.automaton.find_overlapping_iter(text);
            boundaries_after(text, matches, is_cut, false, rules)
        }
    }
}

/// What a backend knows about one added token.
pub(crate) struct AddedTokenInfo<'a> {
    pub content: &'a str,
    pub special: bool,
    pub lstrip: bool,
    pub rstrip: bool,
    pub single_word: bool,
    pub normalized: bool,
}

/// Fill the added-token parts of [`PrefixSplitRules`] for a tokenizer that matches added
/// tokens the way Hugging Face `tokenizers` does. `inert_normalizer`: the normalizer
/// leaves every text as it is.
pub(crate) fn added_token_rules(
    tokens: &[AddedTokenInfo<'_>],
    inert_normalizer: bool,
) -> PrefixSplitRules {
    let mut rules = PrefixSplitRules::default();
    let tokens: Vec<&AddedTokenInfo<'_>> = tokens
        .iter()
        .filter(|token| !token.content.is_empty())
        .collect();
    let vocabulary: Vec<&str> = tokens.iter().map(|token| token.content).collect();
    for token in &tokens {
        if token.rstrip {
            rules.rstrip.push(token.content.to_string());
        }
        if token.single_word {
            rules.single_word.push(token.content.to_string());
        }
    }
    // The tokenizer matches tokens that are not normalized on the raw text first and
    // normalized ones on what is left, each pass leftmost-longest. A normalized token is
    // found where one pass over the raw text finds it only if normalizing changes
    // nothing and no token of the first pass takes whitespace its spelling starts or
    // ends with (`rstrip`, `lstrip`).
    let (normalized, plain): (Vec<&AddedTokenInfo<'_>>, Vec<&AddedTokenInfo<'_>>) =
        tokens.iter().partition(|token| token.normalized);
    let plain_lstrip = plain.iter().any(|token| token.lstrip);
    let plain_rstrip = plain.iter().any(|token| token.rstrip);
    let normalized_match_raw_text = inert_normalizer
        && !normalized.iter().any(|token| {
            (plain_rstrip && token.content.starts_with(char::is_whitespace))
                || (plain_lstrip && token.content.ends_with(char::is_whitespace))
        });
    // Without a scan of the whole vocabulary: non-special tokens that no other added
    // token (and no second occurrence of themselves) can overlap. `special` plays no
    // part in encoding; `rstrip` and `single_word` make the match depend on what
    // follows.
    rules.extra_cut_tokens = tokens
        .iter()
        .filter(|token| {
            !token.special
                && !token.rstrip
                && !token.single_word
                && (!token.normalized || normalized_match_raw_text)
                && !token.content.trim().is_empty()
                && cannot_overlap(token.content, &vocabulary)
        })
        .map(|token| token.content.to_string())
        .collect();
    // The two passes equal one leftmost-longest pass over the raw text when no token is
    // normalized, or when the normalized ones are found on the raw text and none can
    // overlap a token of the first pass. `single_word` is left out: the cache's scan does
    // not check the characters around a match.
    let one_pass = normalized.is_empty()
        || (normalized_match_raw_text
            && !normalized.iter().any(|a| {
                plain
                    .iter()
                    .any(|b| tokens_can_overlap(a.content, b.content))
            }));
    if one_pass && !tokens.iter().any(|token| token.single_word) && !tokens.is_empty() {
        rules.match_vocabulary = Some(vocabulary.iter().map(|token| token.to_string()).collect());
    }
    rules
}

fn has_nontrivial_self_overlap(token: &str) -> bool {
    let bytes = token.as_bytes();
    (1..bytes.len()).any(|overlap| bytes[bytes.len() - overlap..] == bytes[..overlap])
}

fn tokens_can_overlap(a: &str, b: &str) -> bool {
    if a.contains(b) || b.contains(a) {
        return true;
    }

    let a = a.as_bytes();
    let b = b.as_bytes();
    let max_overlap = a.len().min(b.len());
    (1..max_overlap).any(|overlap| {
        a[a.len() - overlap..] == b[..overlap] || b[b.len() - overlap..] == a[..overlap]
    })
}

/// Whether no occurrence of `token` can overlap an occurrence of itself or of another
/// entry of `vocabulary` (which may hold `token`).
pub(super) fn cannot_overlap(token: &str, vocabulary: &[&str]) -> bool {
    !has_nontrivial_self_overlap(token)
        && vocabulary
            .iter()
            .all(|other| *other == token || !tokens_can_overlap(token, other))
}

/// Whether an occurrence of one of `tokens` can overlap one of `others`.
pub(super) fn any_can_overlap(tokens: &[String], others: &[&str]) -> bool {
    tokens
        .iter()
        .any(|token| others.iter().any(|other| tokens_can_overlap(token, other)))
}

/// Returns the first pair of special tokens whose occurrences can overlap.
///
/// The cache cuts after the end of *every* occurrence of *every* special token.
/// That equals the tokenizer's own segmentation only when occurrences cannot overlap;
/// otherwise a reported boundary can land strictly inside the span the tokenizer actually
/// consumed, and splitting there breaks the module invariant
/// `tokenize(prefix) + tokenize(suffix) == tokenize(prefix + suffix)`.
pub(super) fn first_unsafe_overlap(special_tokens: &[String]) -> Option<(&str, &str)> {
    for (index, token) in special_tokens.iter().enumerate() {
        if token.is_empty() {
            continue;
        }
        if has_nontrivial_self_overlap(token) {
            return Some((token, token));
        }
        for other in &special_tokens[index + 1..] {
            if !other.is_empty() && token != other && tokens_can_overlap(token, other) {
                return Some((token, other));
            }
        }
    }

    None
}

/// Test-only reference: build a one-off automaton and find boundaries. Production goes
/// through [`L1Cache::boundaries`], which reuses a process-once automaton.
#[cfg(test)]
fn find_special_token_boundaries(text: &str, special_tokens: &[&str]) -> Vec<usize> {
    if special_tokens.is_empty() {
        return Vec::new();
    }
    let matcher = AhoCorasick::new(special_tokens)
        .expect("special tokens form a valid Aho-Corasick automaton");
    let matches = matcher.find_overlapping_iter(text);
    boundaries_after(text, matches, |_| true, false, &PrefixSplitRules::default())
}

/// Optional per-event observer. `on_hit` runs after each cache hit, `on_miss`
/// after each miss — wired by `CachedTokenizer::with_observer` to push events
/// straight into Prometheus counters without a periodic sampling step.
pub type CacheEventFn = Arc<dyn Fn() + Send + Sync>;

/// L1 cache: prefix matching at special-token boundaries, backed by a weighted W-TinyLFU
/// [`moka`] cache that owns storage, recency/frequency tracking, and eviction. Hit/miss
/// counts (our notion of a *prefix* hit) are tracked separately for metrics.
pub struct L1Cache {
    cache: SharedTokenizerCache,
    shared: bool,
    namespace: Vec<u8>,
    namespace_hash: Blake3Hash,
    /// Finds the boundaries of the prefix entries in a single pass; built once at
    /// construction (`None` when there are no special tokens).
    matcher: Option<BoundaryMatcher>,
    /// Finds the boundaries of the span entries, where those have more cut tokens than
    /// the prefix entries (`None`: the same boundaries).
    span_matcher: Option<BoundaryMatcher>,
    /// Set by [`super::CachedTokenizer`] from its inner tokenizer; empty otherwise.
    pub(super) split_rules: PrefixSplitRules,
    hits: AtomicU64,
    misses: AtomicU64,
    on_hit: Option<CacheEventFn>,
    on_miss: Option<CacheEventFn>,
}

impl L1Cache {
    /// `special_tokens` is the atomic special-token set whose boundaries the cache splits
    /// at; an empty set leaves L1 inert (no boundaries, no entries).
    pub fn new(max_memory: usize, special_tokens: Vec<String>) -> Self {
        Self {
            shared: false,
            ..Self::new_with_cache(SharedTokenizerCache::new(max_memory), special_tokens, b"")
        }
    }

    /// Use shared storage. Equal namespaces must describe identical tokenizer behavior.
    pub fn new_with_cache(
        cache: SharedTokenizerCache,
        mut special_tokens: Vec<String>,
        namespace: &[u8],
    ) -> Self {
        special_tokens.retain(|token| !token.is_empty());

        // Build the boundary automaton once; `None` when there are no special tokens.
        let matcher = BoundaryMatcher::after_each(&special_tokens, &[]);

        Self {
            cache,
            shared: true,
            namespace: namespace.to_vec(),
            namespace_hash: *namespace_hasher(namespace).finalize().as_bytes(),
            matcher,
            span_matcher: None,
            split_rules: PrefixSplitRules::default(),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            on_hit: None,
            on_miss: None,
        }
    }

    fn hasher(&self) -> blake3::Hasher {
        namespace_hasher(&self.namespace)
    }

    fn hash_prefix(&self, prefix: &[u8]) -> Blake3Hash {
        let mut hasher = self.hasher();
        hasher.update(prefix);
        *hasher.finalize().as_bytes()
    }

    pub(super) fn insert(&self, hash: Blake3Hash, tokens: Arc<[TokenIdType]>) {
        self.cache.cache.insert(
            hash,
            CachedPrefix {
                namespace: self.namespace_hash,
                tokens,
                chunk_state: None,
            },
        );
    }

    /// Hasher for chunk keys of one ordinary segment: feed it the segment text in order
    /// and finalize at each chunk end. A chunk key is the digest of the segment prefix
    /// that ends at the chunk, so it identifies the chunk's start, end and the reference
    /// cut state at its start. UTF-8 never contains `0xFE`, so the key space is disjoint
    /// from prefix keys; the first byte also differs from segment keys.
    pub(super) fn chunk_hasher(&self, rule: OrdinaryChunking) -> blake3::Hasher {
        let mut hasher = self.hasher();
        hasher.update(&[CHUNK_KEY_TAG]);
        hasher.update(&rule.key_tag());
        hasher
    }

    pub(super) fn insert_chunk(
        &self,
        hash: Blake3Hash,
        tokens: Arc<[TokenIdType]>,
        state: ReferenceCutState,
    ) {
        self.cache.cache.insert(
            hash,
            CachedPrefix {
                namespace: self.namespace_hash,
                tokens,
                chunk_state: Some(state),
            },
        );
    }

    pub(super) fn get_chunk(
        &self,
        key: &Blake3Hash,
    ) -> Option<(Arc<[TokenIdType]>, ReferenceCutState)> {
        let entry = self.cache.cache.get(key)?;
        Some((entry.tokens, entry.chunk_state?))
    }

    /// Key of one renderer segment's tokens.
    ///
    /// Prefix keys hash UTF-8 text, which never contains the byte `0xFF`; starting the
    /// segment key with it keeps the two key spaces disjoint within a namespace.
    pub(super) fn segment_key(&self, text: &str, allow_special: bool) -> Blake3Hash {
        let mut hasher = self.hasher();
        hasher.update(&[SEGMENT_KEY_TAG, allow_special as u8]);
        hasher.update(text.as_bytes());
        *hasher.finalize().as_bytes()
    }

    /// Key of the tokens of a run of consecutive renderer segments. Each segment is
    /// framed by its `allow_special` flag and length, so two runs with the same joined
    /// text but different segments or flags get different keys.
    pub(super) fn packed_key(&self, segments: &[EncodeSegment<'_>]) -> Blake3Hash {
        let mut hasher = self.hasher();
        hasher.update(&[PACKED_KEY_TAG]);
        for segment in segments {
            hasher.update(&[segment.allow_special as u8]);
            hasher.update(&(segment.text.len() as u64).to_le_bytes());
            hasher.update(segment.text.as_bytes());
        }
        *hasher.finalize().as_bytes()
    }

    /// Key of the tokens of one span of text between two boundaries.
    pub(super) fn span_key(&self, text: &str) -> Blake3Hash {
        let mut hasher = self.hasher();
        hasher.update(&[SPAN_KEY_TAG]);
        hasher.update(text.as_bytes());
        *hasher.finalize().as_bytes()
    }

    pub(super) fn get(&self, key: &Blake3Hash) -> Option<Arc<[TokenIdType]>> {
        self.cache.cache.get(key).map(|entry| entry.tokens)
    }

    /// Count one lookup in the hit / miss counters and notify the observers.
    pub(super) fn record_lookup(&self, hit: bool) {
        if hit {
            self.hits.fetch_add(1, Ordering::Relaxed);
            if let Some(cb) = &self.on_hit {
                cb();
            }
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            if let Some(cb) = &self.on_miss {
                cb();
            }
        }
    }

    /// Install hit/miss callbacks. Replaces any previously-set observers.
    pub fn set_observer(&mut self, on_hit: CacheEventFn, on_miss: CacheEventFn) {
        self.on_hit = Some(on_hit);
        self.on_miss = Some(on_miss);
    }

    /// Special-token boundaries in `text` via the process-once Aho-Corasick automaton built
    /// at construction — a single pass over the input rather than one `str::find` sweep per
    /// token. Empty when the cache has no special tokens.
    fn boundaries(&self, text: &str) -> Vec<usize> {
        match &self.matcher {
            Some(matcher) => matcher.boundaries(text, &self.split_rules),
            None => Vec::new(),
        }
    }

    /// The boundaries the span entries of [`super::CachedTokenizer`] are cut at: those of
    /// the prefix entries, and the further ones a tokenizer reports as safe.
    pub(super) fn span_boundaries(&self, text: &str) -> Vec<usize> {
        match &self.span_matcher {
            Some(matcher) => matcher.boundaries(text, &self.split_rules),
            None => self.boundaries(text),
        }
    }

    /// Cut prefix entries after every occurrence of `special_tokens` and span entries
    /// after every occurrence of `span_cut_tokens`: the special tokens and the further
    /// cut tokens the tokenizer reports (it holds `special_tokens`). `other_tokens` are
    /// added tokens that are no safe cut; their occurrences are matched so that no cut
    /// is made into them.
    pub(super) fn cut_after(
        &mut self,
        special_tokens: &[String],
        span_cut_tokens: &[String],
        other_tokens: &[String],
    ) {
        self.matcher = BoundaryMatcher::after_each(special_tokens, other_tokens);
        self.span_matcher = (span_cut_tokens.len() > special_tokens.len())
            .then(|| BoundaryMatcher::after_each(span_cut_tokens, other_tokens))
            .flatten();
    }

    /// Find boundaries by matching the tokenizer's whole added `vocabulary` the way it
    /// does (leftmost-longest, no overlaps). Prefix entries are cut after
    /// `special_tokens` only, span entries after `span_cut_tokens` (which holds
    /// `special_tokens`).
    pub(super) fn scan_vocabulary(
        &mut self,
        vocabulary: &[String],
        special_tokens: &[String],
        span_cut_tokens: &[String],
    ) {
        let automaton = AhoCorasick::builder()
            .match_kind(MatchKind::LeftmostLongest)
            .build(vocabulary)
            .expect("added tokens form a valid Aho-Corasick automaton");
        self.span_matcher = (span_cut_tokens.len() > special_tokens.len())
            .then(|| BoundaryMatcher::scan(automaton.clone(), vocabulary, span_cut_tokens));
        self.matcher = Some(BoundaryMatcher::scan(automaton, vocabulary, special_tokens));
    }

    /// Try to find the longest prefix match at a special-token boundary.
    ///
    /// Returns `(cached_tokens, byte_offset, deepest_boundary)` if found. The caller
    /// extends the cached tokens with a fresh encode of `input[byte_offset..]`;
    /// `deepest_boundary` is the deepest special-token boundary in `input` (end-exclusive),
    /// handed back so [`extend_after_match`] need not rescan the input for it.
    pub fn longest_prefix_match(&self, input: &str) -> Option<(Arc<[TokenIdType]>, usize, usize)> {
        match self.lookup_prefix(input) {
            PrefixLookup::Hit(matched) => {
                Some((matched.tokens, matched.prefix_len, matched.deepest_boundary))
            }
            PrefixLookup::Miss(_) => None,
        }
    }

    /// Look up the longest cached prefix, retaining hashes for extension or population.
    /// The returned offsets and digests must be used with this same input.
    pub(super) fn lookup_prefix(&self, input: &str) -> PrefixLookup {
        let lookup = self.find_prefix(input);
        self.record_lookup(matches!(lookup, PrefixLookup::Hit(_)));
        lookup
    }

    /// [`Self::lookup_prefix`] without counting the lookup, for a caller that counts
    /// several as one.
    pub(super) fn find_prefix(&self, input: &str) -> PrefixLookup {
        let boundaries = self.boundaries(input);

        if boundaries.is_empty() {
            return PrefixLookup::Miss(Vec::new());
        }

        let prefix_hashes: Vec<_> = hash_prefixes(self.hasher(), input, &boundaries).collect();

        for &(boundary_pos, hash_bytes) in prefix_hashes.iter().rev() {
            if let Some(entry) = self.cache.cache.get(&hash_bytes) {
                // Share cached tokens to avoid copying the prefix during lookup.
                let &(deepest_boundary, deepest_hash) =
                    prefix_hashes.last().expect("prefix hashes is non-empty");
                return PrefixLookup::Hit(PrefixMatch {
                    tokens: entry.tokens,
                    prefix_len: boundary_pos,
                    deepest_boundary,
                    deepest_hash: Some(deepest_hash),
                });
            }
        }

        PrefixLookup::Miss(prefix_hashes)
    }

    /// Insert prefix entries at every special-token boundary (e.g. to pre-seed the cache).
    ///
    /// Uses incremental hashing and incremental tokenization (per-segment encode of the
    /// delta text between adjacent boundaries) so populating N entries costs one full
    /// re-tokenize total, split across the segments. The miss path uses
    /// [`Self::populate_and_encode`] instead, which reuses this same work to *also* return
    /// the full token vector (avoiding a redundant second tokenization).
    pub fn insert_at_boundaries<E: Encoder + ?Sized>(
        &self,
        input: &str,
        tokenizer: &E,
    ) -> anyhow::Result<()> {
        let boundaries = self.boundaries(input);
        if boundaries.is_empty() {
            return Ok(());
        }
        self.populate_boundaries(
            input,
            hash_prefixes(self.hasher(), input, &boundaries),
            tokenizer,
        )?;
        Ok(())
    }

    /// Miss-path encode: tokenize `input` exactly once, caching the cumulative prefix at
    /// every special-token boundary as we go, and return the full token-id vector. This
    /// replaces a separate full `encode` + [`Self::insert_at_boundaries`], which together
    /// tokenized the input ~twice (once for the result, once split across segments).
    ///
    /// The concatenation of the per-segment encodes equals an uncached `encode(input)`
    /// because special tokens are atomic in BPE — the same invariant the hit path relies
    /// on. Returns token-ids only; the caller wraps them in [`crate::Encoding::Sp`].
    pub fn populate_and_encode<E: Encoder + ?Sized>(
        &self,
        input: &str,
        tokenizer: &E,
    ) -> anyhow::Result<Vec<TokenIdType>> {
        let boundaries = self.boundaries(input);
        self.populate_and_encode_with_hashes(
            input,
            hash_prefixes(self.hasher(), input, &boundaries),
            tokenizer,
        )
    }

    /// Populate a miss using sorted boundary hashes, then encode the tail.
    /// All offsets and digests must describe this same input; public callers compute
    /// them lazily, while CachedTokenizer supplies hashes retained from lookup.
    pub(super) fn populate_and_encode_with_hashes<E: Encoder + ?Sized>(
        &self,
        input: &str,
        prefix_hashes: impl Iterator<Item = (usize, Blake3Hash)>,
        tokenizer: &E,
    ) -> anyhow::Result<Vec<TokenIdType>> {
        let (mut running, tail_start) =
            self.populate_boundaries(input, prefix_hashes, tokenizer)?;
        if tail_start == 0 {
            return Ok(tokenizer.encode(input)?.token_ids().to_vec());
        }

        let tail = tokenizer.encode(&input[tail_start..])?;
        running.extend_from_slice(tail.token_ids());
        Ok(running)
    }

    /// Tokenize each segment and cache its cumulative prefix with the supplied digest.
    /// Return the running tokens and last boundary. Earlier entries survive later encode failures.
    fn populate_boundaries<E: Encoder + ?Sized>(
        &self,
        input: &str,
        prefix_hashes: impl Iterator<Item = (usize, Blake3Hash)>,
        tokenizer: &E,
    ) -> anyhow::Result<(Vec<TokenIdType>, usize)> {
        #[cfg(debug_assertions)]
        let mut validation_hasher = self.hasher();
        let mut running_tokens: Vec<TokenIdType> = Vec::new();
        let mut last_pos = 0;

        for (boundary_pos, hash_bytes) in prefix_hashes {
            #[cfg(debug_assertions)]
            {
                validation_hasher.update(&input.as_bytes()[last_pos..boundary_pos]);
                debug_assert_eq!(hash_bytes, *validation_hasher.finalize().as_bytes());
            }

            // Incremental tokenization. Dynamo's Encoder has no `add_special_tokens`
            // parameter — equivalent to upstream always passing `false` past the first
            // segment (which is also what Dynamo's HF impl always does for the first).
            let seg = tokenizer.encode(&input[last_pos..boundary_pos])?;
            running_tokens.extend_from_slice(seg.token_ids());

            let prefix_tokens: Arc<[TokenIdType]> = running_tokens.as_slice().into();
            self.insert(hash_bytes, prefix_tokens);

            last_pos = boundary_pos;
        }

        Ok((running_tokens, last_pos))
    }

    /// Extend the cache on a *partial* hit so the next turn of a growing conversation
    /// hits deeper. [`super::CachedTokenizer`] does not call this: with
    /// [`super::CachedTokenizer::with_extend`] it keeps one entry per span instead.
    /// Given the `(prefix_tokens, prefix_len, deepest_boundary)` returned by
    /// [`longest_prefix_match`], tokenize the remaining suffix and cache the cumulative
    /// prefix at the suffix's **deepest** special-token boundary, then return the full
    /// merged token vector.
    ///
    /// Deepest-only is intentional: in an append-only conversation the next turn always
    /// reaches the deepest boundary, so caching it bounds per-turn work to the newest
    /// exchange; shallow/branching coverage already comes from the miss path's
    /// [`insert_at_boundaries`]. Splitting at special-token boundaries is correctness-safe
    /// because special tokens are atomic in BPE
    /// (`tokenize(a) + tokenize(b) == tokenize(a + b)`).
    ///
    /// Note: unlike the read-only fast path, this **writes** to the cache on a hit
    /// (one insert + possible eviction). It relies on the same best-effort memory
    /// accounting as [`insert_at_boundaries`].
    pub fn extend_after_match<E: Encoder + ?Sized>(
        &self,
        input: &str,
        prefix_tokens: Arc<[TokenIdType]>,
        prefix_len: usize,
        deepest_boundary: usize,
        tokenizer: &E,
    ) -> anyhow::Result<Vec<TokenIdType>> {
        self.extend_after_match_with_hash(
            input,
            PrefixMatch {
                tokens: prefix_tokens,
                prefix_len,
                deepest_boundary,
                deepest_hash: None,
            },
            tokenizer,
        )
    }

    /// Extend a partial hit, reusing lookup's deepest digest for the new entry.
    /// `matched` must describe this same input. The public compatibility wrapper alone
    /// omits the digest and computes it here when an insertion is needed.
    pub(super) fn extend_after_match_with_hash<E: Encoder + ?Sized>(
        &self,
        input: &str,
        matched: PrefixMatch,
        tokenizer: &E,
    ) -> anyhow::Result<Vec<TokenIdType>> {
        let PrefixMatch {
            tokens: prefix_tokens,
            prefix_len,
            deepest_boundary,
            deepest_hash,
        } = matched;
        // Boundaries exclude input.len(), so the trailing segment is nonempty.
        let deepest = (deepest_boundary > prefix_len).then_some(deepest_boundary);

        let Some(deepest) = deepest else {
            let suffix_enc = tokenizer.encode(&input[prefix_len..])?;
            // Reserve once to avoid copying the cached prefix during vector growth.
            let mut merged = Vec::with_capacity(prefix_tokens.len() + suffix_enc.token_ids().len());
            merged.extend_from_slice(&prefix_tokens);
            merged.extend_from_slice(suffix_enc.token_ids());
            return Ok(merged);
        };

        // Encode both segments first to reserve capacity without recopying the prefix.
        let seg_a = tokenizer.encode(&input[prefix_len..deepest])?;
        let seg_b = tokenizer.encode(&input[deepest..])?;
        let mut cumulative = Vec::with_capacity(
            prefix_tokens.len() + seg_a.token_ids().len() + seg_b.token_ids().len(),
        );
        cumulative.extend_from_slice(&prefix_tokens);
        cumulative.extend_from_slice(seg_a.token_ids());

        let hash_bytes =
            deepest_hash.unwrap_or_else(|| self.hash_prefix(&input.as_bytes()[..deepest]));
        debug_assert_eq!(hash_bytes, self.hash_prefix(&input.as_bytes()[..deepest]));

        // Copy only the populated prefix, excluding capacity reserved for the tail.
        let tokens: Arc<[TokenIdType]> = cumulative.as_slice().into();
        self.insert(hash_bytes, tokens);

        cumulative.extend_from_slice(seg_b.token_ids());
        Ok(cumulative)
    }

    fn storage_stats(&self) -> SharedTokenizerCacheStats {
        if self.shared {
            self.cache.namespace_stats(&self.namespace_hash)
        } else {
            self.cache.stats()
        }
    }

    /// Number of live entries. Shared caches scan this namespace after maintenance;
    /// private caches use Moka's entry count. Concurrent writes can change the result.
    pub fn len(&self) -> usize {
        self.storage_stats().entries
    }

    pub fn is_empty(&self) -> bool {
        if !self.shared {
            return self.len() == 0;
        }
        self.cache.cache.run_pending_tasks();
        !self
            .cache
            .cache
            .iter()
            .any(|(_, entry)| entry.namespace == self.namespace_hash)
    }

    pub fn stats(&self) -> L1CacheStats {
        let storage = self.storage_stats();
        let hits = self.hits.load(Ordering::Relaxed);
        let misses = self.misses.load(Ordering::Relaxed);
        let total_requests = hits + misses;

        L1CacheStats {
            hits,
            misses,
            entries: storage.entries,
            memory_bytes: storage.memory_bytes,
            hit_rate: if total_requests > 0 {
                hits as f64 / total_requests as f64
            } else {
                0.0
            },
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct L1CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub entries: usize,
    pub memory_bytes: usize,
    pub hit_rate: f64,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "hf")]
    use crate::{HuggingFaceTokenizer, traits::Tokenizer};

    // TinyLlama: real Llama BPE with `<s>` and `</s>` as added tokens with
    // `special: true, normalized: false` — atomic in BPE, safe boundary points.
    #[cfg(feature = "hf")]
    const TINYLLAMA_PATH: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/sample-models/TinyLlama_v1.1/tokenizer.json"
    );

    const SPECIALS: &[&str] = &["<s>", "</s>"];

    #[cfg(feature = "hf")]
    fn load_tokenizer() -> Arc<dyn Tokenizer> {
        Arc::new(HuggingFaceTokenizer::from_file(TINYLLAMA_PATH).expect("load TinyLlama"))
    }

    /// An `L1Cache` over the TinyLlama [`SPECIALS`] with the given byte budget.
    fn test_cache(max_memory: usize) -> L1Cache {
        L1Cache::new(
            max_memory,
            SPECIALS.iter().map(|s| (*s).to_string()).collect(),
        )
    }

    fn strings(tokens: &[&str]) -> Vec<String> {
        tokens.iter().map(|token| token.to_string()).collect()
    }

    #[test]
    fn prefix_hash_length_delimits_the_namespace() {
        let storage = SharedTokenizerCache::new(1024);
        let mut hashes = Vec::new();
        for (namespace, prefix) in [("", "abc"), ("a", "bc"), ("ab", "c")] {
            let cache = L1Cache::new_with_cache(storage.clone(), vec![], namespace.as_bytes());
            let bytes = [
                (namespace.len() as u64).to_le_bytes().as_slice(),
                namespace.as_bytes(),
                prefix.as_bytes(),
            ]
            .concat();
            let expected = *blake3::hash(&bytes).as_bytes();
            assert_eq!(cache.hash_prefix(prefix.as_bytes()), expected);
            assert!(!hashes.contains(&expected));
            hashes.push(expected);
        }
    }

    #[test]
    fn packed_keys_tell_apart_runs_with_the_same_joined_text() {
        let cache = L1Cache::new(1024, Vec::new());
        let segment = |text, allow_special| EncodeSegment {
            text,
            allow_special,
        };
        let keys = [
            cache.packed_key(&[segment("<s>", true), segment("user", false)]),
            cache.packed_key(&[segment("<s>", false), segment("user", false)]),
            cache.packed_key(&[segment("<s>", true), segment("user", true)]),
            cache.packed_key(&[segment("<s>u", true), segment("ser", false)]),
            cache.packed_key(&[segment("<s>user", true)]),
            // The other kinds of key for the same text.
            cache.segment_key("<s>user", true),
            cache.span_key("<s>user"),
            cache.hash_prefix(b"<s>user"),
        ];
        let distinct: HashSet<_> = keys.iter().collect();
        assert_eq!(distinct.len(), keys.len());
        assert_eq!(
            keys[0],
            cache.packed_key(&[segment("<s>", true), segment("user", false)])
        );
    }

    #[test]
    fn small_entries_count_as_the_minimum_weight() {
        let cache = L1Cache::new(1024 * 1024, Vec::new());
        cache.insert(cache.span_key("a"), Arc::from([1, 2, 3]));
        cache.insert(cache.span_key("b"), Arc::from(vec![7; 100]));
        let stats = cache.stats();
        assert_eq!(stats.entries, 2);
        assert_eq!(
            stats.memory_bytes,
            MIN_ENTRY_WEIGHT + 100 * size_of::<TokenIdType>()
        );
    }

    #[test]
    fn boundaries_are_after_each_special_token_occurrence() {
        let input = "<s>system\nHi</s><s>user\nHello</s>";
        let bounds = find_special_token_boundaries(input, SPECIALS);
        // Drop the trailing boundary (==text.len()), so 3 not 4 boundaries.
        assert_eq!(bounds.len(), 3);
        for w in bounds.windows(2) {
            assert!(w[0] < w[1], "boundaries must be strictly increasing");
        }
        assert!(bounds.iter().all(|&b| b < input.len()));
    }

    #[test]
    fn no_special_tokens_yields_no_boundaries() {
        assert!(find_special_token_boundaries("plain text", &[]).is_empty());
    }

    #[test]
    fn unsafe_overlap_detects_containment_crossing_and_self_overlap() {
        let cases = [
            (vec!["〈|", "〈|EOS|〉"], Some(("〈|", "〈|EOS|〉"))),
            (vec!["ab", "bc"], Some(("ab", "bc"))),
            (vec!["|◊|"], Some(("|◊|", "|◊|"))),
            (vec!["<s>", "<s>"], None),
        ];

        for (tokens, expected) in cases {
            let tokens: Vec<String> = tokens.into_iter().map(String::from).collect();
            assert_eq!(first_unsafe_overlap(&tokens), expected);
        }
    }

    /// An added token that is not special, rstrip, single-word or normalized.
    fn added(content: &str) -> AddedTokenInfo<'_> {
        AddedTokenInfo {
            content,
            special: false,
            lstrip: false,
            rstrip: false,
            single_word: false,
            normalized: false,
        }
    }

    fn rules_for(tokens: &[AddedTokenInfo<'_>], inert_normalizer: bool) -> PrefixSplitRules {
        added_token_rules(tokens, inert_normalizer)
    }

    #[test]
    fn extra_cut_tokens_are_the_added_tokens_nothing_can_overlap() {
        let tokens = [
            AddedTokenInfo {
                special: true,
                ..added("<s>")
            },
            added("<tool>"),
            // Contained in `<a><b>`; `<a><b>` contains it.
            added("<a>"),
            added("<a><b>"),
            // An occurrence can overlap the next one.
            added("abab"),
            AddedTokenInfo {
                rstrip: true,
                ..added("<pad>")
            },
            AddedTokenInfo {
                single_word: true,
                ..added("<word>")
            },
            added("  "),
            added(""),
        ];
        let rules = rules_for(&tokens, true);
        assert_eq!(rules.extra_cut_tokens, ["<tool>"]);
        assert_eq!(rules.rstrip, ["<pad>"]);
        assert_eq!(rules.single_word, ["<word>"]);
        // A `single_word` token: a scan over the vocabulary would not match like the
        // tokenizer.
        assert_eq!(rules.match_vocabulary, None);

        // A normalized token is matched on normalized text: a cut only when
        // normalizing changes nothing.
        let normalized = [AddedTokenInfo {
            normalized: true,
            ..added("<tool>")
        }];
        assert_eq!(rules_for(&normalized, true).extra_cut_tokens, ["<tool>"]);
        assert!(rules_for(&normalized, false).extra_cut_tokens.is_empty());

        // A token of the first pass that strips whitespace takes it from a normalized
        // token's spelling, which is then not matched: no cut after that one, and no
        // scan of the vocabulary.
        let with_stripping = |content, lstrip, rstrip| {
            let tokens = [
                AddedTokenInfo {
                    special: true,
                    lstrip,
                    rstrip,
                    ..added("<s>")
                },
                AddedTokenInfo {
                    normalized: true,
                    ..added(content)
                },
            ];
            let rules = rules_for(&tokens, true);
            (
                !rules.extra_cut_tokens.is_empty(),
                rules.match_vocabulary.is_some(),
            )
        };
        assert_eq!(with_stripping("<t> ", false, false), (true, true));
        assert_eq!(with_stripping("<t> ", false, true), (true, true));
        assert_eq!(with_stripping("<t> ", true, false), (false, false));
        assert_eq!(with_stripping(" <n>", false, false), (true, true));
        assert_eq!(with_stripping(" <n>", true, false), (true, true));
        assert_eq!(with_stripping(" <n>", false, true), (false, false));
    }

    #[test]
    fn vocabulary_is_reported_when_one_scan_matches_like_the_tokenizer() {
        let normalized = |content| AddedTokenInfo {
            normalized: true,
            ..added(content)
        };
        let vocabulary = |tokens: &[AddedTokenInfo<'_>], inert_normalizer| {
            rules_for(tokens, inert_normalizer).match_vocabulary
        };
        let some = |tokens: &[&str]| Some(tokens.iter().map(|token| token.to_string()).collect());

        assert_eq!(vocabulary(&[], true), None);
        // No normalized token: one pass over the raw text, whatever the normalizer does.
        assert_eq!(
            vocabulary(&[added("<a>"), added("<a><b>")], false),
            some(&["<a>", "<a><b>"])
        );
        // Normalized tokens are matched on normalized text.
        let all_normalized = [normalized("<a>"), normalized("<b>")];
        assert_eq!(vocabulary(&all_normalized, true), some(&["<a>", "<b>"]));
        assert_eq!(vocabulary(&all_normalized, false), None);
        // Both kinds: the tokenizer matches them in two passes. One pass finds the same
        // when the text is not changed in between and no match of one kind can overlap
        // one of the other.
        let mixed = [added("<a>"), normalized("<b>")];
        assert_eq!(vocabulary(&mixed, true), some(&["<a>", "<b>"]));
        assert_eq!(vocabulary(&mixed, false), None);
        assert_eq!(
            vocabulary(&[added("<a>"), normalized("<a><b>")], true),
            None
        );
    }

    #[test]
    fn scan_boundaries_follow_the_tokenizers_own_matches() {
        let text = "a〈|EOS|〉b〈|c|〉  d";
        let specials = ["〈|EOS|〉", "〈|", "|〉"];
        // Every occurrence, also the `〈|` (byte 5) and `|〉` inside `〈|EOS|〉`.
        assert_eq!(
            find_special_token_boundaries(text, &specials),
            [5, 12, 17, 22]
        );

        let mut cache = L1Cache::new(1024, Vec::new());
        cache.scan_vocabulary(
            &strings(&specials),
            &strings(&specials),
            &strings(&specials),
        );
        assert_eq!(cache.boundaries(text), [12, 17, 22]);

        // An rstrip token takes the whitespace after it.
        cache.split_rules.rstrip = strings(&["|〉"]);
        assert_eq!(cache.boundaries(text), [12, 17, 24]);

        // No cut after a token that is not a cut token, nor inside it. Span entries
        // have their own cut tokens.
        let mut cache = L1Cache::new(1024, Vec::new());
        let vocabulary = strings(&["<a>", "<a><b>", "<c>"]);
        cache.scan_vocabulary(&vocabulary, &strings(&["<a>"]), &strings(&["<a>", "<c>"]));
        assert_eq!(cache.boundaries("x<a><b>y<c>y<a>z"), [15]);
        assert_eq!(cache.span_boundaries("x<a><b>y<c>y<a>z"), [11, 15]);

        // Every match is the tokenizer's: before a first word, `<c>` counts as the
        // next special token although the prefix entries are not cut after it.
        cache.split_rules.first_word_marker = Some('▁');
        assert_eq!(cache.boundaries("x<a><c>y<a>z"), [4]);
        assert_eq!(cache.span_boundaries("x<a><c>y<a> z"), [4, 11]);
    }

    #[test]
    fn span_boundaries_are_the_prefix_boundaries_unless_given_more_cut_tokens() {
        let mut cache = L1Cache::new(1024, vec!["<s>".to_string()]);
        let text = "a<s>b<tool>c<s>d";
        assert_eq!(cache.boundaries(text), [4, 15]);
        assert_eq!(cache.span_boundaries(text), [4, 15]);

        cache.cut_after(&strings(&["<s>"]), &strings(&["<s>", "<tool>"]), &[]);
        assert_eq!(cache.boundaries(text), [4, 15]);
        assert_eq!(cache.span_boundaries(text), [4, 11, 15]);

        // Tokens that are matched without a cut after them: `<r>` does not take the
        // whitespace ` <w>` starts with, and before a first word only a cut token
        // counts as the next special token.
        let cuts = strings(&["<r>", "<s>"]);
        cache.cut_after(&cuts, &cuts, &strings(&[" <w>", "<x>"]));
        cache.split_rules.rstrip = strings(&["<r>"]);
        assert_eq!(cache.boundaries("a<r> <w>b<r> c"), [13]);
        cache.split_rules.first_word_marker = Some('▁');
        assert_eq!(cache.boundaries("a<s><s>b<s><x>c<s> d"), [4, 18]);
    }

    #[test]
    fn llama_numbered_special_tokens_do_not_trigger_overlap_guard() {
        let mut llama: Vec<String> = [
            "<|begin_of_text|>",
            "<|end_of_text|>",
            "<|start_header_id|>",
            "<|end_header_id|>",
            "<|eot_id|>",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        llama.extend((0..251).map(|id| format!("<|reserved_special_token_{id}|>")));

        assert_eq!(first_unsafe_overlap(&llama), None);
    }

    #[cfg(feature = "hf")]
    #[test]
    fn insert_then_lookup_finds_shared_prefix() {
        let cache = test_cache(1024 * 1024);
        let tokenizer = load_tokenizer();

        let warm = "<s>system\nYou are helpful.</s><s>user\nHi</s>";
        cache
            .insert_at_boundaries(warm, tokenizer.as_ref())
            .unwrap();
        assert!(!cache.is_empty());

        let target = "<s>system\nYou are helpful.</s><s>user\nDifferent question</s>";
        let (tokens, offset, _deepest) = cache
            .longest_prefix_match(target)
            .expect("shared prefix should match");
        assert!(offset > 0);
        assert!(!tokens.is_empty());
    }

    #[test]
    fn miss_increments_misses_counter() {
        let cache = test_cache(1024 * 1024);
        assert!(
            cache
                .longest_prefix_match("plain text no specials")
                .is_none()
        );
        assert_eq!(cache.stats().misses, 1);
    }

    #[cfg(feature = "hf")]
    #[test]
    fn hit_increments_hits_counter() {
        let cache = test_cache(1024 * 1024);
        let tokenizer = load_tokenizer();
        let warm = "<s>system\nA.</s><s>user\nB</s>";
        cache
            .insert_at_boundaries(warm, tokenizer.as_ref())
            .unwrap();
        let _ = cache.longest_prefix_match(warm);
        assert!(cache.stats().hits >= 1);
    }

    #[cfg(feature = "hf")]
    #[test]
    fn merge_invariant_holds_against_uncached_encode() {
        // Load-bearing correctness check: cached prefix + fresh suffix encode must
        // equal plain encode of the full input. Relies on `<s>`/`</s>` being atomic
        // in TinyLlama's BPE (they are).
        let cache = test_cache(1024 * 1024);
        let tokenizer = load_tokenizer();

        let template = "<s>system\nYou are helpful.</s><s>user\n";
        let warm = format!("{template}First.</s>");
        cache
            .insert_at_boundaries(&warm, tokenizer.as_ref())
            .unwrap();

        let target = format!("{template}A completely different second question.</s>");
        let (prefix_tokens, prefix_len, _deepest) = cache
            .longest_prefix_match(&target)
            .expect("should find prefix");

        let suffix = &target[prefix_len..];
        let suffix_enc = tokenizer.encode(suffix).unwrap();
        // longest_prefix_match returns the shared `Arc<[u32]>`; copy into a Vec to append the suffix.
        let mut merged = prefix_tokens.to_vec();
        merged.extend_from_slice(suffix_enc.token_ids());

        let plain = tokenizer.encode(&target).unwrap();
        assert_eq!(
            merged,
            plain.token_ids(),
            "merged tokens must equal plain encode"
        );
    }

    #[cfg(feature = "hf")]
    #[test]
    fn eviction_respects_memory_budget() {
        // 4 KB budget — tight enough to force eviction after a few inserts.
        let cache = test_cache(4 * 1024);
        let tokenizer = load_tokenizer();
        for i in 0..50 {
            let input =
                format!("<s>system\nPersona {i} chatty.</s><s>user\nTurn {i} content here.</s>");
            cache
                .insert_at_boundaries(&input, tokenizer.as_ref())
                .unwrap();
        }
        let stats = cache.stats();
        assert!(
            stats.memory_bytes <= 4 * 1024,
            "memory_bytes={} exceeds budget",
            stats.memory_bytes
        );
    }

    #[cfg(feature = "hf")]
    #[test]
    fn concurrent_inserts_and_lookups_do_not_corrupt() {
        use std::thread;

        let cache = Arc::new(test_cache(1024 * 1024));
        let tokenizer = load_tokenizer();

        let mut handles = vec![];
        for i in 0..10 {
            let cache_c = cache.clone();
            let tok = tokenizer.clone();
            handles.push(thread::spawn(move || {
                let input = format!("<s>system\nThread {i}.</s><s>user\nThread {i} body.</s>");
                cache_c.insert_at_boundaries(&input, tok.as_ref()).unwrap();
                let r = cache_c.longest_prefix_match(&input);
                assert!(r.is_some(), "thread {i} expected match after insert");
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert!(cache.stats().memory_bytes > 0);
        assert!(cache.stats().hits >= 10);
    }

    /// Build an append-only multi-turn conversation. `turns[i]` is the full prompt at
    /// turn `i`: the system prompt, `i + 1` completed user/assistant exchanges, and a
    /// diverging open user turn (no trailing special, so the deepest boundary is the
    /// `<s>` that opens it). Each `turns[i]` shares a strictly longer `</s>`-bounded
    /// prefix with `turns[i + 1]`.
    #[cfg(feature = "hf")]
    fn growing_chat_turns(n: usize) -> Vec<String> {
        let mut convo = String::from("<s>system\nYou are a helpful assistant.</s>");
        let mut turns = Vec::with_capacity(n);
        for i in 0..n {
            convo.push_str(&format!(
                "<s>user\nQuestion {i} please answer it.</s><s>assistant\nDetailed answer {i} follows here.</s>"
            ));
            turns.push(format!("{convo}<s>user\nFollow-up {i}"));
        }
        turns
    }

    #[cfg(feature = "hf")]
    #[test]
    fn extend_on_hit_advances_match_depth_each_turn() {
        // The load-bearing behavioral proof. Without extension the match offset is
        // pinned at turn-1 depth (hits never insert); with extension it advances every
        // turn, so the suffix re-tokenized per turn shrinks instead of growing.
        let tok = load_tokenizer();
        let turns = growing_chat_turns(5);

        // EXTEND OFF: seed turn 0 via the miss path, then only look up (never insert).
        let off = test_cache(8 * 1024 * 1024);
        off.insert_at_boundaries(&turns[0], tok.as_ref()).unwrap();
        let pinned = off.longest_prefix_match(&turns[1]).expect("hit").1;
        for t in &turns[1..] {
            let (_toks, offset, _deepest) = off.longest_prefix_match(t).expect("hit");
            assert_eq!(
                offset, pinned,
                "extend-off offset must stay pinned at turn-1 depth"
            );
        }

        // EXTEND ON: each hit caches the deepest boundary, so the next turn hits deeper.
        let on = test_cache(8 * 1024 * 1024);
        on.insert_at_boundaries(&turns[0], tok.as_ref()).unwrap();
        let mut prev = 0usize;
        for (i, t) in turns.iter().enumerate().skip(1) {
            let (prefix_tokens, offset, deepest) = on.longest_prefix_match(t).expect("hit");
            assert!(
                offset > prev,
                "turn {i}: extend-on offset {offset} must exceed previous {prev}"
            );
            prev = offset;

            // Extending must also preserve byte-exact correctness vs an uncached encode.
            let merged = on
                .extend_after_match(t, prefix_tokens, offset, deepest, tok.as_ref())
                .unwrap();
            let plain = tok.encode(t).unwrap();
            assert_eq!(
                merged,
                plain.token_ids(),
                "turn {i}: extend merge must equal plain encode"
            );
        }

        assert!(
            prev > pinned,
            "extend-on frontier ({prev}) must reach deeper than pinned extend-off depth ({pinned})"
        );
    }

    #[cfg(feature = "hf")]
    #[test]
    fn extend_on_hit_respects_budget_and_stays_correct() {
        // Tiny budget forces eviction (and over-budget skips) while extending; every
        // turn's encode must stay correct and memory must stay within budget.
        let tok = load_tokenizer();
        let cache = test_cache(4 * 1024);
        let turns = growing_chat_turns(20);
        cache.insert_at_boundaries(&turns[0], tok.as_ref()).unwrap();

        for t in &turns[1..] {
            let merged = match cache.longest_prefix_match(t) {
                Some((prefix_tokens, offset, deepest)) => cache
                    .extend_after_match(t, prefix_tokens, offset, deepest, tok.as_ref())
                    .unwrap(),
                None => {
                    // Full miss under eviction pressure — mirror the miss path.
                    let enc = tok.encode(t).unwrap();
                    cache.insert_at_boundaries(t, tok.as_ref()).unwrap();
                    enc.token_ids().to_vec()
                }
            };
            let plain = tok.encode(t).unwrap();
            assert_eq!(
                merged,
                plain.token_ids(),
                "encode must stay correct under eviction pressure"
            );
            assert!(
                cache.stats().memory_bytes <= 4 * 1024,
                "memory_bytes={} exceeds budget",
                cache.stats().memory_bytes
            );
        }
    }

    #[cfg(feature = "hf")]
    #[test]
    fn concurrent_extend_on_hit_does_not_corrupt() {
        use std::thread;

        let tok = load_tokenizer();
        let cache = Arc::new(test_cache(8 * 1024 * 1024));
        let turns = growing_chat_turns(8);
        // Seed turn 0 so every thread gets at least a partial hit.
        cache.insert_at_boundaries(&turns[0], tok.as_ref()).unwrap();

        let mut handles = vec![];
        for _ in 0..8 {
            let cache_c = cache.clone();
            let tok_c = tok.clone();
            let turns_c = turns.clone();
            handles.push(thread::spawn(move || {
                for t in &turns_c[1..] {
                    if let PrefixLookup::Hit(matched) = cache_c.lookup_prefix(t) {
                        let merged = cache_c
                            .extend_after_match_with_hash(t, matched, tok_c.as_ref())
                            .unwrap();
                        let plain = tok_c.encode(t).unwrap();
                        assert_eq!(
                            merged,
                            plain.token_ids(),
                            "concurrent extend must stay correct"
                        );
                    }
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert!(cache.stats().memory_bytes > 0);
    }

    #[cfg(feature = "hf")]
    #[test]
    fn extend_after_match_persists_correct_deepest_entry() {
        let tok = load_tokenizer();
        for unicode in [false, true] {
            let turns: Vec<_> = growing_chat_turns(3)
                .into_iter()
                .map(|t| {
                    if unicode {
                        t.replace("system", "system 世界 🦀")
                    } else {
                        t
                    }
                })
                .collect();

            let cache = test_cache(8 * 1024 * 1024);
            cache.insert_at_boundaries(&turns[0], tok.as_ref()).unwrap();

            let PrefixLookup::Hit(matched) = cache.lookup_prefix(&turns[1]) else {
                panic!("partial hit on turns[1]");
            };
            let prefix_len = matched.prefix_len;
            let deepest_boundary = matched.deepest_boundary;
            assert!(deepest_boundary > prefix_len);
            assert_eq!(
                matched.deepest_hash,
                Some(cache.hash_prefix(&turns[1].as_bytes()[..deepest_boundary]))
            );
            assert_ne!(
                matched.deepest_hash,
                Some(cache.hash_prefix(&turns[1].as_bytes()[..prefix_len]))
            );
            let entries_before = cache.stats().entries;

            let _merged = cache
                .extend_after_match_with_hash(&turns[1], matched, tok.as_ref())
                .unwrap();

            assert_eq!(
                cache.stats().entries,
                entries_before + 1,
                "extend must persist exactly one (deepest) entry"
            );

            let deepest = find_special_token_boundaries(&turns[1], SPECIALS)
                .into_iter()
                .rev()
                .find(|&b| b > prefix_len)
                .expect("a deeper boundary must exist in the appended turn");
            assert_eq!(
                deepest_boundary, deepest,
                "longest_prefix_match must return the deepest boundary used by extend"
            );

            let (saved_tokens, saved_offset, _deepest) = cache
                .longest_prefix_match(&turns[1])
                .expect("hit after extend");
            assert_eq!(
                saved_offset, deepest,
                "lookup must now hit at the just-saved deepest boundary"
            );
            let expected = tok.encode(&turns[1][..deepest]).unwrap();
            assert_eq!(
                &*saved_tokens,
                expected.token_ids(),
                "persisted entry tokens must equal the uncached encode of the cached prefix"
            );
        }
    }

    #[cfg(feature = "hf")]
    #[test]
    fn extend_without_deeper_boundary_does_not_insert() {
        let tok = load_tokenizer();
        let cache = test_cache(8 * 1024 * 1024);
        cache.insert_at_boundaries("<s>seed", tok.as_ref()).unwrap();
        for input in ["<s>世界", "<s>世界</s>"] {
            let PrefixLookup::Hit(matched) = cache.lookup_prefix(input) else {
                panic!("expected hit");
            };
            assert_eq!(matched.prefix_len, matched.deepest_boundary);
            let entries = cache.len();
            let merged = cache
                .extend_after_match_with_hash(input, matched, tok.as_ref())
                .unwrap();
            assert_eq!(merged, tok.encode(input).unwrap().token_ids());
            assert_eq!(cache.len(), entries);
        }
    }

    struct FailAt {
        call: std::sync::atomic::AtomicUsize,
        fail_at: usize,
    }
    impl Encoder for FailAt {
        fn encode(&self, _: &str) -> crate::Result<crate::Encoding> {
            if self.call.fetch_add(1, Ordering::Relaxed) == self.fail_at {
                anyhow::bail!("suffix failed");
            }
            Ok(crate::Encoding::Sp(vec![1]))
        }
        fn encode_batch(&self, inputs: &[&str]) -> crate::Result<Vec<crate::Encoding>> {
            inputs.iter().map(|s| self.encode(s)).collect()
        }
    }

    #[cfg(feature = "hf")]
    #[test]
    fn hash_reuse_does_not_insert_when_either_suffix_encode_fails() {
        let tok = load_tokenizer();
        let cache = test_cache(8 * 1024 * 1024);
        cache.insert_at_boundaries("<s>seed", tok.as_ref()).unwrap();
        let input = "<s>世界</s><s>tail";
        for fail_at in [0, 1] {
            let PrefixLookup::Hit(matched) = cache.lookup_prefix(input) else {
                panic!("expected hit");
            };
            let entries = cache.len();
            let error = cache
                .extend_after_match_with_hash(
                    input,
                    matched,
                    &FailAt {
                        call: 0.into(),
                        fail_at,
                    },
                )
                .unwrap_err();
            assert_eq!(error.to_string(), "suffix failed");
            assert_eq!(cache.len(), entries);
        }
    }

    #[cfg(all(debug_assertions, feature = "hf"))]
    #[test]
    fn reused_hashes_reject_mismatched_input_before_insertion() {
        use std::panic::{AssertUnwindSafe, catch_unwind};

        let tok = load_tokenizer();
        let cache = test_cache(8 * 1024 * 1024);
        cache.insert_at_boundaries("<s>seed", tok.as_ref()).unwrap();
        let PrefixLookup::Hit(matched) = cache.lookup_prefix("<s>世界</s><s>tail") else {
            panic!("expected hit");
        };
        let entries = cache.len();
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                cache.extend_after_match_with_hash("<s>日本</s><s>tail", matched, tok.as_ref())
            }))
            .is_err()
        );
        assert_eq!(cache.len(), entries);

        let cache = test_cache(8 * 1024 * 1024);
        let PrefixLookup::Miss(hashes) = cache.lookup_prefix("a<s>世界</s>tail") else {
            panic!("expected miss");
        };
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                cache.populate_and_encode_with_hashes(
                    "b<s>世界</s>tail",
                    hashes.into_iter(),
                    tok.as_ref(),
                )
            }))
            .is_err()
        );
        assert!(cache.is_empty());
    }

    #[test]
    fn boundaries_detected_for_multibyte_deepseek_tool_tokens() {
        // `find_special_token_boundaries` keys off byte offsets; DeepSeek's tool tokens use
        // multibyte code points (｜ = U+FF5C, ▁ = U+2581, 3 bytes each). A boundary must
        // land immediately after each occurrence at a valid char boundary, so the cache can
        // split a tool-call block at its special tokens without panicking on a slice.
        let specials = &["<｜tool▁calls▁begin｜>", "<｜tool▁call▁end｜>"];
        let text = "<｜tool▁calls▁begin｜>payload<｜tool▁call▁end｜>tail";
        let bounds = find_special_token_boundaries(text, specials);

        let after_begin = "<｜tool▁calls▁begin｜>".len();
        let after_end = text.find("<｜tool▁call▁end｜>").unwrap() + "<｜tool▁call▁end｜>".len();
        assert_eq!(bounds, vec![after_begin, after_end]);
        for &b in &bounds {
            assert!(
                text.is_char_boundary(b),
                "boundary {b} is not a char boundary"
            );
            let _ = &text[..b]; // must not panic
        }
    }

    fn populate_miss<E: Encoder + ?Sized>(
        cache: &L1Cache,
        input: &str,
        tokenizer: &E,
        reuse_hashes: bool,
    ) -> anyhow::Result<Vec<TokenIdType>> {
        if reuse_hashes {
            let PrefixLookup::Miss(hashes) = cache.lookup_prefix(input) else {
                panic!("expected miss");
            };
            cache.populate_and_encode_with_hashes(input, hashes.into_iter(), tokenizer)
        } else {
            cache.populate_and_encode(input, tokenizer)
        }
    }

    #[cfg(feature = "hf")]
    #[test]
    fn populate_and_encode_matches_uncached_and_seeds_cache() {
        let tok = load_tokenizer();
        for input in [
            "<s>system\nYou are helpful.</s><s>user\nHello there, friend.</s>",
            "<s>system\n世界 🦀</s><s>user\nこんにちは</s>tail",
        ] {
            let plain = tok.encode(input).unwrap();
            let boundaries = find_special_token_boundaries(input, SPECIALS);
            for reuse_hashes in [false, true] {
                let cache = test_cache(8 * 1024 * 1024);
                let got = populate_miss(&cache, input, tok.as_ref(), reuse_hashes).unwrap();
                assert_eq!(
                    got,
                    plain.token_ids(),
                    "fused miss encode must equal uncached encode"
                );

                let mut expected_bytes = 0;
                for &boundary in &boundaries {
                    let hash = cache.hash_prefix(&input.as_bytes()[..boundary]);
                    let saved = cache
                        .cache
                        .cache
                        .get(&hash)
                        .expect("every prefix is cached");
                    let expected = tok.encode(&input[..boundary]).unwrap();
                    assert_eq!(&*saved.tokens, expected.token_ids());
                    expected_bytes += size_of_val(expected.token_ids()).max(MIN_ENTRY_WEIGHT);
                }
                let stats = cache.stats();
                assert_eq!(stats.entries, boundaries.len());
                assert_eq!(stats.memory_bytes, expected_bytes);
                assert_eq!(stats.hits, 0);
                assert_eq!(stats.misses, u64::from(reuse_hashes));
                let (_t, offset, deepest) = cache
                    .longest_prefix_match(input)
                    .expect("hit after populate");
                assert_eq!(offset, *boundaries.last().unwrap());
                assert_eq!(deepest, offset);
            }
        }
    }

    #[cfg(feature = "hf")]
    #[test]
    fn populate_and_encode_handles_inputs_without_special_tokens() {
        let tok = load_tokenizer();
        for input in ["", "plain text with no special tokens at all", "<s>"] {
            for reuse_hashes in [false, true] {
                let cache = test_cache(8 * 1024 * 1024);
                let got = populate_miss(&cache, input, tok.as_ref(), reuse_hashes).unwrap();
                let plain = tok.encode(input).unwrap();
                assert_eq!(got, plain.token_ids());
                assert!(cache.is_empty(), "nothing cacheable without boundaries");
                assert_eq!(cache.stats().misses, u64::from(reuse_hashes));
            }
        }
    }

    #[cfg(feature = "hf")]
    #[test]
    fn populate_and_encode_handles_trailing_special_token() {
        // The boundary at input.len() is excluded, leaving the final `</s>` in the tail.
        let tok = load_tokenizer();
        let input = "<s>system\nDone.</s>";
        for reuse_hashes in [false, true] {
            let cache = test_cache(8 * 1024 * 1024);
            let got = populate_miss(&cache, input, tok.as_ref(), reuse_hashes).unwrap();
            let plain = tok.encode(input).unwrap();
            assert_eq!(
                got,
                plain.token_ids(),
                "tail-segment assembly must be exact"
            );
        }
    }

    #[test]
    fn miss_encode_failure_retains_only_completed_prefixes() {
        let input = "<s>世界</s><s>tail";
        let boundaries = find_special_token_boundaries(input, SPECIALS);
        for fail_at in 0..=boundaries.len() {
            for reuse_hashes in [false, true] {
                let cache = test_cache(8 * 1024 * 1024);
                let encoder = FailAt {
                    call: 0.into(),
                    fail_at,
                };
                let error = populate_miss(&cache, input, &encoder, reuse_hashes).unwrap_err();
                assert_eq!(error.to_string(), "suffix failed");
                assert_eq!(cache.len(), fail_at);
                for (index, &boundary) in boundaries.iter().enumerate() {
                    let hash = cache.hash_prefix(&input.as_bytes()[..boundary]);
                    let saved = cache.cache.cache.get(&hash);
                    if index < fail_at {
                        assert_eq!(&*saved.unwrap().tokens, vec![1; index + 1]);
                    } else {
                        assert!(saved.is_none());
                    }
                }
            }
        }
    }
}
