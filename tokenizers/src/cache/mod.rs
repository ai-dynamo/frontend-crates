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
//!
//! # Correctness
//!
//! Boundaries are taken **only** at positions immediately following a registered
//! special token (e.g. `<|im_start|>`, `<|im_end|>`, `<s>`, `</s>`). Special tokens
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
//! Tokenizers whose specials change the text around them report how through
//! [`Tokenizer::prefix_split_rules`]; the cache moves or skips boundaries to match.
//!
//! # Storage normalization
//!
//! When L1 is enabled, **every** `encode` returns token ids only ([`Encoding::Sp`]) —
//! hits merge cached prefix ids with a fresh suffix encode, and misses assemble the ids
//! from the per-boundary segment encodes (see [`L1Cache::populate_and_encode`]). No backend
//! returns more than ids, so nothing is lost; revisit if an encoding ever carries offsets or
//! attention masks.
//!
//! # Configuration
//!
//! - `special_tokens: Vec<String>` — must be supplied at construction (the
//!   [`Tokenizer`] trait is intentionally minimal and does not expose them).
//!   An empty list disables L1: `encode`/`encode_batch` short-circuit straight
//!   to the inner tokenizer with no lookup, no miss-counter bump, and no
//!   insert attempt. A list whose members can overlap disables L1 identically.
//! - `encode_segments` caches whole segments instead of prefixes: each segment of at
//!   least 128 bytes is keyed by its exact text and `allow_special` flag (a key space
//!   disjoint from prefix keys), so every turn of a multi-turn conversation re-encodes
//!   only its new segments. Flattening segments for prefix matching would discard their
//!   special-token trust boundaries, and segment caching never needs to: backends
//!   encode segments independently. Shorter segments (control markers) are encoded in
//!   contiguous runs and never cached. Segments are cached only while L1 is active (a
//!   non-empty, non-overlapping special-token set), so an empty set still disables all
//!   caching.
//! - A segment that allows special tokens also shares `encode`'s prefix entries, where
//!   the backend encodes it as `encode` does its text
//!   ([`Tokenizer::validate_segment_prefix_cache`]). A prompt's last such segment grows
//!   with the conversation, so it is looked up by prefix only; an earlier one that misses
//!   by its exact text continues from its longest cached prefix.
//! - Long ordinary segments (`allow_special == false`, at least 32 KiB) are cached in
//!   chunks instead of whole when the inner tokenizer declares an
//!   [`OrdinaryChunking`] rule: each chunk is keyed by the digest of the segment prefix
//!   that ends at it, so a message that grows every turn reuses all chunks of the
//!   previous turn's text and encodes only the junction chunk and the new text. See
//!   `chunked.rs` for the split points and why they are exact. [`CachedTokenizer::with_chunking`]
//!   turns this off.
//! - `max_memory_bytes` — token-ID payload byte budget, excluding keys and metadata.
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

use std::sync::Arc;

pub use chunked::OrdinaryChunking;
use chunked::{MIN_CHUNKED_SEGMENT_BYTES, ReferenceCutState, next_chunk_end};
use l1::PrefixLookup;
pub use l1::{
    CacheEventFn, L1Cache, L1CacheStats, SharedTokenizerCache, SharedTokenizerCacheStats,
};

use crate::{
    EncodeSegment, Encoding, Result, TokenIdType,
    traits::{DecodeResult, Decoder, Encoder, Tokenizer},
};

/// Smallest segment (in bytes) that [`CachedTokenizer::encode_segments`] caches.
/// Shorter segments, such as control markers, encode faster than an entry pays off.
const MIN_CACHED_SEGMENT_BYTES: usize = 128;

/// Token-level cache usage for one successful encode.
///
/// A partial cache hit reports both cached prefix tokens and uncached suffix tokens.
/// Their sum always equals the number of tokens returned by the encode operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheTokenUsage {
    /// Tokens returned from the cached prefix.
    pub cached_tokens: usize,
    /// Tokens freshly encoded from the uncached suffix.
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
    extend_on_hit: bool,
    /// Rule for caching long ordinary segments in chunks; `None` caches them whole.
    chunking: Option<OrdinaryChunking>,
    /// Called once after every successful encode while L1 is active.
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
    /// L1, with a warning, because its boundaries are ambiguous.
    ///
    /// `max_memory_bytes` is the private token-ID payload byte budget. Moka defers
    /// eviction, so the budget is approximate and excludes keys and metadata.
    ///
    /// # Errors
    ///
    /// Returns the inner tokenizer's compatibility error when it cannot be
    /// safely wrapped in the prefix cache.
    pub fn new(
        inner: Arc<dyn Tokenizer>,
        special_tokens: Vec<String>,
        max_memory_bytes: usize,
    ) -> Result<Self> {
        Self::build(inner, special_tokens, |tokens| {
            L1Cache::new(max_memory_bytes, tokens)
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
    /// Returns the inner tokenizer's compatibility error if prefix caching is unsafe.
    pub fn new_with_cache(
        inner: Arc<dyn Tokenizer>,
        special_tokens: Vec<String>,
        shared_cache: SharedTokenizerCache,
        namespace: &[u8],
    ) -> Result<Self> {
        Self::build(inner, special_tokens, |tokens| {
            L1Cache::new_with_cache(shared_cache, tokens, namespace)
        })
    }

    fn build(
        inner: Arc<dyn Tokenizer>,
        mut special_tokens: Vec<String>,
        make_cache: impl FnOnce(Vec<String>) -> L1Cache,
    ) -> Result<Self> {
        inner.validate_prefix_cache()?;
        special_tokens.retain(|token| !token.is_empty());

        // Overlapping matches can create a cache boundary inside a token selected by the
        // inner tokenizer. Preserve correctness by bypassing this optional optimization.
        let overlapping_specials = match l1::first_unsafe_overlap(&special_tokens) {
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

        // A `single_word` token next to a word character is not a special token, and a
        // `normalized` one is matched on text the normalizer has rewritten, so neither is
        // ever a safe split point. Drop them only after the overlap check above.
        let rules = inner.prefix_split_rules();
        special_tokens.retain(|token| {
            !rules.single_word.contains(token) && !rules.normalized.contains(token)
        });

        let l1_enabled = !special_tokens.is_empty() && !overlapping_specials;
        let cache_tokens = if l1_enabled {
            special_tokens
        } else {
            Vec::new()
        };
        let mut l1 = make_cache(cache_tokens);
        l1.split_rules = rules;
        let segment_prefixes = l1_enabled && inner.validate_segment_prefix_cache().is_ok();
        let chunking = if l1_enabled {
            inner.ordinary_segment_chunking()
        } else {
            None
        };
        Ok(Self {
            inner,
            l1,
            l1_enabled,
            segment_prefixes,
            extend_on_hit: false,
            chunking,
            token_observer: None,
        })
    }

    /// Enable partial-hit extension. When on, a partial cache hit also caches the
    /// freshly-tokenized suffix at its deepest special-token boundary, so each turn of
    /// a growing multi-turn conversation hits deeper than the last and per-turn
    /// tokenization cost stops growing with conversation length. Default off.
    pub fn with_extend(mut self, enabled: bool) -> Self {
        self.extend_on_hit = enabled;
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
    /// successful encode while L1 is active. A partial hit reports both categories, which
    /// lets consumers maintain token-level cache totals and derive a reuse ratio. Replaces
    /// any previously-set token observer.
    ///
    /// This observer is not called when the special-token set is empty (and L1 is therefore
    /// disabled) or when encoding returns an error.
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
        let ids = if self.extend_on_hit {
            self.l1
                .extend_after_match_with_hash(input, matched, self.inner.as_ref())?
        } else {
            let suffix_enc = self.inner.encode(&input[matched.prefix_len..])?;
            // Reserve once to avoid copying the cached prefix during vector growth.
            let mut merged: Vec<TokenIdType> =
                Vec::with_capacity(matched.tokens.len() + suffix_enc.token_ids().len());
            merged.extend_from_slice(&matched.tokens);
            merged.extend_from_slice(suffix_enc.token_ids());
            merged
        };
        Ok((ids, cached_tokens))
    }

    /// Wrapper-local hits/misses and namespace-wide entries/token bytes.
    /// Shared storage statistics scan the namespace; private caches use Moka's totals.
    /// Results can change under concurrent writes. Disabled wrappers report zeroes.
    pub fn cache_stats(&self) -> L1CacheStats {
        if self.l1_enabled {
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
        if !self.l1_enabled {
            return self.inner.encode_segments(segments);
        }

        // Exactness assumes the inner tokenizer applies no truncation or padding to
        // the joined ids (HF `post_process` and fastokens `encode_segments` do,
        // whatever `add_special_tokens` says). Prefix caching relies on the same
        // assumption: HF rejects caching when either is set, and `FastTokenizer`
        // drops both at load.
        let mut ids: Vec<TokenIdType> = Vec::new();
        let mut cached_tokens = 0;
        let mut looked_up = false;
        let mut hit = false;
        let mut run_start = 0;
        for (index, segment) in segments.iter().enumerate() {
            if segment.text.len() < MIN_CACHED_SEGMENT_BYTES {
                continue;
            }
            if run_start < index {
                let run = self.inner.encode_segments(&segments[run_start..index])?;
                ids.extend_from_slice(run.token_ids());
            }
            run_start = index + 1;
            looked_up = true;
            let by_prefix = self.segment_prefixes && segment.allow_special;
            if let Some(rule) = self.chunking
                && !segment.allow_special
                && segment.text.len() >= MIN_CHUNKED_SEGMENT_BYTES
            {
                let (chunk_cached, chunk_hit) =
                    self.encode_chunked(rule, segment.text, &mut ids)?;
                cached_tokens += chunk_cached;
                hit |= chunk_hit;
                continue;
            }
            if by_prefix && index + 1 == segments.len() {
                // The prompt's last segment grows with the conversation: only a
                // prefix of it repeats, and the whole is not worth an entry.
                let lookup = self.l1.find_prefix(segment.text);
                let (tokens, cached) = self.encode_after_lookup(segment.text, lookup)?;
                hit |= cached > 0;
                cached_tokens += cached;
                ids.extend_from_slice(&tokens);
                continue;
            }
            let key = self.l1.segment_key(segment.text, segment.allow_special);
            if let Some(tokens) = self.l1.get(&key) {
                hit = true;
                cached_tokens += tokens.len();
                ids.extend_from_slice(&tokens);
            } else {
                let tokens: Arc<[TokenIdType]> = if by_prefix {
                    // It may have grown as the last segment of earlier prompts.
                    let lookup = self.l1.find_prefix(segment.text);
                    let (tokens, cached) = self.encode_after_lookup(segment.text, lookup)?;
                    hit |= cached > 0;
                    cached_tokens += cached;
                    tokens.into()
                } else {
                    let encoding = self.inner.encode_segments(std::slice::from_ref(segment))?;
                    encoding.token_ids().into()
                };
                ids.extend_from_slice(&tokens);
                self.l1.insert(key, tokens);
            }
        }
        if run_start < segments.len() {
            let run = self.inner.encode_segments(&segments[run_start..])?;
            ids.extend_from_slice(run.token_ids());
        }
        if looked_up {
            self.l1.record_lookup(hit);
        }
        self.observe_token_usage(cached_tokens, ids.len());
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

    impl Encoder for FailingTokenizer {
        fn encode(&self, _input: &str) -> Result<Encoding> {
            Err(anyhow::anyhow!("intentional encode failure"))
        }

        fn encode_batch(&self, _inputs: &[&str]) -> Result<Vec<Encoding>> {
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

    #[cfg(feature = "hf")]
    #[test]
    fn laguna_overlapping_specials_bypass_cache() {
        const TOKENIZER_JSON: &str = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 0, "content": "<unk>", "special": true, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false},
                {"id": 2, "content": "〈|EOS|〉", "special": true, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false},
                {"id": 14, "content": "〈|", "special": true, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false},
                {"id": 15, "content": "|〉", "special": true, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false}
            ],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {"<unk>": 0, "〈|EOS|〉": 2, "〈|": 14, "|〉": 15, "tail": 16},
                "unk_token": "<unk>"
            }
        }"#;

        let config = serde_json::from_str(TOKENIZER_JSON).expect("parse test tokenizer");
        let tok: Arc<dyn Tokenizer> =
            Arc::new(HuggingFaceTokenizer::from_json(config).expect("load test tokenizer"));
        let overlapping = vec!["〈|EOS|〉".into(), "〈|".into(), "|〉".into()];
        let (cached, events) = collect_token_usage(
            CachedTokenizer::new(tok.clone(), overlapping, 4096)
                .expect("HuggingFace tokenizer must support prefix caching"),
        );

        let expected = tok.encode("〈|EOS|〉").unwrap();
        assert_eq!(expected.token_ids(), &[2]);
        assert_eq!(
            cached.encode("〈|EOS|〉").unwrap().token_ids(),
            expected.token_ids()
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
    }

    /// `text` repeated past the segment-caching threshold.
    fn long_text(text: &str) -> String {
        text.repeat(MIN_CACHED_SEGMENT_BYTES / text.len() + 1)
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
        // flag must be part of the key; short segments are encoded but never cached.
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
        assert_eq!(stats.entries, 3);
        assert_eq!((stats.hits, stats.misses), (1, 1));
        // The mock encodes each segment as two ids, so the three long segments are six.
        let total = expected.token_ids().len();
        assert_eq!(
            events.lock().unwrap().as_slice(),
            &[
                CacheTokenUsage {
                    cached_tokens: 0,
                    uncached_tokens: total,
                },
                CacheTokenUsage {
                    cached_tokens: 6,
                    uncached_tokens: total - 6,
                },
            ]
        );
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
                let before = "<s>system\nYou are helpful.</s><s>user\nWhat does ".repeat(8);
                let mut after =
                    " mean in a chat template?</s><s>assistant\nIt ends a turn.</s>".repeat(8);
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

            let shared = "<s>system\nYou are helpful.</s><s>user\n";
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
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(FailingTokenizer);
        let (cached, events) = collect_token_usage(
            CachedTokenizer::new(tokenizer, specials(), 4096)
                .expect("test tokenizer explicitly supports prefix caching"),
        );

        assert!(cached.encode("<s>this fails</s>").is_err());
        assert!(events.lock().unwrap().is_empty());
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
            // TinyLlama's `Prepend("▁")` normalizer would give the text after `</s>` a `▁`.
            (
                with_flag("normalized"),
                "<s>user\nHi there </s>\nBye</s><s>",
                true,
            ),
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
    fn normalized_specials_split_only_under_an_identity_normalizer() {
        let mut json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(TINYLLAMA_PATH).unwrap()).unwrap();
        for token in json["added_tokens"].as_array_mut().unwrap() {
            if token["content"] == "</s>" {
                token["normalized"] = true.into();
            }
        }
        let mut identity = json.clone();
        identity["normalizer"] = serde_json::json!({"type": "Sequence", "normalizers": []});

        let temp = tempfile::tempdir().unwrap();
        for (name, json, expected) in [
            ("prepend", json, vec!["</s>".to_string()]),
            ("identity", identity, Vec::new()),
        ] {
            let path = temp.path().join(format!("{name}.json"));
            std::fs::write(&path, serde_json::to_vec(&json).unwrap()).unwrap();
            let path = path.to_str().unwrap();
            let check = |inner: Arc<dyn Tokenizer>| {
                assert_eq!(inner.prefix_split_rules().normalized, expected, "{name}");
            };
            check(Arc::new(HuggingFaceTokenizer::from_file(path).unwrap()));
            #[cfg(feature = "fastokens")]
            check(Arc::new(crate::FastTokenizer::from_file(path).unwrap()));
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
        let tok = inner();
        let (cached, events) = collect_token_usage(
            CachedTokenizer::new(tok.clone(), specials(), 64 * 1024)
                .expect("TinyLlama must support prefix caching"),
        );
        let shared = "<s>system\nShared persona.</s><s>user\n";
        let inputs = [
            format!("{shared}q1</s>"),
            format!("{shared}q2</s>"),
            format!("{shared}q3</s>"),
        ];
        let refs: Vec<&str> = inputs.iter().map(String::as_str).collect();
        let outs = cached.encode_batch(&refs).unwrap();
        assert_eq!(outs.len(), 3);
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
        assert_eq!((stats.hits, stats.misses), (3, 1));
        let events = events.lock().unwrap();
        assert_eq!(events[0].cached_tokens, 0);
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
