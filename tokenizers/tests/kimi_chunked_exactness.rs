// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exactness of the chunked segment cache against a full encode with a real Kimi
//! tokenizer. Set `KIMI_TOKENIZER_DIR` to a directory holding the checkpoint's
//! `tiktoken.model`, `tokenizer_config.json` and `config.json`; the test is skipped
//! without it. `KIMI_CORPUS` optionally names a text file to sample from (for example
//! aiperf's `shakespeare.txt`); otherwise this crate's sources are the corpus.

use std::sync::{Arc, Mutex};

use dynamo_tokenizers::traits::{Encoder, Tokenizer};
use dynamo_tokenizers::{
    CacheTokenUsage, CachedTokenizer, EncodeSegment, OrdinaryChunking, TikTokenTokenizer,
};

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

fn load() -> Option<(Arc<dyn Tokenizer>, Vec<String>)> {
    let dir = std::env::var("KIMI_TOKENIZER_DIR").ok()?;
    let path = format!("{dir}/tiktoken.model");
    let tokenizer = TikTokenTokenizer::from_file_auto(&path).expect("load Kimi tokenizer");
    let specials = tokenizer.special_tokens().to_vec();
    Some((Arc::new(tokenizer), specials))
}

fn corpus() -> String {
    if let Ok(path) = std::env::var("KIMI_CORPUS") {
        return std::fs::read_to_string(path).expect("read KIMI_CORPUS");
    }
    [
        include_str!("../src/tiktoken.rs"),
        include_str!("../src/cache/mod.rs"),
        include_str!("../src/cache/l1.rs"),
        include_str!("../src/lib.rs"),
        include_str!("../README.md"),
    ]
    .concat()
}

/// A slice of `text` of about `len` bytes starting near `at`, on char boundaries.
fn slice_at(text: &str, at: usize, len: usize) -> &str {
    let mut start = at % text.len();
    while !text.is_char_boundary(start) {
        start -= 1;
    }
    let mut end = (start + len).min(text.len());
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[start..end]
}

/// Kimi K3-style segments of a single-message prompt: control markers, a system body and
/// one long user body (a trace replay with no session ids).
fn prompt_segments<'a>(system: &'a str, body: &'a str) -> [EncodeSegment<'a>; 6] {
    [
        EncodeSegment::new("<|im_system|>", true),
        EncodeSegment::new(system, false),
        EncodeSegment::new("<|im_end|><|im_user|>", true),
        EncodeSegment::new(body, false),
        EncodeSegment::new("<|im_end|>", true),
        EncodeSegment::new("<|im_assistant|>", true),
    ]
}

fn cached(
    inner: &Arc<dyn Tokenizer>,
    specials: &[String],
) -> (CachedTokenizer, Arc<Mutex<Vec<CacheTokenUsage>>>) {
    let events = Arc::new(Mutex::new(Vec::new()));
    let observed = events.clone();
    let tokenizer = CachedTokenizer::new(inner.clone(), specials.to_vec(), 8 << 30)
        .expect("Kimi supports prefix caching")
        .with_token_observer(Arc::new(move |usage| observed.lock().unwrap().push(usage)));
    assert_eq!(tokenizer.chunking(), Some(OrdinaryChunking::KimiReference));
    (tokenizer, events)
}

fn token_share(events: &[CacheTokenUsage]) -> f64 {
    let cached: usize = events.iter().map(|e| e.cached_tokens).sum();
    let all: usize = events
        .iter()
        .map(|e| e.cached_tokens + e.uncached_tokens)
        .sum();
    cached as f64 / all.max(1) as f64
}

/// A message that grows every turn by appending corpus text, sometimes after editing
/// the last few bytes, up to about 2.5 MB (about 600K tokens).
#[test]
fn growing_single_message_matches_full_encode() {
    let Some((inner, specials)) = load() else {
        eprintln!("KIMI_TOKENIZER_DIR unset; skipping");
        return;
    };
    let corpus = corpus();
    let (tokenizer, events) = cached(&inner, &specials);
    let mut checked = 0usize;
    for session in 0..3u64 {
        let mut rng = Rng(0x5EED + session * 7919);
        let system = slice_at(&corpus, rng.below(corpus.len()), 3_000).to_string();
        let mut body = String::new();
        let target = [400_000, 1_200_000, 2_500_000][session as usize];
        while body.len() < target {
            // One turn: tool output or a reply appended to the message.
            let grow = 2_000 + rng.below(120_000);
            while body.len() < target && grow > 0 {
                let piece = slice_at(&corpus, rng.below(corpus.len()), grow);
                body.push_str(piece);
                if piece.len() >= grow / 2 {
                    break;
                }
            }
            if rng.below(4) == 0 {
                // A junction that is not a pure append.
                let mut cut = body.len().saturating_sub(rng.below(200));
                while !body.is_char_boundary(cut) {
                    cut -= 1;
                }
                body.truncate(cut);
                body.push_str(["\n\n", " ", "\u{fffd}", "x"][rng.below(4)]);
            }
            let segments = prompt_segments(&system, &body);
            let expected = inner.encode_segments(&segments).unwrap();
            let actual = tokenizer.encode_segments(&segments).unwrap();
            assert_eq!(
                actual.token_ids(),
                expected.token_ids(),
                "session {session}, body {} bytes",
                body.len()
            );
            checked += expected.token_ids().len();
        }
    }
    let share = token_share(&events.lock().unwrap());
    eprintln!("growing: {checked} tokens checked, cached token share {share:.3}");
    assert!(share > 0.8, "cached token share {share}");
}

/// Prompts built the way AIPerf builds `mooncake_trace` prompts (blocks of 9,216 corpus
/// tokens chosen by hash id, joined and decoded), at lengths of 10K to 600K tokens,
/// replayed in session order: each turn shares its leading blocks with the previous one.
#[test]
fn growing_message_prompts_match_full_encode() {
    let Some((inner, specials)) = load() else {
        eprintln!("KIMI_TOKENIZER_DIR unset; skipping");
        return;
    };
    const BLOCK: usize = 9_216;
    let corpus_ids = inner
        .encode_segments(&[EncodeSegment::new(&corpus(), false)])
        .unwrap()
        .token_ids()
        .to_vec();
    let block = |hash_id: u64| -> Vec<u32> {
        let mut rng = Rng(hash_id.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let start = rng.below(corpus_ids.len());
        (0..BLOCK)
            .map(|i| corpus_ids[(start + i) % corpus_ids.len()])
            .collect()
    };
    let (tokenizer, events) = cached(&inner, &specials);
    let mut next_hash = 1u64;
    let mut rng = Rng(77);
    let mut lengths = Vec::new();
    for session in 0..4 {
        // Session lengths from 10K up to 600K tokens, growing a few blocks per turn.
        let mut hash_ids: Vec<u64> = Vec::new();
        let mut input_length = 10_000 + session * 3_000;
        let limit = [120_000, 250_000, 450_000, 600_000][session];
        while input_length <= limit {
            while hash_ids.len() * BLOCK < input_length {
                hash_ids.push(next_hash);
                next_hash += 1;
            }
            // The last block is partial and redrawn each turn, as trace rows are.
            if let Some(last) = hash_ids.last_mut() {
                *last = next_hash;
                next_hash += 1;
            }
            let mut ids: Vec<u32> = hash_ids.iter().flat_map(|&h| block(h)).collect();
            ids.truncate(input_length);
            let body = inner.decode(&ids, false).unwrap().as_str().to_string();
            let segments = prompt_segments("You are a coding agent.", &body);
            let expected = inner.encode_segments(&segments).unwrap();
            let actual = tokenizer.encode_segments(&segments).unwrap();
            assert_eq!(
                actual.token_ids(),
                expected.token_ids(),
                "session {session}, input_length {input_length}"
            );
            lengths.push(expected.token_ids().len());
            input_length += BLOCK / 2 + rng.below(4 * BLOCK);
        }
    }
    let share = token_share(&events.lock().unwrap());
    eprintln!(
        "growing messages: {} prompts, {} to {} tokens, cached token share {share:.3}",
        lengths.len(),
        lengths.iter().min().unwrap(),
        lengths.iter().max().unwrap()
    );
    assert!(*lengths.iter().max().unwrap() >= 590_000);
    assert!(share > 0.8, "cached token share {share}");
}
