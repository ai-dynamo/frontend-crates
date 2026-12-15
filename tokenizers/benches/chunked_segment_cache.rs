// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `CachedTokenizer::encode_segments` on a prompt whose single user message holds the
//! whole conversation, with the chunked ordinary-segment cache on and off.
//!
//! - `first_turn`: a message the cache has never seen.
//! - `next_turn`: the previous turn's message plus one new turn, after the previous
//!   message was encoded.
//!
//! Set `KIMI_TOKENIZER_DIR` to a directory holding a Kimi checkpoint's `tiktoken.model`,
//! `tokenizer_config.json` and `config.json` to bench the real tokenizer. Without it, a
//! small synthetic vocabulary with the Kimi pre-tokenizer pattern is used.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::sync::Arc;
use std::time::Duration;

use base64::Engine as _;
use criterion::{
    BatchSize, BenchmarkId, Criterion, SamplingMode, Throughput, criterion_group, criterion_main,
};
use dynamo_tokenizers::traits::{Encoder, Tokenizer};
use dynamo_tokenizers::{CachedTokenizer, EncodeSegment, Encoding, TikTokenTokenizer};
use rustc_hash::FxHashMap;

const MESSAGE_SIZES: [(usize, &str); 3] = [
    (64 << 10, "64KiB"),
    (256 << 10, "256KiB"),
    (1 << 20, "1MiB"),
];
const TURN_BYTES: usize = 8 << 10;
const CACHE_BYTES: usize = 1 << 30;

const WORDS: &[&str] = &[
    "the", "a", "to", "of", "and", "in", "is", "it", "for", "this", "that", "with", "we", "should",
    "when", "not", "be", "can", "cache", "token", "request", "model", "returns", "error", "value",
    "function", "file", "test", "line", "build", "output", "input", "prefix", "chunk", "segment",
    "message", "turn", "user", "agent", "tool", "call", "result", "string", "length", "bytes",
    "check", "fix", "change", "update", "config", "server", "worker", "queue", "latency", "memory",
    "index", "parse", "encode", "decode", "match", "struct", "impl", "self", "let", "return",
    "None", "Some", "Ok", "Err",
];

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }

    fn word(&mut self) -> &'static str {
        WORDS[self.below(WORDS.len())]
    }
}

fn sentences(rng: &mut Rng, text: &mut String, count: usize) {
    for _ in 0..count {
        let first = rng.word();
        text.push_str(&first[..1].to_uppercase());
        text.push_str(&first[1..]);
        for _ in 0..4 + rng.below(16) {
            text.push(' ');
            text.push_str(rng.word());
        }
        text.push_str(if rng.below(5) == 0 { ", " } else { ". " });
    }
}

/// A deterministic agent transcript: prose, code blocks and tool output.
fn transcript(seed: u64, min_bytes: usize) -> String {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let mut text = String::new();
    while text.len() < min_bytes {
        text.push_str("User: ");
        let count = 1 + rng.below(3);
        sentences(&mut rng, &mut text, count);
        text.push_str("\n\nAssistant: ");
        let count = 2 + rng.below(6);
        sentences(&mut rng, &mut text, count);
        if rng.below(2) == 0 {
            let (name, n) = (rng.word().to_lowercase(), rng.below(1000));
            write!(
                text,
                "\n\n```rust\nfn {name}_{n}(input: &str) -> usize {{\n    let {name} = input.len() * {n};\n    {name} + 1\n}}\n```"
            )
            .unwrap();
        }
        text.push_str("\n\nTool:");
        for _ in 0..1 + rng.below(8) {
            let (file, line, column) = (rng.word(), rng.below(2000), rng.below(80));
            let (a, b) = (rng.word(), rng.word());
            write!(text, "\nsrc/{file}.rs:{line}:{column}: {a} {b}").unwrap();
        }
        text.push_str("\n\n");
    }
    text
}

/// Byte vocabulary plus every prefix of each word, with and without a leading space,
/// tokenized with the exact Kimi pattern so the cache's chunking rule applies.
fn synthetic_tokenizer() -> (Arc<dyn Tokenizer>, Vec<String>) {
    let mut tokens: Vec<Vec<u8>> = (0..=255u8).map(|byte| vec![byte]).collect();
    let mut seen: HashSet<Vec<u8>> = tokens.iter().cloned().collect();
    for word in WORDS {
        for spelling in [word.to_string(), format!(" {word}")] {
            for end in 2..=spelling.len() {
                let token = spelling.as_bytes()[..end].to_vec();
                if seen.insert(token.clone()) {
                    tokens.push(token);
                }
            }
        }
    }
    let engine = base64::engine::general_purpose::STANDARD;
    let model: String = tokens
        .iter()
        .enumerate()
        .map(|(rank, token)| format!("{} {rank}\n", engine.encode(token)))
        .collect();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiktoken.model");
    std::fs::write(&path, model).unwrap();
    let special = "<|im_end|>".to_string();
    let specials = FxHashMap::from_iter([(special.clone(), tokens.len() as u32)]);
    let tokenizer = TikTokenTokenizer::from_file(
        path.to_str().unwrap(),
        dynamo_tokenizers::tiktoken::KIMI_PATTERN,
        specials,
    )
    .unwrap();
    (Arc::new(tokenizer), vec![special])
}

fn load_tokenizer() -> (&'static str, Arc<dyn Tokenizer>, Vec<String>) {
    let Ok(dir) = std::env::var("KIMI_TOKENIZER_DIR") else {
        let (tokenizer, specials) = synthetic_tokenizer();
        return ("synthetic", tokenizer, specials);
    };
    let tokenizer = TikTokenTokenizer::from_file_auto(&format!("{dir}/tiktoken.model"))
        .expect("load the tokenizer in KIMI_TOKENIZER_DIR");
    let specials = tokenizer.special_tokens().to_vec();
    ("kimi", Arc::new(tokenizer), specials)
}

fn encode(tokenizer: &CachedTokenizer, text: &str) -> Encoding {
    tokenizer
        .encode_segments(&[EncodeSegment::ordinary(text)])
        .unwrap()
}

fn bench_growing_message(c: &mut Criterion) {
    let (source, inner, specials) = load_tokenizer();
    let history = transcript(1, MESSAGE_SIZES[MESSAGE_SIZES.len() - 1].0);
    let turn = transcript(2, TURN_BYTES);
    let cached = |chunking: bool| {
        let tokenizer = CachedTokenizer::new(inner.clone(), specials.clone(), CACHE_BYTES)
            .unwrap()
            .with_chunking(chunking);
        assert_eq!(tokenizer.chunking().is_some(), chunking);
        tokenizer
    };

    let mut group = c.benchmark_group(format!("{source}/first_turn"));
    group.sampling_mode(SamplingMode::Flat);
    for (size, label) in MESSAGE_SIZES {
        let message = &history[..size];
        group.throughput(Throughput::Bytes(size as u64));
        for (mode, chunking) in [("chunking_on", true), ("chunking_off", false)] {
            let mut tokenizer = None;
            let mut session = 0u64;
            group.bench_function(BenchmarkId::new(mode, label), |b| {
                let tokenizer = tokenizer.get_or_insert_with(|| cached(chunking));
                // A distinct first line makes every chunk key new.
                b.iter_batched_ref(
                    || {
                        session += 1;
                        format!("[session {session}] {message}")
                    },
                    |text| encode(tokenizer, text),
                    BatchSize::LargeInput,
                );
            });
        }
    }
    group.finish();

    let mut group = c.benchmark_group(format!("{source}/next_turn"));
    group.sampling_mode(SamplingMode::Flat);
    for (size, label) in MESSAGE_SIZES {
        let previous = &history[..size];
        group.throughput(Throughput::Bytes((size + turn.len()) as u64));
        for (mode, chunking) in [("chunking_on", true), ("chunking_off", false)] {
            let mut tokenizer = None;
            let mut turn_index = 0u64;
            group.bench_function(BenchmarkId::new(mode, label), |b| {
                let tokenizer = tokenizer.get_or_insert_with(|| {
                    let tokenizer = cached(chunking);
                    encode(&tokenizer, previous);
                    encode(&tokenizer, previous);
                    assert_eq!(tokenizer.cache_stats().hits, 1);
                    tokenizer
                });
                // Every turn is new text after the same cached history.
                b.iter_batched_ref(
                    || {
                        turn_index += 1;
                        format!("{previous}\n\n[turn {turn_index}] {turn}")
                    },
                    |text| encode(tokenizer, text),
                    BatchSize::LargeInput,
                );
            });
        }
    }
    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .sample_size(10)
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(3));
    targets = bench_growing_message
}
criterion_main!(benches);
