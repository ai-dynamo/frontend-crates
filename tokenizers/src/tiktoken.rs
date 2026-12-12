// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashSet, hash_map::Entry};
use std::path::Path;

use aho_corasick::{AhoCorasick, MatchKind};
use base64::Engine as _;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use tiktoken_rs::CoreBPE;

use super::{
    EncodeSegment, Encoding, Error, Result, TokenIdType,
    traits::{DecodeResult, Decoder, Encoder, Tokenizer},
};

/// Number of reserved special-token slots to generate when filling gaps in the vocabulary.
/// Most tiktoken-based models reserve 256 IDs above the base vocabulary for special tokens.
const DEFAULT_NUM_RESERVED_SPECIAL_TOKENS: u32 = 256;

/// Kimi BPE pattern. `fastokens` takes its Kimi scanner fast path only for this exact string.
const KIMI_PATTERN: &str = fastokens::tiktoken::KIMI_PATTERN;

/// Qwen4 BPE pattern: the `pat_str` of the checkpoint's `tokenization_qwen4.py`, which is
/// the Qwen3.5 pattern. `fastokens` takes its scanner fast path only for this exact string.
const QWEN4_PATTERN: &str = fastokens::tiktoken::QWEN35_PATTERN;

/// Special-token slots the Qwen4 reference tokenizer reserves above its base vocabulary
/// (`num_reserved_special_tokens` in `tokenization_qwen4.py`).
const QWEN4_NUM_RESERVED_SPECIAL_TOKENS: u32 = 276;

/// What a checkpoint's reference tiktoken tokenizer fixes beyond the rank file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TiktokenProfile {
    pub(crate) pattern: &'static str,
    /// Special-token slots above the base vocabulary. Slots that `tokenizer_config.json`
    /// does not name become `<|reserved_token_{id}|>`.
    pub(crate) num_reserved_special_tokens: u32,
    pub(crate) segment_cut: SegmentCut,
}

/// Where text is cut into pieces that are encoded separately. BPE does not merge across a
/// cut.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SegmentCut {
    /// The cuts of the Kimi reference tokenizer (see [`for_each_reference_piece`]), in
    /// segmented encoding. Plain [`Encoder::encode`] hands its input to tiktoken whole.
    KimiReference,
    /// Only the run cut of [`split_long_runs`], in segmented and in plain encoding. The
    /// Qwen4 reference tokenizer hands each text to tiktoken whole, and tiktoken's time
    /// grows with the square of the length of one piece its pattern matches, such as a
    /// run of letters. The ids differ from the reference only where this cut applies.
    LongRuns,
}

const KIMI_PROFILE: TiktokenProfile = TiktokenProfile {
    pattern: KIMI_PATTERN,
    num_reserved_special_tokens: DEFAULT_NUM_RESERVED_SPECIAL_TOKENS,
    segment_cut: SegmentCut::KimiReference,
};

const QWEN4_PROFILE: TiktokenProfile = TiktokenProfile {
    pattern: QWEN4_PATTERN,
    num_reserved_special_tokens: QWEN4_NUM_RESERVED_SPECIAL_TOKENS,
    segment_cut: SegmentCut::LongRuns,
};

pub struct TikTokenTokenizer {
    bpe: CoreBPE,
    special_token_ids: HashSet<u32>,
    special_tokens: Vec<String>,
    /// Explicitly declared added tokens (caller-supplied in `from_file` or
    /// read from `added_tokens_decoder` in `from_file_auto`), excluding
    /// auto-generated `<|reserved_token_{id}|>` gap fillers.
    explicit_added_tokens: FxHashMap<String, TokenIdType>,
    segment_cut: SegmentCut,
    /// Finds the special tokens in text that recognizes them, for
    /// [`split_long_runs_between_special_tokens`]. Set for [`SegmentCut::LongRuns`] when
    /// the checkpoint has special tokens.
    special_token_matcher: Option<AhoCorasick>,
}

/// An automaton that finds `special_tokens` in text, or `None` when there are none. Where
/// two of them start at one position, it reports the longer.
fn special_token_matcher(special_tokens: &[String]) -> Result<Option<AhoCorasick>> {
    let tokens: Vec<&str> = special_tokens
        .iter()
        .map(String::as_str)
        .filter(|token| !token.is_empty())
        .collect();
    if tokens.is_empty() {
        return Ok(None);
    }
    AhoCorasick::builder()
        .match_kind(MatchKind::LeftmostLongest)
        .build(tokens)
        .map(Some)
        .map_err(|err| Error::msg(format!("Error building the special-token matcher: {err}")))
}

pub(crate) fn sorted_special_token_strings(special_tokens: &FxHashMap<String, u32>) -> Vec<String> {
    let mut strings: Vec<String> = special_tokens.keys().cloned().collect();
    strings.sort();
    strings.dedup();
    strings
}

impl TikTokenTokenizer {
    /// Create a TikTokenTokenizer from a tiktoken model file.
    ///
    /// # Arguments
    /// * `path` - Path to the `.model` or `.tiktoken` file (base64 rank-per-line format)
    /// * `pattern` - BPE regex pattern string
    /// * `special_tokens` - Map of special token strings to their IDs
    pub fn from_file(
        path: &str,
        pattern: &str,
        special_tokens: FxHashMap<String, u32>,
    ) -> Result<Self> {
        let encoder = parse_tiktoken_file(path)?;
        let special_token_ids: HashSet<u32> = special_tokens.values().copied().collect();
        let special_token_strings = sorted_special_token_strings(&special_tokens);
        let explicit_added_tokens = special_tokens.clone();

        let bpe = CoreBPE::new(encoder, special_tokens, pattern)
            .map_err(|err| Error::msg(format!("Error creating tiktoken BPE: {err}")))?;

        Ok(Self {
            bpe,
            special_token_ids,
            special_tokens: special_token_strings,
            explicit_added_tokens,
            segment_cut: SegmentCut::KimiReference,
            special_token_matcher: None,
        })
    }

    /// Create a TikTokenTokenizer from a tiktoken model file, auto-detecting
    /// the BPE pattern from `config.json` and special tokens from `tokenizer_config.json`.
    ///
    /// The tiktoken file and config files must be in the same directory.
    pub fn from_file_auto(path: &str) -> Result<Self> {
        let file_path = Path::new(path);
        let directory = file_path
            .parent()
            .ok_or_else(|| Error::msg("Cannot determine parent directory of tiktoken file"))?;

        let profile = detect_tiktoken_profile(directory)?;
        let encoder = parse_tiktoken_file(path)?;
        // Use max rank + 1 (not len) to avoid ID collisions with sparse/non-contiguous ranks
        let num_base_tokens = encoder.values().max().map_or(0, |&m| m + 1) as usize;
        let AddedTokens {
            tokens,
            explicit_tokens,
            skip_ids,
        } = load_added_tokens(
            directory,
            num_base_tokens,
            profile.num_reserved_special_tokens,
        )?;
        let special_token_strings = sorted_special_token_strings(&tokens);
        let special_token_matcher = match profile.segment_cut {
            SegmentCut::KimiReference => None,
            SegmentCut::LongRuns => special_token_matcher(&special_token_strings)?,
        };

        let bpe = CoreBPE::new(encoder, tokens, profile.pattern)
            .map_err(|err| Error::msg(format!("Error creating tiktoken BPE: {err}")))?;

        Ok(Self {
            bpe,
            special_token_ids: skip_ids,
            special_tokens: special_token_strings,
            explicit_added_tokens: explicit_tokens,
            segment_cut: profile.segment_cut,
            special_token_matcher,
        })
    }

    /// Atomic special-token strings registered with the underlying TikToken BPE.
    /// Includes added tokens marked `"special": false`, unlike `special_token_ids`.
    ///
    /// [`CoreBPE::encode_with_special_tokens`] recognizes these strings outside ordinary
    /// BPE. For non-overlapping token spellings, splitting immediately after a match
    /// preserves tokenization.
    pub fn special_tokens(&self) -> &[String] {
        &self.special_tokens
    }
}

impl Encoder for TikTokenTokenizer {
    fn encode(&self, input: &str) -> Result<Encoding> {
        let token_ids: Vec<u32> = match self.segment_cut {
            SegmentCut::KimiReference => self.bpe.encode_with_special_tokens(input),
            SegmentCut::LongRuns => {
                let mut token_ids = Vec::new();
                split_long_runs_between_special_tokens(
                    input,
                    self.special_token_matcher.as_ref(),
                    &mut |piece| token_ids.extend(self.bpe.encode_with_special_tokens(piece)),
                );
                token_ids
            }
        };
        Ok(Encoding::Sp(token_ids))
    }

    fn encode_batch(&self, inputs: &[&str]) -> Result<Vec<Encoding>> {
        inputs.par_iter().map(|input| self.encode(input)).collect()
    }

    fn encode_segments(&self, segments: &[EncodeSegment<'_>]) -> Result<Encoding> {
        let mut token_ids = Vec::new();
        for segment in segments {
            let start = token_ids.len();
            let mut encode_piece = |piece: &str| {
                if segment.allow_special {
                    token_ids.extend(self.bpe.encode_with_special_tokens(piece));
                } else {
                    token_ids.extend(self.bpe.encode_ordinary(piece));
                }
            };
            match (self.segment_cut, segment.allow_special) {
                (SegmentCut::KimiReference, _) => {
                    for_each_reference_piece(segment.text, encode_piece)
                }
                (SegmentCut::LongRuns, true) => split_long_runs_between_special_tokens(
                    segment.text,
                    self.special_token_matcher.as_ref(),
                    &mut encode_piece,
                ),
                (SegmentCut::LongRuns, false) => split_long_runs(segment.text, &mut encode_piece),
            }
            if !segment.allow_special {
                crate::reject_control_ids_in_ordinary_segment(
                    &token_ids[start..],
                    &self.special_token_ids,
                )?;
            }
        }
        Ok(Encoding::Sp(token_ids))
    }
}

/// Longest text, in characters, the reference Kimi tokenizer passes to tiktoken at once.
const MAX_ENCODE_CHARS: usize = 400_000;

/// Longest run of whitespace or non-whitespace characters encoded in one piece: the limit
/// of the reference Kimi tokenizer (<https://github.com/openai/tiktoken/issues/195>),
/// which the Qwen4 profile applies as well.
const MAX_RUN_CHARS: usize = 25_000;

/// Python's `str.isspace`: Unicode `White_Space` plus the ASCII information separators
/// U+001C..U+001F, which Rust's [`char::is_whitespace`] does not include.
fn is_python_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Calls `f`, in order, on the pieces the reference Kimi tokenizer
/// (`TikTokenTokenizer._encode_text_piece` in the checkpoint's `tokenization_kimi.py`)
/// encodes separately: `text` cut into chunks of [`MAX_ENCODE_CHARS`] characters, each
/// split before any whitespace or non-whitespace run would exceed [`MAX_RUN_CHARS`]
/// characters. BPE does not merge across these cuts, so encoding the text whole yields
/// different ids whenever a cut applies.
fn for_each_reference_piece<'a>(text: &'a str, mut f: impl FnMut(&'a str)) {
    // At most MAX_RUN_CHARS bytes means at most that many characters: no cut applies.
    if text.len() <= MAX_RUN_CHARS {
        f(text);
        return;
    }
    let mut chunk_start = 0;
    let mut chunk_chars = 0;
    for (index, _) in text.char_indices() {
        if chunk_chars == MAX_ENCODE_CHARS {
            split_long_runs(&text[chunk_start..index], &mut f);
            chunk_start = index;
            chunk_chars = 0;
        }
        chunk_chars += 1;
    }
    split_long_runs(&text[chunk_start..], &mut f);
}

/// Calls `f` on `chunk` split before any whitespace or non-whitespace run would exceed
/// [`MAX_RUN_CHARS`] characters.
fn split_long_runs<'a>(chunk: &'a str, f: &mut impl FnMut(&'a str)) {
    let mut run_is_space = chunk.chars().next().is_some_and(is_python_space);
    let mut run_len = 0;
    let mut piece_start = 0;
    for (index, c) in chunk.char_indices() {
        let is_space = is_python_space(c);
        if is_space != run_is_space {
            run_is_space = is_space;
            run_len = 1;
        } else {
            run_len += 1;
            if run_len > MAX_RUN_CHARS {
                f(&chunk[piece_start..index]);
                piece_start = index;
                run_len = 1;
            }
        }
    }
    f(&chunk[piece_start..]);
}

/// Whether [`split_long_runs`] cuts `text`.
fn has_long_run(text: &str) -> bool {
    // At most MAX_RUN_CHARS bytes means at most that many characters: no cut applies.
    if text.len() <= MAX_RUN_CHARS {
        return false;
    }
    let mut pieces = 0;
    split_long_runs(text, &mut |_| pieces += 1);
    pieces > 1
}

/// [`split_long_runs`] for text in which special tokens are recognized: calls `f` on
/// `text` cut inside the ordinary text between two special tokens, where a run of that
/// text would exceed [`MAX_RUN_CHARS`] characters.
///
/// A run is counted from the end of the special token before it. A cut therefore never
/// falls inside a special token, and text split right after a special token gets the
/// cuts of the whole text, which plain-text prefix caching
/// ([`CachedTokenizer`](crate::CachedTokenizer)) relies on.
fn split_long_runs_between_special_tokens<'a>(
    text: &'a str,
    special_tokens: Option<&AhoCorasick>,
    f: &mut impl FnMut(&'a str),
) {
    // A run between special tokens is part of a run of the whole text.
    if !has_long_run(text) {
        f(text);
        return;
    }
    let mut piece_start = 0;
    let mut span_start = 0;
    // Each special token ends a span of ordinary text; the end of the text ends the last.
    let spans = special_tokens
        .into_iter()
        .flat_map(|matcher| matcher.find_iter(text))
        .map(|special| (special.start(), special.end()))
        .chain(std::iter::once((text.len(), text.len())));
    for (span_end, next_span_start) in spans {
        let mut cut = span_start;
        split_long_runs(&text[span_start..span_end], &mut |piece: &'a str| {
            cut += piece.len();
            if cut < span_end {
                f(&text[piece_start..cut]);
                piece_start = cut;
            }
        });
        span_start = next_span_start;
    }
    f(&text[piece_start..]);
}

impl Decoder for TikTokenTokenizer {
    fn decode(&self, token_ids: &[TokenIdType], skip_special_tokens: bool) -> Result<DecodeResult> {
        let ids: Vec<u32> = if skip_special_tokens {
            token_ids
                .iter()
                .filter(|&&id| !self.special_token_ids.contains(&id))
                .copied()
                .collect()
        } else {
            token_ids.to_vec()
        };

        // Try strict UTF-8 first: valid bytes get `Complete` with zero extra allocation
        // (takes ownership of the Vec). This correctly handles vocabulary tokens whose
        // raw bytes are EF BF BD (legitimate U+FFFD) -- they are valid UTF-8 and must
        // not be confused with incomplete multi-byte sequences.
        //
        // On failure, fall back to lossy conversion so partial multi-byte sequences
        // become U+FFFD, then classify via the trailing-FFFD heuristic. This path is
        // only hit during incremental detokenization of byte-fallback tokens.
        let bytes: Vec<u8> = self.bpe._decode_native_and_split(ids).flatten().collect();
        match String::from_utf8(bytes) {
            Ok(text) => Ok(DecodeResult::Complete(text)),
            Err(e) => {
                let text = String::from_utf8_lossy(e.as_bytes()).into_owned();
                Ok(DecodeResult::from_decoded(text))
            }
        }
    }
}

impl Tokenizer for TikTokenTokenizer {
    fn validate_prefix_cache(&self) -> Result<()> {
        Ok(())
    }

    // `tiktoken_rs::CoreBPE`'s `encoder` field is `pub(crate)`, so this
    // crate has no way to enumerate, size, or look up ids in the base
    // vocab. `token_to_id` is left at the trait default (unsupported) for
    // the same reason, whereas `added_token_to_id` is served from the
    // explicit added tokens retained by this wrapper.
    fn vocab_size(&self) -> Option<usize> {
        None
    }

    fn added_token_to_id(&self, token: &str) -> Result<Option<TokenIdType>> {
        Ok(self.explicit_added_tokens.get(token).copied())
    }

    fn special_token_ids(&self) -> Result<Vec<TokenIdType>> {
        let mut ids: Vec<TokenIdType> = self.special_token_ids.iter().copied().collect();
        ids.sort_unstable();
        Ok(ids)
    }

    // tiktoken applies no post-processor: `encode`'s `add_special_tokens`
    // option (handled entirely by this crate, not tiktoken_rs) never adds
    // tokens beyond what the caller passed in.
    fn num_special_tokens_added(&self) -> Result<usize> {
        Ok(0)
    }
}

/// Parse a tiktoken model file (base64-encoded token + rank per line).
pub(crate) fn parse_tiktoken_file(path: &str) -> Result<FxHashMap<Vec<u8>, u32>> {
    let contents = std::fs::read_to_string(path)
        .map_err(|err| Error::msg(format!("Failed to read tiktoken file '{path}': {err}")))?;

    let engine = base64::engine::general_purpose::STANDARD;
    let mut encoder = FxHashMap::default();

    for line in contents.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let token_b64 = parts
            .next()
            .ok_or_else(|| Error::msg(format!("Invalid tiktoken line (no token): {line}")))?;
        let rank_str = parts
            .next()
            .ok_or_else(|| Error::msg(format!("Invalid tiktoken line (no rank): {line}")))?;

        let token_bytes = engine
            .decode(token_b64)
            .map_err(|err| Error::msg(format!("Invalid base64 in tiktoken file: {err}")))?;
        let rank: u32 = rank_str
            .parse()
            .map_err(|err| Error::msg(format!("Invalid rank in tiktoken file: {err}")))?;

        encoder.insert(token_bytes, rank);
    }

    Ok(encoder)
}

/// Detect the reference-tokenizer profile for a model by reading `model_type` from
/// `config.json`.
pub(crate) fn detect_tiktoken_profile(directory: &Path) -> Result<TiktokenProfile> {
    let model_type: String = crate::file_json_field(&directory.join("config.json"), "model_type")
        .map_err(|err| {
        Error::msg(format!("Failed to read model_type from config.json: {err}"))
    })?;

    match model_type.as_str() {
        // baseten-admin/Kimi-2.5-text-nvfp4-v3 model has model_type: "deepseek_v3" in its config.json
        // because Kimi K2.5 is built on the DeepSeek V3 architecture.
        // it still ships the Kimi tiktoken tokenizer file, so the KIMI_PATTERN BPE regex is the
        // correct pattern to use.  No pure DeepSeek V3 model uses tiktoken.model files
        // (they use tokenizer.json instead) so this match is safe.
        "kimi" | "kimi_k2" | "kimi_k25" | "kimi_k3" | "kimi_k31" | "kimi_linear"
        | "deepseek_v3" => Ok(KIMI_PROFILE),
        // Qwen4 checkpoints ship `tiktoken.model` and no `tokenizer.json` at the root.
        "qwen4_moe" => Ok(QWEN4_PROFILE),
        _ => Err(Error::msg(format!(
            "Unsupported tiktoken model_type '{model_type}'. \
             Currently supported: kimi, kimi_k2, kimi_k25, kimi_k3, kimi_k31, kimi_linear, deepseek_v3, qwen4_moe. \
             To add a new model type, extend detect_tiktoken_profile() in tokenizers/src/tiktoken.rs \
             with the appropriate BPE regex pattern. \
             Alternatively, provide a tokenizer.json (HuggingFace format) instead."
        ))),
    }
}

/// Added tokens from `tokenizer_config.json`.
pub(crate) struct AddedTokens {
    /// Every added token; each encodes as one unit.
    pub(crate) tokens: FxHashMap<String, u32>,
    /// Explicitly declared added tokens from `added_tokens_decoder`, excluding
    /// auto-generated `<|reserved_token_{id}|>` gap fillers.
    pub(crate) explicit_tokens: FxHashMap<String, u32>,
    /// IDs `skip_special_tokens` removes: `"special": true` entries and reserved slots.
    /// A missing `special` field counts as false, as in Hugging Face.
    pub(crate) skip_ids: HashSet<u32>,
}

/// Load added tokens from `tokenizer_config.json` in the model directory.
///
/// Reads the `added_tokens_decoder` field which maps string token IDs to token definitions.
/// Falls back to generating `<|reserved_token_{id}|>` names for unmapped IDs in the
/// `num_reserved` slots above the base vocabulary.
pub(crate) fn load_added_tokens(
    directory: &Path,
    num_base_tokens: usize,
    num_reserved: u32,
) -> Result<AddedTokens> {
    let config_path = directory.join("tokenizer_config.json");
    let mut tokens = FxHashMap::default();
    let mut explicit_tokens = FxHashMap::default();
    let mut skip_ids = HashSet::new();

    if !config_path.exists() {
        // No tokenizer_config.json — generate default reserved tokens
        for i in 0..num_reserved {
            let id = num_base_tokens as u32 + i;
            tokens.insert(format!("<|reserved_token_{id}|>"), id);
            skip_ids.insert(id);
        }
        return Ok(AddedTokens {
            tokens,
            explicit_tokens,
            skip_ids,
        });
    }

    let contents = std::fs::read_to_string(&config_path)
        .map_err(|err| Error::msg(format!("Failed to read tokenizer_config.json: {err}")))?;

    let config: serde_json::Value = serde_json::from_str(&contents)
        .map_err(|err| Error::msg(format!("Failed to parse tokenizer_config.json: {err}")))?;

    if let Some(added_tokens) = config
        .get("added_tokens_decoder")
        .and_then(|v| v.as_object())
    {
        for (id_str, token_def) in added_tokens {
            let id: u32 = id_str.parse().map_err(|err| {
                Error::msg(format!(
                    "Invalid token ID '{id_str}' in added_tokens_decoder: {err}"
                ))
            })?;

            let content = token_def
                .get("content")
                .and_then(|v| v.as_str())
                .unwrap_or_else(|| {
                    // This shouldn't happen in well-formed configs, but handle gracefully
                    tracing::warn!("Missing 'content' field for token ID {id}");
                    ""
                });

            if !content.is_empty() {
                tokens.insert(content.to_string(), id);
                explicit_tokens.insert(content.to_string(), id);
                if token_def
                    .get("special")
                    .and_then(serde_json::Value::as_bool)
                    == Some(true)
                {
                    skip_ids.insert(id);
                }
            }
        }

        // Fill in any gaps with reserved tokens for the expected range
        let used_ids: HashSet<u32> = tokens.values().copied().collect();
        for i in 0..num_reserved {
            let id = num_base_tokens as u32 + i;
            if !used_ids.contains(&id)
                && let Entry::Vacant(entry) = tokens.entry(format!("<|reserved_token_{id}|>"))
            {
                entry.insert(id);
                skip_ids.insert(id);
            }
        }
    } else {
        // No added_tokens_decoder — generate default reserved tokens
        for i in 0..num_reserved {
            let id = num_base_tokens as u32 + i;
            tokens.insert(format!("<|reserved_token_{id}|>"), id);
            skip_ids.insert(id);
        }
    }

    Ok(AddedTokens {
        tokens,
        explicit_tokens,
        skip_ids,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DecodeStream;
    use std::io::Write;
    use std::sync::Arc;

    fn create_test_tiktoken_file(dir: &Path) -> String {
        let engine = base64::engine::general_purpose::STANDARD;
        let mut content = String::new();

        // Create some simple token entries: single bytes with sequential ranks
        let tokens: Vec<(&[u8], u32)> = vec![
            (b"h", 0),
            (b"e", 1),
            (b"l", 2),
            (b"o", 3),
            (b" ", 4),
            (b"w", 5),
            (b"r", 6),
            (b"d", 7),
            (b"he", 8),
            (b"ll", 9),
            (b"lo", 10),
            (b"wo", 11),
            (b"rl", 12),
            (b"hel", 13),
            (b"llo", 14),
            (b"wor", 15),
            (b"hell", 16),
            (b"ello", 17),
            (b"worl", 18),
            (b"hello", 19),
            (b"world", 20),
        ];

        for (token, rank) in tokens {
            let encoded = engine.encode(token);
            content.push_str(&format!("{encoded} {rank}\n"));
        }

        let file_path = dir.join("tiktoken.model");
        let mut file = std::fs::File::create(&file_path).unwrap();
        file.write_all(content.as_bytes()).unwrap();
        file_path.to_str().unwrap().to_string()
    }

    fn create_test_config(dir: &Path, model_type: &str) {
        let config = serde_json::json!({
            "model_type": model_type,
            "max_position_embeddings": 32768,
            "eos_token_id": [21]
        });
        let file_path = dir.join("config.json");
        std::fs::write(file_path, serde_json::to_string_pretty(&config).unwrap()).unwrap();
    }

    fn create_test_tokenizer_config(dir: &Path, num_base_tokens: usize) {
        let mut added_tokens = serde_json::Map::new();
        let bos_id = num_base_tokens;
        let eos_id = num_base_tokens + 1;

        added_tokens.insert(
            bos_id.to_string(),
            serde_json::json!({"content": "[BOS]", "special": true}),
        );
        added_tokens.insert(
            eos_id.to_string(),
            serde_json::json!({"content": "[EOS]", "special": true}),
        );

        let config = serde_json::json!({
            "added_tokens_decoder": added_tokens
        });

        let file_path = dir.join("tokenizer_config.json");
        std::fs::write(file_path, serde_json::to_string_pretty(&config).unwrap()).unwrap();
    }

    #[test]
    fn test_parse_tiktoken_file() {
        let dir = tempfile::tempdir().unwrap();
        let file_path = create_test_tiktoken_file(dir.path());
        let encoder = parse_tiktoken_file(&file_path).unwrap();
        assert_eq!(encoder.len(), 21);
        assert_eq!(encoder[b"hello".as_slice()], 19);
        assert_eq!(encoder[b"world".as_slice()], 20);
    }

    #[test]
    fn test_parse_tiktoken_file_missing() {
        let result = parse_tiktoken_file("/nonexistent/path/tiktoken.model");
        assert!(result.is_err());
    }

    #[test]
    fn test_tiktoken_from_file() {
        let dir = tempfile::tempdir().unwrap();
        let file_path = create_test_tiktoken_file(dir.path());

        let mut special_tokens = FxHashMap::default();
        special_tokens.insert("[BOS]".to_string(), 21_u32);
        special_tokens.insert("[EOS]".to_string(), 22_u32);

        // Use a simple pattern for testing
        let pattern = r"[\w]+|[^\w\s]+|\s+";

        let tokenizer = TikTokenTokenizer::from_file(&file_path, pattern, special_tokens).unwrap();

        assert_eq!(
            tokenizer.special_tokens(),
            &["[BOS]".to_string(), "[EOS]".to_string()]
        );

        // Test encode
        let encoding = tokenizer.encode("hello world").unwrap();
        let ids = encoding.token_ids();
        assert!(!ids.is_empty());

        // Test decode roundtrip
        let decoded: String = tokenizer.decode(ids, false).unwrap().into();
        assert_eq!(decoded, "hello world");
    }

    #[test]
    fn test_tiktoken_encoding_variant() {
        let dir = tempfile::tempdir().unwrap();
        let file_path = create_test_tiktoken_file(dir.path());

        let special_tokens = FxHashMap::default();
        let pattern = r"[\w]+|[^\w\s]+|\s+";

        let tokenizer = TikTokenTokenizer::from_file(&file_path, pattern, special_tokens).unwrap();
        assert!(tokenizer.special_tokens().is_empty());
        let encoding = tokenizer.encode("hello").unwrap();

        // Verify it produces the Sp variant
        match &encoding {
            Encoding::Sp(_) => {}
            other => panic!("Expected Encoding::Sp, got {:?}", other),
        }
    }

    #[test]
    fn test_tiktoken_skip_special_tokens() {
        let dir = tempfile::tempdir().unwrap();
        let file_path = create_test_tiktoken_file(dir.path());

        let mut special_tokens = FxHashMap::default();
        special_tokens.insert("[BOS]".to_string(), 21_u32);
        special_tokens.insert("[EOS]".to_string(), 22_u32);

        let pattern = r"[\w]+|[^\w\s]+|\s+";

        let tokenizer = TikTokenTokenizer::from_file(&file_path, pattern, special_tokens).unwrap();

        // Encode hello and prepend/append special tokens
        let encoding = tokenizer.encode("hello").unwrap();
        let mut ids = vec![21u32]; // [BOS]
        ids.extend(encoding.token_ids());
        ids.push(22); // [EOS]

        // Decode with skip_special_tokens=true should strip special tokens
        let decoded_skip: String = tokenizer.decode(&ids, true).unwrap().into();
        assert_eq!(decoded_skip, "hello");

        // Decode with skip_special_tokens=false should include them
        let decoded_all: String = tokenizer.decode(&ids, false).unwrap().into();
        assert!(decoded_all.contains("hello"));
    }

    #[test]
    fn test_special_token_ids_reports_configured_ids_sorted() {
        let dir = tempfile::tempdir().unwrap();
        let file_path = create_test_tiktoken_file(dir.path());

        let mut special_tokens = FxHashMap::default();
        special_tokens.insert("[EOS]".to_string(), 22_u32);
        special_tokens.insert("[BOS]".to_string(), 21_u32);

        let pattern = r"[\w]+|[^\w\s]+|\s+";
        let tokenizer = TikTokenTokenizer::from_file(&file_path, pattern, special_tokens).unwrap();

        assert_eq!(tokenizer.special_token_ids().unwrap(), vec![21, 22]);
    }

    #[test]
    fn test_vocab_size_and_token_to_id_are_unsupported() {
        let dir = tempfile::tempdir().unwrap();
        let file_path = create_test_tiktoken_file(dir.path());
        let pattern = r"[\w]+|[^\w\s]+|\s+";
        let tokenizer =
            TikTokenTokenizer::from_file(&file_path, pattern, FxHashMap::default()).unwrap();

        assert_eq!(tokenizer.vocab_size(), None);
        assert!(tokenizer.token_to_id("hello").is_err());
        assert_eq!(tokenizer.added_token_to_id("hello").unwrap(), None);
        assert_eq!(tokenizer.added_token_to_id("<|missing|>").unwrap(), None);
    }

    #[test]
    fn test_added_token_to_id_contract() {
        // Explicit caller-supplied special_tokens via from_file.
        let dir = tempfile::tempdir().unwrap();
        let file_path = create_test_tiktoken_file(dir.path());
        let mut special_tokens = FxHashMap::default();
        special_tokens.insert("[BOS]".to_string(), 21_u32);
        special_tokens.insert("[EOS]".to_string(), 22_u32);
        let manual =
            TikTokenTokenizer::from_file(&file_path, r"[\w]+|[^\w\s]+|\s+", special_tokens)
                .unwrap();
        assert_eq!(manual.added_token_to_id("[BOS]").unwrap(), Some(21));
        assert_eq!(manual.added_token_to_id("[EOS]").unwrap(), Some(22));
        assert_eq!(manual.added_token_to_id("hello").unwrap(), None);
        assert_eq!(manual.added_token_to_id("<|missing|>").unwrap(), None);

        // from_file_auto with partial added_tokens_decoder covering:
        // - base-vocab-only token ("hello") -> Ok(None)
        // - explicit entry matching a base rank spelling ("world") -> Ok(Some(25))
        // - special:false ("<|open|>") and omitted special ("<|sep|>") -> Ok(Some(_))
        // - explicitly declared "<|reserved_token_24|>" -> Ok(Some(24)),
        //   while auto-generated gap filler "<|reserved_token_26|>" -> Ok(None)
        // - empty content entry is ignored
        // - unknown token -> Ok(None)
        let auto_dir = tempfile::tempdir().unwrap();
        let auto_path = create_test_tiktoken_file(auto_dir.path());
        create_test_config(auto_dir.path(), "kimi_k3");
        let config = serde_json::json!({"added_tokens_decoder": {
            "21": {"content": "[BOS]", "special": true},
            "22": {"content": "<|open|>", "special": false},
            "23": {"content": "<|sep|>"},
            "24": {"content": "<|reserved_token_24|>", "special": true},
            "25": {"content": "world", "special": false},
            "27": {"content": "", "special": true},
        }});
        std::fs::write(
            auto_dir.path().join("tokenizer_config.json"),
            config.to_string(),
        )
        .unwrap();

        let auto = TikTokenTokenizer::from_file_auto(&auto_path).unwrap();
        let specials = auto.special_token_ids().unwrap();

        // Base-vocab-only token
        assert_eq!(auto.encode("hello").unwrap().token_ids(), &[19]);
        assert!(auto.token_to_id("hello").is_err());
        assert_eq!(auto.added_token_to_id("hello").unwrap(), None);

        // Explicit added tokens, including one reusing a base-rank spelling
        assert_eq!(auto.added_token_to_id("[BOS]").unwrap(), Some(21));
        assert_eq!(auto.added_token_to_id("world").unwrap(), Some(25));
        assert!(specials.contains(&21));
        assert!(!specials.contains(&25));

        // Non-special added tokens (special:false and omitted special)
        assert_eq!(auto.added_token_to_id("<|open|>").unwrap(), Some(22));
        assert_eq!(auto.added_token_to_id("<|sep|>").unwrap(), Some(23));
        assert!(!specials.contains(&22));
        assert!(!specials.contains(&23));

        // Explicitly declared reserved-like name vs auto-generated gap filler
        assert_eq!(
            auto.added_token_to_id("<|reserved_token_24|>").unwrap(),
            Some(24)
        );
        assert!(specials.contains(&24));
        assert!(
            auto.special_tokens()
                .iter()
                .any(|token| token == "<|reserved_token_26|>")
        );
        assert_eq!(
            auto.added_token_to_id("<|reserved_token_26|>").unwrap(),
            None
        );
        assert_eq!(auto.added_token_to_id("").unwrap(), None);

        // Unknown token
        assert_eq!(auto.added_token_to_id("<|missing|>").unwrap(), None);

        // Without tokenizer_config.json or without added_tokens_decoder, all reserved
        // slots are auto-generated fillers and must return Ok(None).
        let bare_dir = tempfile::tempdir().unwrap();
        let bare_path = create_test_tiktoken_file(bare_dir.path());
        create_test_config(bare_dir.path(), "kimi_k3");
        for cfg in [None, Some("{}")] {
            if let Some(contents) = cfg {
                std::fs::write(bare_dir.path().join("tokenizer_config.json"), contents).unwrap();
            }
            let tok = TikTokenTokenizer::from_file_auto(&bare_path).unwrap();
            assert!(
                tok.special_tokens()
                    .iter()
                    .any(|token| token == "<|reserved_token_21|>")
            );
            assert_eq!(
                tok.added_token_to_id("<|reserved_token_21|>").unwrap(),
                None
            );
        }
    }

    #[test]
    fn test_gap_filler_does_not_overwrite_explicit_reserved_token_name() {
        let dir = tempfile::tempdir().unwrap();
        let path = create_test_tiktoken_file(dir.path());
        create_test_config(dir.path(), "kimi_k3");
        // ID 26 is an unused slot in the reserved range (21..21+256); its default
        // filler name must not overwrite the explicitly declared ID 21 entry.
        let config = serde_json::json!({"added_tokens_decoder": {
            "21": {"content": "<|reserved_token_26|>", "special": true},
        }});
        std::fs::write(dir.path().join("tokenizer_config.json"), config.to_string()).unwrap();

        let tokenizer = TikTokenTokenizer::from_file_auto(&path).unwrap();
        assert_eq!(
            tokenizer
                .added_token_to_id("<|reserved_token_26|>")
                .unwrap(),
            Some(21)
        );
        assert_eq!(
            tokenizer
                .encode("<|reserved_token_26|>")
                .unwrap()
                .token_ids(),
            &[21]
        );
        assert_eq!(
            tokenizer.decode(&[21], false).unwrap().as_str(),
            "<|reserved_token_26|>"
        );
        let specials = tokenizer.special_token_ids().unwrap();
        assert!(specials.contains(&21));
        assert!(!specials.contains(&26));
    }

    #[test]
    fn test_tiktoken_from_file_auto() {
        let dir = tempfile::tempdir().unwrap();
        let file_path = create_test_tiktoken_file(dir.path());

        create_test_config(dir.path(), "kimi");
        create_test_tokenizer_config(dir.path(), 21);

        let mut expected_specials: Vec<String> =
            load_added_tokens(dir.path(), 21, DEFAULT_NUM_RESERVED_SPECIAL_TOKENS)
                .unwrap()
                .tokens
                .into_keys()
                .collect();
        expected_specials.sort();
        let tokenizer = TikTokenTokenizer::from_file_auto(&file_path).unwrap();
        assert_eq!(tokenizer.special_tokens(), expected_specials);

        // Basic encode/decode roundtrip
        let encoding = tokenizer.encode("hello world").unwrap();
        let ids = encoding.token_ids();
        assert!(!ids.is_empty());

        let decoded: String = tokenizer.decode(ids, false).unwrap().into();
        assert_eq!(decoded, "hello world");

        // K3.1 ships the same tiktoken vocabulary format under a new model type.
        create_test_config(dir.path(), "kimi_k31");
        let k31_tokenizer = TikTokenTokenizer::from_file_auto(&file_path).unwrap();
        assert_eq!(
            k31_tokenizer.encode("hello world").unwrap().token_ids(),
            ids
        );
        let decoded: String = k31_tokenizer.decode(ids, false).unwrap().into();
        assert_eq!(decoded, "hello world");
    }

    #[test]
    fn test_detect_bpe_pattern_unknown() {
        let dir = tempfile::tempdir().unwrap();
        create_test_config(dir.path(), "unknown_model");
        let result = detect_tiktoken_profile(dir.path());
        assert!(result.is_err());
    }

    #[test]
    fn test_kimi_k3_uses_kimi_bpe_pattern() {
        let dir = tempfile::tempdir().unwrap();
        for model_type in ["kimi_k3", "kimi_k31"] {
            create_test_config(dir.path(), model_type);
            assert_eq!(detect_tiktoken_profile(dir.path()).unwrap(), KIMI_PROFILE);
        }
    }

    #[test]
    fn test_detect_bpe_pattern_kimi_linear() {
        let dir = tempfile::tempdir().unwrap();
        create_test_config(dir.path(), "kimi_linear");
        assert_eq!(detect_tiktoken_profile(dir.path()).unwrap(), KIMI_PROFILE);
    }

    #[test]
    fn test_load_special_tokens_no_config() {
        let dir = tempfile::tempdir().unwrap();
        let tokens = load_added_tokens(dir.path(), 100, DEFAULT_NUM_RESERVED_SPECIAL_TOKENS)
            .unwrap()
            .tokens;
        assert_eq!(tokens.len(), 256);
        assert_eq!(tokens["<|reserved_token_100|>"], 100);
        assert_eq!(tokens["<|reserved_token_355|>"], 355);
    }

    /// `pat_str` copied from the Qwen4 checkpoint's `tokenization_qwen4.py`.
    const QWEN4_PAT_STR_FROM_MODEL: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

    #[test]
    fn test_qwen4_profile_matches_reference_tokenizer() {
        let dir = tempfile::tempdir().unwrap();
        create_test_config(dir.path(), "qwen4_moe");
        let profile = detect_tiktoken_profile(dir.path()).unwrap();
        assert_eq!(profile, QWEN4_PROFILE);
        assert_eq!(profile.pattern, QWEN4_PAT_STR_FROM_MODEL);
        assert_eq!(profile.num_reserved_special_tokens, 276);
        assert_eq!(profile.segment_cut, SegmentCut::LongRuns);

        // The previous generation ships `tokenizer.json`; its model type has no tiktoken
        // profile and must not pick up this one by accident.
        create_test_config(dir.path(), "qwen4_exp");
        assert!(detect_tiktoken_profile(dir.path()).is_err());
    }

    #[test]
    fn test_qwen4_reserves_276_special_token_slots() {
        let dir = tempfile::tempdir().unwrap();
        // Named slots as in the checkpoint: a control token, and a format marker that is
        // one unit but not skipped on decode.
        let config = serde_json::json!({"added_tokens_decoder": {
            "100": {"content": "<|endoftext|>", "special": true},
            "101": {"content": "<|fim_prefix|>", "special": false},
        }});
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            serde_json::to_string(&config).unwrap(),
        )
        .unwrap();

        let AddedTokens {
            tokens,
            explicit_tokens,
            skip_ids,
        } = load_added_tokens(dir.path(), 100, QWEN4_NUM_RESERVED_SPECIAL_TOKENS).unwrap();
        assert_eq!(tokens.len(), 276);
        assert_eq!(tokens["<|endoftext|>"], 100);
        assert_eq!(tokens["<|fim_prefix|>"], 101);
        assert_eq!(tokens["<|reserved_token_102|>"], 102);
        // Last slot of the 276; the 256-slot default would stop at 355.
        assert_eq!(tokens["<|reserved_token_375|>"], 375);
        assert!(!tokens.contains_key("<|reserved_token_376|>"));
        assert_eq!(explicit_tokens.len(), 2);
        assert_eq!(explicit_tokens["<|endoftext|>"], 100);
        assert_eq!(explicit_tokens["<|fim_prefix|>"], 101);
        assert!(!explicit_tokens.contains_key("<|reserved_token_102|>"));
        assert!(skip_ids.contains(&100) && skip_ids.contains(&375));
        assert!(!skip_ids.contains(&101));
    }

    /// Byte tokens plus the merges `aa` and `aaa`, so that a cut inside a long run of `a`
    /// changes the ids, and a control token whose text also tokenizes as ordinary bytes.
    fn create_qwen4_tokenizer(dir: &Path) -> TikTokenTokenizer {
        let engine = base64::engine::general_purpose::STANDARD;
        let tokens: [&[u8]; 8] = [b"a", b" ", b"\n", b"<", b">", b"t", b"aa", b"aaa"];
        let content: String = tokens
            .iter()
            .enumerate()
            .map(|(rank, token)| format!("{} {rank}\n", engine.encode(token)))
            .collect();
        let file_path = dir.join("tiktoken.model");
        std::fs::write(&file_path, content).unwrap();
        create_test_config(dir, "qwen4_moe");
        let config = serde_json::json!({"added_tokens_decoder": {
            "8": {"content": "<|im_start|>", "special": true},
            "9": {"content": "<t>", "special": true},
        }});
        std::fs::write(
            dir.join("tokenizer_config.json"),
            serde_json::to_string(&config).unwrap(),
        )
        .unwrap();
        TikTokenTokenizer::from_file_auto(file_path.to_str().unwrap()).unwrap()
    }

    #[test]
    fn test_qwen4_segments_keep_control_text_in_data_ordinary() {
        let dir = tempfile::tempdir().unwrap();
        let tokenizer = create_qwen4_tokenizer(dir.path());

        // A protocol segment resolves the control token; the same text in a data segment
        // is ordinary text and never reaches id 9.
        let segments = [
            EncodeSegment {
                text: "<t>",
                allow_special: true,
            },
            EncodeSegment {
                text: "<t>",
                allow_special: false,
            },
        ];
        let ids = tokenizer.encode_segments(&segments).unwrap();
        assert_eq!(ids.token_ids(), &[9, 3, 5, 4]);
    }

    #[test]
    fn test_qwen4_segment_is_cut_only_inside_a_long_run() {
        let dir = tempfile::tempdir().unwrap();
        let tokenizer = create_qwen4_tokenizer(dir.path());
        let encode = |text: &str| {
            let segments = [EncodeSegment {
                text,
                allow_special: false,
            }];
            tokenizer.encode_segments(&segments).unwrap()
        };

        // One run longer than the limit: the cut ends a piece after MAX_RUN_CHARS
        // characters, which leaves a lone `a`. Whole, the run would end in the `aaa` merge.
        let run = "a".repeat(MAX_RUN_CHARS + 1);
        let mut cut = vec![6; MAX_RUN_CHARS / 2];
        cut.push(0);
        assert_eq!(encode(&run).token_ids(), cut.as_slice());
        let mut whole = vec![6; MAX_RUN_CHARS / 2 - 1];
        whole.push(7);
        assert_eq!(tokenizer.bpe.encode_ordinary(&run), whole);

        // Short runs past the Kimi chunk limit: character MAX_ENCODE_CHARS is the third
        // `a` of an `aaa`, where the Kimi chunk cut would split the merge.
        let words = format!("a {}", "aaa ".repeat(MAX_ENCODE_CHARS / 4 + 1));
        let whole = tokenizer.bpe.encode_ordinary(&words);
        assert_eq!(encode(&words).token_ids(), whole.as_slice());
        let mut chunked = Vec::new();
        for_each_reference_piece(&words, |piece| {
            chunked.extend(tokenizer.bpe.encode_ordinary(piece))
        });
        assert_ne!(chunked, whole);
    }

    /// The ids of `text` cut by [`split_long_runs`] alone, which counts a run through the
    /// special tokens in it.
    fn encode_cut_through_special_tokens(tokenizer: &TikTokenTokenizer, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        split_long_runs(text, &mut |piece| {
            ids.extend(tokenizer.bpe.encode_with_special_tokens(piece))
        });
        ids
    }

    /// One run of MAX_RUN_CHARS + 1 letters whose last three are `aaa`: cut after
    /// MAX_RUN_CHARS characters it ends in `aa` and a lone `a` (ids 6, 0), whole in the
    /// `aaa` merge (id 7). The `t` before them never merges, which keeps BPE fast.
    fn run_one_past_the_limit() -> String {
        "t".repeat(MAX_RUN_CHARS - 2) + "aaa"
    }

    /// The ids of the `t` of [`run_one_past_the_limit`] followed by `tail`.
    fn run_ids(tail: &[u32]) -> Vec<u32> {
        let mut ids = vec![5; MAX_RUN_CHARS - 2];
        ids.extend_from_slice(tail);
        ids
    }

    #[test]
    fn test_qwen4_plain_encode_is_cut_inside_a_long_run() {
        let dir = tempfile::tempdir().unwrap();
        let tokenizer = create_qwen4_tokenizer(dir.path());

        // Raw prompts reach the tokenizer through `encode`: it cuts a long run like an
        // ordinary segment, where encoding the run whole would not.
        let run = run_one_past_the_limit();
        let cut = run_ids(&[6, 0]);
        assert_eq!(tokenizer.encode(&run).unwrap().token_ids(), cut.as_slice());
        assert_eq!(
            tokenizer.bpe.encode_with_special_tokens(&run),
            run_ids(&[7])
        );
        let batch = tokenizer.encode_batch(&[run.as_str(), "a"]).unwrap();
        assert_eq!(batch[0].token_ids(), cut.as_slice());
        assert_eq!(batch[1].token_ids(), &[0]);

        // Text without a long run is not cut, however long it is.
        let words = "aaa ".repeat(MAX_RUN_CHARS);
        assert_eq!(
            tokenizer.encode(&words).unwrap().token_ids(),
            tokenizer.bpe.encode_with_special_tokens(&words).as_slice()
        );
    }

    #[test]
    fn test_qwen4_run_cut_keeps_special_tokens_whole() {
        let dir = tempfile::tempdir().unwrap();
        let tokenizer = create_qwen4_tokenizer(dir.path());

        // Character MAX_RUN_CHARS of this text is the `t` of the control token `<t>`.
        // Counted through the token, the run would be cut there and the token lost.
        let text = format!("{}<t>{}", "t".repeat(MAX_RUN_CHARS - 1), "t".repeat(10));
        let whole = tokenizer.bpe.encode_with_special_tokens(&text);
        assert!(whole.contains(&9));
        assert!(!encode_cut_through_special_tokens(&tokenizer, &text).contains(&9));
        // Neither side of the token is a long run, so nothing is cut.
        assert_eq!(
            tokenizer.encode(&text).unwrap().token_ids(),
            whole.as_slice()
        );
        let control = tokenizer
            .encode_segments(&[EncodeSegment::control(&text)])
            .unwrap();
        assert_eq!(control.token_ids(), whole.as_slice());

        // A run is counted from the end of the special token before it, so this one is
        // cut before its last `a`. Counted through the token, the cut comes three
        // characters earlier and leaves `aaa` whole.
        let text = format!("<t>{}", run_one_past_the_limit());
        let mut expected = vec![9];
        expected.extend(run_ids(&[6, 0]));
        assert_eq!(
            tokenizer.encode(&text).unwrap().token_ids(),
            expected.as_slice()
        );
        let control = tokenizer
            .encode_segments(&[EncodeSegment::control(&text)])
            .unwrap();
        assert_eq!(control.token_ids(), expected.as_slice());
        let mut through = vec![9];
        through.extend(run_ids(&[7]));
        assert_eq!(
            encode_cut_through_special_tokens(&tokenizer, &text),
            through
        );

        // In a data segment `<t>` is ordinary text and part of the run.
        let data = tokenizer
            .encode_segments(&[EncodeSegment::ordinary(&text)])
            .unwrap();
        let mut ordinary = vec![3, 5, 4];
        ordinary.extend(run_ids(&[7]));
        assert_eq!(data.token_ids(), ordinary.as_slice());
    }

    #[test]
    fn test_qwen4_run_cut_keeps_special_tokens_cache_safe_boundaries() {
        let dir = tempfile::tempdir().unwrap();
        let tokenizer = create_qwen4_tokenizer(dir.path());

        // Prefix caching encodes the text up to a special token and the rest separately.
        // A run on either side of the token must be cut at the same place both ways.
        let short = "t".repeat(100);
        let long = run_one_past_the_limit();
        assert_special_split_invariant(&tokenizer, &short, "<t>", &long);
        assert_special_split_invariant(&tokenizer, &long, "<t>", &short);
        assert_special_split_invariant(&tokenizer, &long, "<t>", &long);
        let whole = tokenizer.encode(&format!("{short}<t>{long}")).unwrap();
        let mut expected = vec![5; 100];
        expected.push(9);
        expected.extend(run_ids(&[6, 0]));
        assert_eq!(whole.token_ids(), expected.as_slice());

        // Counted through the token, the whole text is cut where its two parts are not.
        let mut split = encode_cut_through_special_tokens(&tokenizer, &format!("{short}<t>"));
        split.extend(encode_cut_through_special_tokens(&tokenizer, &long));
        assert_ne!(
            encode_cut_through_special_tokens(&tokenizer, &format!("{short}<t>{long}")),
            split
        );
    }

    #[test]
    fn test_load_special_tokens_with_config() {
        let dir = tempfile::tempdir().unwrap();
        create_test_tokenizer_config(dir.path(), 100);
        let tokens = load_added_tokens(dir.path(), 100, DEFAULT_NUM_RESERVED_SPECIAL_TOKENS)
            .unwrap()
            .tokens;
        assert_eq!(tokens["[BOS]"], 100);
        assert_eq!(tokens["[EOS]"], 101);
        // Should also have reserved tokens filling gaps
        assert!(tokens.len() > 2);
    }

    /// Kimi-style `added_tokens_decoder`: a control token marked special, a format marker
    /// marked `"special": false`, and one with no `special` field (Hugging Face default false).
    fn create_tokenizer_with_non_special_added_tokens(dir: &Path) -> TikTokenTokenizer {
        let file_path = create_test_tiktoken_file(dir);
        create_test_config(dir, "kimi_k3");
        let config = serde_json::json!({"added_tokens_decoder": {
            "21": {"content": "[BOS]", "special": true},
            "22": {"content": "<|open|>", "special": false},
            "23": {"content": "<|sep|>"},
        }});
        std::fs::write(dir.join("tokenizer_config.json"), config.to_string()).unwrap();
        TikTokenTokenizer::from_file_auto(&file_path).unwrap()
    }

    #[test]
    fn test_skip_special_tokens_keeps_non_special_added_tokens() {
        let dir = tempfile::tempdir().unwrap();
        let tokenizer = create_tokenizer_with_non_special_added_tokens(dir.path());

        let encoding = tokenizer.encode("<|open|>hello").unwrap();
        assert_eq!(encoding.token_ids(), &[22, 19]);

        let special_ids = tokenizer.special_token_ids().unwrap();
        assert!(special_ids.contains(&21));
        assert!(special_ids.contains(&24), "reserved placeholder");
        assert!(!special_ids.contains(&22));
        assert!(!special_ids.contains(&23));

        let ids = [21, 22, 19, 23];
        let skipped: String = tokenizer.decode(&ids, true).unwrap().into();
        assert_eq!(skipped, "<|open|>hello<|sep|>");
        let kept: String = tokenizer.decode(&ids, false).unwrap().into();
        assert_eq!(kept, "[BOS]<|open|>hello<|sep|>");
    }

    #[test]
    fn test_decode_stream_emits_leading_non_special_added_token() {
        let dir = tempfile::tempdir().unwrap();
        let tokenizer = create_tokenizer_with_non_special_added_tokens(dir.path());
        let tokenizer_arc: Arc<dyn crate::traits::Tokenizer> = Arc::new(tokenizer);

        let mut stream = DecodeStream::new(tokenizer_arc, &[19], true);
        assert_eq!(stream.step(22).unwrap().as_deref(), Some("<|open|>"));
        assert_eq!(stream.step(19).unwrap().as_deref(), Some("hello"));
        assert_eq!(stream.step(21).unwrap(), None);
        assert_eq!(stream.step(23).unwrap().as_deref(), Some("<|sep|>"));
    }

    /// Helper: create a tiktoken file that includes raw byte tokens (byte fallback tokens).
    fn create_test_tiktoken_file_with_byte_tokens(dir: &Path) -> String {
        let engine = base64::engine::general_purpose::STANDARD;
        let mut content = String::new();

        let tokens: Vec<(&[u8], u32)> = vec![
            (b"h", 0),
            (b"e", 1),
            (b"l", 2),
            (b"o", 3),
            (b" ", 4),
            (b"hello", 5),
        ];

        for (token, rank) in &tokens {
            let encoded = engine.encode(token);
            content.push_str(&format!("{encoded} {rank}\n"));
        }

        // Byte-fallback tokens: individual bytes that form CJK character "你" (U+4F60)
        // UTF-8 encoding: 0xE4 0xBD 0xA0
        let byte_tokens: Vec<(Vec<u8>, u32)> =
            vec![(vec![0xE4], 100), (vec![0xBD], 101), (vec![0xA0], 102)];

        for (token, rank) in &byte_tokens {
            let encoded = engine.encode(token);
            content.push_str(&format!("{encoded} {rank}\n"));
        }

        // Bytes for emoji "😀" (U+1F600) — 4-byte UTF-8: 0xF0 0x9F 0x98 0x80
        let emoji_tokens: Vec<(Vec<u8>, u32)> = vec![
            (vec![0xF0], 200),
            (vec![0x9F], 201),
            (vec![0x98], 202),
            (vec![0x80], 203),
        ];

        for (token, rank) in &emoji_tokens {
            let encoded = engine.encode(token);
            content.push_str(&format!("{encoded} {rank}\n"));
        }

        // Legitimate U+FFFD token: valid UTF-8 bytes EF BF BD (replacement character
        // as an actual vocabulary entry, not an artifact of lossy conversion)
        let fffd_token: Vec<(Vec<u8>, u32)> = vec![(vec![0xEF, 0xBF, 0xBD], 300)];

        for (token, rank) in &fffd_token {
            let encoded = engine.encode(token);
            content.push_str(&format!("{encoded} {rank}\n"));
        }

        let file_path = dir.join("tiktoken.model");
        let mut file = std::fs::File::create(&file_path).unwrap();
        file.write_all(content.as_bytes()).unwrap();
        file_path.to_str().unwrap().to_string()
    }

    fn create_byte_token_tokenizer(dir: &Path) -> TikTokenTokenizer {
        let file_path = create_test_tiktoken_file_with_byte_tokens(dir);
        let special_tokens = FxHashMap::default();
        let pattern = r"[\w]+|[^\w\s]+|\s+";
        TikTokenTokenizer::from_file(&file_path, pattern, special_tokens).unwrap()
    }

    /// Reproduces the original panic: decoding a single byte-fallback token that is
    /// part of a multi-byte UTF-8 character. Before the fix, CoreBPE::decode() would
    /// call String::from_utf8() on [0xE4] and error with "incomplete utf-8 byte sequence".
    #[test]
    fn test_decode_single_incomplete_utf8_byte_does_not_error() {
        let dir = tempfile::tempdir().unwrap();
        let tokenizer = create_byte_token_tokenizer(dir.path());

        let result = tokenizer.decode(&[100], false);
        assert!(
            result.is_ok(),
            "decode() should not error on incomplete UTF-8 bytes"
        );
        let decode_result = result.unwrap();
        assert!(
            decode_result.is_partial(),
            "incomplete UTF-8 byte should produce DecodeResult::Partial, got: {:?}",
            decode_result
        );
    }

    /// Without the fix, fails with "incomplete utf-8 byte sequence" from CoreBPE::decode().
    #[test]
    fn test_decode_two_of_three_utf8_bytes_does_not_error() {
        let dir = tempfile::tempdir().unwrap();
        let tokenizer = create_byte_token_tokenizer(dir.path());

        let result = tokenizer.decode(&[100, 101], false);
        assert!(result.is_ok());
        let decode_result = result.unwrap();
        assert!(
            decode_result.is_partial(),
            "incomplete 2-of-3 UTF-8 bytes should produce DecodeResult::Partial, got: {:?}",
            decode_result
        );
    }

    /// When all bytes of a multi-byte character are present, the concatenated bytes form
    /// valid UTF-8, so this test passes both before and after the fix. It serves as a
    /// correctness check that the lossy conversion doesn't corrupt complete characters.
    #[test]
    fn test_decode_complete_multibyte_utf8_produces_correct_char() {
        let dir = tempfile::tempdir().unwrap();
        let tokenizer = create_byte_token_tokenizer(dir.path());

        let result = tokenizer.decode(&[100, 101, 102], false);
        assert!(result.is_ok());
        assert_eq!(String::from(result.unwrap()), "你");
    }

    /// All 4 emoji bytes together form valid UTF-8, so this passes both before and after
    /// the fix. Validates that lossy conversion doesn't alter complete multi-byte sequences.
    #[test]
    fn test_decode_complete_4byte_emoji_from_byte_tokens() {
        let dir = tempfile::tempdir().unwrap();
        let tokenizer = create_byte_token_tokenizer(dir.path());

        let result = tokenizer.decode(&[200, 201, 202, 203], false);
        assert!(result.is_ok());
        assert_eq!(String::from(result.unwrap()), "😀");
    }

    /// Regression test: a vocabulary token whose raw bytes are EF BF BD (the valid
    /// UTF-8 encoding of U+FFFD) must decode as `Complete`, not `Partial`. Before the
    /// from_utf8 fast-path fix, from_utf8_lossy + the trailing-FFFD heuristic would
    /// misclassify this as Partial, causing the incremental decoder to suppress it.
    #[test]
    fn test_decode_legitimate_replacement_char_token_is_complete() {
        let dir = tempfile::tempdir().unwrap();
        let tokenizer = create_byte_token_tokenizer(dir.path());

        let result = tokenizer.decode(&[300], false);
        assert!(result.is_ok());
        let decode_result = result.unwrap();
        assert!(
            decode_result.is_complete(),
            "legitimate U+FFFD vocab token must be Complete, got: {:?}",
            decode_result
        );
        assert_eq!(decode_result.as_str(), "\u{FFFD}");
    }

    /// Without the fix, fails with "incomplete utf-8 byte sequence" from CoreBPE::decode().
    #[test]
    fn test_decode_partial_emoji_does_not_error() {
        let dir = tempfile::tempdir().unwrap();
        let tokenizer = create_byte_token_tokenizer(dir.path());

        let result = tokenizer.decode(&[200], false);
        assert!(result.is_ok());
        assert!(result.unwrap().is_partial());
    }

    /// Without the fix, fails with "incomplete utf-8 byte sequence" from CoreBPE::decode().
    #[test]
    fn test_decode_mixed_ascii_and_incomplete_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let tokenizer = create_byte_token_tokenizer(dir.path());

        let result = tokenizer.decode(&[5, 100], false);
        assert!(result.is_ok());
        let decode_result = result.unwrap();
        assert!(
            decode_result.is_partial(),
            "trailing incomplete byte should produce DecodeResult::Partial"
        );
        let text: String = decode_result.into();
        assert!(
            text.starts_with("hello"),
            "should start with 'hello', got: {:?}",
            text
        );
    }

    /// End-to-end incremental detokenization: DecodeStream buffers partial bytes,
    /// emits the complete character once all bytes arrive.
    /// Without the fix, fails with "incomplete utf-8 byte sequence" from CoreBPE::decode().
    #[test]
    fn test_decode_stream_incremental_multibyte_reassembly() {
        let dir = tempfile::tempdir().unwrap();
        let tokenizer = create_byte_token_tokenizer(dir.path());
        let tokenizer_arc: Arc<dyn crate::traits::Tokenizer> = Arc::new(tokenizer);

        let mut stream = DecodeStream::new(tokenizer_arc, &[5], false);

        let r1 = stream.step(100).unwrap();
        assert_eq!(r1, None, "first byte of 3-byte char should be buffered");

        let r2 = stream.step(101).unwrap();
        assert_eq!(r2, None, "second byte of 3-byte char should be buffered");

        let r3 = stream.step(102).unwrap();
        assert!(r3.is_some(), "third byte should complete the character");
        assert_eq!(r3.unwrap(), "你");
    }

    /// Without the fix, fails with "incomplete utf-8 byte sequence" from CoreBPE::decode().
    #[test]
    fn test_decode_stream_incremental_emoji_reassembly() {
        let dir = tempfile::tempdir().unwrap();
        let tokenizer = create_byte_token_tokenizer(dir.path());
        let tokenizer_arc: Arc<dyn crate::traits::Tokenizer> = Arc::new(tokenizer);

        let mut stream = DecodeStream::new(tokenizer_arc, &[5], false);

        let r1 = stream.step(200).unwrap();
        assert_eq!(r1, None, "byte 1/4 of emoji should be buffered");

        let r2 = stream.step(201).unwrap();
        assert_eq!(r2, None, "byte 2/4 of emoji should be buffered");

        let r3 = stream.step(202).unwrap();
        assert_eq!(r3, None, "byte 3/4 of emoji should be buffered");

        let r4 = stream.step(203).unwrap();
        assert!(r4.is_some(), "byte 4/4 should complete the emoji");
        assert_eq!(r4.unwrap(), "😀");
    }

    #[test]
    fn test_tiktoken_encode_batch() {
        let dir = tempfile::tempdir().unwrap();
        let file_path = create_test_tiktoken_file(dir.path());

        let special_tokens = FxHashMap::default();
        let pattern = r"[\w]+|[^\w\s]+|\s+";

        let tokenizer = TikTokenTokenizer::from_file(&file_path, pattern, special_tokens).unwrap();

        let inputs = &["hello", "world"];
        let encodings = tokenizer.encode_batch(inputs).unwrap();
        assert_eq!(encodings.len(), 2);

        for (encoding, input) in encodings.iter().zip(inputs.iter()) {
            let decoded: String = tokenizer
                .decode(encoding.token_ids(), false)
                .unwrap()
                .into();
            assert_eq!(decoded, *input);
        }
    }

    /// Helper: create a tiktoken file containing all 256 single-byte tokens (ranks 0..255).
    /// This gives a complete byte-level base vocabulary so any ASCII string can be encoded.
    fn create_byte_level_tiktoken_file(dir: &Path) -> String {
        let engine = base64::engine::general_purpose::STANDARD;
        let mut content = String::new();
        for byte_val in 0u16..256 {
            let encoded = engine.encode([byte_val as u8]);
            content.push_str(&format!("{encoded} {byte_val}\n"));
        }
        let file_path = dir.join("tiktoken.model");
        std::fs::write(&file_path, &content).unwrap();
        file_path.to_str().unwrap().to_string()
    }

    #[test]
    fn test_segment_encoding_preserves_special_vs_ordinary_boundary() {
        let dir = tempfile::tempdir().unwrap();
        let file_path = create_byte_level_tiktoken_file(dir.path());
        let marker = "<|open|>";
        let marker_id = 256;
        let mut special_tokens = FxHashMap::default();
        special_tokens.insert(marker.to_string(), marker_id);
        let tokenizer =
            TikTokenTokenizer::from_file(&file_path, r"(?s).+", special_tokens).unwrap();

        let structural = tokenizer
            .encode_segments(&[EncodeSegment::control(marker)])
            .unwrap();
        let user_text = tokenizer
            .encode_segments(&[EncodeSegment::ordinary(marker)])
            .unwrap();

        assert_eq!(structural.token_ids(), &[marker_id]);
        assert_ne!(user_text.token_ids(), &[marker_id]);
        let decoded: String = tokenizer
            .decode(user_text.token_ids(), false)
            .unwrap()
            .into();
        assert_eq!(decoded, marker);
    }

    /// Character lengths of [`for_each_reference_piece`]'s pieces, to compare with the
    /// Python reference.
    fn piece_chars(text: &str) -> Vec<usize> {
        let mut lengths = Vec::new();
        for_each_reference_piece(text, |piece| lengths.push(piece.chars().count()));
        lengths
    }

    #[test]
    fn test_reference_pieces_match_kimi_reference_split() {
        // Expected lengths come from the checkpoint's `_encode_text_piece` split, run in
        // Python on the same strings.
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
        // Python's isspace counts U+001C..U+001F as whitespace, so the separators start a
        // new run; with `char::is_whitespace` this is one 30,000-character run, cut at
        // 25,000.
        assert_eq!(
            piece_chars(&("a".repeat(20_000) + &"\u{1c}".repeat(10_000))),
            vec![30_000]
        );
        // Lengths are in characters, not bytes.
        assert_eq!(piece_chars(&"é".repeat(26_000)), vec![25_000, 1_000]);
        // Chunks of 400k characters, even without long runs.
        let chunked: String = "ab ".repeat(136_667).chars().take(410_000).collect();
        assert_eq!(piece_chars(&chunked), vec![400_000, 10_000]);
    }

    #[test]
    fn test_segment_encoding_cuts_long_runs_like_the_reference() {
        // Byte vocabulary plus one merge ("aa"), so a cut inside an "aa" pair changes ids.
        let dir = tempfile::tempdir().unwrap();
        let engine = base64::engine::general_purpose::STANDARD;
        let mut content = String::new();
        for byte_val in 0u16..256 {
            let encoded = engine.encode([byte_val as u8]);
            content.push_str(&format!("{encoded} {byte_val}\n"));
        }
        content.push_str(&format!("{} 256\n", engine.encode(b"aa")));
        let file_path = dir.path().join("tiktoken.model");
        std::fs::write(&file_path, &content).unwrap();
        let tokenizer = TikTokenTokenizer::from_file(
            file_path.to_str().unwrap(),
            r"(?s).+",
            FxHashMap::default(),
        )
        .unwrap();

        // One non-whitespace run of 25,001 characters: the reference encodes the first
        // 25,000 ("b" + 24,999 "a") and the last "a" separately.
        let text = "b".to_string() + &"a".repeat(25_000);
        let segmented = tokenizer
            .encode_segments(&[EncodeSegment::ordinary(&text)])
            .unwrap();
        let mut expected = tokenizer.bpe.encode_ordinary(&text[..25_000]);
        expected.extend(tokenizer.bpe.encode_ordinary(&text[25_000..]));
        assert_eq!(segmented.token_ids(), expected.as_slice());
        assert_ne!(
            segmented.token_ids(),
            tokenizer.bpe.encode_ordinary(&text).as_slice(),
            "the cut must change ids for this input, or the test proves nothing"
        );
    }

    fn has_nontrivial_self_overlap(token: &str) -> bool {
        let bytes = token.as_bytes();
        (1..bytes.len()).any(|overlap| bytes[bytes.len() - overlap..] == bytes[..overlap])
    }

    fn have_ambiguous_overlap(a: &str, b: &str) -> bool {
        let a = a.as_bytes();
        let b = b.as_bytes();

        if a.windows(b.len()).any(|window| window == b)
            || b.windows(a.len()).any(|window| window == a)
        {
            return true;
        }

        let max_overlap = a.len().min(b.len());
        (1..max_overlap).any(|overlap| {
            a[a.len() - overlap..] == b[..overlap] || b[b.len() - overlap..] == a[..overlap]
        })
    }

    fn assert_special_split_invariant(
        tokenizer: &TikTokenTokenizer,
        left: &str,
        special: &str,
        right: &str,
    ) {
        let whole = tokenizer
            .encode(&format!("{left}{special}{right}"))
            .unwrap()
            .token_ids()
            .to_vec();
        let mut split = tokenizer
            .encode(&format!("{left}{special}"))
            .unwrap()
            .token_ids()
            .to_vec();
        split.extend_from_slice(tokenizer.encode(right).unwrap().token_ids());
        assert_eq!(
            whole, split,
            "splitting after registered special token {special:?} must preserve tokenization"
        );
    }

    #[test]
    fn test_registered_special_tokens_are_cache_safe_boundaries() {
        let dir = tempfile::tempdir().unwrap();
        let file_path = create_byte_level_tiktoken_file(dir.path());
        create_test_config(dir.path(), "kimi");
        create_test_tokenizer_config(dir.path(), 256);

        let tokenizer = TikTokenTokenizer::from_file_auto(&file_path).unwrap();
        let specials = tokenizer.special_tokens();
        assert!(!specials.is_empty());

        for (index, special) in specials.iter().enumerate() {
            assert!(
                !has_nontrivial_self_overlap(special),
                "registered special token has an ambiguous self-overlap: {special:?}"
            );
            for other in &specials[index + 1..] {
                assert!(
                    !have_ambiguous_overlap(special, other),
                    "registered special tokens overlap ambiguously: {special:?} and {other:?}"
                );
            }

            for (left, right) in [
                ("ordinary prefix ", " ordinary suffix"),
                ("line before\n", "\tUnicode after: 北京 😀"),
                ("", " trailing text"),
            ] {
                assert_special_split_invariant(&tokenizer, left, special, right);
            }
        }

        let bos = specials
            .iter()
            .find(|token| token.as_str() == "[BOS]")
            .unwrap();
        let eos = specials
            .iter()
            .find(|token| token.as_str() == "[EOS]")
            .unwrap();
        assert_special_split_invariant(
            &tokenizer,
            "prefix ",
            bos,
            &format!("{eos}<|reserved_token_258|>Unicode 尾部"),
        );
    }

    /// Regression test for Kimi K2.5 tokenizer inflation.
    ///
    /// Python's tokenization_kimi.py names unnamed reserved tokens by absolute ID:
    ///   `<|reserved_token_{absolute_id}|>`
    ///
    /// The Rust code previously used relative offsets (0..255) as the naming index,
    /// so when a prompt contained `<|reserved_token_258|>` the Rust tokenizer did NOT
    /// recognize it as a special token. Each occurrence was encoded as multiple BPE
    /// tokens instead of 1, inflating an 8192-token prompt to 9038 tokens and causing
    /// TRT-LLM to reject the request.
    #[test]
    fn test_reserved_token_absolute_id_naming_kimi_k25_regression() {
        let dir = tempfile::tempdir().unwrap();
        let file_path = create_byte_level_tiktoken_file(dir.path());

        // config.json with kimi model type -> triggers KIMI_PATTERN
        create_test_config(dir.path(), "kimi");

        // tokenizer_config.json: BOS at 256, EOS at 257. Base vocab is IDs 0..255.
        create_test_tokenizer_config(dir.path(), 256);

        let tokenizer = TikTokenTokenizer::from_file_auto(&file_path).unwrap();

        // ID 256 = [BOS], ID 257 = [EOS].
        // ID 258 = first UNNAMED reserved token.
        //   With fix:   named <|reserved_token_258|>  (absolute ID)
        //   Before fix: named <|reserved_token_2|>    (relative offset)

        // Single unnamed reserved token should be recognized as 1 special token.
        let single = "<|reserved_token_258|>";
        let enc = tokenizer.encode(single).unwrap();
        assert_eq!(
            enc.token_ids().len(),
            1,
            "'{single}' should be 1 special token, got {} tokens: {:?}. \
             This means fallback naming still uses relative offsets instead of absolute IDs.",
            enc.token_ids().len(),
            enc.token_ids()
        );
        assert_eq!(enc.token_ids()[0], 258);

        // Multiple unnamed reserved tokens in sequence (mini version of the benchmark).
        // IDs 258..268 are all unnamed; with the fix they're <|reserved_token_258|>..267.
        let multi: String = (258u32..268)
            .map(|id| format!("<|reserved_token_{id}|>"))
            .collect();
        let enc_multi = tokenizer.encode(&multi).unwrap();
        assert_eq!(
            enc_multi.token_ids().len(),
            10,
            "10 reserved token strings should produce exactly 10 tokens, got {}: {:?}",
            enc_multi.token_ids().len(),
            enc_multi.token_ids()
        );
        let expected_ids: Vec<u32> = (258..268).collect();
        assert_eq!(enc_multi.token_ids(), &expected_ids);
    }

    /// Confirm that the old relative-offset naming would cause token inflation.
    /// Manually builds a tokenizer whose special-token map uses the WRONG names
    /// (relative offsets), then shows the same string encodes as many tokens.
    #[test]
    fn test_relative_offset_naming_causes_inflation() {
        let dir = tempfile::tempdir().unwrap();
        let file_path = create_byte_level_tiktoken_file(dir.path());

        let _encoder = parse_tiktoken_file(&file_path).unwrap();
        let num_base_tokens = 256usize;

        // Build special tokens with the OLD (buggy) relative-offset naming
        let mut bad_special_tokens: FxHashMap<String, u32> = FxHashMap::default();
        bad_special_tokens.insert("[BOS]".to_string(), 256);
        bad_special_tokens.insert("[EOS]".to_string(), 257);
        for i in 0..DEFAULT_NUM_RESERVED_SPECIAL_TOKENS {
            let id = num_base_tokens as u32 + i;
            if id != 256 && id != 257 {
                // OLD naming: relative offset i, not absolute id
                bad_special_tokens.insert(format!("<|reserved_token_{i}|>"), id);
            }
        }

        let bad_tokenizer =
            TikTokenTokenizer::from_file(&file_path, KIMI_PATTERN, bad_special_tokens).unwrap();

        // With the wrong naming, <|reserved_token_258|> is NOT recognized as special.
        // It gets split into byte-level BPE tokens -> many more than 1.
        let input = "<|reserved_token_258|>";
        let enc = bad_tokenizer.encode(input).unwrap();
        assert!(
            enc.token_ids().len() > 1,
            "With buggy relative-offset naming, '{}' should NOT be recognized as a \
             single special token. Got {} token(s): {:?}",
            input,
            enc.token_ids().len(),
            enc.token_ids()
        );

        // Show the inflation: 10 reserved tokens produce far more than 10 BPE tokens.
        let multi: String = (258u32..268)
            .map(|id| format!("<|reserved_token_{id}|>"))
            .collect();
        let enc_multi = bad_tokenizer.encode(&multi).unwrap();
        assert!(
            enc_multi.token_ids().len() > 10,
            "With buggy naming, 10 reserved token strings should inflate beyond 10 tokens. \
             Got {}",
            enc_multi.token_ids().len(),
        );
    }
}
