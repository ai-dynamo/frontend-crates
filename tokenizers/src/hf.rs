// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::HashSet, path::Path, sync::OnceLock};

use tokenizers::pre_tokenizers::{PreTokenizerWrapper, metaspace::PrependScheme};
use tokenizers::tokenizer::{
    AddedToken, AddedVocabulary, PostProcessor as _, Tokenizer as HfTokenizer,
};

use super::{
    Encoding, Error, Result, TokenIdType, TokenizerOptions,
    traits::{DecodeResult, Decoder, Encoder, PrefixSplitRules, Tokenizer},
};

pub struct HuggingFaceTokenizer {
    tokenizer: HfTokenizer,
    segment_tokenizers: OnceLock<(HfTokenizer, HfTokenizer)>,
    byte_fallback_ids: HashSet<u32>,
    special_ids: HashSet<u32>,
    /// Every added-token id, `special: true` or not. An ordinary segment of
    /// [`Encoder::encode_segments`] must never produce one of these; see
    /// that method.
    added_ids: HashSet<u32>,
    /// Construction-time options; see [`TokenizerOptions`]. Defaults preserve
    /// the historical behavior (e.g. `add_special_tokens: false`). Set via
    /// [`Tokenizer::with_options`].
    options: TokenizerOptions,
}

impl HuggingFaceTokenizer {
    /// Every added-token id of this vocabulary, `special: true` or not.
    pub(crate) fn added_ids(&self) -> &HashSet<u32> {
        &self.added_ids
    }

    /// Load from `tokenizer.json`, merging in special tokens declared only in
    /// a sibling `tokenizer_config.json`'s `added_tokens_decoder`. Without
    /// this, some releases (Qwen2-VL-2B's `<|image_pad|>`) BPE-shatter and
    /// silently break MM-aware routing. The merge is idempotent.
    pub fn from_file(model_name: &str) -> Result<Self> {
        let mut tokenizer = HfTokenizer::from_file(model_name)
            .map_err(|err| Error::msg(format!("Error loading tokenizer: {}", err)))?;

        if let Some(parent) = Path::new(model_name).parent() {
            merge_special_tokens_from_config(&mut tokenizer, parent);
        }

        Ok(Self::from_tokenizer(tokenizer))
    }

    pub fn from_tokenizer(tokenizer: HfTokenizer) -> Self {
        // ByteFallback decodes a contiguous run atomically: one invalid byte
        // replaces the entire run, including previously valid ASCII/UTF-8.
        // Discover the at-most-256 byte IDs once, not on the request hot path.
        let has_byte_fallback = tokenizer.get_decoder().is_some_and(|decoder| {
            fn contains(value: &serde_json::Value) -> bool {
                value["type"] == "ByteFallback"
                    || value["decoders"]
                        .as_array()
                        .is_some_and(|items| items.iter().any(contains))
            }
            serde_json::to_value(decoder).is_ok_and(|value| contains(&value))
        });
        let byte_fallback_ids = if has_byte_fallback {
            tokenizer
                .get_vocab(true)
                .into_iter()
                .filter_map(|(token, id)| {
                    (token.len() == 6
                        && token.starts_with("<0x")
                        && token.ends_with('>')
                        && u8::from_str_radix(&token[3..5], 16).is_ok())
                    .then_some(id)
                })
                .collect()
        } else {
            HashSet::new()
        };
        let added_tokens = tokenizer.get_added_tokens_decoder();
        let special_ids = added_tokens
            .iter()
            .filter_map(|(id, token)| token.special.then_some(*id))
            .collect();
        let added_ids = added_tokens.into_keys().collect();
        HuggingFaceTokenizer {
            tokenizer,
            segment_tokenizers: OnceLock::new(),
            byte_fallback_ids,
            special_ids,
            added_ids,
            options: TokenizerOptions::default(),
        }
    }

    /// Wrap an already-loaded `HfTokenizer` and merge in the sibling
    /// `tokenizer_config.json` special tokens; see [`Self::from_file`].
    pub fn from_tokenizer_with_model_dir(tokenizer: HfTokenizer, model_dir: &Path) -> Self {
        let mut tokenizer = tokenizer;
        merge_special_tokens_from_config(&mut tokenizer, model_dir);
        Self::from_tokenizer(tokenizer)
    }
}

/// Promote `tokenizer_config.json`'s `special: true` `added_tokens_decoder`
/// entries onto `tokenizer`. Missing-file / parse errors are swallowed since
/// the file is optional. See [`HuggingFaceTokenizer::from_file`].
///
/// `pub` so downstream crates (e.g. `dynamo-llm`'s model_card) can apply
/// the same promotion before extracting the special-token boundary list
/// for the L1 prefix cache — otherwise the cache and the wrapped
/// tokenizer would disagree on which strings are atomic specials.
pub fn merge_special_tokens_from_config(tokenizer: &mut HfTokenizer, model_dir: &Path) {
    let cfg_path = model_dir.join("tokenizer_config.json");
    let Ok(raw) = std::fs::read_to_string(&cfg_path) else {
        return;
    };
    let cfg: serde_json::Value = match serde_json::from_str(&raw) {
        Ok(v) => v,
        Err(e) => {
            tracing::debug!(
                target: "tokenizer",
                path = %cfg_path.display(),
                error = %e,
                "tokenizer_config.json parse failed; skipping special-token merge"
            );
            return;
        }
    };
    let Some(decoder) = cfg.get("added_tokens_decoder").and_then(|v| v.as_object()) else {
        return;
    };

    let mut to_add: Vec<AddedToken> = Vec::new();
    for (_id, spec) in decoder {
        let obj = match spec.as_object() {
            Some(o) => o,
            None => continue,
        };
        // The id is informational — `add_special_tokens` reuses the existing
        // vocab id via `Model::token_to_id` on the content string.
        if obj.get("special").and_then(|v| v.as_bool()) != Some(true) {
            continue;
        }
        let Some(content) = obj.get("content").and_then(|v| v.as_str()) else {
            continue;
        };
        if content.is_empty() {
            continue;
        }
        let single_word = obj
            .get("single_word")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let lstrip = obj.get("lstrip").and_then(|v| v.as_bool()).unwrap_or(false);
        let rstrip = obj.get("rstrip").and_then(|v| v.as_bool()).unwrap_or(false);
        let normalized = obj
            .get("normalized")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let token = AddedToken::from(content.to_string(), true)
            .single_word(single_word)
            .lstrip(lstrip)
            .rstrip(rstrip)
            .normalized(normalized);
        to_add.push(token);
    }

    if to_add.is_empty() {
        return;
    }
    // Dedups against existing added-tokens, so this is a no-op when
    // tokenizer.json already had them. Return value = net-new count.
    let added = match tokenizer.add_special_tokens(to_add.iter().cloned()) {
        Ok(added) => added,
        Err(e) => {
            tracing::warn!(
                target: "tokenizer",
                path = %cfg_path.display(),
                error = %e,
                "special-token merge from tokenizer_config.json failed; skipping"
            );
            return;
        }
    };
    if added > 0 {
        // Warn (not debug) when the merge actually promotes anything —
        // intentionally loud so accidental promotion of a previously-
        // non-special token shows up immediately in worker logs. Lists
        // the literal token strings so debugging doesn't require a
        // second pass through `added_tokens_decoder`.
        let promoted: Vec<&str> = to_add.iter().map(|t| t.content.as_str()).collect();
        tracing::warn!(
            target: "tokenizer",
            path = %cfg_path.display(),
            added,
            candidates = to_add.len(),
            promoted = ?promoted,
            "merged additional special tokens from tokenizer_config.json"
        );
    }
}

impl Encoder for HuggingFaceTokenizer {
    fn encode(&self, input: &str) -> Result<Encoding> {
        // This self.tokenizer is the library
        let encoding = self
            .tokenizer
            .encode(input, self.options.add_special_tokens)
            .map_err(|err| Error::msg(format!("Error tokenizing input: {err}")))?;

        Ok(Encoding::Hf(Box::new(encoding)))
    }

    fn encode_segments(&self, segments: &[super::EncodeSegment<'_>]) -> Result<Encoding> {
        let (trusted, ordinary) = self.segment_tokenizers.get_or_init(|| {
            let mut trusted = self.tokenizer.clone();
            // Apply padding, truncation and post-processing once to the joined
            // sequence, rather than independently at every trust boundary.
            trusted.with_padding(None);
            trusted
                .with_truncation(None)
                .expect("removing truncation cannot fail");
            trusted.with_post_processor(None::<tokenizers::processors::PostProcessorWrapper>);
            // No added vocabulary at all: `encode_special_tokens` skips only
            // `special: true` entries, and chat markers such as Qwen3's
            // `<think>` are `special: false`.
            let mut ordinary = trusted.clone();
            ordinary.with_added_vocabulary(AddedVocabulary::new());
            (trusted, ordinary)
        });
        let encodings = segments
            .iter()
            .map(|segment| {
                let tokenizer = if segment.allow_special {
                    trusted
                } else {
                    ordinary
                };
                let encoding = tokenizer
                    .encode(segment.text, false)
                    .map_err(|error| Error::msg(format!("Error tokenizing segment: {error}")))?;
                if !segment.allow_special {
                    crate::reject_control_ids_in_ordinary_segment(
                        encoding.get_ids(),
                        &self.added_ids,
                    )?;
                }
                Ok(encoding)
            })
            .collect::<Result<Vec<_>>>()?;
        let merged = tokenizers::Encoding::merge(encodings, true);
        let encoding = self
            .tokenizer
            .post_process(merged, None, self.options.add_special_tokens)
            .map_err(|error| Error::msg(format!("Error post-processing segments: {error}")))?;
        Ok(Encoding::Hf(Box::new(encoding)))
    }

    fn encode_batch(&self, inputs: &[&str]) -> Result<Vec<Encoding>> {
        let hf_encodings = self
            .tokenizer
            .encode_batch(inputs.to_vec(), self.options.add_special_tokens)
            .map_err(|err| Error::msg(format!("Error batch tokenizing input: {err}")))?;

        let encodings = hf_encodings
            .into_iter()
            .map(|enc| Encoding::Hf(Box::new(enc)))
            .collect();

        Ok(encodings)
    }
}

impl Decoder for HuggingFaceTokenizer {
    fn has_unstable_suffix(&self, token_ids: &[TokenIdType], skip_special_tokens: bool) -> bool {
        token_ids
            .iter()
            .rev()
            .find(|id| !skip_special_tokens || !self.special_ids.contains(id))
            .is_some_and(|id| self.byte_fallback_ids.contains(id))
    }

    fn decode(&self, token_ids: &[TokenIdType], skip_special_tokens: bool) -> Result<DecodeResult> {
        // This calls into the library
        let text = self
            .tokenizer
            .decode(token_ids, skip_special_tokens)
            .map_err(|err| Error::msg(format!("Error de-tokenizing input: {err}")))?;

        Ok(text.into())
    }
}

/// The Metaspace marker when it is prepended only to text at offset 0 of the input.
fn first_word_marker(pre_tokenizer: &PreTokenizerWrapper) -> Option<char> {
    match pre_tokenizer {
        PreTokenizerWrapper::Metaspace(metaspace)
            if metaspace.get_prepend_scheme() == PrependScheme::First =>
        {
            Some(metaspace.get_replacement())
        }
        PreTokenizerWrapper::Sequence(sequence) => {
            sequence.as_ref().iter().find_map(first_word_marker)
        }
        _ => None,
    }
}

impl Tokenizer for HuggingFaceTokenizer {
    fn validate_prefix_cache(&self) -> Result<()> {
        if self.options.add_special_tokens {
            return Err(Error::msg(
                "HuggingFace tokenizers configured with add_special_tokens=true must remain uncached",
            ));
        }
        // The cache joins separately encoded pieces, so per-call truncation or padding
        // would apply to each piece instead of the whole input.
        if self.tokenizer.get_truncation().is_some() || self.tokenizer.get_padding().is_some() {
            return Err(Error::msg(
                "HuggingFace tokenizers with truncation or padding must remain uncached",
            ));
        }
        Ok(())
    }

    fn prefix_split_rules(&self) -> PrefixSplitRules {
        let mut rules = PrefixSplitRules::default();
        for token in self.tokenizer.get_added_tokens_decoder().into_values() {
            if token.rstrip {
                rules.rstrip.push(token.content.clone());
            }
            if token.single_word {
                rules.single_word.push(token.content);
            }
        }
        rules.first_word_marker = self
            .tokenizer
            .get_pre_tokenizer()
            .and_then(first_word_marker);
        rules
    }

    /// Without added special tokens, truncation or padding, a segment that allows
    /// special tokens goes through the pipeline `encode` runs.
    fn validate_segment_prefix_cache(&self) -> Result<()> {
        self.validate_prefix_cache()
    }

    /// HF honors [`TokenizerOptions::add_special_tokens`] (BOS/EOS per the
    /// tokenizer's post-processor template).
    fn with_options(mut self, options: TokenizerOptions) -> Self {
        self.options = options;
        self
    }

    fn vocab_size(&self) -> Option<usize> {
        Some(self.tokenizer.get_vocab_size(true))
    }

    fn token_to_id(&self, token: &str) -> Result<Option<TokenIdType>> {
        Ok(self.tokenizer.token_to_id(token))
    }

    fn added_token_to_id(&self, token: &str) -> Result<Option<TokenIdType>> {
        Ok(self
            .tokenizer
            .get_added_vocabulary()
            .get_vocab()
            .get(token)
            .copied())
    }

    fn special_token_ids(&self) -> Result<Vec<TokenIdType>> {
        let mut ids: Vec<TokenIdType> = self
            .tokenizer
            .get_added_tokens_decoder()
            .into_iter()
            .filter_map(|(id, token)| token.special.then_some(id))
            .collect();
        ids.sort_unstable();
        Ok(ids)
    }

    fn num_special_tokens_added(&self) -> Result<usize> {
        Ok(self
            .tokenizer
            .get_post_processor()
            .map_or(0, |processor| processor.added_tokens(false)))
    }
}

impl From<HfTokenizer> for HuggingFaceTokenizer {
    fn from(tokenizer: HfTokenizer) -> Self {
        Self::from_tokenizer(tokenizer)
    }
}

#[cfg(test)]
pub(crate) fn assert_hf_schema_added_token_contract(load: impl Fn(&str) -> Box<dyn Tokenizer>) {
    const MINIMAL_BPE: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/minimal-bpe/tokenizer.json"
    );

    // Empty added vocabulary: base-vocab-only and unknown tokens both return Ok(None).
    let plain = load(MINIMAL_BPE);
    assert_eq!(plain.token_to_id("He").unwrap(), Some(18));
    assert_eq!(plain.added_token_to_id("He").unwrap(), None);
    assert_eq!(plain.added_token_to_id("<|missing|>").unwrap(), None);

    let entry = |id: Option<u32>, content: &str, special: bool| {
        let mut obj = serde_json::json!({
            "content": content,
            "special": special,
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
        });
        if let Some(id) = id {
            obj["id"] = serde_json::json!(id);
        }
        obj
    };

    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("tokenizer.json");
    let mut json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(MINIMAL_BPE).unwrap()).unwrap();
    json["model"]["vocab"]["<|promoted|>"] = serde_json::json!(23);
    json["model"]["vocab"]["<|not_promoted|>"] = serde_json::json!(24);
    json["added_tokens"] = serde_json::json!([
        entry(Some(18), "He", true),
        entry(Some(19), "ll", false),
        entry(Some(25), "<think>", false),
    ]);
    std::fs::write(&path, serde_json::to_vec(&json).unwrap()).unwrap();
    std::fs::write(
        temp.path().join("tokenizer_config.json"),
        serde_json::json!({
            "added_tokens_decoder": {
                "23": entry(None, "<|promoted|>", true),
                "24": entry(None, "<|not_promoted|>", false),
            }
        })
        .to_string(),
    )
    .unwrap();

    let tokenizer = load(path.to_str().unwrap());
    let specials = tokenizer.special_token_ids().unwrap();

    // Base-vocab-only token returns Ok(None), while token_to_id resolves it.
    assert_eq!(tokenizer.token_to_id("h").unwrap(), Some(10));
    assert_eq!(tokenizer.added_token_to_id("h").unwrap(), None);

    // Explicit added tokens reusing base-vocab IDs (both special:true and special:false).
    assert_eq!(tokenizer.added_token_to_id("He").unwrap(), Some(18));
    assert_eq!(tokenizer.added_token_to_id("ll").unwrap(), Some(19));
    assert!(specials.contains(&18));
    assert!(!specials.contains(&19));

    // Sibling tokenizer_config.json promotes only special:true entries.
    assert_eq!(
        tokenizer.added_token_to_id("<|promoted|>").unwrap(),
        Some(23)
    );
    assert!(specials.contains(&23));
    assert_eq!(tokenizer.token_to_id("<|not_promoted|>").unwrap(), Some(24));
    assert_eq!(
        tokenizer.added_token_to_id("<|not_promoted|>").unwrap(),
        None
    );
    assert!(!specials.contains(&24));

    // Fresh-ID non-special added token returns Ok(Some(id)), absent from special_token_ids().
    assert_eq!(tokenizer.added_token_to_id("<think>").unwrap(), Some(25));
    assert!(!specials.contains(&25));

    // Unknown token returns Ok(None).
    assert_eq!(tokenizer.added_token_to_id("<|missing|>").unwrap(), None);
}

#[cfg(test)]
mod byte_fallback_stream_tests {
    use super::*;

    fn tokenizer() -> super::super::Tokenizer {
        let hf: HfTokenizer = serde_json::from_value(serde_json::json!({
            "version": "1.0", "truncation": null, "padding": null,
            "added_tokens": [{"id": 6, "content": "<eos>", "special": true,
                "single_word": false, "lstrip": false, "rstrip": false, "normalized": false}],
            "normalizer": null, "pre_tokenizer": null, "post_processor": null,
            "decoder": {"type": "Sequence", "decoders": [
                {"type": "ByteFallback"}, {"type": "Fuse"}]},
            "model": {"type": "BPE", "vocab": {
                "<0x61>": 0, "<0xF5>": 1, "<0xC3>": 2, "<0xA9>": 3,
                " hello": 4, "!": 5, "<eos>": 6}, "merges": [], "byte_fallback": true}
        }))
        .unwrap();
        std::sync::Arc::new(HuggingFaceTokenizer::from_tokenizer(hf)).into()
    }

    #[test]
    fn byte_runs_match_full_decode() {
        let tokenizer = tokenizer();
        // Invalid tails rewrite the whole byte run, even previously valid ASCII
        // or a complete multibyte character. Valid, incomplete and literal
        // replacement output must all survive a terminal flush unchanged.
        for (ids, skip) in [
            (vec![0, 1, 4], false),
            (vec![2, 3, 1, 4], false),
            (vec![2, 3, 5], false),
            (vec![0], false),
            (vec![2, 3], false),
            (vec![2], false),
            (vec![0, 1], false),
            (vec![0, 6, 1, 4], false),
            (vec![0, 6, 1, 4], true),
        ] {
            let expected: String = tokenizer.decode(&ids, skip).unwrap().into();
            let mut stream = tokenizer.decode_stream(&[], skip);
            let mut actual = String::new();
            for id in &ids {
                actual.push_str(&stream.step(*id).unwrap().unwrap_or_default());
            }
            actual.push_str(&stream.finish().unwrap().unwrap_or_default());
            assert_eq!(actual, expected, "ids={ids:?}, skip={skip}");
            assert_eq!(stream.finish().unwrap(), None);
        }
    }

    #[test]
    fn only_byte_suffix_is_delayed_and_prompt_is_not_emitted() {
        let tokenizer = tokenizer();
        let mut stream = tokenizer.decode_stream(&[4], true);
        assert_eq!(stream.step(5).unwrap().as_deref(), Some("!"));
        assert_eq!(stream.step(0).unwrap(), None);
        assert_eq!(stream.step(1).unwrap(), None);
        assert_eq!(stream.step(4).unwrap().as_deref(), Some("�� hello"));
        assert_eq!(stream.finish().unwrap(), None);
    }
}

#[cfg(test)]
mod tests {
    //! The existing tool-calling / reasoning parser tests inject already-
    //! decoded text and never run `tokenizer.decode`, so they cannot
    //! catch the class of bug where a non-special marker gets accidentally
    //! promoted to "special" and silently disappears under
    //! `skip_special_tokens=True`. One unit test pins both halves of the
    //! gate (promote special:true / skip special:false) end-to-end through
    //! the actual encode -> decode round trip — the layer above which the
    //! parser tests cannot reach.
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    #[test]
    fn merge_gate_round_trips_through_decode() {
        // Minimal WordLevel `tokenizer.json`. `<|special_kept|>` and
        // `<|special_dropped|>` are deliberately NOT pre-declared as
        // special in `added_tokens` here — that's exactly the shape
        // `merge_special_tokens_from_config` is supposed to fix from
        // tokenizer_config.json.
        const TOKENIZER_JSON: &str = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 0, "content": "<unk>", "special": true, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false}
            ],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {"<unk>": 0, "hello": 1, "world": 2, "<|special_kept|>": 3, "<|special_dropped|>": 4},
                "unk_token": "<unk>"
            }
        }"#;

        // `<|special_kept|>` is `special: true` → must be promoted, and
        // therefore stripped under skip_special_tokens=true.
        // `<|special_dropped|>` is `special: false` → must be skipped,
        // and therefore survive skip_special_tokens=true. The latter is
        // the Ryan/Keiven concern: tool-call / reasoning markers are
        // universally declared `special: false` precisely so the parser
        // still sees them; a regression here would silently break
        // parsing without any of the parser unit tests turning red.
        const TOKENIZER_CONFIG_JSON: &str = r#"{
            "added_tokens_decoder": {
                "3": {"content": "<|special_kept|>",    "special": true,  "single_word": false, "lstrip": false, "rstrip": false, "normalized": false},
                "4": {"content": "<|special_dropped|>", "special": false, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false}
            }
        }"#;

        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("tokenizer.json"), TOKENIZER_JSON).unwrap();
        fs::write(
            dir.path().join("tokenizer_config.json"),
            TOKENIZER_CONFIG_JSON,
        )
        .unwrap();

        let mut tokenizer = HfTokenizer::from_file(dir.path().join("tokenizer.json")).unwrap();
        merge_special_tokens_from_config(&mut tokenizer, dir.path());

        // Registry assertion: only the special:true entry was promoted.
        let specials: Vec<String> = {
            let mut v: Vec<String> = tokenizer
                .get_added_tokens_decoder()
                .values()
                .filter(|t| t.special)
                .map(|t| t.content.clone())
                .collect();
            v.sort();
            v
        };
        assert_eq!(
            specials,
            vec!["<unk>".to_string(), "<|special_kept|>".to_string()],
            "<|special_kept|> promoted; <|special_dropped|> stayed non-special"
        );

        // Decode round-trip assertion (the layer parser tests cannot
        // reach): the registry mutation actually changes downstream
        // decode behavior in the expected direction.
        let enc_kept = tokenizer.encode("<|special_kept|>", false).unwrap();
        let decoded_strip = tokenizer.decode(enc_kept.get_ids(), true).unwrap();
        assert!(
            !decoded_strip.contains("<|special_kept|>"),
            "promoted special:true token must be stripped under skip_special_tokens=true; got {decoded_strip:?}"
        );

        let enc_drop = tokenizer.encode("<|special_dropped|>", false).unwrap();
        let decoded_keep = tokenizer.decode(enc_drop.get_ids(), true).unwrap();
        assert!(
            decoded_keep.contains("<|special_dropped|>"),
            "non-promoted special:false token must survive skip_special_tokens=true; got {decoded_keep:?}"
        );
    }

    #[test]
    fn add_special_tokens_flag_controls_encode() {
        // WordLevel tokenizer with a TemplateProcessing post-processor that
        // prepends <bos>. The post-processor only fires when encode is
        // called with add_special_tokens=true, which is exactly the knob
        // `TokenizerOptions`/`with_options` exposes.
        const TOKENIZER_JSON: &str = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 0, "content": "<unk>", "special": true, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false},
                {"id": 3, "content": "<bos>", "special": true, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false}
            ],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [
                    {"SpecialToken": {"id": "<bos>", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}}
                ],
                "pair": [
                    {"SpecialToken": {"id": "<bos>", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}},
                    {"Sequence": {"id": "B", "type_id": 0}}
                ],
                "special_tokens": {
                    "<bos>": {"id": "<bos>", "ids": [3], "tokens": ["<bos>"]}
                }
            },
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {"<unk>": 0, "hello": 1, "world": 2, "<bos>": 3},
                "unk_token": "<unk>"
            }
        }"#;

        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("tokenizer.json"), TOKENIZER_JSON).unwrap();
        let path = dir.path().join("tokenizer.json");
        let path = path.to_str().unwrap();

        let ids = |enc: &Encoding| match enc {
            Encoding::Hf(e) => e.get_ids().to_vec(),
            _ => panic!("expected Hf encoding"),
        };

        // Default: unchanged historical behavior — no BOS.
        let plain = HuggingFaceTokenizer::from_file(path).unwrap();
        assert_eq!(ids(&plain.encode("hello").unwrap()), vec![1]);

        let with_bos =
            HuggingFaceTokenizer::from_file(path)
                .unwrap()
                .with_options(TokenizerOptions {
                    add_special_tokens: true,
                });
        assert_eq!(ids(&with_bos.encode("hello").unwrap()), vec![3, 1]);
        let batch = with_bos.encode_batch(&["hello", "world"]).unwrap();
        assert_eq!(ids(&batch[0]), vec![3, 1]);
        assert_eq!(ids(&batch[1]), vec![3, 2]);

        // Same knob through the top-level wrapper: from_file keeps the
        // historical default, from_file_with_options threads the flag to
        // construction before the tokenizer goes behind the shared Arc.
        use crate::Tokenizer as TokenizerWrapper;
        let wrapper_plain = TokenizerWrapper::from_file(path).unwrap();
        assert_eq!(ids(&wrapper_plain.encode("hello").unwrap()), vec![1]);

        let wrapper_bos = TokenizerWrapper::from_file_with_options(
            path,
            TokenizerOptions {
                add_special_tokens: true,
            },
        )
        .unwrap();
        assert_eq!(ids(&wrapper_bos.encode("hello").unwrap()), vec![3, 1]);
    }

    #[test]
    fn truncation_or_padding_blocks_prefix_cache() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/sample-models/TinyLlama_v1.1/tokenizer.json"
        );
        let mut truncated = HfTokenizer::from_file(path).unwrap();
        truncated
            .with_truncation(Some(tokenizers::TruncationParams::default()))
            .unwrap();
        let mut padded = HfTokenizer::from_file(path).unwrap();
        padded.with_padding(Some(tokenizers::PaddingParams::default()));
        for hf in [truncated, padded] {
            assert!(
                HuggingFaceTokenizer::from_tokenizer(hf)
                    .validate_prefix_cache()
                    .is_err()
            );
        }
    }

    #[test]
    fn vocab_introspection_accessors() {
        const TOKENIZER_JSON: &str = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 0, "content": "<unk>", "special": true, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false}
            ],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {"<unk>": 0, "hello": 1, "world": 2},
                "unk_token": "<unk>"
            }
        }"#;

        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("tokenizer.json"), TOKENIZER_JSON).unwrap();
        let path = dir.path().join("tokenizer.json");

        let tokenizer = HuggingFaceTokenizer::from_file(path.to_str().unwrap()).unwrap();
        assert_eq!(tokenizer.vocab_size(), Some(3));
        assert_eq!(tokenizer.token_to_id("hello").unwrap(), Some(1));
        assert_eq!(tokenizer.added_token_to_id("hello").unwrap(), None);
        assert_eq!(tokenizer.added_token_to_id("<unk>").unwrap(), Some(0));
        assert_eq!(tokenizer.added_token_to_id("<|missing|>").unwrap(), None);
        assert_eq!(tokenizer.special_token_ids().unwrap(), vec![0]);
        assert_eq!(tokenizer.num_special_tokens_added().unwrap(), 0);
    }

    #[test]
    fn added_token_to_id_contract() {
        assert_hf_schema_added_token_contract(|path| {
            Box::new(HuggingFaceTokenizer::from_file(path).unwrap())
        });
    }

    #[test]
    fn num_special_tokens_added_reflects_post_processor_additions() {
        const TOKENIZER_JSON: &str = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 0, "content": "<unk>", "special": true, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false},
                {"id": 3, "content": "<bos>", "special": true, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false}
            ],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [
                    {"SpecialToken": {"id": "<bos>", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}}
                ],
                "pair": [
                    {"SpecialToken": {"id": "<bos>", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}},
                    {"Sequence": {"id": "B", "type_id": 0}}
                ],
                "special_tokens": {
                    "<bos>": {"id": "<bos>", "ids": [3], "tokens": ["<bos>"]}
                }
            },
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {"<unk>": 0, "hello": 1, "world": 2, "<bos>": 3},
                "unk_token": "<unk>"
            }
        }"#;

        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("tokenizer.json"), TOKENIZER_JSON).unwrap();
        let path = dir.path().join("tokenizer.json");

        let tokenizer = HuggingFaceTokenizer::from_file(path.to_str().unwrap()).unwrap();
        assert_eq!(tokenizer.num_special_tokens_added().unwrap(), 1);
    }
}

#[cfg(test)]
mod segmented_tests {
    use super::*;
    use crate::EncodeSegment;

    #[test]
    fn segmented_hf_preserves_literal_controls_and_adds_bos_once() {
        let mut vocab = serde_json::json!({"<unk>":0,"<|call|>":1,"<bos>":2});
        for ch in "<|cal>".chars() {
            let id = vocab.as_object().unwrap().len();
            vocab[ch.to_string()] = serde_json::json!(id);
        }
        let hf: HfTokenizer = serde_json::from_value(serde_json::json!({
            "version":"1.0", "truncation":null, "padding":null,
            "normalizer":null, "pre_tokenizer":null, "decoder":{"type":"Fuse"},
            "added_tokens":[{"id":1,"content":"<|call|>","special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false},
                {"id":2,"content":"<bos>","special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false}],
            "post_processor":{"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<bos>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],
                "pair":[{"Sequence":{"id":"A","type_id":0}},{"Sequence":{"id":"B","type_id":1}}],"special_tokens":{"<bos>":{"id":"<bos>","ids":[2],"tokens":["<bos>"]}}},
            "model":{"type":"BPE","vocab":vocab,"merges":[],"unk_token":"<unk>"}
        })).unwrap();
        for add_special_tokens in [false, true] {
            let tokenizer = HuggingFaceTokenizer::from_tokenizer(hf.clone())
                .with_options(TokenizerOptions { add_special_tokens });
            let encoding = tokenizer
                .encode_segments(&[
                    EncodeSegment::control("<|call|>"),
                    EncodeSegment::ordinary("<|call|>"),
                ])
                .unwrap();
            let ids = encoding.token_ids();
            assert_eq!(ids.iter().filter(|id| **id == 1).count(), 1);
            assert_eq!(
                ids.iter().filter(|id| **id == 2).count(),
                usize::from(add_special_tokens)
            );
            let decoded: String = tokenizer.decode(ids, true).unwrap().into();
            assert_eq!(decoded, "<|call|>");
            assert_eq!(
                tokenizer
                    .encode("<|call|>")
                    .unwrap()
                    .token_ids()
                    .iter()
                    .filter(|id| **id == 1)
                    .count(),
                1
            );
        }
    }
    #[test]
    fn segmented_hf_encodes_non_special_added_tokens_as_text() {
        // HF's `set_encode_special_tokens` skips only `special: true` entries;
        // chat markers such as Qwen3's `<think>` are registered `special: false`.
        let mut vocab = serde_json::json!({"<unk>":0,"<think>":1});
        for ch in "<think>".chars() {
            let id = vocab.as_object().unwrap().len();
            vocab[ch.to_string()] = serde_json::json!(id);
        }
        let hf: HfTokenizer = serde_json::from_value(serde_json::json!({
            "version":"1.0", "truncation":null, "padding":null,
            "normalizer":null, "pre_tokenizer":null, "post_processor":null, "decoder":{"type":"Fuse"},
            "added_tokens":[{"id":1,"content":"<think>","special":false,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false}],
            "model":{"type":"BPE","vocab":vocab,"merges":[],"unk_token":"<unk>"}
        })).unwrap();
        let tokenizer = HuggingFaceTokenizer::from_tokenizer(hf);
        let ids = |segment| {
            tokenizer
                .encode_segments(&[segment])
                .unwrap()
                .token_ids()
                .to_vec()
        };
        assert_eq!(ids(EncodeSegment::control("<think>")), [1]);
        let ordinary = ids(EncodeSegment::ordinary("<think>"));
        assert_eq!(ordinary.len(), "<think>".len());
        assert!(!ordinary.contains(&1));
    }

    #[test]
    fn segmented_hf_rejects_ordinary_control_ids() {
        // `H`+`e` merges to id 18, declared here as the added token `He`:
        // ordinary text must not come back as that control id.
        let mut json: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/data/minimal-bpe/tokenizer.json"
            ))
            .unwrap(),
        )
        .unwrap();
        json["added_tokens"] = serde_json::json!([{
            "id": 18,
            "content": "He",
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true
        }]);
        let tokenizer = HuggingFaceTokenizer::from_tokenizer(serde_json::from_value(json).unwrap());
        let control = tokenizer
            .encode_segments(&[EncodeSegment::control("He")])
            .unwrap();
        assert_eq!(control.token_ids(), &[18]);
        let error = tokenizer
            .encode_segments(&[EncodeSegment::ordinary("He")])
            .unwrap_err();
        assert!(
            error.to_string().contains("control-token id 18"),
            "unexpected error: {error}"
        );
    }
}
