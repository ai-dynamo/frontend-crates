// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Baseten Tokenizer backend for high-performance BPE encoding and decoding.
//!
//! Some Kimi repositories ship tiktoken assets without a directly loadable
//! `tokenizer.json`. Baseten publishes compatible tokenizer artifacts,
//! including [`baseten/kimi-k3-tokenizer`](https://huggingface.co/baseten/kimi-k3-tokenizer).

use std::{collections::HashSet, path::Path};

use super::{
    EncodeSegment, Encoding, Error, Result, TokenIdType, TokenizerOptions,
    traits::{DecodeResult, Decoder, Encoder, Tokenizer},
};

/// Tokenizer backed by the `basetenkenizer` crate.
pub struct BasetenTokenizer {
    tokenizer: basetenkenizer::Tokenizer,
    options: TokenizerOptions,
    /// Every added-token id, `special: true` or not; see
    /// [`crate::reject_control_ids_in_ordinary_segment`].
    added_ids: HashSet<u32>,
    special_tokens: Vec<String>,
    token_id_bound: Option<usize>,
}

impl BasetenTokenizer {
    /// Load a tokenizer from a Hugging Face `tokenizer.json` file.
    pub fn from_file(path: &str) -> Result<Self> {
        let path = Path::new(path);
        let raw = std::fs::read_to_string(path)
            .map_err(|e| Error::msg(format!("Error reading Baseten tokenizer: {e}")))?;
        let mut json: serde_json::Value = serde_json::from_str(&raw)
            .map_err(|e| Error::msg(format!("Error parsing Baseten tokenizer: {e}")))?;
        if let Some(parent) = path.parent() {
            crate::merge_special_tokens_from_config(&mut json, parent);
        }
        let token_id_bound = declared_token_id_bound(&json);
        let tokenizer = basetenkenizer::Tokenizer::from_json(json)
            .map_err(|e| Error::msg(format!("Error loading Baseten tokenizer: {e}")))?;
        let added_ids = tokenizer
            .added_tokens()
            .into_iter()
            .flat_map(|added| added.iter().map(|info| info.id))
            .collect();
        let mut special_tokens: Vec<String> = tokenizer
            .added_tokens()
            .into_iter()
            .flat_map(|added| added.iter())
            .filter(|info| info.special)
            .map(|info| info.content.to_string())
            .collect();
        special_tokens.sort();
        special_tokens.dedup();
        Ok(Self {
            tokenizer,
            options: TokenizerOptions::default(),
            added_ids,
            special_tokens,
            token_id_bound,
        })
    }

    /// The contents of the added tokens marked `special`, sorted: the strings a prefix cache
    /// must treat as atomic. See [`CachedTokenizer`](crate::CachedTokenizer).
    pub fn special_tokens(&self) -> &[String] {
        &self.special_tokens
    }

    /// One more than the largest token id `tokenizer.json` declares, added tokens included.
    /// Ids can have gaps, so [`Tokenizer::vocab_size`] is not this bound.
    pub fn token_id_bound(&self) -> Option<usize> {
        self.token_id_bound
    }
}

/// One more than the largest id a parsed `tokenizer.json` declares, added tokens included.
/// A model vocabulary is a `token -> id` object, or for Unigram a list indexed by id.
fn declared_token_id_bound(json: &serde_json::Value) -> Option<usize> {
    let model = match json.get("model").and_then(|model| model.get("vocab")) {
        Some(serde_json::Value::Object(vocab)) => vocab
            .values()
            .filter_map(serde_json::Value::as_u64)
            .max()
            .map(|id| id + 1),
        Some(serde_json::Value::Array(pieces)) if !pieces.is_empty() => Some(pieces.len() as u64),
        _ => None,
    };
    let added = json
        .get("added_tokens")
        .and_then(serde_json::Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|token| token.get("id").and_then(serde_json::Value::as_u64))
        .max()
        .map(|id| id + 1);
    model
        .into_iter()
        .chain(added)
        .max()
        .map(|bound| bound as usize)
}

impl Encoder for BasetenTokenizer {
    fn encode(&self, input: &str) -> Result<Encoding> {
        let ids = self
            .tokenizer
            .encode_with_special_tokens(input, self.options.add_special_tokens)
            .map_err(|e| Error::msg(format!("Baseten tokenizer encode error: {e}")))?;
        Ok(Encoding::Sp(ids))
    }

    #[cfg(feature = "parallel")]
    fn encode_batch(&self, inputs: &[&str]) -> Result<Vec<Encoding>> {
        self.tokenizer
            .encode_batch(inputs, self.options.add_special_tokens)
            .map(|ids| ids.into_iter().map(Encoding::Sp).collect())
            .map_err(|e| Error::msg(format!("Baseten tokenizer batch encode error: {e}")))
    }

    fn encode_segments(&self, segments: &[EncodeSegment<'_>]) -> Result<Encoding> {
        // Each segment is encoded once, without post-processing, which then
        // runs on the joined ids as it does for a single segmented encode.
        let mut ids = Vec::new();
        for segment in segments {
            let start = ids.len();
            ids.extend(
                self.tokenizer
                    .encode_segments_tiktoken_safe([(segment.text, segment.allow_special)], false)
                    .map_err(|e| {
                        Error::msg(format!("Baseten tokenizer segment encode error: {e}"))
                    })?,
            );
            if !segment.allow_special {
                crate::reject_control_ids_in_ordinary_segment(&ids[start..], &self.added_ids)?;
            }
        }
        Ok(Encoding::Sp(
            self.tokenizer
                .post_process(ids, self.options.add_special_tokens),
        ))
    }
}

impl Decoder for BasetenTokenizer {
    fn decode(&self, token_ids: &[TokenIdType], skip_special_tokens: bool) -> Result<DecodeResult> {
        self.tokenizer
            .decode(token_ids, skip_special_tokens)
            .map(DecodeResult::from)
            .map_err(|e| Error::msg(format!("Baseten tokenizer decode error: {e}")))
    }
}

impl Tokenizer for BasetenTokenizer {
    fn validate_prefix_cache(&self) -> Result<()> {
        if self.options.add_special_tokens {
            return Err(Error::msg(
                "Baseten tokenizers configured with add_special_tokens=true must remain uncached",
            ));
        }
        Ok(())
    }

    fn with_options(mut self, options: TokenizerOptions) -> Self {
        self.options = options;
        self
    }

    fn vocab_size(&self) -> Option<usize> {
        // `basetenkenizer::Tokenizer::vocab_size` sums the model vocab size
        // and the added-tokens count with no dedup, but real tokenizer.json
        // files (this crate's own TinyLlama_v1.1 fixture included) list
        // `added_tokens` entries whose ids already exist in `model.vocab` --
        // metadata for special tokens, not additional vocabulary. Count only
        // added tokens whose content isn't already in the model vocab.
        let model = self.tokenizer.model();
        let model_size = model.vocab_size();
        let extra = self.tokenizer.added_tokens().map_or(0, |added| {
            added
                .iter()
                .filter(|info| model.token_to_id(info.content).is_none())
                .count()
        });
        Some(model_size + extra)
    }

    fn token_to_id(&self, token: &str) -> Result<Option<TokenIdType>> {
        Ok(self.tokenizer.token_to_id(token))
    }

    fn special_token_ids(&self) -> Result<Vec<TokenIdType>> {
        let Some(added_tokens) = self.tokenizer.added_tokens() else {
            return Ok(Vec::new());
        };
        let mut ids: Vec<TokenIdType> = added_tokens
            .iter()
            .filter_map(|info| info.special.then_some(info.id))
            .collect();
        ids.sort_unstable();
        Ok(ids)
    }

    fn num_special_tokens_added(&self) -> Result<usize> {
        // basetenkenizer exposes no direct count, but post-processing an
        // empty sequence with add_special_tokens=true is content-length
        // independent for every basetenkenizer::PostProcessor variant:
        // ByteLevel is identity (adds 0); TemplateProcessing::apply_single
        // walks a fixed template where SpecialToken pieces insert a
        // fixed-length id vector and Sequence pieces are replaced 1:1 by
        // whatever content came in, so the *added* length never depends on
        // content length; Sequence(steps) folds that same guarantee across
        // steps. So this reveals exactly what the post-processor inserts
        // around a bare encoding, for real content of any length.
        Ok(self.tokenizer.post_process(Vec::new(), true).len())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::{Tokenizer as TokenizerWrapper, traits::Tokenizer as TokenizerTrait};

    const TOKENIZER_PATH: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/minimal-bpe/tokenizer.json"
    );

    #[cfg(feature = "hf")]
    #[test]
    fn encode_matches_hugging_face() {
        let baseten = BasetenTokenizer::from_file(TOKENIZER_PATH).unwrap();
        let hf = crate::HuggingFaceTokenizer::from_file(TOKENIZER_PATH).unwrap();

        for text in ["Hello, world!", "Hello", " world", "He llo"] {
            let baseten_ids = baseten.encode(text).unwrap();
            let hf_ids = hf.encode(text).unwrap();
            assert_eq!(
                baseten_ids.token_ids(),
                hf_ids.token_ids(),
                "Baseten and Hugging Face must produce identical token IDs for '{text}'"
            );
        }
    }

    #[test]
    fn batch_encode_matches_sequential_encode() {
        let tokenizer = BasetenTokenizer::from_file(TOKENIZER_PATH).unwrap();
        let inputs = ["Hello", " world", "Hello, world!"];
        let batch = tokenizer.encode_batch(&inputs).unwrap();

        for (encoding, input) in batch.iter().zip(inputs) {
            let sequential = tokenizer.encode(input).unwrap();
            assert_eq!(encoding.token_ids(), sequential.token_ids());
        }
    }

    #[test]
    fn encode_decode_roundtrip() {
        let tokenizer = BasetenTokenizer::from_file(TOKENIZER_PATH).unwrap();
        let encoding = tokenizer.encode("Hello, world!").unwrap();
        let decoded = tokenizer.decode(encoding.token_ids(), true).unwrap();

        assert_eq!(decoded.as_str(), "Hello, world!");
    }

    #[test]
    fn works_with_decode_stream() {
        let tokenizer = Arc::new(BasetenTokenizer::from_file(TOKENIZER_PATH).unwrap());
        let wrapper = TokenizerWrapper::from(tokenizer);
        let prompt_ids = wrapper.encode("Hello").unwrap().token_ids().to_vec();
        let continuation_ids = wrapper.encode(", world!").unwrap().token_ids().to_vec();
        let mut stream = wrapper.decode_stream(&prompt_ids, true);
        let mut accumulated = String::new();

        for id in &continuation_ids {
            if let Some(chunk) = stream.step(*id).unwrap() {
                accumulated.push_str(&chunk);
            }
        }

        let mut all_ids = prompt_ids.clone();
        all_ids.extend_from_slice(&continuation_ids);
        let full_text: String = wrapper.decode(&all_ids, true).unwrap().into();
        let prompt_text: String = wrapper.decode(&prompt_ids, true).unwrap().into();
        assert_eq!(accumulated, full_text[prompt_text.len()..]);
    }

    #[test]
    fn prefix_cache_rejects_special_token_post_processing() {
        let plain = BasetenTokenizer::from_file(TOKENIZER_PATH).unwrap();
        assert!(plain.validate_prefix_cache().is_ok());

        let with_special_tokens = BasetenTokenizer::from_file(TOKENIZER_PATH)
            .unwrap()
            .with_options(TokenizerOptions {
                add_special_tokens: true,
            });
        assert!(with_special_tokens.validate_prefix_cache().is_err());
    }

    #[test]
    fn segments_preserve_special_token_trust_boundary() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("tokenizer.json");
        let mut json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(TOKENIZER_PATH).unwrap()).unwrap();
        let vocab = json["model"]["vocab"].as_object_mut().unwrap();
        vocab.insert("<".to_string(), serde_json::json!(23));
        vocab.insert(">".to_string(), serde_json::json!(24));
        vocab.insert("c".to_string(), serde_json::json!(25));
        json["added_tokens"] = serde_json::json!([{
            "id": 26,
            "content": "<ctl>",
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true
        }]);
        std::fs::write(&path, serde_json::to_vec(&json).unwrap()).unwrap();

        let tokenizer: Arc<dyn TokenizerTrait> =
            Arc::new(BasetenTokenizer::from_file(path.to_str().unwrap()).unwrap());
        let segments = [
            EncodeSegment::new("Hello", true),
            EncodeSegment::new("<ctl>", false),
            EncodeSegment::new(" world!", true),
        ];

        let segmented = tokenizer.encode_segments(&segments).unwrap();
        let flattened = tokenizer.encode("Hello<ctl> world!").unwrap();

        assert_ne!(
            segmented.token_ids(),
            flattened.token_ids(),
            "untrusted control-token-looking text must not become an added token"
        );
        assert!(flattened.token_ids().contains(&26));
        assert!(!segmented.token_ids().contains(&26));
    }

    #[test]
    fn segments_reject_ordinary_control_ids() {
        // `H`+`e` merges to id 18, declared here as the added token `He`:
        // ordinary text must not come back as that control id.
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("tokenizer.json");
        let mut json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(TOKENIZER_PATH).unwrap()).unwrap();
        json["added_tokens"] = serde_json::json!([{
            "id": 18,
            "content": "He",
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true
        }]);
        std::fs::write(&path, serde_json::to_vec(&json).unwrap()).unwrap();

        let tokenizer: Arc<dyn TokenizerTrait> =
            Arc::new(BasetenTokenizer::from_file(path.to_str().unwrap()).unwrap());
        let control = tokenizer
            .encode_segments(&[EncodeSegment::new("He", true)])
            .unwrap();
        assert_eq!(control.token_ids(), &[18]);
        let error = tokenizer
            .encode_segments(&[EncodeSegment::new("He", false)])
            .unwrap_err();
        assert!(
            error.to_string().contains("control-token id 18"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn segments_honor_add_special_tokens_option() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("tokenizer.json");
        let mut json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(TOKENIZER_PATH).unwrap()).unwrap();
        json["model"]["vocab"]["<bos>"] = serde_json::json!(23);
        json["added_tokens"] = serde_json::json!([{
            "id": 23,
            "content": "<bos>",
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true
        }]);
        json["post_processor"] = serde_json::json!({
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
                "<bos>": {"id": "<bos>", "ids": [23], "tokens": ["<bos>"]}
            }
        });
        std::fs::write(&path, serde_json::to_vec(&json).unwrap()).unwrap();
        let segments = [EncodeSegment::new("Hello", false)];

        let plain = BasetenTokenizer::from_file(path.to_str().unwrap()).unwrap();
        let plain_ids = plain
            .encode_segments(&segments)
            .unwrap()
            .token_ids()
            .to_vec();

        let with_bos = BasetenTokenizer::from_file(path.to_str().unwrap())
            .unwrap()
            .with_options(TokenizerOptions {
                add_special_tokens: true,
            });
        assert_eq!(
            with_bos.encode_segments(&segments).unwrap().token_ids(),
            [&[23], plain_ids.as_slice()].concat()
        );
    }

    #[test]
    fn num_special_tokens_added_reflects_bos_post_processor() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("tokenizer.json");
        let mut json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(TOKENIZER_PATH).unwrap()).unwrap();
        json["model"]["vocab"]["<bos>"] = serde_json::json!(23);
        json["added_tokens"] = serde_json::json!([{
            "id": 23,
            "content": "<bos>",
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true
        }]);
        json["post_processor"] = serde_json::json!({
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
                "<bos>": {"id": "<bos>", "ids": [23], "tokens": ["<bos>"]}
            }
        });
        std::fs::write(&path, serde_json::to_vec(&json).unwrap()).unwrap();

        let with_bos = BasetenTokenizer::from_file(path.to_str().unwrap()).unwrap();
        assert_eq!(with_bos.num_special_tokens_added().unwrap(), 1);

        let plain = BasetenTokenizer::from_file(TOKENIZER_PATH).unwrap();
        assert_eq!(plain.num_special_tokens_added().unwrap(), 0);
    }

    #[test]
    fn num_special_tokens_added_is_length_independent_under_sequence_post_processor() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("tokenizer.json");
        let mut json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(TOKENIZER_PATH).unwrap()).unwrap();
        json["model"]["vocab"]["<bos>"] = serde_json::json!(23);
        json["model"]["vocab"]["<eos>"] = serde_json::json!(24);
        json["added_tokens"] = serde_json::json!([
            {
                "id": 23,
                "content": "<bos>",
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            },
            {
                "id": 24,
                "content": "<eos>",
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            }
        ]);
        json["post_processor"] = serde_json::json!({
            "type": "Sequence",
            "processors": [
                {
                    "type": "TemplateProcessing",
                    "single": [
                        {"SpecialToken": {"id": "<bos>", "type_id": 0}},
                        {"Sequence": {"id": "A", "type_id": 0}}
                    ],
                    "pair": [],
                    "special_tokens": {
                        "<bos>": {"id": "<bos>", "ids": [23], "tokens": ["<bos>"]}
                    }
                },
                {
                    "type": "TemplateProcessing",
                    "single": [
                        {"Sequence": {"id": "A", "type_id": 0}},
                        {"SpecialToken": {"id": "<eos>", "type_id": 0}}
                    ],
                    "pair": [],
                    "special_tokens": {
                        "<eos>": {"id": "<eos>", "ids": [24], "tokens": ["<eos>"]}
                    }
                }
            ]
        });
        std::fs::write(&path, serde_json::to_vec(&json).unwrap()).unwrap();

        let tokenizer = BasetenTokenizer::from_file(path.to_str().unwrap()).unwrap();
        assert_eq!(tokenizer.num_special_tokens_added().unwrap(), 2);

        let with_specials = tokenizer.with_options(TokenizerOptions {
            add_special_tokens: true,
        });
        let plain = BasetenTokenizer::from_file(path.to_str().unwrap()).unwrap();

        for text in ["h", "hello there world"] {
            let without = plain.encode(text).unwrap().token_ids().len();
            let with = with_specials.encode(text).unwrap().token_ids().len();
            assert_eq!(
                with - without,
                2,
                "'{text}' should grow by exactly num_special_tokens_added()"
            );
        }
    }

    #[test]
    fn merges_config_only_special_tokens() {
        let temp = tempfile::tempdir().unwrap();
        let tokenizer_path = temp.path().join("tokenizer.json");
        std::fs::copy(TOKENIZER_PATH, &tokenizer_path).unwrap();
        std::fs::write(
            temp.path().join("tokenizer_config.json"),
            serde_json::json!({
                "added_tokens_decoder": {
                    "23": {
                        "content": "<ctl>",
                        "special": true,
                        "single_word": false,
                        "lstrip": false,
                        "rstrip": false,
                        "normalized": false
                    }
                }
            })
            .to_string(),
        )
        .unwrap();

        let tokenizer = BasetenTokenizer::from_file(tokenizer_path.to_str().unwrap()).unwrap();
        let encoding = tokenizer.encode("<ctl>").unwrap();
        assert_eq!(encoding.token_ids(), &[23]);
        assert_eq!(tokenizer.decode(&[23], false).unwrap().as_str(), "<ctl>");
        assert_eq!(tokenizer.decode(&[23], true).unwrap().as_str(), "");
    }

    #[test]
    fn declared_bound_counts_unigram_pieces_and_sparse_ids() {
        let unigram = serde_json::json!({"model": {"vocab": [["x", 0.0], ["y", -1.0]]}});
        assert_eq!(declared_token_id_bound(&unigram), Some(2));
        let sparse = serde_json::json!({"model": {"vocab": {"x": 0, "y": 7}}});
        assert_eq!(declared_token_id_bound(&sparse), Some(8));
    }

    #[test]
    fn vocab_introspection_accessors() {
        let plain = BasetenTokenizer::from_file(TOKENIZER_PATH).unwrap();
        assert_eq!(plain.vocab_size(), Some(23));
        assert_eq!(plain.token_id_bound(), Some(23));
        assert_eq!(plain.token_to_id("hello").unwrap(), None);
        assert_eq!(plain.token_to_id("h").unwrap(), Some(10));
        assert!(plain.special_token_ids().unwrap().is_empty());

        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("tokenizer.json");
        let mut json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(TOKENIZER_PATH).unwrap()).unwrap();
        json["model"]["vocab"]["<bos>"] = serde_json::json!(23);
        json["added_tokens"] = serde_json::json!([{
            "id": 23,
            "content": "<bos>",
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true
        }]);
        std::fs::write(&path, serde_json::to_vec(&json).unwrap()).unwrap();

        let with_added = BasetenTokenizer::from_file(path.to_str().unwrap()).unwrap();
        assert_eq!(with_added.vocab_size(), Some(24));
        assert_eq!(with_added.token_to_id("<bos>").unwrap(), Some(23));
        assert_eq!(with_added.special_token_ids().unwrap(), vec![23]);

        let path2 = temp.path().join("tokenizer2.json");
        let mut json2: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(TOKENIZER_PATH).unwrap()).unwrap();
        json2["added_tokens"] = serde_json::json!([{
            "id": 23,
            "content": "<extra>",
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true
        }]);
        std::fs::write(&path2, serde_json::to_vec(&json2).unwrap()).unwrap();

        let genuinely_added = BasetenTokenizer::from_file(path2.to_str().unwrap()).unwrap();
        assert_eq!(genuinely_added.vocab_size(), Some(24));
        assert_eq!(genuinely_added.token_id_bound(), Some(24));
        assert_eq!(genuinely_added.token_to_id("<extra>").unwrap(), Some(23));
    }
}
