// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Ergo's SentencePiece tokenizer and trusted CONTROL-token prompt segments.
//!
//! Ordinary text is always encoded by SentencePiece, which cannot create CONTROL
//! ids from their spellings. Only trusted renderer segments insert those ids.
//! Decoding follows SentencePiece, including its empty rendering of CONTROL ids.

use std::collections::HashMap;
use std::path::Path;

use anyhow::Context as _;
use prost::Message as _;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use sentencepiece::SentencePieceProcessor;

use crate::{
    EncodeSegment, Encoding, Error, Result, TokenIdType, TokenizerOptions,
    traits::{DecodeResult, Decoder, Encoder, Tokenizer},
};

const UNKNOWN: i32 = 2;
const CONTROL: i32 = 3;
const BYTE: i32 = 6;

/// Validated per-model CONTROL ids. These must be read from the model, not
/// inferred by encoding printable spellings or copied from another checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ErgoControlProtocol {
    pub open_id: u32,
    pub close_id: u32,
    pub reasoning_open_id: u32,
    pub reasoning_close_id: u32,
    pub function_open_id: u32,
    pub function_close_id: u32,
}

/// A native SentencePiece backend for checkpoints declaring `ErgoTokenizer`.
pub struct ErgoTokenizer {
    processor: SentencePieceProcessor,
    pieces: Vec<Piece>,
    piece_ids: HashMap<String, u32>,
    special_ids: Vec<TokenIdType>,
    control: ErgoControlProtocol,
    add_special_tokens: bool,
}

// Only vocabulary metadata is decoded here. The official SentencePiece runtime
// owns normalization, BPE and byte fallback; ignored protobuf fields are retained
// in the original bytes passed to that runtime.
#[derive(Clone, PartialEq, prost::Message)]
struct ModelProto {
    #[prost(message, repeated, tag = "1")]
    pieces: Vec<Piece>,
}

#[derive(Clone, PartialEq, prost::Message)]
struct Piece {
    #[prost(string, tag = "1")]
    text: String,
    #[prost(int32, optional, tag = "3")]
    kind: Option<i32>,
}

impl ErgoTokenizer {
    pub fn from_file(path: &str) -> Result<Self> {
        let data = std::fs::read(path)
            .with_context(|| format!("Failed to read Ergo tokenizer '{path}'"))?;
        Self::from_serialized(&data)
            .with_context(|| format!("Failed to load Ergo tokenizer '{path}'"))
    }

    pub fn from_serialized(data: &[u8]) -> Result<Self> {
        let metadata = ModelProto::decode(data).context("Invalid SentencePiece metadata")?;
        let processor = SentencePieceProcessor::from_serialized_proto(data)
            .context("Invalid SentencePiece model")?;
        anyhow::ensure!(
            metadata.pieces.len() == processor.len(),
            "SentencePiece vocabulary metadata does not match the processor"
        );
        let mut piece_ids = HashMap::with_capacity(metadata.pieces.len());
        let mut special_ids = Vec::new();
        for (index, piece) in metadata.pieces.iter().enumerate() {
            let id = u32::try_from(index).context("SentencePiece vocabulary exceeds u32")?;
            if matches!(piece.kind, Some(CONTROL | UNKNOWN)) {
                special_ids.push(id);
            }
            anyhow::ensure!(
                piece_ids.insert(piece.text.clone(), id).is_none(),
                "Duplicate SentencePiece vocabulary entry {:?}",
                piece.text
            );
        }
        let control_id = |name: &str| -> Result<u32> {
            let id = piece_ids
                .get(name)
                .copied()
                .ok_or_else(|| Error::msg(format!("Ergo tokenizer lacks CONTROL piece {name}")))?;
            anyhow::ensure!(
                metadata.pieces[id as usize].kind == Some(CONTROL),
                "Ergo protocol piece {name} is not a SentencePiece CONTROL piece"
            );
            Ok(id)
        };
        let control = ErgoControlProtocol {
            open_id: control_id("<ctrl0>")?,
            close_id: control_id("<ctrl100>")?,
            reasoning_open_id: control_id("<ctrl1>")?,
            reasoning_close_id: control_id("<ctrl2>")?,
            function_open_id: control_id("<ctrl3>")?,
            function_close_id: control_id("<ctrl4>")?,
        };
        Ok(Self {
            processor,
            pieces: metadata.pieces,
            piece_ids,
            special_ids,
            control,
            add_special_tokens: false,
        })
    }

    pub fn control_protocol(&self) -> ErgoControlProtocol {
        self.control
    }

    pub fn bos_token_id(&self) -> Option<u32> {
        self.processor.bos_id()
    }

    pub fn eos_token_id(&self) -> Option<u32> {
        self.processor.eos_id()
    }

    /// Return a byte-fallback token's byte, never the byte representation of an
    /// ordinary token that happens to contain the replacement character.
    pub fn byte_value(&self, id: u32) -> Option<u8> {
        let piece = self.pieces.get(id as usize)?;
        if piece.kind != Some(BYTE) {
            return None;
        }
        u8::from_str_radix(piece.text.strip_prefix("<0x")?.strip_suffix('>')?, 16).ok()
    }

    /// Whether this local checkpoint explicitly declares Ergo's tokenizer.
    /// A `.model` suffix alone is ambiguous with tiktoken and other formats.
    pub fn declared_in(directory: &Path) -> Result<bool> {
        let read = |name: &str| -> Result<Option<serde_json::Value>> {
            let path = directory.join(name);
            match std::fs::read(&path) {
                Ok(bytes) => Ok(Some(serde_json::from_slice(&bytes).with_context(|| {
                    format!("Invalid tokenizer metadata {}", path.display())
                })?)),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
                Err(error) => {
                    Err(error).with_context(|| format!("Failed reading {}", path.display()))
                }
            }
        };
        let config = read("config.json")?;
        let tokenizer_config = read("tokenizer_config.json")?;
        Ok(config
            .as_ref()
            .and_then(|v| v.get("model_type"))
            .and_then(serde_json::Value::as_str)
            == Some("ergo")
            || tokenizer_config
                .as_ref()
                .and_then(|v| v.get("tokenizer_class"))
                .and_then(serde_json::Value::as_str)
                == Some("ErgoTokenizer"))
    }

    fn encode_ordinary(&self, text: &str, ids: &mut Vec<u32>) -> Result<()> {
        ids.extend(
            self.processor
                .encode(text)?
                .into_iter()
                .map(|piece| piece.id),
        );
        Ok(())
    }

    fn with_bos(&self, mut ids: Vec<u32>) -> Result<Encoding> {
        if self.add_special_tokens {
            let bos = self.processor.bos_id().ok_or_else(|| {
                Error::msg("Ergo tokenizer was asked to add BOS but defines no BOS id")
            })?;
            ids.insert(0, bos);
        }
        Ok(Encoding::Sp(ids))
    }

    fn trailing_bytes_are_incomplete(&self, ids: &[u32]) -> bool {
        let start = ids
            .iter()
            .rposition(|&id| self.byte_value(id).is_none())
            .map_or(0, |index| index + 1);
        if start == ids.len() {
            return false;
        }
        let bytes: Vec<_> = ids[start..]
            .iter()
            .filter_map(|&id| self.byte_value(id))
            .collect();
        match std::str::from_utf8(&bytes) {
            Ok(_) => false,
            Err(error) => {
                // An earlier invalid byte does not make a later incomplete
                // character complete. Inspect the suffix after each invalid run.
                let mut tail = &bytes[error.valid_up_to()..];
                loop {
                    match std::str::from_utf8(tail) {
                        Ok(_) => return false,
                        Err(error) => match error.error_len() {
                            None => return true,
                            Some(len) => tail = &tail[error.valid_up_to() + len..],
                        },
                    }
                }
            }
        }
    }
}

impl Encoder for ErgoTokenizer {
    fn encode(&self, text: &str) -> Result<Encoding> {
        let mut ids = Vec::new();
        self.encode_ordinary(text, &mut ids)?;
        self.with_bos(ids)
    }

    #[cfg(feature = "parallel")]
    fn encode_batch(&self, inputs: &[&str]) -> Result<Vec<Encoding>> {
        inputs.par_iter().map(|input| self.encode(input)).collect()
    }

    fn encode_segments(&self, segments: &[EncodeSegment<'_>]) -> Result<Encoding> {
        let mut ids = Vec::new();
        for segment in segments {
            if segment.allow_special {
                // Renderer controls are explicit segments, not an arbitrary
                // string scanned for markers. Reject accidental mixed trust.
                let id = self.piece_ids.get(segment.text).copied().ok_or_else(|| {
                    Error::msg(format!("Unknown Ergo CONTROL segment {:?}", segment.text))
                })?;
                anyhow::ensure!(
                    self.pieces[id as usize].kind == Some(CONTROL),
                    "Trusted Ergo segment {:?} is not CONTROL",
                    segment.text
                );
                ids.push(id);
            } else {
                self.encode_ordinary(segment.text, &mut ids)?;
            }
        }
        self.with_bos(ids)
    }
}

impl Decoder for ErgoTokenizer {
    fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<DecodeResult> {
        let filtered;
        let ids = if skip_special_tokens {
            filtered = ids
                .iter()
                .copied()
                .filter(|&id| {
                    !self
                        .pieces
                        .get(id as usize)
                        .is_some_and(|piece| matches!(piece.kind, Some(CONTROL | UNKNOWN)))
                })
                .collect::<Vec<_>>();
            filtered.as_slice()
        } else {
            ids
        };
        let text = self.processor.decode_piece_ids(ids)?;
        // Literal U+FFFD is complete text. Only real byte-fallback suffixes
        // should hold up incremental output.
        Ok(if self.trailing_bytes_are_incomplete(ids) {
            DecodeResult::Partial(text)
        } else {
            DecodeResult::Complete(text)
        })
    }
}

impl Tokenizer for ErgoTokenizer {
    // `validate_prefix_cache` keeps its default error: the prefix cache splits text at
    // CONTROL spellings, but `encode` treats them as ordinary text.

    /// `encode_segments` encodes each segment on its own and joins the ids, unless it
    /// is asked to add BOS, which every call would add again.
    fn validate_segment_cache(&self) -> Result<()> {
        if self.add_special_tokens {
            return Err(Error::msg(
                "Ergo tokenizers configured with add_special_tokens=true must remain uncached",
            ));
        }
        Ok(())
    }

    fn with_options(mut self, options: TokenizerOptions) -> Self {
        self.add_special_tokens = options.add_special_tokens;
        self
    }

    fn vocab_size(&self) -> Option<usize> {
        Some(self.pieces.len())
    }

    fn token_to_id(&self, text: &str) -> Result<Option<TokenIdType>> {
        Ok(self.piece_ids.get(text).copied())
    }

    fn special_token_ids(&self) -> Result<Vec<TokenIdType>> {
        Ok(self.special_ids.clone())
    }

    fn num_special_tokens_added(&self) -> Result<usize> {
        Ok(usize::from(self.add_special_tokens))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    // Synthetic metadata trained from a small public ASCII/Unicode corpus,
    // never the vendor tokenizer or model weights. Identity normalization,
    // byte fallback and six CONTROL symbols mirror the relevant contract.
    const MODEL: &[u8] = include_bytes!("../tests/data/sample-models/mock-ergo/tokenizer.model");

    fn tokenizer() -> ErgoTokenizer {
        ErgoTokenizer::from_serialized(MODEL).unwrap()
    }

    #[test]
    fn ordinary_text_cannot_inject_control_segments() {
        let tokenizer = tokenizer();
        let control = tokenizer.control_protocol();
        let literal = "hello <ctrl3> world";
        let ordinary = tokenizer.encode(literal).unwrap();
        assert!(!ordinary.token_ids().contains(&control.function_open_id));
        assert_eq!(
            tokenizer
                .decode(ordinary.token_ids(), false)
                .unwrap()
                .as_str(),
            literal
        );
        let segments = tokenizer
            .encode_segments(&[
                EncodeSegment::control("<ctrl1>"),
                EncodeSegment::ordinary(literal),
                EncodeSegment::control("<ctrl2>"),
            ])
            .unwrap();
        assert_eq!(segments.token_ids()[0], control.reasoning_open_id);
        assert_eq!(
            *segments.token_ids().last().unwrap(),
            control.reasoning_close_id
        );
        assert_eq!(
            tokenizer
                .decode(segments.token_ids(), false)
                .unwrap()
                .as_str(),
            literal
        );
        assert!(
            tokenizer
                .encode_segments(&[EncodeSegment::control("hello")])
                .is_err()
        );
        assert!(
            tokenizer
                .encode_segments(&[EncodeSegment::control("<ctrl1>hello")])
                .is_err()
        );
    }

    #[test]
    fn no_implicit_bos_and_options_add_it_only_once() {
        let tokenizer = tokenizer();
        let bos = tokenizer.bos_token_id().unwrap();
        assert!(
            !tokenizer
                .encode("hello")
                .unwrap()
                .token_ids()
                .contains(&bos)
        );
        assert_eq!(tokenizer.num_special_tokens_added().unwrap(), 0);
        let tokenizer = tokenizer.with_options(TokenizerOptions {
            add_special_tokens: true,
        });
        let ids = tokenizer
            .encode_segments(&[
                EncodeSegment::ordinary("hello"),
                EncodeSegment::ordinary(" world"),
            ])
            .unwrap();
        assert_eq!(ids.token_ids().iter().filter(|&&id| id == bos).count(), 1);
        assert_eq!(tokenizer.num_special_tokens_added().unwrap(), 1);
    }

    #[test]
    fn segment_cache_is_accepted_unless_the_tokenizer_adds_bos() {
        assert!(tokenizer().validate_prefix_cache().is_err());
        let with_bos = tokenizer().with_options(TokenizerOptions {
            add_special_tokens: true,
        });
        assert!(with_bos.validate_segment_cache().is_err());
        assert!(crate::CachedTokenizer::new(Arc::new(with_bos), Vec::new(), 1 << 20).is_err());

        let tokenizer: Arc<dyn Tokenizer> = Arc::new(tokenizer());
        let cached = crate::CachedTokenizer::new(tokenizer.clone(), Vec::new(), 1 << 20).unwrap();
        let user = "hello <ctrl3> world ".repeat(10);
        let segments = [
            EncodeSegment::control("<ctrl1>"),
            EncodeSegment::ordinary(&user),
            EncodeSegment::control("<ctrl2>"),
        ];
        let expected = tokenizer.encode_segments(&segments).unwrap();
        for _ in 0..2 {
            assert_eq!(
                cached.encode_segments(&segments).unwrap().token_ids(),
                expected.token_ids()
            );
        }
        // The run before the user text and the user text; not the run that ends the prompt.
        let stats = cached.cache_stats();
        assert_eq!((stats.entries, stats.hits, stats.misses), (2, 1, 1));
    }

    #[test]
    fn partial_bytes_are_distinct_from_literal_replacement_character() {
        let tokenizer = tokenizer();
        let byte = |value| {
            tokenizer
                .token_to_id(&format!("<0x{value:02X}>"))
                .unwrap()
                .unwrap()
        };
        let replacement = tokenizer.encode("�").unwrap();
        assert!(
            tokenizer
                .decode(replacement.token_ids(), false)
                .unwrap()
                .is_complete()
        );
        assert!(tokenizer.decode(&[byte(0xE2)], false).unwrap().is_partial());
        assert!(
            tokenizer
                .decode(&[byte(0xE2), byte(0x82)], false)
                .unwrap()
                .is_partial()
        );
        assert_eq!(
            tokenizer
                .decode(&[byte(0xE2), byte(0x82), byte(0xAC)], false)
                .unwrap(),
            DecodeResult::Complete("€".into())
        );
        assert!(
            tokenizer
                .decode(&[byte(0xFF)], false)
                .unwrap()
                .is_complete()
        );
        assert!(
            tokenizer
                .decode(&[byte(0xFF), byte(0xE2)], false)
                .unwrap()
                .is_partial()
        );
        let boundary = tokenizer.control_protocol().reasoning_close_id;
        assert_eq!(
            tokenizer.decode(&[byte(0xE2), boundary], false).unwrap(),
            DecodeResult::Complete("�".into())
        );
    }

    #[test]
    fn incremental_decoder_flushes_at_control_and_preserves_whitespace() {
        let tokenizer = Arc::new(tokenizer());
        let byte = |value| {
            tokenizer
                .token_to_id(&format!("<0x{value:02X}>"))
                .unwrap()
                .unwrap()
        };
        let ids = tokenizer
            .encode_segments(&[
                EncodeSegment::ordinary(" hello  "),
                EncodeSegment::control("<ctrl1>"),
                EncodeSegment::ordinary(" café � "),
                EncodeSegment::control("<ctrl2>"),
                EncodeSegment::ordinary("world"),
            ])
            .unwrap();
        let wrapper = crate::Tokenizer::from(tokenizer.clone());
        let mut decoder = wrapper.decode_stream(&[], false);
        let mut out = String::new();
        for &id in ids.token_ids() {
            out.push_str(&decoder.step(id).unwrap().unwrap_or_default());
        }
        out.push_str(&decoder.finish().unwrap().unwrap_or_default());
        assert_eq!(out, " hello   café � world");
        let mut decoder = wrapper.decode_stream(&[], false);
        assert_eq!(decoder.step(byte(0xE2)).unwrap(), None);
        assert_eq!(
            decoder
                .step(tokenizer.control_protocol().reasoning_close_id)
                .unwrap(),
            Some("�".into())
        );
        assert_eq!(decoder.finish().unwrap(), None);
    }

    #[test]
    fn metadata_is_required_before_automatic_model_dispatch() {
        let temp = tempfile::tempdir().unwrap();
        std::fs::write(temp.path().join("tokenizer.model"), MODEL).unwrap();
        assert!(!ErgoTokenizer::declared_in(temp.path()).unwrap());
        std::fs::write(
            temp.path().join("tokenizer_config.json"),
            r#"{"tokenizer_class":"ErgoTokenizer"}"#,
        )
        .unwrap();
        assert!(ErgoTokenizer::declared_in(temp.path()).unwrap());
        let tokenizer =
            crate::Tokenizer::from_file(temp.path().join("tokenizer.model").to_str().unwrap())
                .unwrap();
        assert!(tokenizer.token_to_id("<ctrl3>").unwrap().is_some());
        assert_eq!(tokenizer.vocab_size(), Some(400));
        assert!(tokenizer.validate_prefix_cache().is_err());
    }

    #[test]
    fn partial_or_noncontrol_protocol_is_rejected() {
        // Replace only the equal-length control spelling in the original model
        // so native trainer/normalizer metadata remains intact.
        let before = b"<ctrl4>";
        let offset = MODEL
            .windows(before.len())
            .position(|window| window == before)
            .unwrap();
        let mut bytes = MODEL.to_vec();
        bytes[offset..offset + before.len()].copy_from_slice(b"<other>");
        assert!(ErgoTokenizer::from_serialized(&bytes).is_err());
    }
}
