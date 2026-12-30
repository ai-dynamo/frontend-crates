// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared multimodal input processing and accounting for LLM inference
//! serving. Model-family image pipelines reproduce HF `AutoProcessor`.
//!
//! Model families implement [`processor::MmFamilyProcessor`] (decoded media →
//! named tensors, prompt geometry as data, position encodings, pixel-free
//! token accounting), selected through [`registry::ProcessorSpec`] — resolved
//! from the HF config files ([`registry::spec_from_model_dir`]) or handed
//! over pre-resolved, with the facts a host reads around the processor
//! ([`registry::ProcessorSpec::model_facts`]), the support check of each
//! modality ([`registry::ProcessorSpec::entry`]) and the model's names for each
//! item's inputs ([`engine_fields`]). The crate also carries what
//! routers and engines must agree on: token accounting and content-hash identity
//! ([`content_hash_bytes`], [`content_hash_canonical_image`],
//! [`content_hash_canonical_video`]). The
//! feature-gated `fetch` module offers `MediaFetcher`, a protected http(s)/data:
//! fetcher with the SSRF policy and byte caps; its trusted-source `fetch_bytes*`
//! helpers are still stubs that return [`MmError::Unsupported`]. Request
//! orchestration — concurrency, whole-request caps, failure policy, packing —
//! stays in the consumer's driver, as on the Python path; the README maps the
//! boundary.
//!
//! Bit-exactness is the contract: the resize kernels ([`image::resize`]) and
//! each family's normalize/patchify reproduce the mirrored HF processor's
//! arithmetic exactly, so an engine can swap this crate in without output
//! drift.
//!
//! The opt-in `audio` building blocks are experimental. Their generic
//! FFT/resampling backends are not qualified as bit-exact model processors;
//! no audio family is automatically selected by the registry.
//!
//! [`MmError`] preserves a small failure taxonomy so each consumer can choose
//! its own fallback or rejection policy without matching display strings.
//!
//! The crate reads one environment variable, `DYN_MM_BUFFER_POOL_MB` (see
//! [`buffers::set_idle_limit`]), and owns no threads until a consumer arms the
//! rayon pool; see [`execution`]. It reads no other environment variable,
//! unless a consumer of the `fetch` module asks for the proxy variables
//! (`FetchPolicy::env_proxy`).

#[cfg(feature = "audio")]
pub mod audio;
pub mod buffers;
pub mod engine_fields;
pub mod execution;
#[cfg(any(feature = "fetch", feature = "fetch-native-tls"))]
pub mod fetch;
pub mod frames;
#[cfg(feature = "audio-decode")]
mod host_codec;
pub mod image;
pub mod models;
pub mod processor;
pub mod registry;
pub mod token_layout;
pub mod video;
#[cfg(feature = "video-decode")]
pub mod video_decode;

/// A multimodal preprocessing failure.
#[derive(Debug)]
#[non_exhaustive]
pub enum MmError {
    Unsupported {
        message: String,
        source: Option<Box<dyn std::error::Error + Send + Sync>>,
    },
    InvalidInput {
        message: String,
        source: Option<Box<dyn std::error::Error + Send + Sync>>,
    },
    LimitExceeded {
        message: String,
        source: Option<Box<dyn std::error::Error + Send + Sync>>,
    },
    Internal {
        message: String,
        source: Option<Box<dyn std::error::Error + Send + Sync>>,
    },
}

impl MmError {
    pub fn invalid_input(message: impl Into<String>) -> Self {
        Self::InvalidInput {
            message: message.into(),
            source: None,
        }
    }

    pub fn invalid_input_with_source(
        message: impl Into<String>,
        source: impl std::error::Error + Send + Sync + 'static,
    ) -> Self {
        Self::InvalidInput {
            message: message.into(),
            source: Some(Box::new(source)),
        }
    }

    pub fn unsupported(message: impl Into<String>) -> Self {
        Self::Unsupported {
            message: message.into(),
            source: None,
        }
    }

    pub fn limit_exceeded(message: impl Into<String>) -> Self {
        Self::LimitExceeded {
            message: message.into(),
            source: None,
        }
    }

    pub fn internal(message: impl Into<String>) -> Self {
        Self::Internal {
            message: message.into(),
            source: None,
        }
    }

    pub fn internal_with_source(
        message: impl Into<String>,
        source: impl std::error::Error + Send + Sync + 'static,
    ) -> Self {
        Self::Internal {
            message: message.into(),
            source: Some(Box::new(source)),
        }
    }

    /// `LimitExceeded` for a failed allocation; the message stays empty when
    /// the heap cannot hold it, so building the error never aborts.
    pub(crate) fn allocation_failed(message: &'static str) -> Self {
        Self::limit_exceeded(error_text(format_args!("{message}")))
    }
}

/// The text of an error, or an empty string when the heap cannot hold it.
/// `format!` and `to_string` abort there, for example when an invalid image
/// follows images whose outputs fill the heap.
pub(crate) fn error_text(message: std::fmt::Arguments<'_>) -> String {
    struct Fallible(String);
    impl std::fmt::Write for Fallible {
        fn write_str(&mut self, part: &str) -> std::fmt::Result {
            (self.0.try_reserve(part.len())).map_err(|_| std::fmt::Error)?;
            self.0.push_str(part);
            Ok(())
        }
    }
    let mut text = Fallible(String::new());
    match std::fmt::Write::write_fmt(&mut text, message) {
        Ok(()) => text.0,
        Err(_) => String::new(),
    }
}

impl std::fmt::Display for MmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unsupported { message, .. }
            | Self::InvalidInput { message, .. }
            | Self::LimitExceeded { message, .. }
            | Self::Internal { message, .. } => f.write_str(message),
        }
    }
}

impl std::error::Error for MmError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        let source = match self {
            Self::Unsupported { source, .. }
            | Self::InvalidInput { source, .. }
            | Self::LimitExceeded { source, .. }
            | Self::Internal { source, .. } => source.as_deref(),
        };
        source.map(|source| source as &(dyn std::error::Error + 'static))
    }
}

pub type Result<T> = std::result::Result<T, MmError>;

/// BLAKE3 over encoded media bytes, truncated to a big-endian `u64`.
pub fn content_hash_bytes(data: &[u8]) -> u64 {
    let digest = blake3::hash(data);
    u64::from_be_bytes(digest.as_bytes()[..8].try_into().unwrap())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MediaDtype {
    U8,
}

/// Dynamo's canonical XXH3-64 identity for a decoded image.
///
/// Hashes tensor rank, dimensions, dtype, and contiguous RGB bytes. Other
/// modalities have separate identity contracts; in particular, the video
/// identity also covers the caller's metadata
/// ([`content_hash_canonical_video`]).
pub fn content_hash_canonical_image(shape: &[usize], dtype: MediaDtype, data: &[u8]) -> u64 {
    let mut hasher = xxhash_rust::xxh3::Xxh3::new();
    // Rank and dimensions are fixed-width so distinct shapes cannot alias
    // after concatenation.
    hasher.update(&(shape.len() as u64).to_le_bytes());
    for &dim in shape {
        hasher.update(&(dim as u64).to_le_bytes());
    }
    let dtype_byte: u8 = match dtype {
        MediaDtype::U8 => 0,
    };
    hasher.update(&[dtype_byte]);
    hasher.update(data);
    hasher.digest()
}

/// An XXH3-64 identity for a decoded video, defined by the bytes it hashes, so
/// that a router and a worker that each compute it name the same video the
/// same way.
///
/// Hashes, in this order: the tag `video`; the tensor rank and dimensions
/// (`shape`, `[frames, height, width, 3]` for RGB frames); the dtype; the
/// caller's `metadata`; and the contiguous frame bytes. The tag, the metadata
/// and the frames each follow their length, and every length, the rank and
/// each dimension is a little-endian `u64`, so no two inputs concatenate to
/// the same bytes.
///
/// `metadata` is whatever the caller says decides, next to the pixels, what
/// the model sees, as bytes: for example the serialized frame indices and
/// source frame rate, so that the same frames kept from other places in the
/// clip are another video. The bytes are hashed as given; the callers agree
/// on their serialization and keep it stable.
///
/// `ai-dynamo/dynamo` computes the same bytes in its frontend
/// (`hash_video_content`), which is what the pinned test value comes from.
pub fn content_hash_canonical_video(
    shape: &[usize],
    dtype: MediaDtype,
    metadata: &[u8],
    data: &[u8],
) -> u64 {
    fn length_prefixed(hasher: &mut xxhash_rust::xxh3::Xxh3, bytes: &[u8]) {
        hasher.update(&(bytes.len() as u64).to_le_bytes());
        hasher.update(bytes);
    }
    let mut hasher = xxhash_rust::xxh3::Xxh3::new();
    length_prefixed(&mut hasher, b"video");
    hasher.update(&(shape.len() as u64).to_le_bytes());
    for &dim in shape {
        hasher.update(&(dim as u64).to_le_bytes());
    }
    let dtype_byte: u8 = match dtype {
        MediaDtype::U8 => 0,
    };
    hasher.update(&[dtype_byte]);
    length_prefixed(&mut hasher, metadata);
    length_prefixed(&mut hasher, data);
    hasher.digest()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Both identities are cross-process contracts — a router hashes and an
    /// engine looks the key up — so they are pinned to the values the mirrored
    /// implementations produce, not merely to being stable here.
    #[test]
    fn identities_match_the_mirrored_implementations() {
        // Dynamo's `canonical_content_hash` (lib/llm preprocessor::media::rdma).
        assert_eq!(
            content_hash_canonical_image(&[1, 2, 3], MediaDtype::U8, &[0, 1, 2, 3, 4, 5]),
            0x7a9b_bcb1_1a89_8630
        );
        // SGLang's fallback: BLAKE3 of b"abc", first 8 bytes big-endian.
        assert_eq!(content_hash_bytes(b"abc"), 0x6437_b3ac_3846_5133);
    }

    /// The byte layout on two 1x2 frames and a JSON metadata string: the
    /// inputs of the test of `ai-dynamo/dynamo`'s `hash_video_content`, which
    /// writes the same bytes.
    #[test]
    fn canonical_video_identity_is_its_byte_layout() {
        let metadata =
            br#"{"source_fps":24.0,"source_duration":10.0,"sampled_timestamps":[0.0,5.0]}"#;
        let data: Vec<u8> = (0..12).collect();
        let hash = content_hash_canonical_video(&[2, 1, 2, 3], MediaDtype::U8, metadata, &data);
        // Computed outside this crate: python-xxhash 4.1.0 (xxHash 0.8.4),
        // `xxh3_64_intdigest` of the 155 bytes laid out below. The same
        // script gives the image identity pinned above.
        assert_eq!(hash, 0x7e4b_54c4_6acd_410c);
        // The construction, written out and hashed in one call.
        let mut bytes = Vec::new();
        bytes.extend(5u64.to_le_bytes());
        bytes.extend(b"video");
        bytes.extend(4u64.to_le_bytes());
        for dim in [2u64, 1, 2, 3] {
            bytes.extend(dim.to_le_bytes());
        }
        bytes.push(0);
        bytes.extend((metadata.len() as u64).to_le_bytes());
        bytes.extend(metadata);
        bytes.extend(12u64.to_le_bytes());
        bytes.extend(&data);
        assert_eq!(bytes.len(), 155);
        assert_eq!(hash, xxhash_rust::xxh3::xxh3_64(&bytes));
        // One 1x1 frame without metadata, from the same script.
        assert_eq!(
            content_hash_canonical_video(&[1, 1, 1, 3], MediaDtype::U8, b"", &[7, 8, 9]),
            0xbd1a_9f30_c59b_f834
        );
    }

    /// The cases of `ai-dynamo/dynamo`'s
    /// `video_hash_covers_metadata_shape_and_rgb_bytes`; and the
    /// lengths keep the metadata and the frames apart.
    #[test]
    fn canonical_video_identity_covers_metadata_geometry_and_pixels() {
        let data: Vec<u8> = (0..12).collect();
        let hash = |shape: &[usize], metadata: &[u8], data: &[u8]| {
            content_hash_canonical_video(shape, MediaDtype::U8, metadata, data)
        };
        let expected = hash(&[2, 1, 2, 3], b"[0.0,5.0]", &data);
        assert_eq!(hash(&[2, 1, 2, 3], b"[0.0,5.0]", &data), expected);
        assert_ne!(hash(&[2, 1, 2, 3], b"[0.0,5.1]", &data), expected);
        assert_ne!(hash(&[1, 2, 2, 3], b"[0.0,5.0]", &data), expected);
        let mut changed = data.clone();
        changed[0] = 42;
        assert_ne!(hash(&[2, 1, 2, 3], b"[0.0,5.0]", &changed), expected);
        assert_ne!(
            hash(&[1, 1, 1, 3], b"ab", b"cde"),
            hash(&[1, 1, 1, 3], b"abc", b"de")
        );
        // A video is never the image of the same tensor.
        assert_ne!(
            hash(&[2, 1, 2, 3], b"", &data),
            content_hash_canonical_image(&[2, 1, 2, 3], MediaDtype::U8, &data)
        );
    }

    /// Shape and dtype are hashed alongside the pixels, so two buffers that
    /// differ only in geometry cannot collide into one cache entry.
    #[test]
    fn canonical_image_identity_covers_geometry() {
        let data = [0u8, 1, 2, 3, 4, 5];
        let hash = |shape: &[usize]| content_hash_canonical_image(shape, MediaDtype::U8, &data);
        assert_ne!(hash(&[1, 2, 3]), hash(&[3, 2, 1]));
        assert_ne!(hash(&[1, 2, 3]), hash(&[2, 3]));
    }
}
