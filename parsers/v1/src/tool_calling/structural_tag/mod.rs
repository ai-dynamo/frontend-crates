// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Structural tag builder for guided decoding with tool calls.
//!
//! Parsers with a [`StructuralTagBuilder`] can generate xgrammar structural
//! tags that constrain guided decoding to a model-specific tool-call format.
//!
//! # Module layout
//!
//! - [`format`] — typed representations of xgrammar format nodes
//! - [`builder`] — public builder API used by the preprocessor
//! - [`triggered_tags`] — `triggered_tags` format implementation
//! - [`dsml`] — DeepSeek V3.2+ DSML tool-call format implementation
//! - [`glm47`] — GLM-4.7 / GLM-5.x native tool-call format
//! - [`inkling`] — Inkling JSON tool-call format with flexible whitespace
//! - [`kimi_k2`] — Kimi K2 native tool-call section format
//! - [`kimi_k3`] — Kimi K3 native XTML channel format

pub mod builder;
pub mod dsml;
pub mod format;
pub mod glm47;
pub mod inkling;
pub mod kimi_k2;
pub mod kimi_k3;
pub mod triggered_tags;

/// Placeholder in structural tag templates that is replaced with the tool
/// function name at request time.
pub const TOOL_NAME_PLACEHOLDER: &str = "{name}";

pub use builder::{StructuralTagBuilder, StructuralTagSchemaMode, ToolCallFormatBuildContext};
pub use dsml::DsmlToolCallsConfig;
pub use triggered_tags::TriggeredTagsConfig;

#[cfg(test)]
mod tests;

#[cfg(test)]
fn xgrammar_verifier() -> std::path::PathBuf {
    // Bazel runfiles include the verifier but may omit the v1 package directory.
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .with_file_name("v2")
        .join("tests/check_structural_tag_xgrammar.py")
}
