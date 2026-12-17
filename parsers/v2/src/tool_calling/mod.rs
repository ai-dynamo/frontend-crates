// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

pub(crate) mod arguments;
pub mod beam_body;
pub(crate) mod beam_py;
pub mod debug;
pub mod dsml;
pub mod gemma4;
pub mod glm47;
#[cfg(feature = "harmony")]
pub mod harmony;
pub(crate) mod json_prefix;
pub mod kimi_k2;
pub mod kimi_k3;
pub(crate) mod kimi_progress;
pub mod minimax_m2;
pub mod minimax_m3;
/// Mistral has no tool-only parser; the unified parser is its only entry point.
pub(crate) mod mistral;
pub mod muse_glimmer;
// Spark has different recipient semantics but shares Glimmer's ATEM scanner.
pub mod muse_spark;
#[cfg(test)]
mod numeric_tests;
pub mod qwen3_coder;
mod registry;
/// Shared marker-scan core. Crate-visible because `crate::unified` builds on the
/// same scanner rather than reimplementing marker handling.
pub(crate) mod scan;
pub mod traits;
/// Vendored batch extraction copied from v1 so v2 is standalone (see module docs).
pub(crate) mod v1core;

// Vendored types that surface in the public streaming API.
pub use v1core::{CalledFunctionStream, ToolCallResponseChunk, ToolCallType};

pub use registry::{
    REGISTERED_FAMILIES, create_tool_parser_for_family, standalone_batch_tool_family,
    structural_tag_builder_for_family,
};
