// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Model-family structural tags for tool calling, optionally combined with
//! structured output.
//!
//! The public API describes request semantics. The xgrammar JSON wire format is
//! intentionally private so support can grow without exposing backend-specific
//! format nodes as a stable parser API.
//!
//! Kimi K3 structural tags require XGrammar 0.2 or newer for the `optional`
//! format node. Check the version bundled with the inference backend.
//! XGrammar 0.1.32 also ignores JSON Schema `any_order`, so it does not honor
//! reordered JSON keys requested by [`StructuralTagOptions::tool_arguments_any_order`].
//!
//! DeepSeek V4.1 tool arguments reserve the `</｜` closing-control prefix with
//! `JSONSchemaFormat.excludes` when special-token exclusion is enabled. This is a
//! generation restriction, not parser recovery. XGrammar 0.2.8 drops `minLength`/`maxLength`
//! on strings while an exclusion is active (mlc-ai/xgrammar#912), so a tool whose schema
//! declares either bound is left unguarded and keeps its bounds. XGrammar also leaves strings
//! with `pattern` or `format` unfiltered, so those arguments are not guarded either.
//! XGrammar 0.2.7 and older ignore `excludes`.

pub(crate) mod builders;
mod context;
pub mod ergo;
mod policy;
mod wire;

pub use builders::StructuralTagBuilder;
pub use context::{
    PromptChannel, ReasoningBoundary, StructuralTagContext, StructuralTagOptions,
    StructuralTagSchemaMode, StructuralTagToolChoice,
};

#[cfg(test)]
mod test_support;
#[cfg(test)]
mod tests;
