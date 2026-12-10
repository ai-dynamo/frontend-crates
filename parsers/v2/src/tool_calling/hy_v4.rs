// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tencent Hy4 (`hy_v4`) tool-call grammar.
//!
//! Hy4 wraps back-to-back GLM-style invokes in a plural block, with every
//! marker carrying the checkpoint's `:opensource` suffix:
//!
//! ```text
//! <tool_calls:opensource>
//!   <tool_call:opensource>NAME<arg_key:opensource>K</arg_key:opensource><arg_value:opensource>V</arg_value:opensource>...</tool_call:opensource>
//!   ...
//! </tool_calls:opensource>
//! ```
//!
//! `WrappedBlockScanner` owns buffering, recovery and chunk-boundary handling.
//! Each delimited invoke is typed by the shared GLM emitter configured with the
//! Hy4 markers.

use crate::tool_calling::glm47::{
    Glm47BoundaryProgress, Glm47Emitter, Glm47Markers, is_tool_identifier_char,
};
use crate::tool_calling::scan::{
    BareRecoveryLatch, GuidedInvokePrefix, GuidedInvokePrefixContext, InvokeBoundary,
    InvokeBoundaryFactory, InvokeLatch, WrappedBlockScanner, WrappedBlockSpec,
    marker_prefix_suffix_len,
};
use crate::tool_calling::traits::Tool;
use crate::tool_calling::v1core::Glm47ParserConfig;

pub(crate) const BLOCK_START: &str = "<tool_calls:opensource>";
pub(crate) const BLOCK_END: &str = "</tool_calls:opensource>";
pub(crate) const INVOKE_START: &str = "<tool_call:opensource>";
pub(crate) const INVOKE_END: &str = "</tool_call:opensource>";
pub(crate) const ARG_KEY_START: &str = "<arg_key:opensource>";
pub(crate) const ARG_KEY_END: &str = "</arg_key:opensource>";
pub(crate) const ARG_VALUE_START: &str = "<arg_value:opensource>";
pub(crate) const ARG_VALUE_END: &str = "</arg_value:opensource>";
pub(crate) const THINK_START: &str = "<think:opensource>";
pub(crate) const THINK_END: &str = "</think:opensource>";

const MARKERS: Glm47Markers = Glm47Markers {
    invoke_start: INVOKE_START,
    invoke_end: INVOKE_END,
    arg_key_start: ARG_KEY_START,
    arg_key_end: ARG_KEY_END,
    arg_value_start: ARG_VALUE_START,
    arg_value_end: ARG_VALUE_END,
};

fn config() -> Glm47ParserConfig {
    Glm47ParserConfig {
        tool_call_start: INVOKE_START.to_string(),
        tool_call_end: INVOKE_END.to_string(),
        arg_key_start: ARG_KEY_START.to_string(),
        arg_key_end: ARG_KEY_END.to_string(),
        arg_value_start: ARG_VALUE_START.to_string(),
        arg_value_end: ARG_VALUE_END.to_string(),
        allow_eof_recovery: false,
    }
}

fn spec() -> WrappedBlockSpec {
    WrappedBlockSpec {
        family: "hy_v4",
        block_starts: vec![BLOCK_START.to_string()],
        block_ends: vec![BLOCK_END.to_string()],
        invoke_start: INVOKE_START.to_string(),
        invoke_end: INVOKE_END.to_string(),
        orphan_markers: vec![BLOCK_END.to_string()],
        // BLOCK_END is held back so a split orphan close is stripped whole.
        holdback_markers: vec![
            BLOCK_START.to_string(),
            INVOKE_START.to_string(),
            BLOCK_END.to_string(),
        ],
        bare_recovery_latch: BareRecoveryLatch::Clear,
        invoke_latch: InvokeLatch::IfEmitted,
        drop_invoke_crossing_block_end: false,
        // Hy4's tool and think markers are ordinary added tokens (ids
        // 120029-120043 have `special: false`), so default decoding keeps them.
        preserve_special_tokens: false,
        invoke_boundary_factory: Some(InvokeBoundaryFactory::custom(hy_v4_boundary)),
        // Hy4's template writes `<tool_calls:opensource>` directly before the
        // first `<tool_call:opensource>` and never writes an invoke outside a
        // block. Inside a thought, a block opener followed by anything else, or
        // a bare invoke opener, is the model quoting its tool instructions.
        // Treating either as structure swallowed the thought's closer and the
        // answer in BFCL traffic (live_irrelevance_408-90-0, 186-31-5). Only the
        // marker is stripped: the narrated-header path would scan a quoted
        // header with Hy4's value-aware boundary, whose answer depends on bytes
        // that have already streamed (live_irrelevance_187-32-0).
        reasoning_block_requires_invoke: true,
        ..Default::default()
    }
}

/// GLM's value-aware invoke end under Hy4's markers: a value ends only at
/// `</arg_value:opensource>`, so invoke and block markers inside it stay data.
struct HyV4Boundary {
    native: Glm47BoundaryProgress,
    guided: Glm47BoundaryProgress,
    candidate_len: usize,
    guided_body_len: usize,
}

impl Default for HyV4Boundary {
    fn default() -> Self {
        Self {
            native: Glm47BoundaryProgress::new(MARKERS),
            guided: Glm47BoundaryProgress::new(MARKERS),
            candidate_len: 0,
            guided_body_len: 0,
        }
    }
}

fn hy_v4_boundary() -> Box<dyn InvokeBoundary> {
    Box::new(HyV4Boundary::default())
}

impl InvokeBoundary for HyV4Boundary {
    fn owns_guided_prefix(&self) -> bool {
        true
    }

    fn guided_invoke_at(&self, text: &str) -> Option<(usize, usize)> {
        text.find(INVOKE_START).map(|at| (at, INVOKE_START.len()))
    }

    fn is_guided_invoke_marker(&self, marker: &str) -> bool {
        marker == INVOKE_START
    }

    fn guided_prefix_append(
        &mut self,
        candidate: &str,
        _append: &str,
        context: GuidedInvokePrefixContext,
    ) -> Option<GuidedInvokePrefix> {
        let body = candidate.strip_prefix(INVOKE_START)?;
        if body.trim_start().starts_with(['{', '[']) {
            return Some(GuidedInvokePrefix::Match(INVOKE_START.len()));
        }
        // `NAME[` or `NAME{`: a named opener directly before the guided payload.
        let name_len = body
            .find(|ch: char| !is_tool_identifier_char(ch))
            .unwrap_or(body.len());
        if name_len > 0 && body[name_len..].starts_with(['{', '[']) {
            return Some(if context.outside_reasoning {
                GuidedInvokePrefix::Match(INVOKE_START.len() + name_len)
            } else {
                GuidedInvokePrefix::Strip(INVOKE_START.len())
            });
        }
        // Once an argument body has started, a following marker is value data.
        let after_name = &body[name_len..];
        if name_len == 0 || !after_name.starts_with(ARG_KEY_START) {
            // A marker right after the opener means no invoke follows it.
            if context.followed_by_competing_marker || body.trim_start().starts_with('<') {
                return Some(GuidedInvokePrefix::Strip(INVOKE_START.len()));
            }
            // Inside a thought, a name with no argument body is narration: strip
            // the opener only. Wait while the text after the name may become one.
            if !context.outside_reasoning {
                return Some(if ARG_KEY_START.starts_with(after_name) {
                    GuidedInvokePrefix::Pending
                } else {
                    GuidedInvokePrefix::Strip(INVOKE_START.len())
                });
            }
        }
        // Inside a thought, `NAME<arg_key>` is a complete native header: the
        // native scan owns its body through the value-aware end, across chunks.
        if !context.outside_reasoning {
            return Some(GuidedInvokePrefix::NativeBody);
        }
        // Before the payload, a native body is narration that ends only at its
        // value-aware closer, so it never leaks or dispatches a call.
        if body.len() < self.guided_body_len {
            self.guided = Glm47BoundaryProgress::new(MARKERS);
        }
        self.guided_body_len = body.len();
        self.guided
            .end(body, false)
            .map(|end| GuidedInvokePrefix::Strip(INVOKE_START.len() + end))
            .or(Some(GuidedInvokePrefix::Pending))
    }

    fn end_append(
        &mut self,
        candidate: &str,
        append: &str,
        flush: bool,
        _tool_index: usize,
    ) -> Option<usize> {
        // A candidate that does not extend the previous one is a new invoke.
        if candidate.len() != self.candidate_len + append.len() {
            self.native = Glm47BoundaryProgress::new(MARKERS);
        }
        self.candidate_len = candidate.len();
        self.native.end(candidate, flush)
    }

    fn opens(&self, _text: &str, _at: usize) -> bool {
        true
    }

    fn owns_prose_invoke(&self, text: &str, at: usize) -> bool {
        let Some(body) = text[at..].strip_prefix(INVOKE_START) else {
            return false;
        };
        let name = body.split('<').next().unwrap_or(body).trim();
        !name.is_empty() && name.chars().all(is_tool_identifier_char)
    }

    fn holdback(&self, text: &str) -> usize {
        marker_prefix_suffix_len(text, [INVOKE_END, ARG_VALUE_START, ARG_VALUE_END])
    }

    fn resync(&mut self, _text: &str, _flush: bool, _tool_index: usize) -> Option<usize> {
        None
    }

    fn reset(&mut self) {
        *self = Self::default();
    }
}

/// The one Hy4 scanner construction site.
pub(crate) fn hy_v4_scanner(tools: &[Tool]) -> WrappedBlockScanner<Glm47Emitter> {
    WrappedBlockScanner::new(spec(), Glm47Emitter::new(config(), MARKERS, tools))
}
