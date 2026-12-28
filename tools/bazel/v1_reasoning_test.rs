// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[path = "../../parsers/v1/src/reasoning/contract.rs"]
mod contract;
pub use contract::{NormalTextSegment, ParserResult, ReasoningOutput, ReasoningParser};

#[cfg(feature = "gemma4")]
#[path = "../../parsers/v1/src/reasoning/gemma4_parser.rs"]
pub mod gemma4_parser;
#[cfg(feature = "granite")]
#[path = "../../parsers/v1/src/reasoning/granite_parser.rs"]
pub mod granite_parser;
#[cfg(feature = "minimax_append_think")]
#[path = "../../parsers/v1/src/reasoning/minimax_append_think_parser.rs"]
pub mod minimax_append_think_parser;
