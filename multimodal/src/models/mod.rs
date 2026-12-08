// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One module per model family. A family implements
//! [`crate::processor::MmFamilyProcessor`] and registers a spec variant in
//! [`crate::registry::ProcessorSpec`]; everything else (request flow, caps,
//! failure semantics) comes from the driver for free.
//! Geometry-only modules can be consumed independently before a full processor lands.

pub mod clip;
pub mod deepseek_v41;
pub mod gemma4;
pub mod glm5_next;
pub mod hy_v4_vl;
pub mod inkling;
pub mod inkling2;
pub mod kimi_k25;
pub mod kimi_k3;
pub mod llama4;
pub mod llava;
pub mod llava_next;
pub mod moonvit;
pub mod muse_spark;
pub mod nemotron_shortcut;
pub mod nemotron_vl;
pub mod phi3v;
pub mod pixtral;
#[cfg(feature = "audio")]
pub mod qwen3_asr;
pub mod qwen_vl;
pub mod step3_vl;
