// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Experimental protocol types.
//!
//! **Everything under this module is exempt from the crate's stability
//! guarantees.** Types, functions, constants, error variants, and wire
//! behavior may change or be removed in any release, including patch releases,
//! without a deprecation period. Each protocol sits behind its own
//! `experimental-*` cargo feature, all of which are off by default.
#![warn(warnings, clippy::all, missing_docs)]

#[cfg(feature = "experimental-openpi")]
pub mod openpi;
