// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Image decode, bit-exact resize kernels, and reusable transform primitives.

use std::ops::RangeInclusive;

use crate::{MmError, Result};

pub mod decode;
#[cfg(test)]
mod decode_channels_table;
#[cfg(test)]
mod decode_table;
pub mod resize;
pub mod transforms;

/// The Pillow releases, as `(major, minor)`, whose decode and resize the crate
/// reproduces bit for bit. Pillow 12.1 and older, and 13.0, order the two passes
/// of a resize by other rules, so they give other pixels for some images.
pub const PILLOW_VERSIONS: RangeInclusive<(u32, u32)> = (12, 2)..=(12, 3);

/// `len` copies of `value`; `LimitExceeded` with `failed` when `len` overflowed
/// or the allocation fails.
pub(crate) fn try_filled<T: Clone>(
    len: Option<usize>,
    value: T,
    failed: &'static str,
) -> Result<Vec<T>> {
    let len = len.ok_or_else(|| MmError::allocation_failed(failed))?;
    let mut out = Vec::new();
    if out.try_reserve_exact(len).is_err() {
        // Idle pool buffers must not fail an allocation that succeeds without them.
        crate::buffers::release();
        out.try_reserve_exact(len)
            .map_err(|_| MmError::allocation_failed(failed))?;
    }
    out.resize(len, value);
    Ok(out)
}

/// Whether the crate reproduces the Pillow of `version`, such as `PIL.__version__`.
pub fn mirrors_pillow(version: &str) -> bool {
    let mut parts = version.split('.').map(str::parse::<u32>);
    match (parts.next(), parts.next()) {
        (Some(Ok(major)), Some(Ok(minor))) => PILLOW_VERSIONS.contains(&(major, minor)),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::mirrors_pillow;

    #[test]
    fn mirrors_pillow_12_2_and_12_3_only() {
        let cases = [
            ("12.1.1", false),
            ("12.2.0", true),
            ("12.3.1", true),
            ("13.0.0", false),
            ("12", false),
            ("", false),
        ];
        for (version, mirrored) in cases {
            assert_eq!(mirrors_pillow(version), mirrored, "{version}");
        }
    }
}
