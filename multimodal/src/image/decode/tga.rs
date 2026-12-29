// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// The image crate decodes TGA with an explicit format but doesn't sniff it.
/// TGA 2.0 identifies itself in the footer. For older, footerless files, only
/// try TGA when the header is consistent and the file can hold its pixels.
pub(super) fn looks_like_tga(data: &[u8]) -> bool {
    let Some(h) = data.first_chunk::<18>() else {
        return false;
    };
    let footer = data.len() >= 44 && data.ends_with(b"TRUEVISION-XFILE.\0");

    let le16 = |at| u64::from(u16::from_le_bytes([h[at], h[at + 1]]));
    let map_len = le16(5);
    let map_bits = h[7];
    let depth = h[16];
    let base_type = h[2] & !8;
    let valid = match (h[1], base_type, depth) {
        (1, 1, 8 | 16) => map_len > 0 && matches!(map_bits, 15 | 16 | 24 | 32),
        (0, 2, 15 | 16 | 24 | 32) | (0, 3, 8 | 16) => footer || h[3..8] == [0; 5],
        _ => false,
    };
    let pixels = le16(12) * le16(14);
    if !valid || pixels == 0 || h[17] & 0xc0 != 0 {
        return false;
    }
    let start = 18 + u64::from(h[0]) + map_len * u64::from(map_bits.div_ceil(8));
    let sample = u64::from(depth.div_ceil(8));
    let minimum = if h[2] & 8 == 0 {
        pixels * sample
    } else {
        // Each RLE packet supplies at most 128 pixels, and at least one value.
        pixels.div_ceil(128) * (1 + sample)
    };
    footer || start + minimum <= data.len() as u64
}

/// A true-color TGA whose TGA 2.0 extension sets the attributes type to 0, no
/// alpha. Pillow then makes every pixel opaque, and the image crate keeps the alpha.
pub(super) fn declares_no_alpha(data: &[u8]) -> bool {
    let (Some(h), Some(footer)) = (data.first_chunk::<18>(), data.last_chunk::<26>()) else {
        return false;
    };
    if h[2] & !8 != 2 || !matches!(h[16], 16 | 32) || !footer.ends_with(b"TRUEVISION-XFILE.\0") {
        return false;
    }
    let offset = u32::from_le_bytes([footer[0], footer[1], footer[2], footer[3]]) as usize;
    offset != 0 && data.get(offset.saturating_add(494)) == Some(&0)
}

/// A TGA with 15- or 16-bit pixels or color map entries. Pillow reads the top
/// bit of each as inverted alpha, and the image crate drops that bit.
pub(super) fn five_bit_color(data: &[u8]) -> bool {
    let Some(h) = data.first_chunk::<18>() else {
        return false;
    };
    match h[2] & !8 {
        1 => matches!(h[7], 15 | 16),
        2 => matches!(h[16], 15 | 16),
        _ => false,
    }
}
