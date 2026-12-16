// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! WebP pixels from libwebp 1.6.0, the decoder and version that the Pillow 12.3
//! wheels bundle.

use crate::{MmError, Result};
use image::DynamicImage;
use libwebp_sys as ffi;

/// The first frame as `PIL.Image.open` decodes it. With `native`, in Pillow's
/// mode: straight-alpha RGBA when libwebp reports alpha, else RGB (Pillow's
/// RGBX). Else RGB. `(height, width)` is the size the caller checked.
pub(super) fn decode(
    data: &[u8],
    height: usize,
    width: usize,
    native: bool,
) -> Result<DynamicImage> {
    decode_within(
        data,
        height,
        width,
        native,
        Some(super::DEFAULT_DECODE_BUDGET),
    )
}

/// [`decode`], with `budget` bytes for the pixel buffers in place of 512 MiB:
/// the output of a still image, and three RGBA canvases for an animation.
pub(super) fn decode_within(
    data: &[u8],
    height: usize,
    width: usize,
    native: bool,
    budget: Option<u64>,
) -> Result<DynamicImage> {
    let features = features(data)?;
    let rgba = native && features.has_alpha != 0;
    if (features.height as usize, features.width as usize) != (height, width) {
        return Err(MmError::invalid_input(
            "webp: the header probe and libwebp disagree on the size",
        ));
    }
    if features.has_animation != 0 {
        let frame = first_frame(data, height, width, rgba, budget)?;
        return image(frame, height, width, rgba);
    }
    // `WebPAnimDecoder` decodes the frame that `WebPDemux` cuts out, under the
    // demuxer's container rules; this skips only its canvas copy.
    let (frame, frame_size) = demuxed_frame(data)?;
    if frame_size != (height, width) {
        return Err(MmError::invalid_input(
            "webp: the frame and the canvas differ in size",
        ));
    }
    let channels = if rgba { 4 } else { 3 };
    let stride = width * channels;
    let len = stride * height;
    super::within_budget("webp", len as u64, budget)?;
    // Uninitialized: zeroing a reused heap block costs about 5% of the decode.
    let mut pixels = pixel_buffer(len)?;
    let mut config = ffi::WebPDecoderConfig::new()
        .map_err(|()| MmError::internal("webp: decoder config init failed"))?;
    config.output.colorspace = if rgba {
        ffi::WEBP_CSP_MODE::MODE_RGBA
    } else {
        ffi::WEBP_CSP_MODE::MODE_RGB
    };
    config.output.is_external_memory = 1;
    config.output.u.RGBA = ffi::WebPRGBABuffer {
        rgba: pixels.as_mut_ptr(),
        stride: stride as i32,
        size: len,
    };
    // SAFETY: `pixels` has room for `height` rows of `stride` bytes; libwebp
    // writes inside it and keeps no pointer after the call.
    match unsafe { ffi::WebPDecode(frame.as_ptr(), frame.len(), &mut config) } {
        ffi::VP8StatusCode::VP8_STATUS_OK => {}
        ffi::VP8StatusCode::VP8_STATUS_OUT_OF_MEMORY => {
            return Err(MmError::internal("webp decode: out of memory"));
        }
        _ => return Err(MmError::invalid_input("webp decode failed")),
    }
    // SAFETY: a successful decode writes every row, and the rows are contiguous.
    unsafe { pixels.set_len(len) };
    image(pixels, height, width, rgba)
}

/// Whether libwebp reports alpha, which [`decode`] with `native` keeps.
pub(super) fn has_alpha(data: &[u8]) -> Result<bool> {
    Ok(features(data)?.has_alpha != 0)
}

fn image(pixels: Vec<u8>, height: usize, width: usize, rgba: bool) -> Result<DynamicImage> {
    let (width, height) = (width as u32, height as u32);
    if rgba {
        image::RgbaImage::from_raw(width, height, pixels).map(DynamicImage::ImageRgba8)
    } else {
        image::RgbImage::from_raw(width, height, pixels).map(DynamicImage::ImageRgb8)
    }
    .ok_or_else(|| MmError::invalid_input("webp dimensions disagree with the pixels"))
}

/// Pillow decodes every WebP with `WebPAnimDecoder`, which starts frame 1 on a
/// zero canvas and does not blend it.
fn first_frame(
    data: &[u8],
    height: usize,
    width: usize,
    rgba: bool,
    budget: Option<u64>,
) -> Result<Vec<u8>> {
    struct AnimDecoder(*mut ffi::WebPAnimDecoder);
    impl Drop for AnimDecoder {
        fn drop(&mut self) {
            // SAFETY: `self.0` came from `WebPAnimDecoderNew` and is deleted once.
            unsafe { ffi::WebPAnimDecoderDelete(self.0) }
        }
    }

    // libwebp keeps the canvas and the disposed canvas, and the copy out is a third.
    super::within_budget("webp", height as u64 * width as u64 * 4 * 3, budget)?;
    let canvas_len = height * width * 4;
    let input = ffi::WebPData {
        bytes: data.as_ptr(),
        size: data.len(),
    };
    // SAFETY: `input` borrows `data`, which outlives the decoder; null options
    // are Pillow's: RGBA output, no threads.
    let decoder = AnimDecoder(unsafe { ffi::WebPAnimDecoderNew(&input, std::ptr::null()) });
    if decoder.0.is_null() {
        return Err(MmError::invalid_input("webp: animation decoder failed"));
    }
    let mut canvas = std::ptr::null_mut();
    let mut timestamp = 0;
    // SAFETY: valid decoder; `canvas` stays valid until the next call on it.
    if unsafe { ffi::WebPAnimDecoderGetNext(decoder.0, &mut canvas, &mut timestamp) } == 0 {
        return Err(MmError::invalid_input(
            "webp: animation frame decode failed",
        ));
    }
    // SAFETY: the canvas is `width` x `height` RGBA, the size `decode` checked.
    let canvas = unsafe { std::slice::from_raw_parts(canvas, canvas_len) };
    let mut pixels = pixel_buffer(if rgba { canvas_len } else { height * width * 3 })?;
    if rgba {
        pixels.extend_from_slice(canvas);
    } else {
        pixels.extend(canvas.chunks_exact(4).flat_map(|pixel| &pixel[..3]));
    }
    Ok(pixels)
}

fn pixel_buffer(len: usize) -> Result<Vec<u8>> {
    let mut pixels = Vec::new();
    pixels.try_reserve_exact(len).map_err(|error| {
        MmError::internal_with_source("webp: cannot allocate the pixel buffer", error)
    })?;
    Ok(pixels)
}

/// Frame 1 as `WebPDemux` cuts it out of `data`, and its `(height, width)`.
fn demuxed_frame(data: &[u8]) -> Result<(&[u8], (usize, usize))> {
    struct Demuxer(*mut ffi::WebPDemuxer);
    impl Drop for Demuxer {
        fn drop(&mut self) {
            // SAFETY: `self.0` came from `WebPDemuxInternal` and is deleted once.
            unsafe { ffi::WebPDemuxDelete(self.0) }
        }
    }

    let input = ffi::WebPData {
        bytes: data.as_ptr(),
        size: data.len(),
    };
    // SAFETY: `input` borrows `data`, which outlives the demuxer. Not partial,
    // as `WebPDemux` is.
    let demuxer = Demuxer(unsafe {
        ffi::WebPDemuxInternal(
            &input,
            0,
            std::ptr::null_mut(),
            ffi::WEBP_DEMUX_ABI_VERSION as i32,
        )
    });
    if demuxer.0.is_null() {
        return Err(MmError::invalid_input("webp: demux failed"));
    }
    // SAFETY: an all-zero iterator (integers, null pointers); libwebp fills it.
    let mut iter: ffi::WebPIterator = unsafe { std::mem::zeroed() };
    // SAFETY: valid demuxer and iterator.
    if unsafe { ffi::WebPDemuxGetFrame(demuxer.0, 1, &mut iter) } == 0 {
        return Err(MmError::invalid_input("webp: no frame"));
    }
    let start = (iter.fragment.bytes as usize).wrapping_sub(data.as_ptr() as usize);
    let size = (iter.height as usize, iter.width as usize);
    let frame = start
        .checked_add(iter.fragment.size)
        .and_then(|end| data.get(start..end));
    // SAFETY: the iterator came from `WebPDemuxGetFrame`.
    unsafe { ffi::WebPDemuxReleaseIterator(&mut iter) };
    let frame = frame.ok_or_else(|| MmError::invalid_input("webp: frame outside the file"))?;
    Ok((frame, size))
}

fn features(data: &[u8]) -> Result<ffi::WebPBitstreamFeatures> {
    // SAFETY: an all-zero struct of integers; libwebp fills it.
    let mut features: ffi::WebPBitstreamFeatures = unsafe { std::mem::zeroed() };
    // SAFETY: `data` and `features` are valid for the call.
    let status = unsafe { ffi::WebPGetFeatures(data.as_ptr(), data.len(), &mut features) };
    if status != ffi::VP8StatusCode::VP8_STATUS_OK {
        return Err(MmError::invalid_input(format!(
            "webp probe failed: {status:?}"
        )));
    }
    Ok(features)
}

#[cfg(test)]
mod tests {
    /// The parity tables mirror Pillow 12.3, whose wheels bundle libwebp 1.6.0.
    #[test]
    fn vendored_libwebp_is_pillows_version() {
        // SAFETY: the call takes no arguments.
        assert_eq!(unsafe { libwebp_sys::WebPGetDecoderVersion() }, 0x01_06_00);
    }

    #[test]
    fn a_pixel_buffer_that_cannot_be_allocated_is_an_error() {
        let error = super::pixel_buffer(usize::MAX).unwrap_err();
        assert!(matches!(error, crate::MmError::Internal { .. }));
        assert_eq!(error.to_string(), "webp: cannot allocate the pixel buffer");
    }
}
