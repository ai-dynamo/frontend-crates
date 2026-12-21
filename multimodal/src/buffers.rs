// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Large buffers kept between calls.
//!
//! The feature tensor is the largest buffer of a call: a 3840x2160 Qwen image
//! writes 196 MB. Decoded pixels and resize planes come next. Each fresh
//! buffer costs one page fault per page on its first write. A caller that
//! gives its outputs back with [`recycle`], and its decoded media with
//! [`recycle_media`], lets the next call write into pages that are already
//! mapped. The pool keeps nothing until the first such call, so a caller that
//! does neither gets the allocations it had without the pool.
//!
//! The pool keeps only the buffers it handed out. A buffer that another
//! producer allocated goes back to the allocator, which reuses it for that
//! producer's next call.

use std::collections::{TryReserveError, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};

use crate::processor::{DecodedMedia, ProcessedItem, TensorData};

/// The idle capacity the pools keep together, in bytes. A buffer given back
/// past it is freed.
const BOUND: usize = 640 << 20;
/// A buffer under this many bytes stays with the allocator, which reuses it
/// without page faults.
const SMALLEST: usize = 256 << 10;
/// The handed-out buffers a pool remembers; it forgets the oldest past this.
const OUT: usize = 256;

/// The idle bytes of every pool.
static HELD: AtomicUsize = AtomicUsize::new(0);
/// Set by the first [`recycle`] or [`recycle_media`].
static KEEP: AtomicBool = AtomicBool::new(false);

pub(crate) struct Pool<T> {
    idle: Vec<Vec<T>>,
    /// Address and capacity of each buffer handed out and not given back.
    out: VecDeque<(usize, usize)>,
}

/// An element type with a pool of its own.
///
/// # Safety
///
/// All-zero bytes must be a valid value, equal to `Default::default()`.
pub(crate) unsafe trait Pooled: Copy + Default + Send + 'static {
    fn pool() -> &'static Mutex<Pool<Self>>;
}

macro_rules! pooled {
    ($($t:ty),*) => {$(
        // SAFETY: all-zero bytes are 0 or 0.0, the type's default.
        unsafe impl Pooled for $t {
            fn pool() -> &'static Mutex<Pool<$t>> {
                static POOL: Mutex<Pool<$t>> = Mutex::new(Pool {
                    idle: Vec::new(),
                    out: VecDeque::new(),
                });
                &POOL
            }
        }
    )*};
}

pooled!(u8, u16, f32);

fn pool<T: Pooled>() -> std::sync::MutexGuard<'static, Pool<T>> {
    T::pool().lock().unwrap_or_else(PoisonError::into_inner)
}

fn id<T>(buf: &Vec<T>) -> (usize, usize) {
    (buf.as_ptr() as usize, buf.capacity())
}

fn bytes<T>(buf: &Vec<T>) -> usize {
    buf.capacity() * size_of::<T>()
}

/// Give the tensor buffers of `items` to the next calls of any processor.
pub fn recycle(items: impl IntoIterator<Item = ProcessedItem>) {
    KEEP.store(true, Ordering::Relaxed);
    for item in items {
        let tensors = std::iter::once(item.feature).chain(item.aux.into_iter().map(|(_, t)| t));
        for tensor in tensors {
            match tensor.data {
                TensorData::F32(buf) => give_back(buf),
                TensorData::Bf16(buf) => give_back(buf),
                _ => {}
            }
        }
    }
}

/// Give the pixel buffers of decoded `media` to the next decodes.
pub fn recycle_media(media: impl IntoIterator<Item = DecodedMedia>) {
    KEEP.store(true, Ordering::Relaxed);
    for media in media {
        match media {
            DecodedMedia::Image { rgb: buf, .. }
            | DecodedMedia::ImageRgba { rgba: buf, .. }
            | DecodedMedia::Video { rgb: buf, .. } => give_back(buf),
            DecodedMedia::Audio { samples, .. } => give_back(samples),
        }
    }
}

/// Free every idle buffer, for a caller that wants the memory back.
pub fn release() {
    fn drain<T: Pooled>() {
        let idle = std::mem::take(&mut pool::<T>().idle);
        HELD.fetch_sub(idle.iter().map(bytes).sum(), Ordering::Relaxed);
    }
    drain::<u8>();
    drain::<u16>();
    drain::<f32>();
}

/// Keep `buf` for a later take when the pool handed it out.
pub(crate) fn give_back<T: Pooled>(buf: Vec<T>) {
    let size = bytes(&buf);
    if !KEEP.load(Ordering::Relaxed) || !(SMALLEST..=BOUND).contains(&size) {
        return;
    }
    let mut pool = pool::<T>();
    let Some(at) = pool.out.iter().position(|&out| out == id(&buf)) else {
        return;
    };
    pool.out.remove(at);
    if pool.idle.try_reserve(1).is_err() {
        return;
    }
    let fits = HELD.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |held| {
        (held + size <= BOUND).then_some(held + size)
    });
    if fits.is_ok() {
        pool.idle.push(buf);
    }
}

/// Free `buf` without keeping it, for a producer whose decode failed.
pub(crate) fn discard<T: Pooled>(buf: Vec<T>) {
    pool::<T>().out.retain(|&out| out != id(&buf));
}

fn kept<T>(pool: &mut Pool<T>, len: usize) -> Option<Vec<T>> {
    let (at, _) = (pool.idle.iter().enumerate())
        .filter(|(_, b)| (len..=len.saturating_mul(2)).contains(&b.capacity()))
        .min_by_key(|(_, b)| b.capacity())?;
    let buf = pool.idle.swap_remove(at);
    HELD.fetch_sub(bytes(&buf), Ordering::Relaxed);
    Some(buf)
}

fn reserved<T>(len: usize) -> Result<Vec<T>, TryReserveError> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(len)?;
    Ok(buf)
}

/// `len` zeros. Fresh pages from the allocator are zero already, so a large
/// buffer costs no write here.
fn zeroed<T: Pooled>(len: usize) -> Result<Vec<T>, TryReserveError> {
    if let Ok(layout) = std::alloc::Layout::array::<T>(len)
        && layout.size() > 0
    {
        // SAFETY: the layout is not zero-sized.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if !ptr.is_null() {
            // SAFETY: the global allocator gave `ptr` this layout, and `Pooled`
            // makes all-zero bytes a valid `T`.
            return Ok(unsafe { Vec::from_raw_parts(ptr.cast(), len, len) });
        }
    }
    let mut buf = reserved(len)?;
    buf.resize(len, T::default());
    Ok(buf)
}

/// A buffer for `len` values, and whether the pool kept it from an earlier call.
fn kept_or_fresh<T: Pooled>(
    len: usize,
    fresh: fn(usize) -> Result<Vec<T>, TryReserveError>,
) -> Result<(Vec<T>, bool), TryReserveError> {
    // Idle buffers must not fail an allocation that succeeds without them.
    let alloc = || {
        fresh(len).or_else(|error| {
            if std::alloc::Layout::array::<T>(len).is_err() {
                return Err(error);
            }
            release();
            fresh(len)
        })
    };
    if len.saturating_mul(size_of::<T>()) < SMALLEST {
        return Ok((alloc()?, false));
    }
    // Track every checkout, so that the first recycle keeps what it gives back.
    let kept = KEEP
        .load(Ordering::Relaxed)
        .then(|| kept(&mut pool::<T>(), len))
        .flatten();
    let was_kept = kept.is_some();
    let buf = match kept {
        Some(buf) => buf,
        None => alloc()?,
    };
    let mut pool = pool::<T>();
    if pool.out.len() == OUT {
        pool.out.pop_front();
    }
    // An untracked buffer goes back to the allocator when it is given back.
    if pool.out.try_reserve(1).is_ok() {
        pool.out.push_back(id(&buf));
    }
    Ok((buf, was_kept))
}

/// An empty buffer with room for `len` values, for a producer that appends
/// them or writes its spare capacity.
pub(crate) fn try_empty<T: Pooled>(len: usize) -> Result<Vec<T>, TryReserveError> {
    let (mut buf, _) = kept_or_fresh(len, reserved)?;
    buf.clear();
    Ok(buf)
}

/// `len` values for a producer that writes every one: zeros in a fresh
/// buffer, a previous call's values in a kept one.
pub(crate) fn try_dirty<T: Pooled>(len: usize) -> Result<Vec<T>, TryReserveError> {
    let (mut buf, _) = kept_or_fresh(len, zeroed)?;
    buf.truncate(len);
    buf.resize(len, T::default());
    Ok(buf)
}

/// `len` zeros, for a producer that may leave some values unwritten.
pub(crate) fn try_zeroed<T: Pooled>(len: usize) -> Result<Vec<T>, TryReserveError> {
    let (mut buf, kept) = kept_or_fresh(len, zeroed)?;
    buf.truncate(len);
    if kept {
        buf.fill(T::default());
    }
    buf.resize(len, T::default());
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pool_keeps_nothing_before_a_recycle_then_serves_the_next_take() {
        let len = 9_999_991;
        give_back(try_dirty::<f32>(len).unwrap());
        assert!(pool::<f32>().idle.is_empty());

        let mut buf = try_dirty::<f32>(len).unwrap();
        buf[len - 1] = 7.0;
        let at = buf.as_ptr();
        recycle(Vec::new());
        give_back(buf);
        let again = try_dirty::<f32>(len).unwrap();
        assert_eq!((again.as_ptr(), again[len - 1]), (at, 7.0));
        give_back(again);
        let zeros = try_zeroed::<f32>(len).unwrap();
        assert_eq!((zeros.as_ptr(), zeros[len - 1]), (at, 0.0));

        let foreign = vec![0.0f32; len];
        let at = foreign.as_ptr();
        give_back(foreign);
        assert!(pool::<f32>().idle.iter().all(|b| b.as_ptr() != at));
    }
}
