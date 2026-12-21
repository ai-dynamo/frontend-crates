// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Large buffers kept between calls.
//!
//! The feature tensor is the largest buffer of a call: a 3840x2160 Qwen image
//! writes 196 MB. Decoded pixels and resize planes come next. Each fresh
//! buffer costs one page fault per page on its first write. A caller that sets
//! an idle limit with [`set_idle_limit`] or `DYN_MM_BUFFER_POOL_MB`, and gives
//! its outputs back with [`recycle_processed_items`] and its decoded media with
//! [`recycle_decoded_media`], lets the next call write into pages that are
//! already mapped. The default limit is 0 and the pool keeps nothing before the
//! first give-back, so a caller that does not do both gets the allocations it
//! had without the pool. The first give-back also turns on a cache of resize
//! coefficients (at most 8 MiB), which only an explicit limit of 0 turns off.
//!
//! The pool keeps only the buffers it handed out. A buffer that another
//! producer allocated goes back to the allocator, which reuses it for that
//! producer's next call.

use std::collections::TryReserveError;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

use crate::processor::{DecodedMedia, ProcessedItem, TensorData};

/// The idle bytes the pools keep together unless [`set_idle_limit`] or
/// `DYN_MM_BUFFER_POOL_MB` sets another limit. A buffer given back past the
/// limit is freed.
const DEFAULT_LIMIT: usize = 0;
/// The limit from [`set_idle_limit`]; `usize::MAX` until its first call.
static LIMIT: AtomicUsize = AtomicUsize::new(usize::MAX);
/// A buffer under this many bytes stays with the allocator, which reuses it
/// without page faults.
const SMALLEST: usize = 256 << 10;
/// The idle buffers a pool keeps at most, and the handed-out buffers it
/// remembers; it forgets the oldest past this.
const SLOTS: usize = 256;

/// The idle bytes of every pool.
static HELD: AtomicUsize = AtomicUsize::new(0);
/// Set by the first [`recycle_processed_items`] or [`recycle_decoded_media`].
static KEEP: AtomicBool = AtomicBool::new(false);
/// Held while a buffer is admitted and while [`set_idle_limit`] swaps the
/// limit, so the setter sees the admitted bytes or the giver sees the new limit.
static ADMIT: Mutex<()> = Mutex::new(());

/// Both lists are inline, so that an empty pool leaves nothing on the heap.
pub(crate) struct Pool<T> {
    /// A slot with no capacity is free.
    idle: [Vec<T>; SLOTS],
    /// Address and capacity of each buffer handed out and not given back: empty slots,
    /// then the oldest first.
    out: [(usize, usize); SLOTS],
}

impl<T> Pool<T> {
    const EMPTY: Self = Self {
        idle: [const { Vec::new() }; SLOTS],
        out: [(0, 0); SLOTS],
    };

    fn track(&mut self, buf: &Vec<T>) {
        self.out.rotate_left(1);
        self.out[SLOTS - 1] = id(buf);
    }

    /// Forget `buf`; false when the pool did not hand it out.
    fn untrack(&mut self, buf: &Vec<T>) -> bool {
        let Some(at) = self.out.iter().position(|&out| out == id(buf)) else {
            return false;
        };
        self.out[at] = (0, 0);
        self.out[..=at].rotate_right(1);
        true
    }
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
                static POOL: Mutex<Pool<$t>> = Mutex::new(Pool::EMPTY);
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

/// Give the tensor buffers of `items` to the next calls of any processor, up to
/// the limit of [`set_idle_limit`], and turn on its cache of resize coefficients.
pub fn recycle_processed_items(items: impl IntoIterator<Item = ProcessedItem>) {
    keep();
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

/// Give the pixel buffers of decoded `media` to the next decodes, up to the
/// limit of [`set_idle_limit`], and turn on its cache of resize coefficients.
pub fn recycle_decoded_media(media: impl IntoIterator<Item = DecodedMedia>) {
    keep();
    for media in media {
        match media {
            DecodedMedia::Image { rgb: buf, .. }
            | DecodedMedia::ImageRgba { rgba: buf, .. }
            | DecodedMedia::Video { rgb: buf, .. } => give_back(buf),
            DecodedMedia::Audio { samples, .. } => give_back(samples),
        }
    }
}

/// Keep at most `bytes` of idle buffers, and free them all when more are idle.
/// The last call wins over `DYN_MM_BUFFER_POOL_MB` (MiB) and the default of 0,
/// which keeps none. An explicit 0, from this call or the variable, also turns
/// off the cache of resize coefficients (at most 8 MiB), which the first
/// give-back turns on.
pub fn set_idle_limit(bytes: usize) {
    let held = {
        let _admit = ADMIT.lock().unwrap_or_else(PoisonError::into_inner);
        LIMIT.store(bytes.min(usize::MAX - 1), Ordering::Relaxed);
        HELD.load(Ordering::Relaxed)
    };
    if held > bytes || bytes == 0 {
        release();
    }
}

/// Whether small tables can stay between calls: a give-back ran, and the caller
/// did not set the limit to 0.
pub(crate) fn keeps_tables() -> bool {
    KEEP.load(Ordering::Acquire) && explicit_limit() != Some(0)
}

fn keep() {
    // Read the environment here: give_back also runs when an allocation fails.
    limit();
    KEEP.store(true, Ordering::Release);
}

/// The first call reads the environment, which allocates and can abort, so call
/// this before a request holds memory.
pub(crate) fn limit() -> usize {
    explicit_limit().unwrap_or(DEFAULT_LIMIT)
}

/// The limit that the caller or the environment sets.
fn explicit_limit() -> Option<usize> {
    static ENV: OnceLock<Option<usize>> = OnceLock::new();
    match LIMIT.load(Ordering::Relaxed) {
        usize::MAX => *ENV.get_or_init(|| env_limit(std::env::var("DYN_MM_BUFFER_POOL_MB").ok())),
        set => Some(set),
    }
}

/// The limit for a `DYN_MM_BUFFER_POOL_MB` value; `None` when it is unset or
/// not a whole number.
fn env_limit(mib: Option<String>) -> Option<usize> {
    let mib = mib?.trim().parse::<usize>().ok()?;
    Some(mib.saturating_mul(1 << 20).min(usize::MAX - 1))
}

/// Free every idle buffer and kept coefficient table.
pub(crate) fn release() {
    fn drain<T: Pooled>() {
        let idle = std::mem::replace(&mut pool::<T>().idle, [const { Vec::new() }; SLOTS]);
        HELD.fetch_sub(idle.iter().map(bytes).sum(), Ordering::Relaxed);
    }
    drain::<u8>();
    drain::<u16>();
    drain::<f32>();
    crate::image::resize::forget_kept_coeffs();
}

/// Keep `buf` for a later take when the pool handed it out.
pub(crate) fn give_back<T: Pooled>(buf: Vec<T>) {
    let size = bytes(&buf);
    if !KEEP.load(Ordering::Acquire) || size < SMALLEST {
        return;
    }
    let mut pool = pool::<T>();
    if !pool.untrack(&buf) {
        return;
    }
    let Some(slot) = pool.idle.iter_mut().find(|slot| slot.capacity() == 0) else {
        return;
    };
    let admit = ADMIT.lock().unwrap_or_else(PoisonError::into_inner);
    let held = HELD.load(Ordering::Relaxed);
    if held.checked_add(size).is_some_and(|held| held <= limit()) {
        HELD.fetch_add(size, Ordering::Relaxed);
        drop(admit);
        *slot = buf;
    }
}

/// Free `buf` without keeping it, for a producer whose decode failed.
pub(crate) fn discard<T: Pooled>(buf: Vec<T>) {
    pool::<T>().untrack(&buf);
}

/// An idle buffer of exactly `len` values: a larger one would hold memory that
/// the caller's next allocation may need.
fn kept<T>(pool: &mut Pool<T>, len: usize) -> Option<Vec<T>> {
    let buf = std::mem::take((pool.idle.iter_mut()).find(|b| b.capacity() == len)?);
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
    // At a limit of 0 no give-back keeps a buffer, so there is nothing to track.
    if len.saturating_mul(size_of::<T>()) < SMALLEST || limit() == 0 {
        return Ok((alloc()?, false));
    }
    // Track every checkout, so that the first give-back can keep it.
    let kept = KEEP
        .load(Ordering::Relaxed)
        .then(|| kept(&mut pool::<T>(), len))
        .flatten();
    let was_kept = kept.is_some();
    let buf = match kept {
        Some(buf) => buf,
        None => alloc()?,
    };
    pool::<T>().track(&buf);
    Ok((buf, was_kept))
}

/// A buffer with room for `len` values that holds a previous call's values
/// when the pool kept one, for a producer that overwrites them.
pub(crate) fn try_kept<T: Pooled>(len: usize) -> Result<Vec<T>, TryReserveError> {
    kept_or_fresh(len, reserved).map(|(buf, _)| buf)
}

/// Grow `buf` to room for `len` values. A pool that keeps buffers lends a
/// replacement; otherwise `buf` grows in place, so that two buffers are not both live.
#[cfg(feature = "audio-decode")]
pub(crate) fn try_grow<T: Pooled>(buf: &mut Vec<T>, len: usize) -> Result<(), TryReserveError> {
    if KEEP.load(Ordering::Acquire)
        && limit() > 0
        && let Ok(mut grown) = try_kept(len)
    {
        grown.clear();
        grown.extend_from_slice(buf);
        *buf = grown;
        return Ok(());
    }
    let lent = id(buf);
    let additional = len.saturating_sub(buf.len());
    if buf.try_reserve_exact(additional).is_err() {
        release();
        buf.try_reserve_exact(additional)?;
    }
    if id(buf) != lent
        && let Some(out) = pool::<T>().out.iter_mut().find(|out| **out == lent)
    {
        *out = id(buf);
    }
    Ok(())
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
    use std::sync::Barrier;

    use super::*;

    /// Serializes the tests that change `KEEP` or the limit.
    static SERIAL: Mutex<()> = Mutex::new(());
    /// An idle limit above every buffer that the tests give back.
    const ROOM: usize = 640 << 20;

    fn idle<T: Pooled>() -> usize {
        (pool::<T>().idle.iter())
            .filter(|b| b.capacity() > 0)
            .count()
    }

    fn all_idle() -> usize {
        idle::<u8>() + idle::<u16>() + idle::<f32>()
    }

    #[test]
    fn the_pool_keeps_nothing_before_a_recycle_then_serves_the_next_take() {
        let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
        KEEP.store(false, Ordering::Relaxed);
        set_idle_limit(ROOM);
        let len = 9_999_991;
        give_back(try_dirty::<f32>(len).unwrap());
        assert_eq!(idle::<f32>(), 0);

        let mut buf = try_dirty::<f32>(len).unwrap();
        buf[len - 1] = 7.0;
        let at = buf.as_ptr();
        recycle_processed_items(Vec::new());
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

        let kept = zeros.as_ptr();
        give_back(zeros);
        assert!(pool::<f32>().idle.iter().any(|b| b.as_ptr() == kept));
        set_idle_limit(0);
        assert_eq!(idle::<f32>(), 0);
        give_back(try_dirty::<f32>(len).unwrap());
        assert_eq!(idle::<f32>(), 0);
        let untracked = try_dirty::<f32>(len - 1).unwrap();
        assert!(!pool::<f32>().out.contains(&id(&untracked)));
        LIMIT.store(usize::MAX, Ordering::Relaxed);
    }

    #[test]
    fn a_smaller_take_gets_no_spare_capacity_from_a_kept_buffer() {
        let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
        set_idle_limit(ROOM);
        recycle_processed_items(Vec::new());
        let len = 1024 * 256 * 3;
        give_back(try_dirty::<u8>(len).unwrap());
        let smaller = 513 * 256 * 3;
        assert_eq!(try_empty::<u8>(smaller).unwrap().capacity(), smaller);
        LIMIT.store(usize::MAX, Ordering::Relaxed);
    }

    #[test]
    fn a_full_pool_frees_the_next_buffer() {
        let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
        set_idle_limit(0);
        set_idle_limit(ROOM);
        recycle_processed_items(Vec::new());
        for extra in 0..=SLOTS {
            give_back(try_dirty::<u8>(SMALLEST + extra).unwrap());
        }
        assert_eq!(idle::<u8>(), SLOTS);
        set_idle_limit(0);
        assert_eq!((idle::<u8>(), HELD.load(Ordering::Relaxed)), (0, 0));
        LIMIT.store(usize::MAX, Ordering::Relaxed);
    }

    #[test]
    fn no_buffer_is_idle_after_set_idle_limit_zero_returns_during_give_backs() {
        let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
        recycle_processed_items(Vec::new());
        for _ in 0..500 {
            set_idle_limit(ROOM);
            let bufs: Vec<Vec<u8>> = (0..8).map(|_| try_dirty::<u8>(SMALLEST).unwrap()).collect();
            let start = Barrier::new(bufs.len() + 1);
            std::thread::scope(|s| {
                for buf in bufs {
                    let start = &start;
                    s.spawn(move || {
                        start.wait();
                        give_back(buf);
                    });
                }
                start.wait();
                set_idle_limit(0);
                assert_eq!(all_idle(), 0);
            });
            assert_eq!(all_idle(), 0);
        }
        LIMIT.store(usize::MAX, Ordering::Relaxed);
    }

    #[test]
    fn tables_stay_by_default_after_a_give_back_until_the_limit_is_set_to_zero() {
        let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
        if std::env::var_os("DYN_MM_BUFFER_POOL_MB").is_some() {
            return;
        }
        KEEP.store(false, Ordering::Relaxed);
        LIMIT.store(usize::MAX, Ordering::Relaxed);
        assert!(!keeps_tables());
        recycle_processed_items(Vec::new());
        assert_eq!((limit(), keeps_tables()), (0, true));
        set_idle_limit(0);
        assert!(!keeps_tables());
        LIMIT.store(usize::MAX, Ordering::Relaxed);
    }

    #[test]
    fn the_env_limit_is_whole_mib_or_none() {
        assert_eq!(env_limit(None), None);
        assert_eq!(env_limit(Some(" 512 ".into())), Some(512 << 20));
        assert_eq!(env_limit(Some("0".into())), Some(0));
        assert_eq!(env_limit(Some("1.5".into())), None);
        assert_eq!(env_limit(Some("-1".into())), None);
    }
}
