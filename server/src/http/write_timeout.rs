// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Connection-level write-idle and transfer timeouts, adapted from Dynamo's `dynamo-http-server`.

use std::collections::BTreeMap;
use std::future::Future;
use std::io;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::{Context, Poll};
use std::time::Duration;

use futures::task::AtomicWaker;
use parking_lot::Mutex;
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::time::{Instant, Sleep};

#[derive(Clone, Default)]
pub struct ConnectionDeadline(Arc<Deadlines>);

#[derive(Default)]
struct Deadlines {
    transfers: Mutex<BTreeMap<Instant, usize>>,
    is_active: AtomicBool,
    waker: AtomicWaker,
}

impl ConnectionDeadline {
    pub fn start(&self, timeout: Duration) -> TransferDeadline {
        let now = Instant::now();
        let deadline = now
            .checked_add(timeout)
            .unwrap_or_else(|| now + Duration::from_secs(600));
        *self.0.transfers.lock().entry(deadline).or_default() += 1;
        self.0.is_active.store(true, Ordering::Release);
        self.0.waker.wake();
        TransferDeadline {
            connection: self.clone(),
            deadline,
        }
    }

    fn next(&self, cx: &mut Context<'_>) -> Option<Instant> {
        self.0.waker.register(cx.waker());
        if !self.0.is_active.load(Ordering::Acquire) {
            return None;
        }
        self.0
            .transfers
            .lock()
            .first_key_value()
            .map(|(deadline, _)| *deadline)
    }
}

pub struct TransferDeadline {
    connection: ConnectionDeadline,
    deadline: Instant,
}

impl Drop for TransferDeadline {
    fn drop(&mut self) {
        let mut transfers = self.connection.0.transfers.lock();
        if let Some(count) = transfers.get_mut(&self.deadline) {
            *count -= 1;
            if *count == 0 {
                transfers.remove(&self.deadline);
            }
        }
        self.connection
            .0
            .is_active
            .store(!transfers.is_empty(), Ordering::Release);
        drop(transfers);
        self.connection.0.waker.wake();
    }
}

#[derive(Clone)]
pub(crate) struct ConnectionService<S> {
    inner: S,
    deadline: ConnectionDeadline,
}

impl<S> ConnectionService<S> {
    pub(crate) fn new(inner: S, deadline: ConnectionDeadline) -> Self {
        Self { inner, deadline }
    }
}

impl<S, B> tower::Service<axum::http::Request<B>> for ConnectionService<S>
where
    S: tower::Service<axum::http::Request<B>>,
{
    type Response = S::Response;
    type Error = S::Error;
    type Future = S::Future;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    #[inline]
    fn call(&mut self, mut request: axum::http::Request<B>) -> Self::Future {
        request.extensions_mut().insert(self.deadline.clone());
        self.inner.call(request)
    }
}

pub(crate) struct WriteTimeoutIo<I> {
    inner: I,
    timeout: Duration,
    stalled: Option<Pin<Box<Sleep>>>,
    is_write_pending: bool,
    expired: bool,
    connection_deadline: ConnectionDeadline,
    transfer_timer: Option<Pin<Box<Sleep>>>,
}

impl<I> WriteTimeoutIo<I> {
    pub(crate) fn new(
        inner: I,
        timeout: Duration,
        connection_deadline: ConnectionDeadline,
    ) -> Self {
        Self {
            inner,
            timeout,
            stalled: None,
            is_write_pending: false,
            expired: false,
            connection_deadline,
            transfer_timer: None,
        }
    }

    fn check_timeout(&mut self, cx: &mut Context<'_>) -> io::Result<()> {
        if let Some(deadline) = self.connection_deadline.next(cx) {
            let timer = self
                .transfer_timer
                .get_or_insert_with(|| Box::pin(tokio::time::sleep_until(deadline)));
            if timer.deadline() != deadline {
                timer.as_mut().reset(deadline);
            }
            if timer.as_mut().poll(cx).is_ready() {
                self.expired = true;
            }
        } else {
            self.transfer_timer = None;
        }
        if self
            .stalled
            .as_mut()
            .is_some_and(|timer| timer.as_mut().poll(cx).is_ready())
        {
            self.expired = true;
        }
        if self.expired {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "Frontend connection transfer deadline expired",
            ));
        }
        Ok(())
    }

    fn start_timer(&mut self, cx: &mut Context<'_>) {
        let timer = self
            .stalled
            .get_or_insert_with(|| Box::pin(tokio::time::sleep(self.timeout)));
        let _ = timer.as_mut().poll(cx);
    }

    fn track_write(&mut self, cx: &mut Context<'_>, result: &Poll<io::Result<usize>>) {
        match result {
            Poll::Pending => {
                self.is_write_pending = true;
                self.start_timer(cx);
            }
            Poll::Ready(Ok(written)) if *written > 0 => {
                self.is_write_pending = false;
                self.stalled = None;
            }
            _ => {}
        }
    }

    fn track_flush(&mut self, cx: &mut Context<'_>, result: &Poll<io::Result<()>>) {
        match result {
            Poll::Pending => self.start_timer(cx),
            Poll::Ready(Ok(())) if !self.is_write_pending => self.stalled = None,
            _ => {}
        }
    }
}

impl<I: AsyncRead + Unpin> AsyncRead for WriteTimeoutIo<I> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        self.check_timeout(cx)?;
        Pin::new(&mut self.inner).poll_read(cx, buf)
    }
}

impl<I: AsyncWrite + Unpin> AsyncWrite for WriteTimeoutIo<I> {
    #[inline]
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        self.check_timeout(cx)?;
        let result = Pin::new(&mut self.inner).poll_write(cx, buf);
        self.track_write(cx, &result);
        result
    }

    #[inline]
    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        self.check_timeout(cx)?;
        let result = Pin::new(&mut self.inner).poll_write_vectored(cx, bufs);
        self.track_write(cx, &result);
        result
    }

    fn is_write_vectored(&self) -> bool {
        self.inner.is_write_vectored()
    }

    #[inline]
    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        self.check_timeout(cx)?;
        let result = Pin::new(&mut self.inner).poll_flush(cx);
        self.track_flush(cx, &result);
        result
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        self.check_timeout(cx)?;
        let result = Pin::new(&mut self.inner).poll_shutdown(cx);
        self.track_flush(cx, &result);
        result
    }
}
