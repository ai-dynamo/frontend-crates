// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Two-phase service lifecycle and inflight request tracking for HTTP and gRPC servers.
//!
//! Adapted from Dynamo's `dynamo-http-server` lifecycle state machine:
//! `Ready -> Draining -> Stopping`.

use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::task::{Context as TaskContext, Poll};
use std::time::Duration;

use axum::body::{Body, Bytes, HttpBody};
use axum::http::Response;
use http_body::{Frame, SizeHint};
use tokio::sync::Notify;

/// Middleware that echoes `x-request-id` from request to response headers.
pub async fn echo_request_id_header(
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    let x_request_id = request.headers().get("x-request-id").cloned();
    let mut response = next.run(request).await;
    if let Some(value) = x_request_id {
        response.headers_mut().insert("x-request-id", value);
    }
    response
}

/// Lifecycle stage for the frontend server.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ServiceStage {
    /// Admitting new inference requests.
    Ready = 0,
    /// Rejecting new requests while admitted responses drain.
    Draining = 1,
    /// Cancelling remaining work and shutting down.
    Stopping = 2,
}

impl ServiceStage {
    fn as_u8(self) -> u8 {
        self as u8
    }

    fn from_u8(value: u8) -> Self {
        match value {
            0 => Self::Ready,
            1 => Self::Draining,
            _ => Self::Stopping,
        }
    }
}

impl std::fmt::Display for ServiceStage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Ready => f.write_str("ready"),
            Self::Draining => f.write_str("draining"),
            Self::Stopping => f.write_str("stopping"),
        }
    }
}

/// Shared lifecycle stage and inflight request tracker across HTTP and OpenEngine gRPC.
#[derive(Debug)]
pub struct ServiceObserver {
    stage: AtomicU8,
    inflight_inference: AtomicU64,
    inflight_zero: Notify,
}

impl Default for ServiceObserver {
    fn default() -> Self {
        Self {
            stage: AtomicU8::new(ServiceStage::Ready.as_u8()),
            inflight_inference: AtomicU64::new(0),
            inflight_zero: Notify::new(),
        }
    }
}

impl ServiceObserver {
    pub fn stage(&self) -> ServiceStage {
        ServiceStage::from_u8(self.stage.load(Ordering::Acquire))
    }

    pub fn is_ready(&self) -> bool {
        self.stage() == ServiceStage::Ready
    }

    /// Transition `Ready -> Draining`. Returns `true` if this call caused the transition.
    pub fn start_draining(&self) -> bool {
        let moved = self
            .stage
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |stage| {
                (ServiceStage::from_u8(stage) == ServiceStage::Ready)
                    .then_some(ServiceStage::Draining.as_u8())
            });
        if let Ok(previous) = moved {
            tracing::info!(
                previous_stage = ?ServiceStage::from_u8(previous),
                inflight_requests = self.inflight_count(),
                "frontend service entering draining stage"
            );
            true
        } else {
            false
        }
    }

    /// Transition to `Stopping` (monotonic).
    pub fn start_stopping(&self) {
        let moved = self
            .stage
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |stage| {
                (ServiceStage::from_u8(stage) != ServiceStage::Stopping)
                    .then_some(ServiceStage::Stopping.as_u8())
            });
        if let Ok(previous) = moved {
            tracing::info!(
                previous_stage = ?ServiceStage::from_u8(previous),
                inflight_requests = self.inflight_count(),
                "frontend service entering stopping stage"
            );
        }
    }

    /// Acquire a permit tracking one admitted inference request for its entire response lifetime.
    pub fn acquire_inflight(self: &Arc<Self>) -> InflightPermit {
        self.inflight_inference.fetch_add(1, Ordering::Relaxed);
        InflightPermit {
            observer: self.clone(),
        }
    }

    pub fn inflight_count(&self) -> u64 {
        self.inflight_inference.load(Ordering::Acquire)
    }

    /// Wait until all admitted inference permits are dropped or `timeout` elapses.
    pub async fn wait_inflight_zero_or_timeout(&self, timeout: Duration) -> bool {
        tokio::time::timeout(timeout, async {
            loop {
                let notified = self.inflight_zero.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                if self.inflight_count() == 0 {
                    return;
                }
                notified.await;
            }
        })
        .await
        .is_ok()
    }
}

/// RAII permit keeping an admitted inference request counted until dropped.
#[derive(Debug)]
pub struct InflightPermit {
    observer: Arc<ServiceObserver>,
}

impl Drop for InflightPermit {
    fn drop(&mut self) {
        if self
            .observer
            .inflight_inference
            .fetch_sub(1, Ordering::AcqRel)
            == 1
        {
            self.observer.inflight_zero.notify_waiters();
        }
    }
}

struct TrackedBody {
    inner: Body,
    _permit: InflightPermit,
}

impl HttpBody for TrackedBody {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        Pin::new(&mut self.inner).poll_frame(cx)
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
}

/// Attach `permit` to an HTTP response body so it stays alive until the stream finishes or drops.
pub fn track_inflight_response(response: Response<Body>, permit: InflightPermit) -> Response<Body> {
    response.map(|inner| {
        Body::new(TrackedBody {
            inner,
            _permit: permit,
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn service_stage_transitions_are_monotonic() {
        let observer = ServiceObserver::default();
        assert_eq!(observer.stage(), ServiceStage::Ready);
        assert!(observer.is_ready());

        assert!(observer.start_draining());
        assert!(!observer.start_draining());
        assert_eq!(observer.stage(), ServiceStage::Draining);
        assert!(!observer.is_ready());

        observer.start_stopping();
        assert_eq!(observer.stage(), ServiceStage::Stopping);
        assert!(!observer.start_draining());
        assert_eq!(observer.stage(), ServiceStage::Stopping);
    }

    #[tokio::test]
    async fn wait_inflight_wakes_when_last_permit_drops() {
        let observer = Arc::new(ServiceObserver::default());
        let p1 = observer.acquire_inflight();
        let p2 = observer.acquire_inflight();
        assert_eq!(observer.inflight_count(), 2);

        let obs = observer.clone();
        let waiter = tokio::spawn(async move {
            obs.wait_inflight_zero_or_timeout(Duration::from_secs(2))
                .await
        });

        drop(p1);
        tokio::task::yield_now().await;
        assert_eq!(observer.inflight_count(), 1);
        drop(p2);

        assert!(waiter.await.unwrap());
        assert_eq!(observer.inflight_count(), 0);
    }
}
