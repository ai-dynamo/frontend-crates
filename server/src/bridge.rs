// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Zero-boilerplate channel bridge for synchronous or dedicated-thread GPU schedulers.
//!
//! Designed for custom engines (e.g. a Rust `resin-core` + `cutile` loop) whose scheduler
//! owns GPU state on a dedicated OS thread:
//!
//! ```no_run
//! use dynamo_server::{EngineInfo, FinishReason, SchedulerBridge};
//!
//! let info = EngineInfo::new("my-engine", "Qwen/Qwen3-0.6B", 4096);
//! let (engine, mut rx, handle) = SchedulerBridge::new(info, 256);
//!
//! std::thread::spawn(move || {
//!     while let Some(req) = rx.blocking_recv() {
//!         if req.is_cancelled() {
//!             req.finish(FinishReason::Cancelled, None);
//!             continue;
//!         }
//!         // Feed req.request.input into your scheduler and stream tokens back:
//!         req.send_token(42);
//!         req.finish(FinishReason::Stop, None);
//!     }
//! });
//! ```

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use parking_lot::RwLock;
use tokio::sync::{broadcast, mpsc};
use tokio_stream::StreamExt;
use tokio_stream::wrappers::BroadcastStream;
use tokio_util::sync::CancellationToken;

use crate::engine::{
    EngineError, EngineHealth, EngineInfo, EngineLoad, FinishReason, GenerateOutput,
    GenerateRequest, GenerateStream, GenerationUsage, InferenceEngine, KvCacheEvent, KvEventBatch,
    KvEventStream,
};

const DEFAULT_TOKEN_CHANNEL_CAPACITY: usize = 256;
const DEFAULT_KV_EVENT_CHANNEL_CAPACITY: usize = 1024;

/// A single request delivered to your scheduler loop.
pub struct ScheduledRequest {
    pub request: GenerateRequest,
    cancel: CancellationToken,
    tx: mpsc::Sender<Result<GenerateOutput, EngineError>>,
}

impl ScheduledRequest {
    /// Returns `true` when the client disconnected, `Control.Abort` fired, or the server stopped.
    pub fn is_cancelled(&self) -> bool {
        self.cancel.is_cancelled()
    }

    /// Access the underlying cancellation token (e.g. for `tokio::select!`).
    pub fn cancel_token(&self) -> &CancellationToken {
        &self.cancel
    }

    /// Push one generated token ID to the client stream. Returns `false` if the client dropped.
    pub fn send_token(&self, token_id: u32) -> bool {
        self.send_chunk(GenerateOutput::token(token_id))
    }

    /// Push raw text (when running without a tokenizer). Returns `false` if the client dropped.
    pub fn send_text(&self, text: impl Into<String>) -> bool {
        self.send_chunk(GenerateOutput::text(text))
    }

    /// Push an arbitrary [`GenerateOutput`] chunk. Returns `false` if the client dropped.
    pub fn send_chunk(&self, output: GenerateOutput) -> bool {
        match self.tx.try_send(Ok(output)) {
            Ok(()) => true,
            Err(mpsc::error::TrySendError::Full(item)) => self.tx.blocking_send(item).is_ok(),
            Err(mpsc::error::TrySendError::Closed(_)) => false,
        }
    }

    /// Async variant of [`Self::send_chunk`] for async schedulers.
    pub async fn send_chunk_async(&self, output: GenerateOutput) -> bool {
        self.tx.send(Ok(output)).await.is_ok()
    }

    /// Emit the terminal completion chunk and close the stream.
    pub fn finish(self, reason: FinishReason, usage: Option<GenerationUsage>) {
        let _ = self.send_chunk(GenerateOutput::finished(reason, usage));
    }

    /// Async variant of [`Self::finish`].
    pub async fn finish_async(self, reason: FinishReason, usage: Option<GenerationUsage>) {
        let _ = self
            .tx
            .send(Ok(GenerateOutput::finished(reason, usage)))
            .await;
    }

    /// Emit a terminal error and close the stream.
    pub fn fail(self, err: EngineError) {
        match self.tx.try_send(Err(err)) {
            Ok(()) => {}
            Err(mpsc::error::TrySendError::Full(item)) => {
                let _ = self.tx.blocking_send(item);
            }
            Err(mpsc::error::TrySendError::Closed(_)) => {}
        }
    }
}

struct BridgeShared {
    info: EngineInfo,
    ready: AtomicBool,
    load: RwLock<Option<EngineLoad>>,
    kv_seq: AtomicU64,
    kv_tx: Option<broadcast::Sender<KvEventBatch>>,
    shutdown: CancellationToken,
}

/// Side handle held by the scheduler loop to publish live load, KV events, and readiness.
#[derive(Clone)]
pub struct BridgeHandle {
    shared: Arc<BridgeShared>,
}

impl BridgeHandle {
    /// Update the live load snapshot returned by `/metrics` and OpenEngine `Control.GetLoad`.
    pub fn update_load(&self, load: EngineLoad) {
        *self.shared.load.write() = Some(load);
    }

    /// Mark the engine ready or not ready for `/ready` and OpenEngine `Control.Health`.
    pub fn set_ready(&self, ready: bool) {
        self.shared.ready.store(ready, Ordering::Release);
    }

    /// Broadcast a batch of KV cache events to OpenEngine `SubscribeKvEvents` subscribers.
    ///
    /// Automatically assigns a monotonic sequence number and wall-clock timestamp.
    pub fn publish_kv_events(&self, data_parallel_rank: u32, events: Vec<KvCacheEvent>) {
        if events.is_empty() {
            return;
        }
        let Some(kv_tx) = &self.shared.kv_tx else {
            return;
        };
        let sequence_number = self.shared.kv_seq.fetch_add(1, Ordering::Relaxed) + 1;
        let timestamp_unix_nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let _ = kv_tx.send(KvEventBatch {
            sequence_number,
            timestamp_unix_nanos,
            data_parallel_rank,
            events,
        });
    }

    /// Token cancelled when the server initiates graceful shutdown (SIGTERM or `Control.Shutdown`).
    pub fn shutdown_token(&self) -> CancellationToken {
        self.shared.shutdown.clone()
    }
}

/// Channel-backed [`InferenceEngine`] implementation paired with an `mpsc::Receiver<ScheduledRequest>`.
pub struct SchedulerBridge {
    shared: Arc<BridgeShared>,
    request_tx: mpsc::Sender<ScheduledRequest>,
    token_channel_capacity: usize,
}

impl SchedulerBridge {
    /// Create a bridge with `queue_capacity` buffered pending requests.
    ///
    /// Returns `(engine, request_rx, handle)`:
    /// - Pass `engine` to [`crate::FrontendServer::builder`].
    /// - Pull requests from `request_rx` in your scheduler thread/task.
    /// - Use `handle` to publish load snapshots, KV events, and readiness updates.
    pub fn new(
        info: EngineInfo,
        queue_capacity: usize,
    ) -> (Arc<Self>, mpsc::Receiver<ScheduledRequest>, BridgeHandle) {
        let kv_tx = info
            .supports_kv_events
            .then(|| broadcast::channel(DEFAULT_KV_EVENT_CHANNEL_CAPACITY).0);
        let shared = Arc::new(BridgeShared {
            info,
            ready: AtomicBool::new(true),
            load: RwLock::new(None),
            kv_seq: AtomicU64::new(0),
            kv_tx,
            shutdown: CancellationToken::new(),
        });
        let (request_tx, request_rx) = mpsc::channel(queue_capacity.max(1));
        let engine = Arc::new(Self {
            shared: shared.clone(),
            request_tx,
            token_channel_capacity: DEFAULT_TOKEN_CHANNEL_CAPACITY,
        });
        let handle = BridgeHandle { shared };
        (engine, request_rx, handle)
    }
}

#[async_trait]
impl InferenceEngine for SchedulerBridge {
    fn info(&self) -> EngineInfo {
        self.shared.info.clone()
    }

    async fn generate(
        &self,
        request: GenerateRequest,
        cancel: CancellationToken,
    ) -> Result<GenerateStream, EngineError> {
        let (tx, mut rx) = mpsc::channel(self.token_channel_capacity);
        let scheduled = ScheduledRequest {
            request,
            cancel: cancel.clone(),
            tx,
        };

        self.request_tx
            .try_send(scheduled)
            .map_err(|err| match err {
                mpsc::error::TrySendError::Full(_) => {
                    EngineError::overloaded("scheduler queue is full")
                }
                mpsc::error::TrySendError::Closed(_) => {
                    EngineError::internal("scheduler loop has exited")
                }
            })?;

        let stream = async_stream::stream! {
            while let Some(item) = rx.recv().await {
                let terminal = match &item {
                    Ok(out) => out.is_terminal(),
                    Err(_) => true,
                };
                yield item;
                if terminal {
                    return;
                }
            }
            if cancel.is_cancelled() {
                yield Ok(GenerateOutput::finished(FinishReason::Cancelled, None));
            }
        };
        Ok(Box::pin(stream))
    }

    async fn load(&self) -> Option<EngineLoad> {
        self.shared.load.read().clone()
    }

    fn subscribe_kv_events(&self) -> Option<KvEventStream> {
        let kv_tx = self.shared.kv_tx.as_ref()?;
        let rx = kv_tx.subscribe();
        let stream = BroadcastStream::new(rx).filter_map(|item| item.ok());
        Some(Box::pin(stream))
    }

    async fn health(&self) -> EngineHealth {
        if self.shared.ready.load(Ordering::Acquire) {
            EngineHealth::ready()
        } else {
            EngineHealth::not_ready("engine reported not ready")
        }
    }

    async fn shutdown(&self) {
        self.shared.shutdown.cancel();
    }
}
