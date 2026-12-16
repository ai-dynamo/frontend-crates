// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Production HTTP/1.1 + HTTP/2 and OpenEngine v1 gRPC frontend server
//! for pluggable inference engines.
//!
//! # Pluggable Engine Integration
//!
//! Implement [`InferenceEngine`] (only [`InferenceEngine::info`] and [`InferenceEngine::generate`]
//! are required), or use [`EngineServerHandle::spawn`] / [`SchedulerBridge`] for a zero-boilerplate
//! channel bridge to a synchronous GPU scheduler loop.

pub mod bridge;
pub mod echo;
pub mod engine;
pub mod grpc;
pub mod http;
pub mod kv_ledger;
pub mod lifecycle;
pub mod metrics;
pub mod openengine;
pub mod pipeline;
pub mod runner;

pub use bridge::{BridgeHandle, ScheduledRequest, SchedulerBridge};
pub use echo::EchoEngine;
pub use engine::{
    EngineCapacity, EngineError, EngineErrorCode, EngineHealth, EngineInfo, EngineLoad, EngineRole,
    FinishReason, GenerateOutput, GenerateRequest, GenerateStream, GenerationUsage, GuidedDecoding,
    HealthCheck, HealthStatus, InferenceEngine, KvCacheEvent, KvEventBatch, KvEventStream,
    KvParams, LogprobCandidate, LogprobParams, PromptInput, RankLoad, SamplingParams, StopMatch,
    StoppingParams, StorageMedium, TokenLogprob,
};
pub use kv_ledger::{KvLedger, KvLedgerStream, KvSubscribeError};
pub use lifecycle::{InflightPermit, ServiceObserver, ServiceStage};
pub use metrics::ServerMetrics;
pub use pipeline::{FrontendState, ParsedEvent, ParsedStream, RawGeneration};
pub use runner::{
    EngineServerHandle, FrontendServer, FrontendServerBuilder, ServerConfig, ServerHandle,
};

/// Re-export the OpenEngine v1 generated protobuf/tonic types for clients and tests.
pub use ::openengine as openengine_proto;
