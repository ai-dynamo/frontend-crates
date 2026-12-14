// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pluggable inference engine contract.
//!
//! Implement [`InferenceEngine`] (only [`InferenceEngine::info`] and
//! [`InferenceEngine::generate`] are required) or use [`crate::bridge::SchedulerBridge`]
//! for a synchronous scheduler loop to immediately get:
//! - Production HTTP/1.1 + HTTP/2 server (OpenAI Chat, Completions, Responses, Anthropic Messages)
//! - OpenEngine v1 gRPC server (`openengine.v1.Inference` + `Control`) for Dynamo direct & sidecar modes

use std::collections::HashMap;
use std::pin::Pin;
use std::sync::Arc;

use async_trait::async_trait;
use futures::Stream;
use tokio_util::sync::CancellationToken;

/// Stream of incremental token/text outputs produced by [`InferenceEngine::generate`].
///
/// The last item must be either an `Ok(output)` with `finish_reason.is_some()` or an `Err(EngineError)`.
pub type GenerateStream = Pin<Box<dyn Stream<Item = Result<GenerateOutput, EngineError>> + Send>>;

/// Stream of KV cache event batches broadcast to OpenEngine `Control.SubscribeKvEvents` clients.
pub type KvEventStream = Pin<Box<dyn Stream<Item = KvEventBatch> + Send>>;

/// Deployment role reported via OpenEngine `Control.GetServerInfo`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum EngineRole {
    #[default]
    Aggregated,
    Prefill,
    Decode,
    Encoder,
}

/// Static capacity metadata reported via OpenEngine `Control.GetServerInfo` and `/metrics`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EngineCapacity {
    /// Tokens per KV cache block. Required (alongside `total_kv_blocks`) when emitting KV events or KV load.
    pub kv_block_size: Option<u32>,
    /// Total allocatable KV cache blocks across the reporting scope.
    pub total_kv_blocks: Option<u64>,
    /// Maximum concurrent running requests.
    pub max_running_requests: Option<u64>,
    /// Maximum batched tokens per scheduler step.
    pub max_batched_tokens: Option<u64>,
    /// Maximum resident LoRA adapters.
    pub max_loras: Option<u32>,
}

/// Static engine and model metadata.
#[derive(Debug, Clone)]
pub struct EngineInfo {
    /// Engine identifier (e.g., `"qwen-cutile"`, `"my-engine"`).
    pub engine_name: String,
    /// Engine version string (e.g., `"0.1.0"`).
    pub engine_version: String,
    /// Deployment role (defaults to [`EngineRole::Aggregated`]).
    pub role: EngineRole,
    /// HuggingFace repo ID or local model path (used by Dynamo to load tokenizers/templates).
    pub model_id: String,
    /// Public model name returned in `/v1/models`, OpenEngine `GetModelInfo`, and responses.
    pub served_model_name: String,
    /// Optional aliases accepted for this model.
    pub served_model_aliases: Vec<String>,
    /// Maximum sequence length (prompt + completion). Must be positive.
    pub max_context_length: u32,
    /// Optional cap on generated tokens per request.
    pub max_output_tokens: Option<u32>,
    /// Capacity advertisement (KV block size, total blocks, concurrency limits).
    pub capacity: EngineCapacity,
    /// Data-parallel size (defaults to 1).
    pub data_parallel_size: u32,
    /// Tensor-parallel size (defaults to 1).
    pub tensor_parallel_size: u32,
    /// Pipeline-parallel size (defaults to 1).
    pub pipeline_parallel_size: u32,
    /// Optional tool-call parser name advertised to Dynamo (e.g., `"qwen3"`, `"hermes"`).
    pub tool_call_parser: Option<String>,
    /// Optional reasoning parser name advertised to Dynamo (e.g., `"qwen3"`, `"deepseek_r1"`).
    pub reasoning_parser: Option<String>,
    /// Optional `dynamo-parsers-v2` unified parser family applied locally on HTTP endpoints
    /// (e.g., `"qwen3"`, `"hermes"`, `"deepseek_v4"`, `"harmony"`).
    pub unified_parser_family: Option<String>,
    /// Default EOS token IDs recognized by the model.
    pub eos_token_ids: Vec<u32>,
    /// Whether the engine emits KV cache events via [`InferenceEngine::subscribe_kv_events`].
    pub supports_kv_events: bool,
    /// Whether the engine accepts raw text input when no frontend tokenizer is configured.
    pub supports_text_input: bool,
    /// Whether the engine accepts pre-tokenized token IDs (true for all standard LLM engines).
    pub supports_token_ids_input: bool,
}

impl EngineInfo {
    /// Create a minimal [`EngineInfo`] with sensible defaults for a single-GPU aggregated engine.
    pub fn new(
        engine_name: impl Into<String>,
        model_id: impl Into<String>,
        max_context_length: u32,
    ) -> Self {
        let model_id = model_id.into();
        let served_model_name = model_id.clone();
        Self {
            engine_name: engine_name.into(),
            engine_version: env!("CARGO_PKG_VERSION").to_string(),
            role: EngineRole::Aggregated,
            model_id,
            served_model_name,
            served_model_aliases: Vec::new(),
            max_context_length: max_context_length.max(1),
            max_output_tokens: None,
            capacity: EngineCapacity::default(),
            data_parallel_size: 1,
            tensor_parallel_size: 1,
            pipeline_parallel_size: 1,
            tool_call_parser: None,
            reasoning_parser: None,
            unified_parser_family: None,
            eos_token_ids: Vec::new(),
            supports_kv_events: false,
            supports_text_input: true,
            supports_token_ids_input: true,
        }
    }

    pub fn matches_model(&self, requested: &str) -> bool {
        requested.is_empty()
            || requested == self.served_model_name
            || requested == self.model_id
            || self.served_model_aliases.iter().any(|a| a == requested)
    }
}

/// Prompt input passed to [`InferenceEngine::generate`].
#[derive(Debug, Clone)]
pub enum PromptInput {
    /// Pre-tokenized input token IDs (preferred fast path for HTTP with tokenizer and OpenEngine).
    Tokens(Vec<u32>),
    /// Raw prompt text (used when no tokenizer is loaded or an OpenEngine client sends text directly).
    Text(String),
}

impl PromptInput {
    pub fn token_ids(&self) -> Option<&[u32]> {
        match self {
            Self::Tokens(ids) => Some(ids),
            Self::Text(_) => None,
        }
    }

    pub fn text(&self) -> Option<&str> {
        match self {
            Self::Text(text) => Some(text),
            Self::Tokens(_) => None,
        }
    }

    pub fn estimated_prompt_tokens(&self) -> u32 {
        match self {
            Self::Tokens(ids) => ids.len() as u32,
            Self::Text(s) => (s.len() as u32).div_ceil(4),
        }
    }
}

/// Sampling parameters normalized across HTTP and OpenEngine.
#[derive(Debug, Clone, Default)]
pub struct SamplingParams {
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<i32>,
    pub min_p: Option<f64>,
    pub frequency_penalty: Option<f64>,
    pub presence_penalty: Option<f64>,
    pub repetition_penalty: Option<f64>,
    pub seed: Option<u64>,
}

/// Stopping parameters normalized across HTTP and OpenEngine.
#[derive(Debug, Clone, Default)]
pub struct StoppingParams {
    pub max_tokens: Option<u32>,
    pub min_tokens: Option<u32>,
    pub stop_token_ids: Vec<u32>,
    pub stop_strings: Vec<String>,
    pub ignore_eos: bool,
    pub include_stop_in_output: bool,
}

/// Logprob request options.
#[derive(Debug, Clone, Default)]
pub struct LogprobParams {
    pub return_output_logprobs: bool,
    pub top_logprobs: Option<u32>,
}

/// Prefix-cache / KV routing options.
#[derive(Debug, Clone, Default)]
pub struct KvParams {
    pub cache_salt: Option<String>,
    pub bypass_prefix_cache: bool,
}

/// Constrained / guided decoding constraint.
#[derive(Debug, Clone)]
pub enum GuidedDecoding {
    JsonSchema(String),
    Regex(String),
    EbnfGrammar(String),
    StructuralTag(String),
    Choice(Vec<String>),
    JsonObject,
}

/// Unified generation request handed to [`InferenceEngine::generate`].
#[derive(Debug, Clone)]
pub struct GenerateRequest {
    pub request_id: String,
    pub model: String,
    pub input: PromptInput,
    pub sampling: SamplingParams,
    pub stopping: StoppingParams,
    pub logprobs: LogprobParams,
    pub kv: KvParams,
    pub guided: Option<GuidedDecoding>,
    pub priority: Option<i32>,
    pub target_dp_rank: Option<u32>,
    pub lora_name: Option<String>,
    pub extra: HashMap<String, serde_json::Value>,
}

impl GenerateRequest {
    pub fn from_tokens(
        request_id: impl Into<String>,
        model: impl Into<String>,
        ids: Vec<u32>,
    ) -> Self {
        Self {
            request_id: request_id.into(),
            model: model.into(),
            input: PromptInput::Tokens(ids),
            sampling: SamplingParams::default(),
            stopping: StoppingParams::default(),
            logprobs: LogprobParams::default(),
            kv: KvParams::default(),
            guided: None,
            priority: None,
            target_dp_rank: None,
            lora_name: None,
            extra: HashMap::new(),
        }
    }

    pub fn from_text(
        request_id: impl Into<String>,
        model: impl Into<String>,
        text: String,
    ) -> Self {
        Self {
            request_id: request_id.into(),
            model: model.into(),
            input: PromptInput::Text(text),
            sampling: SamplingParams::default(),
            stopping: StoppingParams::default(),
            logprobs: LogprobParams::default(),
            kv: KvParams::default(),
            guided: None,
            priority: None,
            target_dp_rank: None,
            lora_name: None,
            extra: HashMap::new(),
        }
    }
}

/// Alternative candidate token logprob.
#[derive(Debug, Clone)]
pub struct LogprobCandidate {
    pub token_id: u32,
    pub token: Option<String>,
    pub logprob: f64,
    pub rank: Option<u32>,
}

/// Per-token logprob metadata.
#[derive(Debug, Clone)]
pub struct TokenLogprob {
    pub token_id: u32,
    pub token: Option<String>,
    pub logprob: f64,
    pub rank: Option<u32>,
    pub top_candidates: Vec<LogprobCandidate>,
}

/// Reason generation terminated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    Cancelled,
}

/// Exact stop condition that ended generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopMatch {
    TokenId(u32),
    Text(String),
    Eos(u32),
}

/// Token usage counters for a completed request.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GenerationUsage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub cached_prompt_tokens: Option<u32>,
}

impl GenerationUsage {
    pub fn total_tokens(&self) -> u32 {
        self.prompt_tokens.saturating_add(self.completion_tokens)
    }
}

/// One incremental output chunk from [`InferenceEngine::generate`].
///
/// Engines may emit either `token_ids` (detokenized by the server's `dynamo-tokenizers`
/// `DecodeStream`) or `text` directly (useful for echo/mock or text-native backends).
#[derive(Debug, Clone, Default)]
pub struct GenerateOutput {
    pub token_ids: Vec<u32>,
    pub text: Option<String>,
    pub logprobs: Vec<TokenLogprob>,
    pub finish_reason: Option<FinishReason>,
    pub stop_match: Option<StopMatch>,
    pub usage: Option<GenerationUsage>,
}

impl GenerateOutput {
    /// Non-terminal chunk carrying a single generated token ID.
    pub fn token(token_id: u32) -> Self {
        Self {
            token_ids: vec![token_id],
            ..Default::default()
        }
    }

    /// Non-terminal chunk carrying multiple token IDs.
    pub fn tokens(token_ids: Vec<u32>) -> Self {
        Self {
            token_ids,
            ..Default::default()
        }
    }

    /// Non-terminal chunk carrying raw text (for tokenizer-less engines).
    pub fn text(text: impl Into<String>) -> Self {
        Self {
            text: Some(text.into()),
            ..Default::default()
        }
    }

    /// Terminal chunk marking completion with a finish reason and optional usage.
    pub fn finished(reason: FinishReason, usage: Option<GenerationUsage>) -> Self {
        Self {
            finish_reason: Some(reason),
            usage,
            ..Default::default()
        }
    }

    pub fn with_stop_match(mut self, stop_match: StopMatch) -> Self {
        self.stop_match = Some(stop_match);
        self
    }

    pub fn with_usage(mut self, usage: GenerationUsage) -> Self {
        self.usage = Some(usage);
        self
    }

    pub fn is_terminal(&self) -> bool {
        self.finish_reason.is_some()
    }
}

/// Live per-rank scheduling load snapshot.
#[derive(Debug, Clone, Default)]
pub struct RankLoad {
    pub data_parallel_rank: u32,
    pub running_requests: u32,
    pub queued_requests: u32,
    pub used_kv_blocks: Option<u64>,
    pub total_kv_blocks: Option<u64>,
    pub prefill_batch_size: Option<u32>,
    pub decode_batch_size: Option<u32>,
}

/// Live engine load snapshot reported by `/metrics` and OpenEngine `Control.GetLoad`.
#[derive(Debug, Clone, Default)]
pub struct EngineLoad {
    pub running_requests: u32,
    pub queued_requests: u32,
    pub active_kv_sessions: Option<u32>,
    pub used_kv_blocks: Option<u64>,
    pub total_kv_blocks: Option<u64>,
    pub running_tokens: Option<u64>,
    pub waiting_tokens: Option<u64>,
    pub prefill_batch_size: Option<u32>,
    pub decode_batch_size: Option<u32>,
    pub ranks: Vec<RankLoad>,
}

/// Engine health state reported by `/ready` and OpenEngine `Control.Health`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HealthStatus {
    Starting,
    Ready,
    Degraded,
    NotReady,
}

#[derive(Debug, Clone)]
pub struct HealthCheck {
    pub name: String,
    pub status: HealthStatus,
    pub message: String,
}

#[derive(Debug, Clone)]
pub struct EngineHealth {
    pub status: HealthStatus,
    pub checks: Vec<HealthCheck>,
}

impl EngineHealth {
    pub fn ready() -> Self {
        Self {
            status: HealthStatus::Ready,
            checks: vec![HealthCheck {
                name: "engine".to_string(),
                status: HealthStatus::Ready,
                message: "ready".to_string(),
            }],
        }
    }

    pub fn not_ready(message: impl Into<String>) -> Self {
        Self {
            status: HealthStatus::NotReady,
            checks: vec![HealthCheck {
                name: "engine".to_string(),
                status: HealthStatus::NotReady,
                message: message.into(),
            }],
        }
    }

    pub fn is_ready(&self) -> bool {
        self.status == HealthStatus::Ready
    }
}

/// Storage tier for KV cache events.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum StorageMedium {
    #[default]
    Gpu,
    CpuPinned,
    Disk,
    External,
}

/// Single KV cache prefix event emitted by an engine for Dynamo KV-aware routing.
#[derive(Debug, Clone)]
pub enum KvCacheEvent {
    BlockStored {
        request_id: String,
        block_hashes: Vec<Vec<u8>>,
        parent_block_hash: Option<Vec<u8>>,
        token_ids: Vec<u32>,
        block_size: u32,
        medium: StorageMedium,
        lora_id: i64,
        lora_name: Option<String>,
    },
    BlockRemoved {
        request_id: String,
        block_hashes: Vec<Vec<u8>>,
        medium: StorageMedium,
    },
    AllBlocksCleared,
}

/// Sequenced batch of KV cache events for one data-parallel rank.
#[derive(Debug, Clone)]
pub struct KvEventBatch {
    pub sequence_number: u64,
    pub timestamp_unix_nanos: u64,
    pub data_parallel_rank: u32,
    pub events: Vec<KvCacheEvent>,
}

/// Standardized engine error categories mapped to HTTP status codes and OpenEngine `EngineError`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineErrorCode {
    InvalidArgument,
    UnsupportedFeature,
    ModelNotFound,
    Overloaded,
    Cancelled,
    Internal,
}

#[derive(Debug, Clone, thiserror::Error)]
#[error("{message}")]
pub struct EngineError {
    pub code: EngineErrorCode,
    pub message: String,
    pub retryable: bool,
}

impl EngineError {
    pub fn invalid_argument(message: impl Into<String>) -> Self {
        Self {
            code: EngineErrorCode::InvalidArgument,
            message: message.into(),
            retryable: false,
        }
    }

    pub fn unsupported(message: impl Into<String>) -> Self {
        Self {
            code: EngineErrorCode::UnsupportedFeature,
            message: message.into(),
            retryable: false,
        }
    }

    pub fn model_not_found(model: impl Into<String>) -> Self {
        Self {
            code: EngineErrorCode::ModelNotFound,
            message: format!("model not found: {}", model.into()),
            retryable: false,
        }
    }

    pub fn overloaded(message: impl Into<String>) -> Self {
        Self {
            code: EngineErrorCode::Overloaded,
            message: message.into(),
            retryable: true,
        }
    }

    pub fn cancelled(message: impl Into<String>) -> Self {
        Self {
            code: EngineErrorCode::Cancelled,
            message: message.into(),
            retryable: false,
        }
    }

    pub fn internal(message: impl Into<String>) -> Self {
        Self {
            code: EngineErrorCode::Internal,
            message: message.into(),
            retryable: false,
        }
    }
}

/// Core trait for plugging any inference engine or scheduler into `dynamo-server`.
///
/// Only [`InferenceEngine::info`] and [`InferenceEngine::generate`] are required.
/// Everything else has production defaults and can be overridden incrementally.
#[async_trait]
pub trait InferenceEngine: Send + Sync + 'static {
    /// Return static metadata about the engine and served model.
    fn info(&self) -> EngineInfo;

    /// Stream generated tokens (or text chunks) for a single request.
    ///
    /// Poll `cancel.is_cancelled()` (or `tokio::select!` on `cancel.cancelled()`) between
    /// steps and emit a terminal chunk with [`FinishReason::Cancelled`] when cancelled.
    async fn generate(
        &self,
        request: GenerateRequest,
        cancel: CancellationToken,
    ) -> Result<GenerateStream, EngineError>;

    /// Optional out-of-band abort hook invoked on OpenEngine `Control.Abort` or client disconnect.
    /// The per-request `CancellationToken` passed to `generate` is always cancelled automatically.
    async fn abort(&self, _request_id: &str) {}

    /// Optional live scheduling and KV-cache load snapshot (used by `/metrics` and OpenEngine `Control.GetLoad`).
    async fn load(&self) -> Option<EngineLoad> {
        None
    }

    /// Optional live KV cache event stream (used by OpenEngine `Control.SubscribeKvEvents`).
    fn subscribe_kv_events(&self) -> Option<KvEventStream> {
        None
    }

    /// Optional health check (defaults to [`EngineHealth::ready`]).
    async fn health(&self) -> EngineHealth {
        EngineHealth::ready()
    }

    /// Optional graceful shutdown hook called after inflight requests drain.
    async fn shutdown(&self) {}
}

/// Blanket impl so callers can pass `Arc<T>` directly where `Arc<dyn InferenceEngine>` is expected.
#[async_trait]
impl<E: InferenceEngine + ?Sized> InferenceEngine for Arc<E> {
    fn info(&self) -> EngineInfo {
        (**self).info()
    }

    async fn generate(
        &self,
        request: GenerateRequest,
        cancel: CancellationToken,
    ) -> Result<GenerateStream, EngineError> {
        (**self).generate(request, cancel).await
    }

    async fn abort(&self, request_id: &str) {
        (**self).abort(request_id).await
    }

    async fn load(&self) -> Option<EngineLoad> {
        (**self).load().await
    }

    fn subscribe_kv_events(&self) -> Option<KvEventStream> {
        (**self).subscribe_kv_events()
    }

    async fn health(&self) -> EngineHealth {
        (**self).health().await
    }

    async fn shutdown(&self) {
        (**self).shutdown().await
    }
}
