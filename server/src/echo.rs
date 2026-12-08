// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Reference [`InferenceEngine`] implementation that echoes prompts back.
//!
//! Serves as both the default backend for `dynamo-demo-server` and a minimal
//! template showing how to implement [`InferenceEngine`] directly.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use dynamo_tokenizers::Tokenizer;
use tokio_util::sync::CancellationToken;

use crate::engine::{
    EngineCapacity, EngineError, EngineInfo, EngineLoad, FinishReason, GenerateOutput,
    GenerateRequest, GenerateStream, GenerationUsage, InferenceEngine, PromptInput,
};

/// Simple echo backend implementing [`InferenceEngine`].
///
/// When given a [`Tokenizer`], it decodes incoming token IDs and streams back
/// real token IDs (exercising the full tokenizer -> engine -> detokenizer path).
/// Without a tokenizer, it streams text chunks directly.
pub struct EchoEngine {
    info: EngineInfo,
    tokenizer: Option<Arc<Tokenizer>>,
    token_delay: Duration,
    running: Arc<AtomicU32>,
}

impl EchoEngine {
    pub fn new(info: EngineInfo) -> Self {
        Self {
            info,
            tokenizer: None,
            token_delay: Duration::from_millis(5),
            running: Arc::new(AtomicU32::new(0)),
        }
    }

    pub fn default_demo(model_name: impl Into<String>) -> Self {
        let mut info = EngineInfo::new("dynamo-echo", model_name, 8192);
        info.capacity = EngineCapacity {
            kv_block_size: Some(16),
            total_kv_blocks: Some(1024),
            max_running_requests: Some(256),
            max_batched_tokens: Some(8192),
            max_loras: None,
        };
        Self::new(info)
    }

    pub fn with_tokenizer(mut self, tokenizer: Arc<Tokenizer>) -> Self {
        self.tokenizer = Some(tokenizer);
        self
    }

    pub fn with_token_delay(mut self, delay: Duration) -> Self {
        self.token_delay = delay;
        self
    }
}

struct RunningGuard(Arc<AtomicU32>);

impl Drop for RunningGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

#[async_trait]
impl InferenceEngine for EchoEngine {
    fn info(&self) -> EngineInfo {
        self.info.clone()
    }

    async fn generate(
        &self,
        request: GenerateRequest,
        cancel: CancellationToken,
    ) -> Result<GenerateStream, EngineError> {
        let max_tokens = request.stopping.max_tokens.map(|m| m as usize);
        let token_delay = self.token_delay;
        let tokenizer = self.tokenizer.clone();
        let running = self.running.clone();
        running.fetch_add(1, Ordering::Relaxed);
        let guard = RunningGuard(running);

        let prompt_tokens = request.input.estimated_prompt_tokens();

        // If a tokenizer is present and we received token IDs, echo as real token IDs.
        if let (Some(tk), PromptInput::Tokens(ids)) = (tokenizer.as_ref(), &request.input) {
            let decoded = tk.decode(ids, true).map(String::from).unwrap_or_default();
            let reply_text = format!("[echo] {}", decoded.trim());
            let mut reply_ids = tk
                .encode(&reply_text)
                .map(|enc| enc.token_ids().to_vec())
                .unwrap_or_else(|_| ids.clone());
            let mut finish_reason = FinishReason::Stop;
            if let Some(limit) = max_tokens
                && reply_ids.len() > limit
            {
                reply_ids.truncate(limit);
                finish_reason = FinishReason::Length;
            }
            let stream = async_stream::stream! {
                let _guard = guard;
                let mut produced = 0u32;
                for token_id in reply_ids {
                    if cancel.is_cancelled() {
                        yield Ok(GenerateOutput::finished(
                            FinishReason::Cancelled,
                            Some(GenerationUsage {
                                prompt_tokens,
                                completion_tokens: produced,
                                cached_prompt_tokens: None,
                            }),
                        ));
                        return;
                    }
                    produced += 1;
                    yield Ok(GenerateOutput::token(token_id));
                    if !token_delay.is_zero() {
                        tokio::select! {
                            _ = cancel.cancelled() => {
                                yield Ok(GenerateOutput::finished(
                                    FinishReason::Cancelled,
                                    Some(GenerationUsage {
                                        prompt_tokens,
                                        completion_tokens: produced,
                                        cached_prompt_tokens: None,
                                    }),
                                ));
                                return;
                            }
                            _ = tokio::time::sleep(token_delay) => {}
                        }
                    }
                }
                yield Ok(GenerateOutput::finished(
                    finish_reason,
                    Some(GenerationUsage {
                        prompt_tokens,
                        completion_tokens: produced,
                        cached_prompt_tokens: None,
                    }),
                ));
            };
            return Ok(Box::pin(stream));
        }

        // Token-ID prompt without tokenizer: echo the token IDs directly.
        if let PromptInput::Tokens(mut ids) = request.input {
            let mut finish_reason = FinishReason::Stop;
            if let Some(limit) = max_tokens
                && ids.len() > limit
            {
                ids.truncate(limit);
                finish_reason = FinishReason::Length;
            }
            let stream = async_stream::stream! {
                let _guard = guard;
                let mut produced = 0u32;
                for token_id in ids {
                    if cancel.is_cancelled() {
                        yield Ok(GenerateOutput::finished(
                            FinishReason::Cancelled,
                            Some(GenerationUsage {
                                prompt_tokens,
                                completion_tokens: produced,
                                cached_prompt_tokens: None,
                            }),
                        ));
                        return;
                    }
                    produced += 1;
                    yield Ok(GenerateOutput::token(token_id));
                    if !token_delay.is_zero() {
                        tokio::select! {
                            _ = cancel.cancelled() => {
                                yield Ok(GenerateOutput::finished(
                                    FinishReason::Cancelled,
                                    Some(GenerationUsage {
                                        prompt_tokens,
                                        completion_tokens: produced,
                                        cached_prompt_tokens: None,
                                    }),
                                ));
                                return;
                            }
                            _ = tokio::time::sleep(token_delay) => {}
                        }
                    }
                }
                yield Ok(GenerateOutput::finished(
                    finish_reason,
                    Some(GenerationUsage {
                        prompt_tokens,
                        completion_tokens: produced,
                        cached_prompt_tokens: None,
                    }),
                ));
            };
            return Ok(Box::pin(stream));
        }

        // Text prompt without tokenizer: echo word by word.
        let text = match request.input {
            PromptInput::Text(s) => s,
            PromptInput::Tokens(_) => unreachable!(),
        };
        let reply = format!("[echo] {text}");
        let mut pieces: Vec<String> = reply.split_inclusive(' ').map(String::from).collect();
        if pieces.is_empty() {
            pieces.push(reply);
        }
        let mut finish_reason = FinishReason::Stop;
        if let Some(limit) = max_tokens
            && pieces.len() > limit
        {
            pieces.truncate(limit);
            finish_reason = FinishReason::Length;
        }

        let stream = async_stream::stream! {
            let _guard = guard;
            let mut produced = 0u32;
            for piece in pieces {
                if cancel.is_cancelled() {
                    yield Ok(GenerateOutput::finished(
                        FinishReason::Cancelled,
                        Some(GenerationUsage {
                            prompt_tokens,
                            completion_tokens: produced,
                            cached_prompt_tokens: None,
                        }),
                    ));
                    return;
                }
                produced += 1;
                yield Ok(GenerateOutput::text(piece));
                if !token_delay.is_zero() {
                    tokio::select! {
                        _ = cancel.cancelled() => {
                            yield Ok(GenerateOutput::finished(
                                FinishReason::Cancelled,
                                Some(GenerationUsage {
                                    prompt_tokens,
                                    completion_tokens: produced,
                                    cached_prompt_tokens: None,
                                }),
                            ));
                            return;
                        }
                        _ = tokio::time::sleep(token_delay) => {}
                    }
                }
            }
            yield Ok(GenerateOutput::finished(
                finish_reason,
                Some(GenerationUsage {
                    prompt_tokens,
                    completion_tokens: produced,
                    cached_prompt_tokens: None,
                }),
            ));
        };

        Ok(Box::pin(stream))
    }

    async fn load(&self) -> Option<EngineLoad> {
        Some(EngineLoad {
            running_requests: self.running.load(Ordering::Relaxed),
            queued_requests: 0,
            used_kv_blocks: Some(0),
            total_kv_blocks: self.info.capacity.total_kv_blocks,
            ..Default::default()
        })
    }
}
