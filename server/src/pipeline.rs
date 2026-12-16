// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared frontend state and generation pipeline wiring:
//! `dynamo-renderer` -> `dynamo-tokenizers` -> [`InferenceEngine`] -> `DecodeStream` -> `dynamo-parsers-v2`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::time::Instant;

use dynamo_parsers_v2::{
    Tool, ToolCallDelta, UnifiedParser, UnifiedParserEvent, UnifiedParserInit, UnifiedParserOutput,
    create_unified_parser_for_family,
};
use dynamo_protocols::types::{
    ChatCompletionRequestMessage, ChatCompletionRequestUserMessageContent,
    ChatCompletionRequestUserMessageContentPart, ChatCompletionTool, CreateChatCompletionRequest,
    Prompt,
};
use dynamo_renderer::{ChatTemplate, ContextMixins, PromptFormatter, RenderedPrompt};
use dynamo_tokenizers::Tokenizer;
use futures::{Stream, StreamExt};
use parking_lot::Mutex;
use tokio_util::sync::CancellationToken;

use crate::engine::{
    EngineError, EngineInfo, FinishReason, GenerateOutput, GenerateRequest, GenerationUsage,
    InferenceEngine, PromptInput, StopMatch,
};
use crate::kv_ledger::KvLedger;
use crate::lifecycle::ServiceObserver;
use crate::metrics::{MetricsGuard, ServerMetrics};

/// Tracks active request cancellation tokens so `Control.Abort` or shutdown can cancel any inflight request.
#[derive(Default)]
pub struct ActiveRequests {
    tokens: Mutex<HashMap<String, CancellationToken>>,
}

impl ActiveRequests {
    pub fn register(&self, request_id: String, token: CancellationToken) -> ActiveRequestGuard<'_> {
        self.tokens.lock().insert(request_id.clone(), token);
        ActiveRequestGuard {
            registry: self,
            request_id,
        }
    }

    /// Cancel one request by ID. Returns `true` if it was active.
    pub fn cancel_one(&self, request_id: &str) -> bool {
        if let Some(token) = self.tokens.lock().get(request_id) {
            token.cancel();
            true
        } else {
            false
        }
    }

    /// Cancel every active request. Returns the number of requests signalled.
    pub fn cancel_all(&self) -> usize {
        let map = self.tokens.lock();
        for token in map.values() {
            token.cancel();
        }
        map.len()
    }

    pub fn len(&self) -> usize {
        self.tokens.lock().len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.lock().is_empty()
    }
}

pub struct ActiveRequestGuard<'a> {
    registry: &'a ActiveRequests,
    request_id: String,
}

impl Drop for ActiveRequestGuard<'_> {
    fn drop(&mut self) {
        self.registry.tokens.lock().remove(&self.request_id);
    }
}

/// Cancels a request's token and notifies the engine if dropped before normal completion (client disconnect).
pub struct CancelOnDrop {
    request_id: String,
    token: CancellationToken,
    engine: Arc<dyn InferenceEngine>,
    metrics: Arc<ServerMetrics>,
    active: Arc<ActiveRequests>,
    completed: bool,
}

impl CancelOnDrop {
    pub fn new(
        request_id: String,
        token: CancellationToken,
        engine: Arc<dyn InferenceEngine>,
        metrics: Arc<ServerMetrics>,
        active: Arc<ActiveRequests>,
    ) -> Self {
        active
            .tokens
            .lock()
            .insert(request_id.clone(), token.clone());
        Self {
            request_id,
            token,
            engine,
            metrics,
            active,
            completed: false,
        }
    }

    pub fn disarm(&mut self) {
        self.completed = true;
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.active.tokens.lock().remove(&self.request_id);
        if !self.completed {
            self.token.cancel();
            self.metrics.record_disconnect();
            let engine = self.engine.clone();
            let request_id = self.request_id.clone();
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                handle.spawn(async move {
                    engine.abort(&request_id).await;
                });
            }
        }
    }
}

/// Shared state across HTTP and OpenEngine v1 gRPC transports.
#[derive(Clone)]
pub struct FrontendState {
    pub engine: Arc<dyn InferenceEngine>,
    pub info: EngineInfo,
    pub instance_id: String,
    pub tokenizer: Option<Arc<Tokenizer>>,
    pub formatter: Option<PromptFormatter>,
    pub parser_family: Option<String>,
    pub observer: Arc<ServiceObserver>,
    pub metrics: Arc<ServerMetrics>,
    pub active_requests: Arc<ActiveRequests>,
    pub kv_ledger: Arc<KvLedger>,
    pub shutdown: CancellationToken,
}

impl FrontendState {
    pub fn new(
        engine: Arc<dyn InferenceEngine>,
        tokenizer: Option<Arc<Tokenizer>>,
        formatter: Option<PromptFormatter>,
        parser_family: Option<String>,
    ) -> Self {
        let info = engine.info();
        let parser_family = parser_family.or_else(|| info.unified_parser_family.clone());
        let kv_ledger = Arc::new(KvLedger::default());
        for rank in 0..info.data_parallel_size.max(1) {
            kv_ledger.ensure_rank(rank);
        }
        Self {
            engine,
            info,
            instance_id: uuid::Uuid::new_v4().to_string(),
            tokenizer,
            formatter,
            parser_family,
            observer: Arc::new(ServiceObserver::default()),
            metrics: Arc::new(ServerMetrics::new()),
            active_requests: Arc::new(ActiveRequests::default()),
            kv_ledger,
            shutdown: CancellationToken::new(),
        }
    }

    /// Spawn a background task draining [`InferenceEngine::subscribe_kv_events`] into
    /// the frontend's [`KvLedger`] so snapshots and cursor replay never stall the engine loop.
    pub fn spawn_kv_relay(&self) -> Option<tokio::task::JoinHandle<()>> {
        let stream = self.engine.subscribe_kv_events()?;
        let ledger = self.kv_ledger.clone();
        let shutdown = self.shutdown.child_token();
        Some(tokio::spawn(async move {
            tokio::pin!(stream);
            loop {
                tokio::select! {
                    biased;
                    _ = shutdown.cancelled() => break,
                    batch = stream.next() => {
                        match batch {
                            Some(batch) => {
                                ledger.ingest(batch);
                            }
                            None => break,
                        }
                    }
                }
            }
        }))
    }

    pub fn count_tokens(&self, text: &str) -> u32 {
        match &self.tokenizer {
            Some(tk) => tk
                .encode(text)
                .map(|enc| enc.token_ids().len() as u32)
                .unwrap_or_else(|_| (text.len() as u32).div_ceil(4)),
            None => (text.len() as u32).div_ceil(4),
        }
    }

    pub fn encode(&self, text: &str) -> Option<Vec<u32>> {
        self.tokenizer
            .as_ref()
            .and_then(|tk| tk.encode(text).ok())
            .map(|enc| enc.token_ids().to_vec())
    }

    /// Encode a rendered prompt with the loaded tokenizer; `None` without one.
    /// A prompt with segments is encoded segment by segment or not at all:
    /// encoded as one text, the request text in its ordinary segments could
    /// come back as control tokens.
    pub fn encode_rendered(
        &self,
        rendered: &RenderedPrompt,
    ) -> Result<Option<Vec<u32>>, EngineError> {
        let Some(tk) = self.tokenizer.as_ref() else {
            return Ok(None);
        };
        if let Some(segments) = rendered.encode_segments() {
            return tk
                .encode_segments(&segments)
                .map(|enc| Some(enc.token_ids().to_vec()))
                .map_err(|e| {
                    EngineError::invalid_argument(format!("prompt tokenization failed: {e}"))
                });
        }
        Ok(tk
            .encode(rendered.as_str())
            .ok()
            .map(|enc| enc.token_ids().to_vec()))
    }

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> Option<String> {
        self.tokenizer
            .as_ref()
            .and_then(|tk| tk.decode(ids, skip_special).ok())
            .map(String::from)
    }

    /// Render a chat completion request using the loaded `dynamo-renderer` chat template,
    /// falling back to a plain transcript extraction when no template is configured.
    pub fn render_chat_prompt(
        &self,
        req: &CreateChatCompletionRequest,
    ) -> Result<RenderedPrompt, EngineError> {
        if let Some(PromptFormatter::OAI(formatter)) = &self.formatter {
            return formatter.render_prompt(req).map_err(|e| {
                EngineError::invalid_argument(format!("chat template render failed: {e}"))
            });
        }
        Ok(RenderedPrompt::text(extract_chat_text(&req.messages)))
    }

    /// Convert a rendered prompt into [`PromptInput::Tokens`] when a tokenizer is loaded,
    /// or [`PromptInput::Text`] otherwise.
    pub fn prompt_input_from_rendered(
        &self,
        rendered: &RenderedPrompt,
    ) -> Result<PromptInput, EngineError> {
        Ok(match self.encode_rendered(rendered)? {
            Some(ids) => PromptInput::Tokens(ids),
            None => PromptInput::Text(rendered.as_str().to_string()),
        })
    }

    /// Convert a plain string prompt into [`PromptInput::Tokens`] when a tokenizer is loaded,
    /// or [`PromptInput::Text`] otherwise.
    pub fn prompt_input_from_text(&self, text: String) -> PromptInput {
        if let Some(ids) = self.encode(&text) {
            PromptInput::Tokens(ids)
        } else {
            PromptInput::Text(text)
        }
    }

    /// Trigger graceful shutdown (idempotent). Returns `true` if this call initiated shutdown.
    pub fn request_shutdown(&self) -> bool {
        let started = self.observer.start_draining();
        self.shutdown.cancel();
        started
    }

    /// Abort a single request by ID, cancelling its token and invoking `engine.abort`.
    pub async fn abort_request(&self, request_id: &str) -> bool {
        let was_active = self.active_requests.cancel_one(request_id);
        self.engine.abort(request_id).await;
        was_active
    }

    /// Abort every active request.
    pub async fn abort_all(&self) -> usize {
        let ids: Vec<String> = self.active_requests.tokens.lock().keys().cloned().collect();
        let count = self.active_requests.cancel_all();
        for id in ids {
            self.engine.abort(&id).await;
        }
        count
    }

    /// Core inference execution shared identically by HTTP and OpenEngine gRPC.
    ///
    /// Owns readiness admission, model validation, `InflightPermit`, `ActiveRequests` +
    /// `CancelOnDrop` disconnect cancellation, TTFT/ITL/token Prometheus metrics, and
    /// guarantees a terminal [`GenerateOutput`] (or error) when the engine stream ends.
    pub async fn generate_raw(
        &self,
        endpoint: &'static str,
        request: GenerateRequest,
    ) -> Result<RawGeneration, EngineError> {
        if !self.observer.is_ready() {
            return Err(EngineError::overloaded("server is draining"));
        }
        if !self.info.matches_model(&request.model) {
            return Err(EngineError::model_not_found(&request.model));
        }

        let permit = self.observer.acquire_inflight();
        let request_id = request.request_id.clone();
        let prompt_tokens = request.input.estimated_prompt_tokens();

        let cancel = self.shutdown.child_token();
        let mut cancel_guard = CancelOnDrop::new(
            request_id,
            cancel.clone(),
            self.engine.clone(),
            self.metrics.clone(),
            self.active_requests.clone(),
        );
        let mut metrics_guard = MetricsGuard::start(self.metrics.clone(), endpoint);

        let raw_stream = match self.engine.generate(request, cancel.clone()).await {
            Ok(s) => s,
            Err(err) => {
                metrics_guard.mark_error();
                cancel_guard.disarm();
                return Err(err);
            }
        };
        let metrics = self.metrics.clone();
        let cancel_for_stream = cancel.clone();

        let stream = async_stream::stream! {
            let _permit = permit;
            let started = Instant::now();
            let mut last_token_at: Option<Instant> = None;
            let mut completion_tokens: u32 = 0;

            tokio::pin!(raw_stream);

            while let Some(item) = raw_stream.next().await {
                match item {
                    Ok(mut chunk) => {
                        let now = Instant::now();
                        let delta_tokens = chunk.token_ids.len() as u32;
                        let has_text = chunk.text.as_deref().is_some_and(|s| !s.is_empty());
                        if delta_tokens > 0 || has_text {
                            if let Some(prev) = last_token_at {
                                metrics.observe_itl(now.duration_since(prev));
                            } else {
                                metrics.observe_ttft(now.duration_since(started));
                            }
                            last_token_at = Some(now);
                        }
                        if delta_tokens > 0 {
                            completion_tokens = completion_tokens.saturating_add(delta_tokens);
                        } else if has_text {
                            completion_tokens = completion_tokens.saturating_add(1);
                        }

                        if chunk.finish_reason.is_some() {
                            let usage = chunk.usage.unwrap_or(GenerationUsage {
                                prompt_tokens,
                                completion_tokens,
                                cached_prompt_tokens: None,
                            });
                            chunk.usage = Some(usage);
                            metrics.add_tokens(usage.prompt_tokens, usage.completion_tokens);
                            metrics_guard.mark_ok();
                            cancel_guard.disarm();
                            yield Ok(chunk);
                            return;
                        }
                        yield Ok(chunk);
                    }
                    Err(err) => {
                        metrics_guard.mark_error();
                        cancel_guard.disarm();
                        yield Err(err);
                        return;
                    }
                }
            }

            let reason = if cancel_for_stream.is_cancelled() {
                FinishReason::Cancelled
            } else {
                FinishReason::Stop
            };
            let usage = GenerationUsage {
                prompt_tokens,
                completion_tokens,
                cached_prompt_tokens: None,
            };
            metrics.add_tokens(usage.prompt_tokens, usage.completion_tokens);
            metrics_guard.mark_ok();
            cancel_guard.disarm();
            yield Ok(GenerateOutput::finished(reason, Some(usage)));
        };

        Ok(RawGeneration {
            stream: Box::pin(stream),
            cancel,
            prompt_tokens,
        })
    }

    /// HTTP text/parser layer built directly on top of [`Self::generate_raw`]:
    /// adds incremental detokenization (`DecodeStream`), stop-string holdback, and
    /// `dynamo-parsers-v2` [`UnifiedParser`] (reasoning + content + tool calls).
    pub async fn generate_parsed(
        &self,
        endpoint: &'static str,
        request: GenerateRequest,
        tools: &[Tool],
        enable_parser: bool,
    ) -> Result<ParsedStream, EngineError> {
        let prompt_ids_for_decode = request.input.token_ids().unwrap_or(&[]).to_vec();
        let stop_strings = request.stopping.stop_strings.clone();
        let include_stop_in_output = request.stopping.include_stop_in_output;

        let mut parser: Option<Box<dyn UnifiedParser>> = if enable_parser {
            self.parser_family.as_deref().and_then(|family| {
                match create_unified_parser_for_family(family, tools) {
                    Ok(mut p) => {
                        let init = UnifiedParserInit {
                            prompt_token_ids: prompt_ids_for_decode.clone(),
                            ..Default::default()
                        };
                        if let Err(err) = p.initialize_request(init) {
                            tracing::warn!(family, error = %err, "failed to initialize unified parser");
                            None
                        } else {
                            Some(p)
                        }
                    }
                    Err(err) => {
                        tracing::warn!(family, error = %err, "unknown unified parser family");
                        None
                    }
                }
            })
        } else {
            None
        };

        let skip_special = parser.as_ref().is_none_or(|p| !p.preserve_special_tokens());
        let mut decode_stream = self
            .tokenizer
            .as_ref()
            .map(|tk| tk.decode_stream(&prompt_ids_for_decode, skip_special));

        let RawGeneration {
            stream: raw_stream,
            cancel,
            prompt_tokens,
        } = self.generate_raw(endpoint, request).await?;

        let stream = async_stream::stream! {
            let mut completion_tokens: u32 = 0;
            let mut accumulated_text = String::new();
            let mut emitted_len = 0usize;
            let mut finished = false;
            let mut final_usage: Option<GenerationUsage> = None;
            let mut final_reason = FinishReason::Stop;
            let mut final_stop_match: Option<StopMatch> = None;
            let mut had_tool_calls = false;

            tokio::pin!(raw_stream);

            while let Some(item) = raw_stream.next().await {
                match item {
                    Ok(chunk) => {
                        let delta_tokens = chunk.token_ids.len() as u32;
                        completion_tokens = completion_tokens.saturating_add(delta_tokens);

                        let mut delta_text = String::new();
                        if let Some(text) = chunk.text {
                            if delta_tokens == 0 && !text.is_empty() {
                                completion_tokens = completion_tokens.saturating_add(1);
                            }
                            delta_text.push_str(&text);
                        } else if let Some(ds) = decode_stream.as_mut() {
                            for tid in &chunk.token_ids {
                                match ds.step(*tid) {
                                    Ok(Some(piece)) => delta_text.push_str(&piece),
                                    Ok(None) => {}
                                    Err(err) => {
                                        tracing::warn!(error = %err, "detokenizer step error");
                                    }
                                }
                            }
                        }

                        if !delta_text.is_empty() {
                            accumulated_text.push_str(&delta_text);

                            if !stop_strings.is_empty() {
                                if let Some((match_pos, matched)) = find_stop_string(&accumulated_text[emitted_len..], &stop_strings) {
                                    let cut = emitted_len + match_pos + if include_stop_in_output { matched.len() } else { 0 };
                                    let emit_slice = &accumulated_text[emitted_len..cut];
                                    if !emit_slice.is_empty() {
                                        for ev in feed_parser(&mut parser, emit_slice, &mut had_tool_calls) {
                                            yield ev;
                                        }
                                    }
                                    cancel.cancel();
                                    finished = true;
                                    final_reason = FinishReason::Stop;
                                    final_stop_match = Some(StopMatch::Text(matched.to_string()));
                                    final_usage = chunk.usage;
                                    break;
                                }
                                let hold = stop_strings.iter().map(|s| s.len()).max().unwrap_or(0).saturating_sub(1);
                                let safe_end = floor_char_boundary(&accumulated_text, accumulated_text.len().saturating_sub(hold));
                                if safe_end > emitted_len {
                                    let emit_slice = &accumulated_text[emitted_len..safe_end];
                                    emitted_len = safe_end;
                                    for ev in feed_parser(&mut parser, emit_slice, &mut had_tool_calls) {
                                        yield ev;
                                    }
                                }
                            } else {
                                let emit_slice = &accumulated_text[emitted_len..];
                                emitted_len = accumulated_text.len();
                                for ev in feed_parser(&mut parser, emit_slice, &mut had_tool_calls) {
                                    yield ev;
                                }
                            }
                        }

                        if let Some(reason) = chunk.finish_reason {
                            finished = true;
                            final_reason = reason;
                            final_stop_match = chunk.stop_match;
                            final_usage = chunk.usage;
                            break;
                        }
                    }
                    Err(err) => {
                        yield ParsedEvent::Error(err);
                        return;
                    }
                }
            }

            if let Some(ds) = decode_stream.as_mut()
                && let Ok(Some(tail)) = ds.finish()
            {
                accumulated_text.push_str(&tail);
            }
            if (!finished || final_stop_match.is_none()) && emitted_len < accumulated_text.len() {
                let tail = &accumulated_text[emitted_len..];
                for ev in feed_parser(&mut parser, tail, &mut had_tool_calls) {
                    yield ev;
                }
            }

            if let Some(mut p) = parser {
                let finalize_res = if final_reason == FinishReason::Stop {
                    p.finish_at_eos()
                } else {
                    p.finish()
                };
                match finalize_res {
                    Ok(tail_out) => {
                        for ev in project_parser_events(tail_out, &mut had_tool_calls) {
                            yield ev;
                        }
                    }
                    Err(err) => {
                        tracing::warn!(error = %err, "unified parser finalize error");
                    }
                }
            }

            let usage = final_usage.unwrap_or(GenerationUsage {
                prompt_tokens,
                completion_tokens,
                cached_prompt_tokens: None,
            });

            yield ParsedEvent::Finished {
                finish_reason: final_reason,
                had_tool_calls,
                stop_match: final_stop_match,
                usage,
            };
        };

        Ok(Box::pin(stream))
    }
}

/// Token-level generation handle returned by [`FrontendState::generate_raw`].
pub struct RawGeneration {
    pub stream: Pin<Box<dyn Stream<Item = Result<GenerateOutput, EngineError>> + Send>>,
    pub cancel: CancellationToken,
    pub prompt_tokens: u32,
}

/// One ordered event produced by [`FrontendState::generate_parsed`].
#[derive(Debug, Clone)]
pub enum ParsedEvent {
    Reasoning(String),
    Text(String),
    ToolCall(ToolCallDelta),
    Finished {
        finish_reason: FinishReason,
        had_tool_calls: bool,
        stop_match: Option<StopMatch>,
        usage: GenerationUsage,
    },
    Error(EngineError),
}

pub type ParsedStream = Pin<Box<dyn Stream<Item = ParsedEvent> + Send>>;

fn feed_parser(
    parser: &mut Option<Box<dyn UnifiedParser>>,
    delta: &str,
    had_tool_calls: &mut bool,
) -> Vec<ParsedEvent> {
    let Some(p) = parser.as_mut() else {
        return vec![ParsedEvent::Text(delta.to_string())];
    };
    let mut out = UnifiedParserOutput::default();
    if let Err(err) = p.parse_into(delta, &mut out) {
        tracing::warn!(error = %err, "unified parser step error; emitting raw delta");
        return vec![ParsedEvent::Text(delta.to_string())];
    }
    project_parser_events(out, had_tool_calls)
}

fn project_parser_events(out: UnifiedParserOutput, had_tool_calls: &mut bool) -> Vec<ParsedEvent> {
    let mut events = Vec::with_capacity(out.events.len());
    for ev in out.events {
        match ev {
            UnifiedParserEvent::Reasoning(r) if !r.is_empty() => {
                events.push(ParsedEvent::Reasoning(r));
            }
            UnifiedParserEvent::Text(t) if !t.is_empty() => {
                events.push(ParsedEvent::Text(t));
            }
            UnifiedParserEvent::ToolCall(delta) => {
                *had_tool_calls = true;
                events.push(ParsedEvent::ToolCall(delta));
            }
            _ => {}
        }
    }
    events
}

fn find_stop_string<'a>(haystack: &str, stops: &'a [String]) -> Option<(usize, &'a str)> {
    let mut best: Option<(usize, &'a str)> = None;
    for s in stops {
        if s.is_empty() {
            continue;
        }
        if let Some(pos) = haystack.find(s.as_str()) {
            match best {
                None => best = Some((pos, s.as_str())),
                Some((best_pos, _)) if pos < best_pos => best = Some((pos, s.as_str())),
                _ => {}
            }
        }
    }
    best
}

fn floor_char_boundary(s: &str, mut index: usize) -> usize {
    index = index.min(s.len());
    while index > 0 && !s.is_char_boundary(index) {
        index -= 1;
    }
    index
}

/// Convert OpenAI chat tools to `dynamo-parsers-v2` [`Tool`] descriptors.
pub fn to_v2_tools(tools: Option<&[ChatCompletionTool]>) -> Vec<Tool> {
    let Some(tools) = tools else {
        return Vec::new();
    };
    tools
        .iter()
        .map(|t| Tool {
            name: t.function.name.clone(),
            description: t.function.description.clone(),
            parameters: t
                .function
                .parameters
                .clone()
                .unwrap_or(serde_json::Value::Object(serde_json::Map::new())),
            strict: t.function.strict,
        })
        .collect()
}

/// Extract text from chat messages when no chat template is configured.
pub fn extract_chat_text(messages: &[ChatCompletionRequestMessage]) -> String {
    for msg in messages.iter().rev() {
        if let ChatCompletionRequestMessage::User(user_msg) = msg {
            match &user_msg.content {
                ChatCompletionRequestUserMessageContent::Text(t) => return t.clone(),
                ChatCompletionRequestUserMessageContent::Array(parts) => {
                    let texts: Vec<&str> = parts
                        .iter()
                        .filter_map(|p| match p {
                            ChatCompletionRequestUserMessageContentPart::Text(t) => {
                                Some(t.text.as_str())
                            }
                            _ => None,
                        })
                        .collect();
                    if !texts.is_empty() {
                        return texts.join(" ");
                    }
                }
            }
        }
    }
    String::new()
}

/// Extract text or token IDs from an OpenAI Completions `Prompt`.
pub fn extract_completion_prompt(prompt: &Prompt) -> Result<PromptInput, EngineError> {
    match prompt {
        Prompt::String(s) => Ok(PromptInput::Text(s.clone())),
        Prompt::StringArray(arr) => Ok(PromptInput::Text(arr.join(" "))),
        Prompt::IntegerArray(ids) => Ok(PromptInput::Tokens(ids.clone())),
        Prompt::ArrayOfIntegerArray(batches) => batches
            .first()
            .cloned()
            .map(PromptInput::Tokens)
            .ok_or_else(|| EngineError::invalid_argument("empty token prompt array")),
    }
}

/// Load a [`Tokenizer`] from a local file path.
pub fn load_tokenizer_from_file(path: &Path) -> anyhow::Result<Arc<Tokenizer>> {
    let path_str = path
        .to_str()
        .ok_or_else(|| anyhow::anyhow!("non-UTF-8 tokenizer path: {}", path.display()))?;
    let tk = Tokenizer::from_file(path_str)?;
    Ok(Arc::new(tk))
}

/// Parse a `tokenizer_config.json` and build a [`PromptFormatter`] if it carries a `chat_template`.
pub fn load_formatter_from_file(path: &Path) -> Option<PromptFormatter> {
    let raw = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            tracing::warn!(path = %path.display(), error = %e, "failed to read tokenizer_config.json");
            return None;
        }
    };
    let config: ChatTemplate = match serde_json::from_str(&raw) {
        Ok(c) => c,
        Err(e) => {
            tracing::warn!(path = %path.display(), error = %e, "failed to parse tokenizer_config.json");
            return None;
        }
    };
    config.chat_template.as_ref()?;
    match PromptFormatter::from_parts(config, ContextMixins::default(), false) {
        Ok(f) => Some(f),
        Err(e) => {
            tracing::warn!(path = %path.display(), error = %e, "failed to build chat-template renderer");
            None
        }
    }
}

/// Download `tokenizer.json` and optional `tokenizer_config.json` from HuggingFace Hub.
pub async fn fetch_hf_assets(
    repo_id: &str,
    revision: &str,
) -> anyhow::Result<(PathBuf, Option<PathBuf>)> {
    use hf_hub::{HFClient, split_id};

    tracing::info!(
        repo = repo_id,
        revision,
        "fetching tokenizer assets from HF Hub"
    );
    let (owner, name) = split_id(repo_id);
    let client = HFClient::new()?;
    let tokenizer_path = client
        .model(owner, name)
        .download_file()
        .filename("tokenizer.json")
        .revision(revision)
        .send()
        .await?;
    let config_path = client
        .model(owner, name)
        .download_file()
        .filename("tokenizer_config.json")
        .revision(revision)
        .send()
        .await
        .ok();
    Ok((tokenizer_path, config_path))
}

/// Helper to build a [`GenerateOutput`] containing one or more token IDs (re-exported for convenience).
pub fn token_output(token_id: u32) -> GenerateOutput {
    GenerateOutput::token(token_id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_renderer::RenderedSegment;

    #[test]
    fn a_segment_encoding_error_is_returned_not_retried_as_one_text() {
        // `H` + `e` merge to id 18, which this tokenizer also declares as the
        // control token `He`, so the request text `He` cannot be encoded as
        // ordinary text. Encoding the prompt as one text instead would turn
        // the request's `</s>` into control token 23.
        let mut json: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../tokenizers/tests/data/minimal-bpe/tokenizer.json"
            ))
            .unwrap(),
        )
        .unwrap();
        let added = |id: u32, content: &str| {
            serde_json::json!({
                "id": id, "content": content, "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true
            })
        };
        json["added_tokens"] = serde_json::json!([added(18, "He"), added(23, "</s>")]);
        let path = std::env::temp_dir().join(format!(
            "dynamo-server-segments-{}.json",
            std::process::id()
        ));
        std::fs::write(&path, json.to_string()).unwrap();
        let tokenizer = load_tokenizer_from_file(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let state = FrontendState::new(
            Arc::new(crate::EchoEngine::new(EngineInfo::new(
                "echo", "test", 4096,
            ))),
            Some(tokenizer),
            None,
            None,
        );

        let prompt = |text: &str| {
            RenderedPrompt::segmented(vec![
                RenderedSegment::new("hello ", true),
                RenderedSegment::new(text, false),
                RenderedSegment::new("</s>", false),
            ])
        };
        match state.prompt_input_from_rendered(&prompt("world")).unwrap() {
            PromptInput::Tokens(ids) => assert!(!ids.contains(&23), "{ids:?}"),
            PromptInput::Text(_) => panic!("a loaded tokenizer encodes the prompt"),
        }
        let error = state.prompt_input_from_rendered(&prompt("He")).unwrap_err();
        assert!(
            error.message.contains("control-token id 18"),
            "unexpected error: {}",
            error.message
        );
    }
}
