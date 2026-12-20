// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared frontend state and generation pipeline wiring:
//! `dynamo-renderer` -> `dynamo-tokenizers` -> [`InferenceEngine`] -> `DecodeStream` -> `dynamo-parsers-v2`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::time::Instant;

use dynamo_parsers_v2::unified::{gemma4, kimi_k3, resolve_unified_parser};
use dynamo_parsers_v2::{
    DecodedPiece, Tool, ToolCallDelta, UnifiedParser, UnifiedParserEvent, UnifiedParserInit,
    UnifiedParserOutput,
};
use dynamo_protocols::types::{
    ChatCompletionRequestMessage, ChatCompletionRequestUserMessageContent,
    ChatCompletionRequestUserMessageContentPart, ChatCompletionTool, CreateChatCompletionRequest,
    Prompt,
};
use dynamo_renderer::{ChatTemplate, ContextMixins, PromptFormatter, RenderedPrompt};
use dynamo_tokenizers::{AdmittedPiece, EncodeSegment, StopGate, Tokenizer};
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

    pub fn encode_rendered(&self, rendered: &RenderedPrompt) -> Option<Vec<u32>> {
        let tk = self.tokenizer.as_ref()?;
        if let Some(segments) = rendered.encode_segments()
            && let Ok(enc) = tk.encode_segments(&segments)
        {
            return Some(enc.token_ids().to_vec());
        }
        tk.encode(rendered.as_str())
            .ok()
            .map(|enc| enc.token_ids().to_vec())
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
    pub fn prompt_input_from_rendered(&self, rendered: &RenderedPrompt) -> PromptInput {
        if let Some(ids) = self.encode_rendered(rendered) {
            PromptInput::Tokens(ids)
        } else {
            PromptInput::Text(rendered.as_str().to_string())
        }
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
        let mut stop_strings = request.stopping.stop_strings.clone();
        stop_strings.retain(|s| !s.is_empty());
        let max_stop = stop_strings.iter().map(String::len).max().unwrap_or(0);
        let hold = max_stop.saturating_sub(1);
        let include_stop_in_output = request.stopping.include_stop_in_output;

        let tokenizer = self.tokenizer.clone();
        let mut setup = Some((
            self.parser_family.clone().filter(|_| enable_parser),
            tools.to_vec(),
        ));
        let RawGeneration {
            stream: raw_stream,
            cancel,
            prompt_tokens,
        } = self.generate_raw(endpoint, request).await?;

        let stream = async_stream::stream! {
            let mut completion_tokens: u32 = 0;
            let mut parser = None;
            let mut decode_stream = None;
            let mut piece_input = None;
            let mut pending = String::new();
            let mut final_usage: Option<GenerationUsage> = None;
            let mut final_reason = FinishReason::Stop;
            let mut final_stop_match: Option<StopMatch> = None;
            let mut calls = ToolCalls::default();

            tokio::pin!(raw_stream);

            while let Some(item) = raw_stream.next().await {
                match item {
                    Ok(chunk) => {
                        let delta_tokens = chunk.token_ids.len() as u32;
                        completion_tokens = completion_tokens.saturating_add(delta_tokens);

                        if delta_tokens == 0 && chunk.text.as_deref().is_none_or(str::is_empty) && chunk.finish_reason.is_none() {
                            continue;
                        }
                        if let Some((family, tools)) = setup.take() {
                            if let Some(family) = family.as_deref() {
                                let tk = tokenizer.as_deref().filter(|_| chunk.text.is_none() && delta_tokens > 0);
                                match serving_parser(family, &tools, &prompt_ids_for_decode, tk, &stop_strings) {
                                    Ok((p, input)) => {
                                        parser = Some(p);
                                        calls.pending = input.as_ref().map(|_| HashMap::new());
                                        piece_input = input;
                                    }
                                    Err(err) => tracing::warn!(family, error = %err, "failed to initialize unified parser"),
                                }
                            }
                            let skip_special = parser.as_ref().is_none_or(|p| !p.preserve_special_tokens());
                            decode_stream = tokenizer.as_ref().map(|tk| tk.decode_stream(&prompt_ids_for_decode, skip_special));
                        }

                        let mut delta_text = String::new();
                        let mut contributions = Vec::new();
                        if let Some(text) = chunk.text {
                            if delta_tokens == 0 && !text.is_empty() {
                                completion_tokens = completion_tokens.saturating_add(1);
                            }
                            delta_text = text;
                        } else if let Some(ds) = decode_stream.as_mut() {
                            for tid in &chunk.token_ids {
                                match ds.step(*tid) {
                                    Ok(Some(piece)) => match &piece_input {
                                        Some(input) => input.contribute(*tid, piece, &mut contributions),
                                        None => delta_text.push_str(&piece),
                                    },
                                    Ok(None) => {}
                                    Err(err) => {
                                        tracing::warn!(error = %err, "detokenizer step error");
                                    }
                                }
                            }
                        }

                        if chunk.finish_reason.is_some()
                            && let Some(ds) = decode_stream.as_mut()
                            && let Ok(Some(tail)) = ds.finish()
                        {
                            delta_text.push_str(&tail);
                        }

                        if let (Some(input), Some(p)) = (&mut piece_input, &mut parser) {
                            if !delta_text.is_empty() {
                                contributions.push((None, delta_text));
                            }
                            let (step, hit) = input.gate.push_batch(contributions, include_stop_in_output);
                            for ev in feed_pieces(p.as_mut(), &step.pieces, &mut calls) {
                                yield ev;
                            }
                            if let Some(index) = hit {
                                cancel.cancel();
                                final_stop_match = Some(StopMatch::Text(stop_strings[index].clone()));
                                final_usage = chunk.usage;
                                break;
                            }
                        } else if !delta_text.is_empty() {
                            pending.push_str(&delta_text);
                            let matched = stop_strings.iter()
                                .filter_map(|s| pending.find(s).map(|pos| (pos, s)))
                                .min_by_key(|(pos, _)| *pos);
                            let end = match matched {
                                Some((pos, stop)) => pos + if include_stop_in_output { stop.len() } else { 0 },
                                None => pending.floor_char_boundary(pending.len().saturating_sub(hold)),
                            };
                            if end > 0 {
                                for ev in feed_parser(&mut parser, &pending[..end], &mut calls) {
                                    yield ev;
                                }
                                pending.drain(..end);
                            }
                            if let Some((_, stop)) = matched {
                                pending.clear();
                                cancel.cancel();
                                final_stop_match = Some(StopMatch::Text(stop.to_owned()));
                                final_usage = chunk.usage;
                                break;
                            }
                        }

                        if let Some(reason) = chunk.finish_reason {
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

            let stopped_on_string = piece_input.is_some() && matches!(final_stop_match, Some(StopMatch::Text(_)));
            if let (Some(input), Some(p)) = (piece_input, &mut parser) {
                for ev in feed_pieces(p.as_mut(), &input.gate.finish().pieces, &mut calls) {
                    yield ev;
                }
            } else if !pending.is_empty() {
                for ev in feed_parser(&mut parser, &pending, &mut calls) {
                    yield ev;
                }
            }

            if let Some(mut p) = parser {
                let finalize_res = if final_reason == FinishReason::Stop && !stopped_on_string {
                    p.finish_at_eos()
                } else {
                    p.finish()
                };
                match finalize_res {
                    Ok(tail_out) => {
                        for ev in project_parser_events(tail_out, &mut calls) {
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
                had_tool_calls: calls.emitted != 0,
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

struct PieceInput {
    controls: HashMap<u32, (u32, &'static str)>,
    gate: StopGate,
}

impl PieceInput {
    fn bind(tk: &Tokenizer, markers: &[(u32, &'static str)], stops: &[String]) -> Option<Self> {
        let special = tk.special_token_ids().unwrap_or_default();
        let mut controls = HashMap::new();
        for &(key, marker) in markers {
            let id = match tk.token_to_id(marker) {
                Ok(None) => return None,
                Ok(Some(id)) if special.contains(&id) => id,
                _ => {
                    // Kimi's added markers can be special:false and TikToken lacks token_to_id.
                    let trusted = tk.encode_segments(&[EncodeSegment::control(marker)]).ok()?;
                    let &[id] = trusted.token_ids() else {
                        return None;
                    };
                    let ordinary = tk
                        .encode_segments(&[EncodeSegment::ordinary(marker)])
                        .ok()?;
                    if ordinary.token_ids().contains(&id) {
                        return None;
                    }
                    id
                }
            };
            if controls.insert(id, (key, marker)).is_some() {
                return None;
            }
        }
        Some(Self {
            controls,
            gate: StopGate::new(stops).ok()?,
        })
    }

    fn contribute(&self, id: u32, mut text: String, out: &mut Vec<(Option<u32>, String)>) {
        let key = self.controls.get(&id).and_then(|&(key, marker)| {
            // A control can also make a pending byte fallback visible.
            let prefix = text.strip_suffix(marker)?;
            if !prefix.is_empty() {
                out.push((None, prefix.to_owned()));
                text.drain(..prefix.len());
            }
            Some(key)
        });
        out.push((key, text));
    }
}

fn serving_parser(
    family: &str,
    tools: &[Tool],
    prompt: &[u32],
    tokenizer: Option<&Tokenizer>,
    stops: &[String],
) -> anyhow::Result<(Box<dyn UnifiedParser>, Option<PieceInput>)> {
    let entry = resolve_unified_parser(family)
        .ok_or_else(|| anyhow::anyhow!("unknown unified parser family {family}"))?;
    let input = tokenizer.filter(|_| !entry.is_vendor()).and_then(|tk| {
        match entry.descriptor.family.as_str() {
            "gemma4" => PieceInput::bind(tk, gemma4::CONTROLS, stops)
                .map(|input| (gemma4::with_decoded_pieces(tools), input)),
            "kimi_k3" => PieceInput::bind(tk, kimi_k3::CONTROLS, stops)
                .map(|input| (kimi_k3::with_decoded_pieces(), input)),
            _ => None,
        }
    });
    let (mut parser, input) = match input {
        Some((p, input)) => (p, Some(input)),
        None => (entry.create(tools)?, None),
    };
    parser.initialize_request(UnifiedParserInit {
        prompt_token_ids: prompt.to_vec(),
        ..Default::default()
    })?;
    Ok((parser, input))
}

#[derive(Default)]
struct ToolCalls {
    pending: Option<HashMap<usize, ToolCallDelta>>,
    emitted: usize,
}

fn feed_pieces(
    parser: &mut dyn UnifiedParser,
    pieces: &[AdmittedPiece],
    calls: &mut ToolCalls,
) -> Vec<ParsedEvent> {
    if pieces.is_empty() {
        return Vec::new();
    }
    let decoded: Vec<_> = pieces
        .iter()
        .map(|piece| match piece {
            AdmittedPiece::Control(id) => DecodedPiece::Control(*id),
            AdmittedPiece::Text(text) => DecodedPiece::Text(text),
        })
        .collect();
    let mut out = UnifiedParserOutput::default();
    if let Err(err) = parser.parse_decoded_pieces_into(&decoded, &mut out) {
        tracing::warn!(error = %err, "unified parser step error");
    }
    project_parser_events(out, calls)
}

fn feed_parser(
    parser: &mut Option<Box<dyn UnifiedParser>>,
    delta: &str,
    calls: &mut ToolCalls,
) -> Vec<ParsedEvent> {
    let Some(p) = parser.as_mut() else {
        return vec![ParsedEvent::Text(delta.to_string())];
    };
    let mut out = UnifiedParserOutput::default();
    if let Err(err) = p.parse_into(delta, &mut out) {
        tracing::warn!(error = %err, "unified parser step error; emitting raw delta");
        return vec![ParsedEvent::Text(delta.to_string())];
    }
    project_parser_events(out, calls)
}

fn project_parser_events(out: UnifiedParserOutput, calls: &mut ToolCalls) -> Vec<ParsedEvent> {
    let mut events = Vec::with_capacity(out.events.len());
    for ev in out.events {
        match ev {
            UnifiedParserEvent::Reasoning(r) if !r.is_empty() => {
                events.push(ParsedEvent::Reasoning(r));
            }
            UnifiedParserEvent::Text(t) if !t.is_empty() => {
                events.push(ParsedEvent::Text(t));
            }
            UnifiedParserEvent::ToolCallAbandoned { tool_index } => {
                if let Some(pending) = &mut calls.pending {
                    pending.remove(&tool_index);
                }
            }
            UnifiedParserEvent::ToolCall(mut delta) => {
                if let Some(pending) = &mut calls.pending {
                    if let Some(mut prefix) = pending.remove(&delta.tool_index) {
                        prefix.arguments.push_str(&delta.arguments);
                        delta.name = prefix.name.or(delta.name);
                        delta.arguments = prefix.arguments;
                    }
                    if !delta.complete {
                        pending.insert(delta.tool_index, delta);
                        continue;
                    }
                    delta.tool_index = calls.emitted;
                }
                calls.emitted += 1;
                events.push(ParsedEvent::ToolCall(delta));
            }
            _ => {}
        }
    }
    events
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
