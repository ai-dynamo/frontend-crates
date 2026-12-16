// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `POST /v1/completions` — OpenAI Legacy Completions API.

use std::convert::Infallible;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::{
    IntoResponse, Response,
    sse::{Event, KeepAlive, Sse},
};
use dynamo_protocols::types::{
    Choice, CompletionFinishReason, CompletionUsage, CreateCompletionRequest,
    CreateCompletionResponse, Prompt, Stop,
};
use futures::StreamExt;

use crate::engine::{FinishReason, GenerateRequest, PromptInput, SamplingParams, StoppingParams};
use crate::http::handlers::engine_error_to_openai_response;
use crate::lifecycle::track_inflight_response;
use crate::pipeline::{FrontendState, ParsedEvent, ParsedStream};

pub async fn handler(
    State(state): State<FrontendState>,
    headers: HeaderMap,
    Json(req): Json<CreateCompletionRequest>,
) -> Response {
    let request_id = headers
        .get("x-request-id")
        .and_then(|v| v.to_str().ok())
        .filter(|s| !s.is_empty())
        .map(String::from)
        .unwrap_or_else(|| format!("cmpl-{}", uuid::Uuid::new_v4()));

    let model = if req.model.is_empty() {
        state.info.served_model_name.clone()
    } else {
        req.model.clone()
    };

    let input = match &req.prompt {
        Prompt::String(s) => state.prompt_input_from_text(s.clone()),
        Prompt::StringArray(arr) => state.prompt_input_from_text(arr.join(" ")),
        Prompt::IntegerArray(ids) => PromptInput::Tokens(ids.clone()),
        Prompt::ArrayOfIntegerArray(batches) => match batches.first() {
            Some(ids) => PromptInput::Tokens(ids.clone()),
            None => {
                return engine_error_to_openai_response(
                    &crate::engine::EngineError::invalid_argument("empty token prompt array"),
                );
            }
        },
    };

    let mut stop_token_ids = state.info.eos_token_ids.clone();
    let mut stop_strings = Vec::new();
    match &req.stop {
        Some(Stop::String(s)) => stop_strings.push(s.clone()),
        Some(Stop::StringArray(arr)) => stop_strings.extend(arr.iter().cloned()),
        Some(Stop::TokenIdArray(ids)) => stop_token_ids.extend(ids.iter().copied()),
        None => {}
    }

    let gen_req = GenerateRequest {
        request_id: request_id.clone(),
        model: model.clone(),
        input,
        sampling: SamplingParams {
            temperature: req.temperature.map(f64::from),
            top_p: req.top_p.map(f64::from),
            frequency_penalty: req.frequency_penalty.map(f64::from),
            presence_penalty: req.presence_penalty.map(f64::from),
            seed: req.seed.and_then(|s| u64::try_from(s).ok()),
            ..Default::default()
        },
        stopping: StoppingParams {
            max_tokens: req.max_tokens,
            stop_token_ids,
            stop_strings,
            ..Default::default()
        },
        logprobs: Default::default(),
        kv: Default::default(),
        guided: None,
        priority: None,
        target_dp_rank: None,
        lora_name: None,
        extra: Default::default(),
    };

    let stream = match state
        .generate_parsed("completions", gen_req, &[], false)
        .await
    {
        Ok(s) => s,
        Err(err) => return engine_error_to_openai_response(&err),
    };

    let created = unix_now_secs();
    if req.stream == Some(true) {
        let permit = state.observer.acquire_inflight();
        let sse = Sse::new(make_stream(request_id, model, created, stream))
            .keep_alive(KeepAlive::default())
            .into_response();
        track_inflight_response(sse, permit)
    } else {
        collect_unary(request_id, model, created, stream).await
    }
}

fn make_stream(
    id: String,
    model: String,
    created: u32,
    mut stream: ParsedStream,
) -> impl futures::Stream<Item = Result<Event, Infallible>> {
    async_stream::stream! {
        while let Some(ev) = stream.next().await {
            match ev {
                ParsedEvent::Text(text) | ParsedEvent::Reasoning(text) => {
                    let chunk = CreateCompletionResponse {
                        id: id.clone(),
                        object: "text_completion".to_string(),
                        created,
                        model: model.clone(),
                        choices: vec![Choice {
                            index: 0,
                            text,
                            finish_reason: None,
                            logprobs: None,
                            token_ids: None,
                            prompt_token_ids: None,
                        }],
                        usage: None,
                        system_fingerprint: None,
                    };
                    yield Ok(Event::default().data(serde_json::to_string(&chunk).unwrap()));
                }
                ParsedEvent::ToolCall(_) => {}
                ParsedEvent::Finished { finish_reason, .. } => {
                    let final_chunk = CreateCompletionResponse {
                        id: id.clone(),
                        object: "text_completion".to_string(),
                        created,
                        model: model.clone(),
                        choices: vec![Choice {
                            index: 0,
                            text: String::new(),
                            finish_reason: Some(map_finish(finish_reason)),
                            logprobs: None,
                            token_ids: None,
                            prompt_token_ids: None,
                        }],
                        usage: None,
                        system_fingerprint: None,
                    };
                    yield Ok(Event::default().data(serde_json::to_string(&final_chunk).unwrap()));
                    break;
                }
                ParsedEvent::Error(err) => {
                    let payload = serde_json::json!({
                        "error": { "message": err.message, "type": "server_error" }
                    });
                    yield Ok(Event::default().data(payload.to_string()));
                    break;
                }
            }
        }
        yield Ok(Event::default().data("[DONE]"));
    }
}

async fn collect_unary(
    id: String,
    model: String,
    created: u32,
    mut stream: ParsedStream,
) -> Response {
    let mut text = String::new();
    let mut finish_reason = FinishReason::Stop;
    let mut usage = None;

    while let Some(ev) = stream.next().await {
        match ev {
            ParsedEvent::Text(t) | ParsedEvent::Reasoning(t) => text.push_str(&t),
            ParsedEvent::ToolCall(_) => {}
            ParsedEvent::Finished {
                finish_reason: fr,
                usage: u,
                ..
            } => {
                finish_reason = fr;
                usage = Some(u);
                break;
            }
            ParsedEvent::Error(err) => return engine_error_to_openai_response(&err),
        }
    }

    let resp = CreateCompletionResponse {
        id,
        object: "text_completion".to_string(),
        created,
        model,
        choices: vec![Choice {
            index: 0,
            text,
            finish_reason: Some(map_finish(finish_reason)),
            logprobs: None,
            token_ids: None,
            prompt_token_ids: None,
        }],
        usage: usage.map(|u| CompletionUsage {
            prompt_tokens: u.prompt_tokens,
            completion_tokens: u.completion_tokens,
            total_tokens: u.total_tokens(),
            prompt_tokens_details: None,
            completion_tokens_details: None,
        }),
        system_fingerprint: None,
    };
    Json(resp).into_response()
}

fn map_finish(reason: FinishReason) -> CompletionFinishReason {
    match reason {
        FinishReason::Stop | FinishReason::Cancelled => CompletionFinishReason::Stop,
        FinishReason::Length => CompletionFinishReason::Length,
    }
}

fn unix_now_secs() -> u32 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as u32)
        .unwrap_or(0)
}
