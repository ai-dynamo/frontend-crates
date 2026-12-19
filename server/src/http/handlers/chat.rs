// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `POST /v1/chat/completions` — OpenAI Chat Completions API.

use std::collections::BTreeMap;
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
    ChatChoice, ChatChoiceStream, ChatCompletionMessageContent, ChatCompletionMessageToolCall,
    ChatCompletionMessageToolCallChunk, ChatCompletionResponseMessage,
    ChatCompletionStreamResponseDelta, CompletionUsage, CreateChatCompletionRequest,
    CreateChatCompletionResponse, CreateChatCompletionStreamResponse, FinishReason as OaiFinish,
    FunctionCall, FunctionCallStream, FunctionType, Role, Stop,
};
use futures::StreamExt;

use crate::engine::{FinishReason, GenerateRequest, SamplingParams, StoppingParams};
use crate::http::handlers::engine_error_to_openai_response;
use crate::lifecycle::track_inflight_response;
use crate::pipeline::{FrontendState, ParsedEvent, ParsedStream, to_v2_tools};

pub async fn handler(
    State(state): State<FrontendState>,
    headers: HeaderMap,
    Json(req): Json<CreateChatCompletionRequest>,
) -> Response {
    let request_id = headers
        .get("x-request-id")
        .and_then(|v| v.to_str().ok())
        .filter(|s| !s.is_empty())
        .map(String::from)
        .unwrap_or_else(|| format!("chatcmpl-{}", uuid::Uuid::new_v4()));

    let model = if req.model.is_empty() {
        state.info.served_model_name.clone()
    } else {
        req.model.clone()
    };

    let rendered = match state.render_chat_prompt(&req) {
        Ok(r) => r,
        Err(err) => return engine_error_to_openai_response(&err),
    };
    let input = match state.prompt_input_from_rendered(&rendered) {
        Ok(input) => input,
        Err(err) => return engine_error_to_openai_response(&err),
    };

    let mut stop_token_ids = state.info.eos_token_ids.clone();
    let mut stop_strings = Vec::new();
    match &req.stop {
        Some(Stop::String(s)) => stop_strings.push(s.clone()),
        Some(Stop::StringArray(arr)) => stop_strings.extend(arr.iter().cloned()),
        Some(Stop::TokenIdArray(ids)) => stop_token_ids.extend(ids.iter().copied()),
        None => {}
    }

    #[allow(deprecated)]
    let max_tokens = req.max_completion_tokens.or(req.max_tokens);

    let mut gen_req = GenerateRequest {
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
            max_tokens,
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
    if let Some(salt) = req.prompt_cache_key.as_ref() {
        gen_req.kv.cache_salt = Some(salt.clone());
    }

    let v2_tools = to_v2_tools(req.tools.as_deref());
    let parsed_stream = match state
        .generate_parsed("chat_completions", gen_req, &v2_tools, true)
        .await
    {
        Ok(s) => s,
        Err(err) => return engine_error_to_openai_response(&err),
    };

    let created = unix_now_secs();
    let include_usage = req.stream_options.as_ref().is_some_and(|o| o.include_usage);

    if req.stream == Some(true) {
        let body_permit = state.observer.acquire_inflight();
        let sse = Sse::new(make_sse_stream(
            request_id,
            model,
            created,
            include_usage,
            parsed_stream,
        ))
        .keep_alive(KeepAlive::default())
        .into_response();
        track_inflight_response(sse, body_permit)
    } else {
        collect_unary(request_id, model, created, parsed_stream).await
    }
}

fn make_sse_stream(
    id: String,
    model: String,
    created: u32,
    include_usage: bool,
    mut stream: ParsedStream,
) -> impl futures::Stream<Item = Result<Event, Infallible>> {
    async_stream::stream! {
        let mut sent_role = false;
        let mut call_ids: BTreeMap<usize, String> = BTreeMap::new();

        while let Some(ev) = stream.next().await {
            match ev {
                ParsedEvent::Reasoning(delta) => {
                    let role = (!sent_role).then_some(Role::Assistant);
                    sent_role = true;
                    let chunk = make_chunk(&id, &model, created, role, None, Some(delta), None, None, None);
                    yield Ok(Event::default().data(serde_json::to_string(&chunk).unwrap()));
                }
                ParsedEvent::Text(delta) => {
                    let role = (!sent_role).then_some(Role::Assistant);
                    sent_role = true;
                    let chunk = make_chunk(
                        &id,
                        &model,
                        created,
                        role,
                        Some(ChatCompletionMessageContent::Text(delta)),
                        None,
                        None,
                        None,
                        None,
                    );
                    yield Ok(Event::default().data(serde_json::to_string(&chunk).unwrap()));
                }
                ParsedEvent::ToolCall(tc) => {
                    let role = (!sent_role).then_some(Role::Assistant);
                    sent_role = true;
                    let is_new = !call_ids.contains_key(&tc.tool_index);
                    let call_id = call_ids
                        .entry(tc.tool_index)
                        .or_insert_with(|| format!("call_{}", uuid::Uuid::new_v4().simple()))
                        .clone();
                    let chunk_tc = ChatCompletionMessageToolCallChunk {
                        custom: None,
                        index: tc.tool_index as u32,
                        id: is_new.then_some(call_id),
                        r#type: is_new.then_some(FunctionType::Function),
                        function: Some(FunctionCallStream {
                            name: tc.name,
                            arguments: (!tc.arguments.is_empty()).then_some(tc.arguments),
                        }),
                    };
                    let chunk = make_chunk(
                        &id,
                        &model,
                        created,
                        role,
                        None,
                        None,
                        Some(vec![chunk_tc]),
                        None,
                        None,
                    );
                    yield Ok(Event::default().data(serde_json::to_string(&chunk).unwrap()));
                }
                ParsedEvent::Finished { finish_reason, had_tool_calls, usage, .. } => {
                    if !sent_role {
                        let first = make_chunk(&id, &model, created, Some(Role::Assistant), None, None, None, None, None);
                        yield Ok(Event::default().data(serde_json::to_string(&first).unwrap()));
                    }
                    let oai_reason = map_finish_reason(finish_reason, had_tool_calls);
                    let final_chunk = make_chunk(
                        &id,
                        &model,
                        created,
                        None,
                        None,
                        None,
                        None,
                        Some(oai_reason),
                        None,
                    );
                    yield Ok(Event::default().data(serde_json::to_string(&final_chunk).unwrap()));

                    if include_usage {
                        let usage_chunk = CreateChatCompletionStreamResponse {
                            id: id.clone(),
                            object: "chat.completion.chunk".to_string(),
                            created,
                            model: model.clone(),
                            choices: Vec::new(),
                            usage: Some(CompletionUsage {
                                prompt_tokens: usage.prompt_tokens,
                                completion_tokens: usage.completion_tokens,
                                total_tokens: usage.total_tokens(),
                                prompt_tokens_details: None,
                                completion_tokens_details: None,
                            }),
                            system_fingerprint: None,
                            service_tier: None,
                        };
                        yield Ok(Event::default().data(serde_json::to_string(&usage_chunk).unwrap()));
                    }
                    break;
                }
                ParsedEvent::Error(err) => {
                    let payload = serde_json::json!({
                        "error": {
                            "message": err.message,
                            "type": "server_error",
                        }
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
    let mut reasoning = String::new();
    let mut calls: BTreeMap<usize, (String, String, String)> = BTreeMap::new();
    let mut finish_reason = FinishReason::Stop;
    let mut had_tool_calls = false;
    let mut usage = None;

    while let Some(ev) = stream.next().await {
        match ev {
            ParsedEvent::Reasoning(r) => reasoning.push_str(&r),
            ParsedEvent::Text(t) => text.push_str(&t),
            ParsedEvent::ToolCall(tc) => {
                had_tool_calls = true;
                let entry = calls.entry(tc.tool_index).or_insert_with(|| {
                    (
                        format!("call_{}", uuid::Uuid::new_v4().simple()),
                        String::new(),
                        String::new(),
                    )
                });
                if let Some(name) = tc.name {
                    entry.1 = name;
                }
                entry.2.push_str(&tc.arguments);
            }
            ParsedEvent::Finished {
                finish_reason: fr,
                had_tool_calls: htc,
                usage: u,
                ..
            } => {
                finish_reason = fr;
                had_tool_calls |= htc;
                usage = Some(u);
                break;
            }
            ParsedEvent::Error(err) => {
                return engine_error_to_openai_response(&err);
            }
        }
    }

    let tool_calls = (!calls.is_empty()).then(|| {
        calls
            .into_values()
            .map(|(call_id, name, arguments)| ChatCompletionMessageToolCall {
                custom: None,
                id: call_id,
                r#type: FunctionType::Function,
                function: FunctionCall { name, arguments },
            })
            .collect::<Vec<_>>()
    });

    let content = if text.is_empty() && tool_calls.is_some() {
        None
    } else {
        Some(ChatCompletionMessageContent::Text(text))
    };
    let reasoning_content = (!reasoning.is_empty()).then_some(reasoning);
    let oai_finish = map_finish_reason(finish_reason, had_tool_calls);

    #[allow(deprecated)]
    let resp = CreateChatCompletionResponse {
        id,
        object: "chat.completion".to_string(),
        created,
        model,
        choices: vec![ChatChoice {
            index: 0,
            message: ChatCompletionResponseMessage {
                role: Role::Assistant,
                content,
                tool_calls,
                refusal: None,
                function_call: None,
                audio: None,
                reasoning_content,
            },
            finish_reason: Some(oai_finish),
            logprobs: None,
            token_ids: None,
        }],
        usage: usage.map(|u| CompletionUsage {
            prompt_tokens: u.prompt_tokens,
            completion_tokens: u.completion_tokens,
            total_tokens: u.total_tokens(),
            prompt_tokens_details: None,
            completion_tokens_details: None,
        }),
        system_fingerprint: None,
        service_tier: None,
    };
    Json(resp).into_response()
}

fn map_finish_reason(reason: FinishReason, had_tool_calls: bool) -> OaiFinish {
    if had_tool_calls && reason == FinishReason::Stop {
        return OaiFinish::ToolCalls;
    }
    match reason {
        FinishReason::Stop | FinishReason::Cancelled => OaiFinish::Stop,
        FinishReason::Length => OaiFinish::Length,
    }
}

#[allow(clippy::too_many_arguments)]
fn make_chunk(
    id: &str,
    model: &str,
    created: u32,
    role: Option<Role>,
    content: Option<ChatCompletionMessageContent>,
    reasoning_content: Option<String>,
    tool_calls: Option<Vec<ChatCompletionMessageToolCallChunk>>,
    finish_reason: Option<OaiFinish>,
    usage: Option<CompletionUsage>,
) -> CreateChatCompletionStreamResponse {
    CreateChatCompletionStreamResponse {
        id: id.to_string(),
        object: "chat.completion.chunk".to_string(),
        created,
        model: model.to_string(),
        choices: vec![ChatChoiceStream {
            index: 0,
            delta: ChatCompletionStreamResponseDelta {
                content,
                role,
                tool_calls,
                function_call: None,
                refusal: None,
                reasoning_content,
            },
            finish_reason,
            logprobs: None,
            token_ids: None,
        }],
        usage,
        system_fingerprint: None,
        service_tier: None,
    }
}

fn unix_now_secs() -> u32 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as u32)
        .unwrap_or(0)
}
