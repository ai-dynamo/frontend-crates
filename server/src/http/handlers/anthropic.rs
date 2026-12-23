// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `POST /v1/messages` — Anthropic Messages API (streaming SSE + unary, thinking/text/tool_use).

use std::collections::BTreeMap;
use std::convert::Infallible;

use axum::Json;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::{
    IntoResponse, Response,
    sse::{Event, KeepAlive, Sse},
};
use dynamo_parsers_v2::Tool;
use dynamo_protocols::types::anthropic::{
    AnthropicContentBlock, AnthropicCreateMessageRequest, AnthropicDelta, AnthropicMessageContent,
    AnthropicMessageDeltaBody, AnthropicMessageResponse, AnthropicResponseContentBlock,
    AnthropicRole, AnthropicStopReason, AnthropicStreamEvent, AnthropicUsage,
};
use futures::StreamExt;

use crate::engine::{FinishReason, GenerateRequest, SamplingParams, StoppingParams};
use crate::http::handlers::engine_error_to_anthropic_response;
use crate::lifecycle::track_inflight_response;
use crate::pipeline::{FrontendState, ParsedEvent, ParsedStream};

pub async fn handler(
    State(state): State<FrontendState>,
    headers: HeaderMap,
    Json(req): Json<AnthropicCreateMessageRequest>,
) -> Response {
    let request_id = headers
        .get("x-request-id")
        .and_then(|v| v.to_str().ok())
        .filter(|s| !s.is_empty())
        .map(String::from)
        .unwrap_or_else(|| format!("msg_{}", uuid::Uuid::new_v4().simple()));

    let model = if req.model.is_empty() {
        state.info.served_model_name.clone()
    } else {
        req.model.clone()
    };

    let prompt_text = extract_anthropic_text(&req.messages);
    let input = state.prompt_input_from_text(prompt_text);
    let prompt_tokens_est = input.estimated_prompt_tokens();

    let tools: Vec<Tool> = req
        .tools
        .as_deref()
        .unwrap_or_default()
        .iter()
        .map(|t| Tool {
            name: t.name.clone(),
            description: t.description.clone(),
            parameters: t
                .input_schema
                .clone()
                .unwrap_or_else(|| serde_json::json!({})),
            strict: None,
        })
        .collect();

    let gen_req = GenerateRequest {
        request_id: request_id.clone(),
        model: model.clone(),
        input,
        sampling: SamplingParams {
            temperature: req.temperature.map(f64::from),
            top_p: req.top_p.map(f64::from),
            top_k: req.top_k.map(|k| k as i32),
            ..Default::default()
        },
        stopping: StoppingParams {
            max_tokens: Some(req.max_tokens),
            stop_token_ids: state.info.eos_token_ids.clone(),
            stop_strings: req.stop_sequences.clone().unwrap_or_default(),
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

    let parsed = match state
        .generate_parsed("anthropic_messages", gen_req, &tools, true)
        .await
    {
        Ok(s) => s,
        Err(err) => return engine_error_to_anthropic_response(&err),
    };

    if req.stream {
        let permit = state.observer.acquire_inflight();
        let sse = Sse::new(make_stream(request_id, model, prompt_tokens_est, parsed))
            .keep_alive(KeepAlive::default())
            .into_response();
        track_inflight_response(sse, permit)
    } else {
        collect_unary(request_id, model, parsed).await
    }
}

fn make_stream(
    id: String,
    model: String,
    prompt_tokens_est: u32,
    mut stream: ParsedStream,
) -> impl futures::Stream<Item = Result<Event, Infallible>> {
    async_stream::stream! {
        let msg_start = AnthropicStreamEvent::MessageStart {
            message: AnthropicMessageResponse {
                id: id.clone(),
                object_type: "message".to_string(),
                role: "assistant".to_string(),
                content: Vec::new(),
                model: model.clone(),
                stop_reason: None,
                stop_sequence: None,
                usage: AnthropicUsage {
                    input_tokens: prompt_tokens_est,
                    output_tokens: 0,
                    cache_creation_input_tokens: None,
                    cache_read_input_tokens: None,
                },
            },
        };
        yield Ok(Event::default()
            .event("message_start")
            .data(serde_json::to_string(&msg_start).unwrap()));

        let mut active_block: Option<(u32, &'static str)> = None;
        let mut next_block_idx: u32 = 0;
        let mut tool_blocks: BTreeMap<usize, u32> = BTreeMap::new();
        let mut stop_reason = AnthropicStopReason::EndTurn;
        let mut final_usage = AnthropicUsage {
            input_tokens: prompt_tokens_est,
            output_tokens: 0,
            cache_creation_input_tokens: None,
            cache_read_input_tokens: None,
        };

        while let Some(ev) = stream.next().await {
            match ev {
                ParsedEvent::Reasoning(delta) => {
                    if !matches!(active_block, Some((_, "thinking"))) {
                        if let Some((idx, _)) = active_block.take() {
                            let stop = AnthropicStreamEvent::ContentBlockStop { index: idx };
                            yield Ok(Event::default().event("content_block_stop").data(serde_json::to_string(&stop).unwrap()));
                        }
                        let idx = next_block_idx;
                        next_block_idx += 1;
                        let start = AnthropicStreamEvent::ContentBlockStart {
                            index: idx,
                            content_block: AnthropicResponseContentBlock::Thinking {
                                thinking: String::new(),
                                signature: String::new(),
                            },
                        };
                        yield Ok(Event::default().event("content_block_start").data(serde_json::to_string(&start).unwrap()));
                        active_block = Some((idx, "thinking"));
                    }
                    let idx = active_block.unwrap().0;
                    let delta_ev = AnthropicStreamEvent::ContentBlockDelta {
                        index: idx,
                        delta: AnthropicDelta::ThinkingDelta { thinking: delta },
                    };
                    yield Ok(Event::default().event("content_block_delta").data(serde_json::to_string(&delta_ev).unwrap()));
                }
                ParsedEvent::Text(delta) => {
                    if !matches!(active_block, Some((_, "text"))) {
                        if let Some((idx, _)) = active_block.take() {
                            let stop = AnthropicStreamEvent::ContentBlockStop { index: idx };
                            yield Ok(Event::default().event("content_block_stop").data(serde_json::to_string(&stop).unwrap()));
                        }
                        let idx = next_block_idx;
                        next_block_idx += 1;
                        let start = AnthropicStreamEvent::ContentBlockStart {
                            index: idx,
                            content_block: AnthropicResponseContentBlock::Text {
                                text: String::new(),
                                citations: None,
                            },
                        };
                        yield Ok(Event::default().event("content_block_start").data(serde_json::to_string(&start).unwrap()));
                        active_block = Some((idx, "text"));
                    }
                    let idx = active_block.unwrap().0;
                    let delta_ev = AnthropicStreamEvent::ContentBlockDelta {
                        index: idx,
                        delta: AnthropicDelta::TextDelta { text: delta },
                    };
                    yield Ok(Event::default().event("content_block_delta").data(serde_json::to_string(&delta_ev).unwrap()));
                }
                ParsedEvent::ToolCall(tc) => {
                    let block_idx = match tool_blocks.get(&tc.tool_index).copied() {
                        Some(idx) => idx,
                        None => {
                            if let Some((idx, _)) = active_block.take() {
                                let stop = AnthropicStreamEvent::ContentBlockStop { index: idx };
                                yield Ok(Event::default().event("content_block_stop").data(serde_json::to_string(&stop).unwrap()));
                            }
                            let idx = next_block_idx;
                            next_block_idx += 1;
                            tool_blocks.insert(tc.tool_index, idx);
                            let start = AnthropicStreamEvent::ContentBlockStart {
                                index: idx,
                                content_block: AnthropicResponseContentBlock::ToolUse {
                                    id: format!("toolu_{}", uuid::Uuid::new_v4().simple()),
                                    name: tc.name.unwrap_or_default(),
                                    input: serde_json::json!({}),
                                },
                            };
                            yield Ok(Event::default().event("content_block_start").data(serde_json::to_string(&start).unwrap()));
                            active_block = Some((idx, "tool_use"));
                            idx
                        }
                    };
                    if !tc.arguments.is_empty() {
                        let delta_ev = AnthropicStreamEvent::ContentBlockDelta {
                            index: block_idx,
                            delta: AnthropicDelta::InputJsonDelta {
                                partial_json: tc.arguments,
                            },
                        };
                        yield Ok(Event::default().event("content_block_delta").data(serde_json::to_string(&delta_ev).unwrap()));
                    }
                }
                ParsedEvent::Finished { finish_reason, had_tool_calls, usage, .. } => {
                    stop_reason = map_stop_reason(finish_reason, had_tool_calls);
                    final_usage = AnthropicUsage {
                        input_tokens: usage.prompt_tokens,
                        output_tokens: usage.completion_tokens,
                        cache_creation_input_tokens: None,
                        cache_read_input_tokens: usage.cached_prompt_tokens,
                    };
                    break;
                }
                ParsedEvent::Error(err) => {
                    let payload = serde_json::json!({
                        "type": "error",
                        "error": { "type": "api_error", "message": err.message }
                    });
                    yield Ok(Event::default().event("error").data(payload.to_string()));
                    return;
                }
            }
        }

        if let Some((idx, _)) = active_block.take() {
            let stop = AnthropicStreamEvent::ContentBlockStop { index: idx };
            yield Ok(Event::default().event("content_block_stop").data(serde_json::to_string(&stop).unwrap()));
        }

        let msg_delta = AnthropicStreamEvent::MessageDelta {
            delta: AnthropicMessageDeltaBody {
                stop_reason: Some(stop_reason),
                stop_sequence: None,
            },
            usage: final_usage,
        };
        yield Ok(Event::default()
            .event("message_delta")
            .data(serde_json::to_string(&msg_delta).unwrap()));

        let msg_stop = AnthropicStreamEvent::MessageStop {};
        yield Ok(Event::default()
            .event("message_stop")
            .data(serde_json::to_string(&msg_stop).unwrap()));
    }
}

async fn collect_unary(id: String, model: String, mut stream: ParsedStream) -> Response {
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut calls: BTreeMap<usize, (String, String, String)> = BTreeMap::new();
    let mut finish_reason = FinishReason::Stop;
    let mut had_tool_calls = false;
    let mut usage = AnthropicUsage {
        input_tokens: 0,
        output_tokens: 0,
        cache_creation_input_tokens: None,
        cache_read_input_tokens: None,
    };

    while let Some(ev) = stream.next().await {
        match ev {
            ParsedEvent::Reasoning(r) => reasoning.push_str(&r),
            ParsedEvent::Text(t) => text.push_str(&t),
            ParsedEvent::ToolCall(tc) => {
                had_tool_calls = true;
                let entry = calls.entry(tc.tool_index).or_insert_with(|| {
                    (
                        format!("toolu_{}", uuid::Uuid::new_v4().simple()),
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
                usage = AnthropicUsage {
                    input_tokens: u.prompt_tokens,
                    output_tokens: u.completion_tokens,
                    cache_creation_input_tokens: None,
                    cache_read_input_tokens: u.cached_prompt_tokens,
                };
                break;
            }
            ParsedEvent::Error(err) => return engine_error_to_anthropic_response(&err),
        }
    }

    let mut content = Vec::new();
    if !reasoning.is_empty() {
        content.push(AnthropicResponseContentBlock::Thinking {
            thinking: reasoning,
            signature: String::new(),
        });
    }
    if !text.is_empty() || calls.is_empty() {
        content.push(AnthropicResponseContentBlock::Text {
            text,
            citations: None,
        });
    }
    for (tool_id, name, args) in calls.into_values() {
        let input = serde_json::from_str(&args).unwrap_or_else(|_| serde_json::json!({}));
        content.push(AnthropicResponseContentBlock::ToolUse {
            id: tool_id,
            name,
            input,
        });
    }

    let resp = AnthropicMessageResponse {
        id,
        object_type: "message".to_string(),
        role: "assistant".to_string(),
        content,
        model,
        stop_reason: Some(map_stop_reason(finish_reason, had_tool_calls)),
        stop_sequence: None,
        usage,
    };
    Json(resp).into_response()
}

fn map_stop_reason(reason: FinishReason, had_tool_calls: bool) -> AnthropicStopReason {
    if had_tool_calls && reason == FinishReason::Stop {
        return AnthropicStopReason::ToolUse;
    }
    match reason {
        FinishReason::Stop | FinishReason::Cancelled => AnthropicStopReason::EndTurn,
        FinishReason::Length => AnthropicStopReason::MaxTokens,
    }
}

fn extract_anthropic_text(
    messages: &[dynamo_protocols::types::anthropic::AnthropicMessage],
) -> String {
    for msg in messages.iter().rev() {
        if msg.role == AnthropicRole::User {
            match &msg.content {
                AnthropicMessageContent::Text { content } => return content.clone(),
                AnthropicMessageContent::Blocks { content } => {
                    let texts: Vec<&str> = content
                        .iter()
                        .filter_map(|b| match b {
                            AnthropicContentBlock::Text { text, .. } => Some(text.as_str()),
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
