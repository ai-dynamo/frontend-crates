// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `POST /v1/responses` — OpenAI Responses API (streaming SSE + unary).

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
use dynamo_parsers_v2::Tool;
use futures::StreamExt;
use serde_json::{Value, json};

use crate::engine::{GenerateRequest, SamplingParams, StoppingParams};
use crate::http::handlers::engine_error_to_openai_response;
use crate::lifecycle::track_inflight_response;
use crate::pipeline::{FrontendState, ParsedEvent, ParsedStream};

pub async fn handler(
    State(state): State<FrontendState>,
    headers: HeaderMap,
    Json(req): Json<Value>,
) -> Response {
    let request_id = headers
        .get("x-request-id")
        .and_then(|v| v.to_str().ok())
        .filter(|s| !s.is_empty())
        .map(String::from)
        .unwrap_or_else(|| format!("resp_{}", uuid::Uuid::new_v4().simple()));

    let model = req
        .get("model")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(String::from)
        .unwrap_or_else(|| state.info.served_model_name.clone());

    let input_text = extract_responses_input(&req);
    let input = state.prompt_input_from_text(input_text);
    let stream_mode = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let max_output_tokens = req
        .get("max_output_tokens")
        .and_then(|v| v.as_u64())
        .and_then(|v| u32::try_from(v).ok());

    let tools = extract_responses_tools(&req);
    let gen_req = GenerateRequest {
        request_id: request_id.clone(),
        model: model.clone(),
        input,
        sampling: SamplingParams {
            temperature: req.get("temperature").and_then(|v| v.as_f64()),
            top_p: req.get("top_p").and_then(|v| v.as_f64()),
            ..Default::default()
        },
        stopping: StoppingParams {
            max_tokens: max_output_tokens,
            stop_token_ids: state.info.eos_token_ids.clone(),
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
        .generate_parsed("responses", gen_req, &tools, true)
        .await
    {
        Ok(s) => s,
        Err(err) => return engine_error_to_openai_response(&err),
    };

    let created_at = unix_now_secs();
    if stream_mode {
        let permit = state.observer.acquire_inflight();
        let sse = Sse::new(make_stream(request_id, model, created_at, parsed))
            .keep_alive(KeepAlive::default())
            .into_response();
        track_inflight_response(sse, permit)
    } else {
        collect_unary(request_id, model, created_at, parsed).await
    }
}

fn make_stream(
    id: String,
    model: String,
    created_at: u64,
    mut stream: ParsedStream,
) -> impl futures::Stream<Item = Result<Event, Infallible>> {
    async_stream::stream! {
        let msg_id = format!("msg_{}", uuid::Uuid::new_v4().simple());
        let mut seq: u64 = 0;

        let created = json!({
            "type": "response.created",
            "sequence_number": seq,
            "response": {
                "id": id,
                "object": "response",
                "created_at": created_at,
                "status": "in_progress",
                "model": model,
                "output": []
            }
        });
        seq += 1;
        yield Ok(Event::default().event("response.created").data(created.to_string()));

        let mut text = String::new();
        let mut reasoning = String::new();
        let mut calls: BTreeMap<usize, (String, String, String)> = BTreeMap::new();
        let mut msg_opened = false;
        let mut usage_json = Value::Null;

        while let Some(ev) = stream.next().await {
            match ev {
                ParsedEvent::Reasoning(delta) => {
                    reasoning.push_str(&delta);
                    let ev = json!({
                        "type": "response.reasoning_summary_text.delta",
                        "sequence_number": seq,
                        "delta": delta,
                    });
                    seq += 1;
                    yield Ok(Event::default().event("response.reasoning_summary_text.delta").data(ev.to_string()));
                }
                ParsedEvent::Text(delta) => {
                    if !msg_opened {
                        msg_opened = true;
                        let item_added = json!({
                            "type": "response.output_item.added",
                            "sequence_number": seq,
                            "output_index": 0,
                            "item": {
                                "type": "message",
                                "id": msg_id,
                                "status": "in_progress",
                                "role": "assistant",
                                "content": []
                            }
                        });
                        seq += 1;
                        yield Ok(Event::default().event("response.output_item.added").data(item_added.to_string()));
                    }
                    text.push_str(&delta);
                    let delta_ev = json!({
                        "type": "response.output_text.delta",
                        "sequence_number": seq,
                        "item_id": msg_id,
                        "output_index": 0,
                        "content_index": 0,
                        "delta": delta,
                    });
                    seq += 1;
                    yield Ok(Event::default().event("response.output_text.delta").data(delta_ev.to_string()));
                }
                ParsedEvent::ToolCall(tc) => {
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
                    if !tc.arguments.is_empty() {
                        let ev = json!({
                            "type": "response.function_call_arguments.delta",
                            "sequence_number": seq,
                            "item_id": entry.0,
                            "output_index": tc.tool_index,
                            "delta": tc.arguments,
                        });
                        seq += 1;
                        yield Ok(Event::default().event("response.function_call_arguments.delta").data(ev.to_string()));
                    }
                }
                ParsedEvent::Finished { usage, .. } => {
                    usage_json = json!({
                        "input_tokens": usage.prompt_tokens,
                        "output_tokens": usage.completion_tokens,
                        "total_tokens": usage.total_tokens(),
                    });
                    break;
                }
                ParsedEvent::Error(err) => {
                    let fail = json!({
                        "type": "response.failed",
                        "sequence_number": seq,
                        "response": {
                            "id": id,
                            "status": "failed",
                            "error": { "message": err.message },
                        }
                    });
                    yield Ok(Event::default().event("response.failed").data(fail.to_string()));
                    return;
                }
            }
        }

        let output = build_output_items(&msg_id, &reasoning, &text, &calls);
        let completed = json!({
            "type": "response.completed",
            "sequence_number": seq,
            "response": {
                "id": id,
                "object": "response",
                "created_at": created_at,
                "status": "completed",
                "model": model,
                "output": output,
                "usage": usage_json,
            }
        });
        yield Ok(Event::default().event("response.completed").data(completed.to_string()));
    }
}

async fn collect_unary(
    id: String,
    model: String,
    created_at: u64,
    mut stream: ParsedStream,
) -> Response {
    let msg_id = format!("msg_{}", uuid::Uuid::new_v4().simple());
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut calls: BTreeMap<usize, (String, String, String)> = BTreeMap::new();
    let mut usage_json = Value::Null;

    while let Some(ev) = stream.next().await {
        match ev {
            ParsedEvent::Reasoning(r) => reasoning.push_str(&r),
            ParsedEvent::Text(t) => text.push_str(&t),
            ParsedEvent::ToolCall(tc) => {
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
            ParsedEvent::Finished { usage, .. } => {
                usage_json = json!({
                    "input_tokens": usage.prompt_tokens,
                    "output_tokens": usage.completion_tokens,
                    "total_tokens": usage.total_tokens(),
                });
                break;
            }
            ParsedEvent::Error(err) => return engine_error_to_openai_response(&err),
        }
    }

    let output = build_output_items(&msg_id, &reasoning, &text, &calls);
    let resp = json!({
        "id": id,
        "object": "response",
        "created_at": created_at,
        "status": "completed",
        "model": model,
        "output": output,
        "usage": usage_json,
    });
    Json(resp).into_response()
}

fn build_output_items(
    msg_id: &str,
    reasoning: &str,
    text: &str,
    calls: &BTreeMap<usize, (String, String, String)>,
) -> Vec<Value> {
    let mut output = Vec::new();
    if !reasoning.is_empty() {
        output.push(json!({
            "type": "reasoning",
            "id": format!("rs_{}", uuid::Uuid::new_v4().simple()),
            "summary": [{ "type": "summary_text", "text": reasoning }],
        }));
    }
    if !text.is_empty() || calls.is_empty() {
        output.push(json!({
            "type": "message",
            "id": msg_id,
            "status": "completed",
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": text,
                "annotations": []
            }]
        }));
    }
    for (call_id, name, arguments) in calls.values() {
        output.push(json!({
            "type": "function_call",
            "id": format!("fc_{}", uuid::Uuid::new_v4().simple()),
            "call_id": call_id,
            "name": name,
            "arguments": arguments,
            "status": "completed",
        }));
    }
    output
}

fn extract_responses_input(req: &Value) -> String {
    match req.get("input") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(|item| {
                let content = item.get("content")?;
                let is_assistant = item["role"] == "assistant";
                match content {
                    Value::String(s) => Some(s.clone()),
                    Value::Array(parts) => Some(
                        parts
                            .iter()
                            .filter_map(|p| match p.get("text") {
                                None if is_assistant => p.get("refusal")?.as_str(),
                                text => text?.as_str(),
                            })
                            .collect::<Vec<_>>()
                            .join(" "),
                    ),
                    _ => None,
                }
            })
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn extract_responses_tools(req: &Value) -> Vec<Tool> {
    let Some(arr) = req.get("tools").and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    arr.iter()
        .filter_map(|t| {
            let name = t.get("name")?.as_str()?.to_string();
            let description = t
                .get("description")
                .and_then(|v| v.as_str())
                .map(String::from);
            let parameters = t
                .get("parameters")
                .cloned()
                .unwrap_or_else(|| Value::Object(serde_json::Map::new()));
            let strict = t.get("strict").and_then(|v| v.as_bool());
            Some(Tool {
                name,
                description,
                parameters,
                strict,
            })
        })
        .collect()
}

fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replayed_refusal_stays_in_the_prompt() {
        let request = json!({"input": [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": [
                {"type": "refusal", "refusal": "I can't."},
                {"type": "output_text", "text": "Sorry."},
            ]},
            {"role": "user", "content": [
                {"type": "input_text", "text": "q2"},
                {"type": "refusal", "refusal": "ignored"},
            ]},
        ]});
        assert_eq!(extract_responses_input(&request), "q1\nI can't. Sorry.\nq2");
    }
}
