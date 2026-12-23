// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Operational (`/health`, `/ready`, `/metrics`, `/v1/models`) and utility
//! (`/v1/tokenize`, `/v1/detokenize`, `/v1/render`, `/v1/tool-parse`, `/v1/reasoning-parse`) handlers.

use axum::Json;
use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use dynamo_parsers::reasoning::{
    ReasoningParser, ReasoningParserType, get_available_reasoning_parsers,
};
use dynamo_parsers::tool_calling::{
    ToolDefinition, detect_and_parse_tool_call, parsers::get_available_tool_parsers,
};
use dynamo_protocols::types::CreateChatCompletionRequest;
use dynamo_renderer::PromptFormatter;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::pipeline::FrontendState;

pub async fn health() -> impl IntoResponse {
    (StatusCode::OK, "ok")
}

pub async fn ready(State(state): State<FrontendState>) -> Response {
    if !state.observer.is_ready() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "status": "draining" })),
        )
            .into_response();
    }
    let health = state.engine.health().await;
    if health.is_ready() {
        (StatusCode::OK, Json(json!({ "status": "ready" }))).into_response()
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "status": "not_ready" })),
        )
            .into_response()
    }
}

pub async fn metrics(State(state): State<FrontendState>) -> Response {
    let load = state.engine.load().await;
    let body = state.metrics.render_prometheus(load.as_ref());
    (
        StatusCode::OK,
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
        .into_response()
}

pub async fn list_models(State(state): State<FrontendState>) -> Response {
    let mut data = vec![json!({
        "id": state.info.served_model_name,
        "object": "model",
        "created": 0,
        "owned_by": state.info.engine_name,
    })];
    for alias in &state.info.served_model_aliases {
        data.push(json!({
            "id": alias,
            "object": "model",
            "created": 0,
            "owned_by": state.info.engine_name,
        }));
    }
    Json(json!({ "object": "list", "data": data })).into_response()
}

#[derive(Deserialize)]
pub struct TokenizeRequest {
    pub text: String,
    #[serde(default)]
    pub add_special_tokens: bool,
}

#[derive(Serialize)]
pub struct TokenizeResponse {
    pub token_ids: Vec<u32>,
    pub count: usize,
}

#[derive(Deserialize)]
pub struct DetokenizeRequest {
    pub token_ids: Vec<u32>,
    #[serde(default)]
    pub skip_special_tokens: bool,
}

#[derive(Serialize)]
pub struct DetokenizeResponse {
    pub text: String,
}

pub async fn tokenize(
    State(state): State<FrontendState>,
    Json(req): Json<TokenizeRequest>,
) -> Response {
    let _ = req.add_special_tokens;
    match state.encode(&req.text) {
        Some(ids) => Json(TokenizeResponse {
            count: ids.len(),
            token_ids: ids,
        })
        .into_response(),
        None => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": "no tokenizer loaded" })),
        )
            .into_response(),
    }
}

pub async fn detokenize(
    State(state): State<FrontendState>,
    Json(req): Json<DetokenizeRequest>,
) -> Response {
    match state.decode(&req.token_ids, req.skip_special_tokens) {
        Some(text) => Json(DetokenizeResponse { text }).into_response(),
        None => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": "no tokenizer loaded" })),
        )
            .into_response(),
    }
}

#[derive(Serialize)]
pub struct RenderResponse {
    pub prompt: String,
    pub model: String,
}

pub async fn render(
    State(state): State<FrontendState>,
    Json(req): Json<CreateChatCompletionRequest>,
) -> Response {
    let Some(PromptFormatter::OAI(formatter)) = &state.formatter else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": "no chat template loaded" })),
        )
            .into_response();
    };
    let model = req.model.clone();
    match formatter.render(&req) {
        Ok(prompt) => Json(RenderResponse { prompt, model }).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
pub struct ToolParseRequest {
    pub text: String,
    pub parser: Option<String>,
    pub tools: Option<Vec<ToolDef>>,
}

#[derive(Deserialize)]
pub struct ToolDef {
    pub name: String,
    pub parameters: Option<serde_json::Value>,
}

#[derive(Serialize)]
pub struct ToolParseResponse {
    pub tool_calls: Vec<ParsedToolCall>,
    pub remaining_content: Option<String>,
    pub available_parsers: Vec<String>,
}

#[derive(Serialize)]
pub struct ParsedToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub tp: String,
    pub function: ParsedFunction,
}

#[derive(Serialize)]
pub struct ParsedFunction {
    pub name: String,
    pub arguments: String,
}

pub async fn tool_parse(Json(req): Json<ToolParseRequest>) -> Response {
    let tool_defs: Option<Vec<ToolDefinition>> = req.tools.map(|tools| {
        tools
            .into_iter()
            .map(|t| ToolDefinition {
                name: t.name,
                parameters: t.parameters,
                strict: None,
            })
            .collect()
    });
    match detect_and_parse_tool_call(&req.text, req.parser.as_deref(), tool_defs.as_deref()).await {
        Ok((calls, remaining)) => {
            let parsed = calls
                .into_iter()
                .map(|tc| ParsedToolCall {
                    id: tc.id,
                    tp: "function".to_string(),
                    function: ParsedFunction {
                        name: tc.function.name,
                        arguments: tc.function.arguments,
                    },
                })
                .collect();
            Json(ToolParseResponse {
                tool_calls: parsed,
                remaining_content: remaining,
                available_parsers: get_available_tool_parsers()
                    .into_iter()
                    .map(String::from)
                    .collect(),
            })
            .into_response()
        }
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": e.to_string(),
                "available_parsers": get_available_tool_parsers(),
            })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
pub struct ReasoningParseRequest {
    pub text: String,
    #[serde(default)]
    pub parser: Option<String>,
}

#[derive(Serialize)]
pub struct ReasoningParseResponse {
    pub reasoning_text: String,
    pub normal_text: String,
    pub parser: String,
    pub available_parsers: Vec<String>,
}

pub async fn reasoning_parse(Json(req): Json<ReasoningParseRequest>) -> Response {
    let name = req.parser.as_deref().unwrap_or("basic");
    let Some(ty) = lookup_reasoning_parser(name) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": format!("unknown reasoning parser: {name}"),
                "available_parsers": get_available_reasoning_parsers(),
            })),
        )
            .into_response();
    };
    let mut parser = ty.get_reasoning_parser();
    let result = parser.detect_and_parse_reasoning(&req.text, &[]);
    Json(ReasoningParseResponse {
        reasoning_text: result.reasoning_text,
        normal_text: result.normal_text,
        parser: name.to_string(),
        available_parsers: get_available_reasoning_parsers()
            .into_iter()
            .map(String::from)
            .collect(),
    })
    .into_response()
}

fn lookup_reasoning_parser(name: &str) -> Option<ReasoningParserType> {
    Some(match name {
        "deepseek_r1" => ReasoningParserType::DeepseekR1,
        "basic" => ReasoningParserType::Basic,
        "gpt_oss" => ReasoningParserType::GptOss,
        "qwen3" => ReasoningParserType::Qwen,
        "deepseek_v4" | "deepseek-v4" | "deepseekv4" => ReasoningParserType::DeepSeekV4,
        "nemotron_deci" | "nemotron_nano" | "nemotron3" => ReasoningParserType::NemotronDeci,
        "kimi" => ReasoningParserType::Kimi,
        "kimi_k25" => ReasoningParserType::KimiK25,
        "step3" => ReasoningParserType::Step3,
        "mistral" => ReasoningParserType::Mistral,
        "granite" => ReasoningParserType::Granite,
        "minimax_append_think" => ReasoningParserType::MiniMaxAppendThink,
        "gemma4" | "gemma-4" => ReasoningParserType::Gemma4,
        "glm45" => ReasoningParserType::NemotronDeci,
        _ => return None,
    })
}
