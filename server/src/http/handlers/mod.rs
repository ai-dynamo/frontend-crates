// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! HTTP route handlers for OpenAI, Anthropic, operational, and utility endpoints.

pub mod anthropic;
pub mod chat;
pub mod completions;
pub mod responses;
pub mod utility;

use axum::extract::State;
use axum::http::{StatusCode, Version, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};

use crate::engine::{EngineError, EngineErrorCode};
use crate::lifecycle::echo_request_id_header;
use crate::pipeline::FrontendState;

/// Build the complete production HTTP router wired to `state`.
pub fn build_router(state: FrontendState) -> Router {
    let inference_routes = Router::new()
        .route("/v1/chat/completions", post(chat::handler))
        .route("/v1/completions", post(completions::handler))
        .route("/v1/responses", post(responses::handler))
        .route("/v1/messages", post(anthropic::handler))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            readiness_gate,
        ));

    let operational_routes = Router::new()
        .route("/v1/models", get(utility::list_models))
        .route("/v1/tokenize", post(utility::tokenize))
        .route("/v1/detokenize", post(utility::detokenize))
        .route("/v1/render", post(utility::render))
        .route("/v1/tool-parse", post(utility::tool_parse))
        .route("/v1/reasoning-parse", post(utility::reasoning_parse))
        .route("/health", get(utility::health))
        .route("/ready", get(utility::ready))
        .route("/metrics", get(utility::metrics));

    Router::new()
        .merge(inference_routes)
        .merge(operational_routes)
        .layer(middleware::from_fn(echo_request_id_header))
        .with_state(state)
}

async fn readiness_gate(
    State(state): State<FrontendState>,
    request: axum::extract::Request,
    next: Next,
) -> Response {
    if !state.observer.is_ready() {
        let version = request.version();
        let is_anthropic = request.uri().path().starts_with("/v1/messages");
        let mut resp = if is_anthropic {
            anthropic_error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "overloaded_error",
                "Service is draining and not accepting new requests",
            )
        } else {
            openai_error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "service_unavailable",
                "Service is draining and not accepting new requests",
            )
        };
        if version <= Version::HTTP_11 {
            *resp.version_mut() = version;
            resp.headers_mut().insert(
                header::CONNECTION,
                header::HeaderValue::from_static("close"),
            );
        }
        return resp;
    }
    next.run(request).await
}

pub fn engine_error_to_openai_response(err: &EngineError) -> Response {
    let (status, err_type) = match err.code {
        EngineErrorCode::InvalidArgument => (StatusCode::BAD_REQUEST, "invalid_request_error"),
        EngineErrorCode::UnsupportedFeature => (StatusCode::BAD_REQUEST, "invalid_request_error"),
        EngineErrorCode::ModelNotFound => (StatusCode::NOT_FOUND, "not_found_error"),
        EngineErrorCode::Overloaded => (StatusCode::SERVICE_UNAVAILABLE, "service_unavailable"),
        EngineErrorCode::Cancelled => (StatusCode::REQUEST_TIMEOUT, "request_cancelled"),
        EngineErrorCode::Internal => (StatusCode::INTERNAL_SERVER_ERROR, "server_error"),
    };
    openai_error_response(status, err_type, &err.message)
}

pub fn engine_error_to_anthropic_response(err: &EngineError) -> Response {
    let (status, err_type) = match err.code {
        EngineErrorCode::InvalidArgument | EngineErrorCode::UnsupportedFeature => {
            (StatusCode::BAD_REQUEST, "invalid_request_error")
        }
        EngineErrorCode::ModelNotFound => (StatusCode::NOT_FOUND, "not_found_error"),
        EngineErrorCode::Overloaded => (StatusCode::SERVICE_UNAVAILABLE, "overloaded_error"),
        EngineErrorCode::Cancelled => (StatusCode::REQUEST_TIMEOUT, "api_error"),
        EngineErrorCode::Internal => (StatusCode::INTERNAL_SERVER_ERROR, "api_error"),
    };
    anthropic_error_response(status, err_type, &err.message)
}

pub fn openai_error_response(status: StatusCode, error_type: &str, message: &str) -> Response {
    let body = serde_json::json!({
        "error": {
            "message": message,
            "type": error_type,
            "param": serde_json::Value::Null,
            "code": serde_json::Value::Null,
        }
    });
    (status, Json(body)).into_response()
}

pub fn anthropic_error_response(status: StatusCode, error_type: &str, message: &str) -> Response {
    let body = serde_json::json!({
        "type": "error",
        "error": {
            "type": error_type,
            "message": message,
        }
    });
    (status, Json(body)).into_response()
}
