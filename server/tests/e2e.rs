// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end integration tests covering:
//! - Production HTTP/1.1 + HTTP/2 server (OpenAI Chat/Completions/Responses, Anthropic Messages,
//!   `dynamo-parsers-v2` unified reasoning+tool parsing, metrics, drain readiness, disconnect cancel)
//! - OpenEngine v1 gRPC (`openengine.v1.Inference` + `Control` + `grpc.health.v1.Health`:
//!   `Generate`, `GetServerInfo`, `GetModelInfo`, `GetLoad`, `Health` probe, `Abort`, `Shutdown`,
//!   `GetKvEventSources`, `SubscribeKvEvents` with exact-cut snapshot & cursor replay)
//! - Single-port HTTP + OpenEngine v1 gRPC multiplexing
//! - Cross-transport shared execution core (`Control.Abort` cancelling an active HTTP request)
//! - Single-handle `EngineServerHandle` for custom scheduler loops

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use dynamo_server::openengine_proto::v1 as oe;
use dynamo_server::openengine_proto::v1::control_client::ControlClient;
use dynamo_server::openengine_proto::v1::inference_client::InferenceClient;
use dynamo_server::{
    EchoEngine, EngineCapacity, EngineError, EngineInfo, EngineLoad, EngineServerHandle,
    FinishReason, FrontendServer, GenerateOutput, GenerateRequest, GenerateStream, GenerationUsage,
    InferenceEngine, KvCacheEvent, ServerConfig, StorageMedium,
};
use futures::StreamExt;
use serde_json::{Value, json};
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;
use tonic_health::pb::HealthCheckRequest;
use tonic_health::pb::health_check_response::ServingStatus;
use tonic_health::pb::health_client::HealthClient;

struct ScriptedEngine {
    info: EngineInfo,
    chunks: Vec<String>,
    chunk_delay: Duration,
    gate: Option<Arc<Notify>>,
    aborted_seen: Arc<AtomicBool>,
}

#[async_trait]
impl InferenceEngine for ScriptedEngine {
    fn info(&self) -> EngineInfo {
        self.info.clone()
    }

    async fn abort(&self, _request_id: &str) {
        self.aborted_seen.store(true, Ordering::SeqCst);
    }

    async fn generate(
        &self,
        _request: GenerateRequest,
        cancel: CancellationToken,
    ) -> Result<GenerateStream, EngineError> {
        let chunks = self.chunks.clone();
        let delay = self.chunk_delay;
        let gate = self.gate.clone();

        let stream = async_stream::stream! {
            for (idx, text) in chunks.into_iter().enumerate() {
                if cancel.is_cancelled() {
                    yield Ok(GenerateOutput::finished(FinishReason::Cancelled, None));
                    return;
                }
                yield Ok(GenerateOutput::text(text));
                if idx == 0 && let Some(g) = &gate {
                    tokio::select! {
                        _ = cancel.cancelled() => {
                            yield Ok(GenerateOutput::finished(FinishReason::Cancelled, None));
                            return;
                        }
                        _ = g.notified() => {}
                    }
                } else if !delay.is_zero() {
                    tokio::select! {
                        _ = cancel.cancelled() => {
                            yield Ok(GenerateOutput::finished(FinishReason::Cancelled, None));
                            return;
                        }
                        _ = tokio::time::sleep(delay) => {}
                    }
                }
            }
            yield Ok(GenerateOutput::finished(
                FinishReason::Stop,
                Some(GenerationUsage {
                    prompt_tokens: 7,
                    completion_tokens: 5,
                    cached_prompt_tokens: None,
                }),
            ));
        };
        Ok(Box::pin(stream))
    }
}

#[tokio::test]
async fn http_openai_anthropic_responses_and_unified_parser_v2() {
    let mut info = EngineInfo::new("scripted", "Qwen/Qwen3-0.6B", 4096);
    info.unified_parser_family = Some("qwen3".to_string());
    let engine = Arc::new(ScriptedEngine {
        info,
        chunks: vec![
            "<think>check".into(),
            " weather</think>".into(),
            "Sure! ".into(),
            "<tool_call><function=get_weather><parameter=city>SF</parameter></function></tool_call>"
                .into(),
        ],
        chunk_delay: Duration::ZERO,
        gate: None,
        aborted_seen: Arc::new(AtomicBool::new(false)),
    });

    let handle = FrontendServer::builder(engine)
        .host("127.0.0.1")
        .http_port(Some(0))
        .grpc_port(None)
        .start()
        .await
        .unwrap();
    let base = format!("http://{}", handle.http_addr().unwrap());
    let client = reqwest::Client::new();

    // 1. Operational endpoints
    assert_eq!(
        client
            .get(format!("{base}/health"))
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    assert_eq!(
        client
            .get(format!("{base}/ready"))
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    let models: Value = client
        .get(format!("{base}/v1/models"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(models["data"][0]["id"], "Qwen/Qwen3-0.6B");

    // 2. Chat completions unary with UnifiedParser v2 (reasoning + content + tool_calls) + x-request-id echo
    let chat_resp = client
        .post(format!("{base}/v1/chat/completions"))
        .header("x-request-id", "req-trace-123")
        .json(&json!({
            "model": "Qwen/Qwen3-0.6B",
            "messages": [{"role": "user", "content": "weather in SF?"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": { "city": { "type": "string" } },
                        "required": ["city"]
                    }
                }
            }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(chat_resp.status(), 200);
    assert_eq!(
        chat_resp
            .headers()
            .get("x-request-id")
            .unwrap()
            .to_str()
            .unwrap(),
        "req-trace-123"
    );
    let body: Value = chat_resp.json().await.unwrap();
    let msg = &body["choices"][0]["message"];
    assert_eq!(msg["reasoning_content"], "check weather");
    assert_eq!(msg["content"], "Sure! ");
    assert_eq!(msg["tool_calls"][0]["function"]["name"], "get_weather");
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(body["usage"]["prompt_tokens"], 7);
    assert_eq!(body["usage"]["completion_tokens"], 5);

    // 3. Chat completions streaming SSE with include_usage
    let sse_text = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "Qwen/Qwen3-0.6B",
            "messages": [{"role": "user", "content": "weather?"}],
            "stream": true,
            "stream_options": { "include_usage": true },
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": { "type": "object", "properties": { "city": { "type": "string" } } }
                }
            }]
        }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(sse_text.contains("\"reasoning_content\":\"check\""));
    assert!(sse_text.contains("\"name\":\"get_weather\""));
    assert!(sse_text.contains("\"total_tokens\":12"));
    assert!(sse_text.contains("data: [DONE]"));

    // 4. OpenAI Responses API
    let resp_unary: Value = client
        .post(format!("{base}/v1/responses"))
        .json(&json!({
            "model": "Qwen/Qwen3-0.6B",
            "input": "weather?",
            "tools": [{ "name": "get_weather", "parameters": { "type": "object" } }]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(resp_unary["status"], "completed");
    let out_types: Vec<&str> = resp_unary["output"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v["type"].as_str())
        .collect();
    assert!(out_types.contains(&"reasoning"));
    assert!(out_types.contains(&"message"));
    assert!(out_types.contains(&"function_call"));

    // 5. Anthropic Messages API (unary + streaming)
    let anth_unary: Value = client
        .post(format!("{base}/v1/messages"))
        .json(&json!({
            "model": "Qwen/Qwen3-0.6B",
            "max_tokens": 128,
            "messages": [{"role": "user", "content": "weather?"}],
            "tools": [{ "name": "get_weather", "input_schema": { "type": "object" } }]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(anth_unary["stop_reason"], "tool_use");
    let anth_types: Vec<&str> = anth_unary["content"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v["type"].as_str())
        .collect();
    assert_eq!(anth_types, vec!["thinking", "text", "tool_use"]);

    let anth_sse = client
        .post(format!("{base}/v1/messages"))
        .json(&json!({
            "model": "Qwen/Qwen3-0.6B",
            "max_tokens": 128,
            "stream": true,
            "messages": [{"role": "user", "content": "weather?"}]
        }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(anth_sse.contains("event: message_start"));
    assert!(anth_sse.contains("event: message_stop"));

    // 6. Prometheus metrics
    let metrics = client
        .get(format!("{base}/metrics"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(metrics.contains("dynamo_frontend_requests_total"));
    assert!(metrics.contains("dynamo_frontend_time_to_first_token_seconds"));

    handle.shutdown();
    handle.wait().await.unwrap();
}

#[tokio::test]
async fn http_disconnect_cancels_engine_and_drain_rejects_new_requests() {
    let aborted_seen = Arc::new(AtomicBool::new(false));
    let engine = Arc::new(ScriptedEngine {
        info: EngineInfo::new("slow", "slow-model", 2048),
        chunks: (0..200).map(|i| format!("tok{i} ")).collect(),
        chunk_delay: Duration::from_millis(20),
        gate: None,
        aborted_seen: aborted_seen.clone(),
    });

    let handle = FrontendServer::builder(engine)
        .host("127.0.0.1")
        .http_port(Some(0))
        .grpc_port(None)
        .graceful_shutdown_timeout(Duration::from_secs(5))
        .start()
        .await
        .unwrap();
    let base = format!("http://{}", handle.http_addr().unwrap());
    let client = reqwest::Client::new();

    let resp = client
        .post(format!("{base}/v1/completions"))
        .json(&json!({
            "model": "slow-model",
            "prompt": "hi",
            "stream": true
        }))
        .send()
        .await
        .unwrap();
    let mut bytes_stream = resp.bytes_stream();
    let first = bytes_stream.next().await.unwrap().unwrap();
    assert!(String::from_utf8_lossy(&first).contains("tok0"));
    drop(bytes_stream);

    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while !aborted_seen.load(Ordering::SeqCst) && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(
        aborted_seen.load(Ordering::SeqCst),
        "dropping SSE client must cancel engine generation and invoke abort()"
    );
    assert!(handle.state().metrics.disconnect_count() >= 1);

    handle.state().observer.start_draining();
    assert_eq!(
        client
            .get(format!("{base}/ready"))
            .send()
            .await
            .unwrap()
            .status(),
        503
    );
    let rejected = client
        .post(format!("{base}/v1/completions"))
        .json(&json!({"model": "slow-model", "prompt": "hi"}))
        .send()
        .await
        .unwrap();
    assert_eq!(rejected.status(), 503);

    handle.shutdown();
    handle.wait().await.unwrap();
}

#[tokio::test]
async fn grpc_openengine_and_health_end_to_end() {
    let mut info = EchoEngine::default_demo("test-model").info();
    info.tool_call_parser = Some("qwen3".into());
    info.reasoning_parser = Some("qwen3".into());
    let engine = EchoEngine::new(info).with_token_delay(Duration::ZERO);

    let handle = FrontendServer::builder(Arc::new(engine))
        .host("127.0.0.1")
        .http_port(None)
        .grpc_port(Some(0))
        .start()
        .await
        .unwrap();

    let addr = handle.grpc_addr().unwrap();
    let endpoint = format!("http://{addr}");

    // 1. Standard grpc.health.v1.Health
    let channel = tonic::transport::Endpoint::from_shared(endpoint.clone())
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut health = HealthClient::new(channel);
    let hc = health
        .check(HealthCheckRequest {
            service: "openengine.v1.Inference".to_string(),
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(hc.status, ServingStatus::Serving as i32);

    // 2. OpenEngine v1 Control + Inference
    let mut ctrl = ControlClient::connect(endpoint.clone()).await.unwrap();
    let server_info = ctrl
        .get_server_info(oe::GetServerInfoRequest {})
        .await
        .unwrap()
        .into_inner();
    assert_eq!(
        server_info.schema_revision,
        dynamo_server::openengine_proto::SCHEMA_REVISION
    );
    assert_eq!(
        server_info.schema_release,
        dynamo_server::openengine_proto::SCHEMA_RELEASE
    );
    assert_eq!(server_info.instance_id, handle.instance_id());
    assert_eq!(server_info.engine_role, oe::EngineRole::Aggregated as i32);

    let model_info = ctrl
        .get_model_info(oe::GetModelInfoRequest {
            model: "test-model".into(),
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(model_info.served_model_name, "test-model");
    assert_eq!(model_info.max_context_length, Some(8192));
    assert_eq!(model_info.tool_call_parser, "qwen3");
    assert_eq!(model_info.reasoning_parser, "qwen3");

    let load = ctrl
        .get_load(oe::GetLoadRequest {
            include_per_rank: true,
        })
        .await
        .unwrap()
        .into_inner();
    assert!(load.timestamp_unix_nanos.unwrap_or(0) > 0);
    assert_eq!(load.ranks.len(), 1);

    let oe_health = ctrl
        .health(oe::HealthRequest {
            include_inference_probe: true,
            model: "test-model".into(),
            role: 0,
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(oe_health.state, oe::HealthState::Ready as i32);
    assert!(oe_health.checks.iter().any(|c| c.name == "inference_probe"));

    let mut inf = InferenceClient::connect(endpoint.clone()).await.unwrap();
    let mut gen_stream = inf
        .generate(oe::GenerateRequest {
            request_id: "oe-req-1".into(),
            model: "test-model".into(),
            input: Some(oe::generate_request::Input::TokenIds(oe::TokenIds {
                ids: vec![10, 20, 30],
            })),
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();

    let mut out_ids = Vec::new();
    let mut saw_finish = false;
    while let Some(msg) = gen_stream.message().await.unwrap() {
        match msg.event {
            Some(oe::generate_response::Event::Token(t)) => {
                assert_eq!(t.output_index, Some(0));
                out_ids.extend(t.tokens.into_iter().map(|ti| ti.token_id));
            }
            Some(oe::generate_response::Event::Finished(fin)) => {
                assert_eq!(fin.output_index, Some(0));
                assert_eq!(fin.reason, oe::FinishReason::Stop as i32);
                assert_eq!(msg.usage.unwrap().completion_tokens, 3);
                saw_finish = true;
            }
            _ => {}
        }
    }
    assert_eq!(out_ids, vec![10, 20, 30]);
    assert!(saw_finish);

    // 3. OpenEngine Control.Shutdown fencing & idempotency
    let empty_err = ctrl
        .shutdown(oe::ShutdownRequest {
            expected_instance_id: String::new(),
        })
        .await
        .unwrap_err();
    assert_eq!(empty_err.code(), tonic::Code::InvalidArgument);

    let mismatch_err = ctrl
        .shutdown(oe::ShutdownRequest {
            expected_instance_id: "wrong-id".into(),
        })
        .await
        .unwrap_err();
    assert_eq!(mismatch_err.code(), tonic::Code::FailedPrecondition);

    let accepted = ctrl
        .shutdown(oe::ShutdownRequest {
            expected_instance_id: server_info.instance_id.clone(),
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(accepted.status, oe::ShutdownStatus::Accepted as i32);

    handle.wait().await.unwrap();
}

#[tokio::test]
async fn single_port_multiplexed_http_and_openengine_share_execution_core() {
    let gate = Arc::new(Notify::new());
    let aborted_seen = Arc::new(AtomicBool::new(false));
    let engine = Arc::new(ScriptedEngine {
        info: EngineInfo::new("unified", "unified-model", 4096),
        chunks: vec!["hello ".into(), "world".into()],
        chunk_delay: Duration::ZERO,
        gate: Some(gate.clone()),
        aborted_seen: aborted_seen.clone(),
    });

    let handle = FrontendServer::builder(engine)
        .config(ServerConfig::single_port("127.0.0.1", 0))
        .start()
        .await
        .unwrap();

    let addr = handle.http_addr().unwrap();
    assert_eq!(handle.grpc_addr(), Some(addr));

    // Start an HTTP SSE request with a known x-request-id, read the first chunk,
    // then cancel it from OpenEngine Control.Abort on the SAME port (proving shared generate_raw!).
    let http = reqwest::Client::new();
    let resp = http
        .post(format!("http://{addr}/v1/completions"))
        .header("x-request-id", "shared-req-42")
        .json(&json!({
            "model": "unified-model",
            "prompt": "same port",
            "stream": true
        }))
        .send()
        .await
        .unwrap();
    let mut bytes_stream = resp.bytes_stream();
    let first = bytes_stream.next().await.unwrap().unwrap();
    assert!(String::from_utf8_lossy(&first).contains("hello "));

    let mut ctrl = ControlClient::connect(format!("http://{addr}"))
        .await
        .unwrap();
    let info = ctrl
        .get_server_info(oe::GetServerInfoRequest {})
        .await
        .unwrap()
        .into_inner();
    assert_eq!(info.supported_models, vec!["unified-model"]);

    let abort_resp = ctrl
        .abort(oe::AbortRequest {
            target: Some(oe::abort_request::Target::RequestId("shared-req-42".into())),
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(abort_resp.status, oe::AbortStatus::Aborted as i32);
    assert!(aborted_seen.load(Ordering::SeqCst));

    // HTTP stream finishes promptly after abort instead of blocking on gate.
    let mut tail = String::new();
    while let Some(chunk) = bytes_stream.next().await {
        tail.push_str(&String::from_utf8_lossy(&chunk.unwrap()));
    }
    assert!(tail.contains("[DONE]"));

    handle.shutdown();
    handle.wait().await.unwrap();
}

#[tokio::test]
async fn engine_server_handle_scheduler_loop_kv_events_and_abort() {
    let mut info = EngineInfo::new("cutile-toy", "Qwen/Qwen3-0.6B", 4096);
    info.supports_kv_events = true;
    info.capacity = EngineCapacity {
        kv_block_size: Some(16),
        total_kv_blocks: Some(512),
        max_running_requests: Some(16),
        max_batched_tokens: Some(4096),
        max_loras: None,
    };

    let mut handle = EngineServerHandle::spawn(info, ServerConfig::single_port("127.0.0.1", 0))
        .await
        .unwrap();
    let addr = handle.http_addr().unwrap();

    // Before the engine calls update_load(), GetLoad must still report valid paired
    // (used_kv_blocks=0, total_kv_blocks=512) counters for rank 0 (required by Dynamo LPX).
    let mut pre_ctrl = ControlClient::connect(format!("http://{addr}"))
        .await
        .unwrap();
    let idle_load = pre_ctrl
        .get_load(oe::GetLoadRequest {
            include_per_rank: true,
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(idle_load.used_kv_blocks, Some(0));
    assert_eq!(idle_load.total_kv_blocks, Some(512));
    assert_eq!(idle_load.ranks.len(), 1);
    assert_eq!(idle_load.ranks[0].used_kv_blocks, Some(0));
    assert_eq!(idle_load.ranks[0].total_kv_blocks, Some(512));

    handle.publish_kv_events(
        0,
        vec![KvCacheEvent::BlockStored {
            request_id: "warmup".into(),
            block_hashes: vec![vec![1, 2, 3, 4]],
            parent_block_hash: None,
            token_ids: (100..116).collect(),
            block_size: 16,
            medium: StorageMedium::Gpu,
            lora_id: 0,
            lora_name: None,
        }],
    );
    handle.update_load(EngineLoad {
        running_requests: 1,
        queued_requests: 0,
        used_kv_blocks: Some(1),
        total_kv_blocks: Some(512),
        ..Default::default()
    });

    tokio::time::sleep(Duration::from_millis(50)).await;

    let mut ctrl = ControlClient::connect(format!("http://{addr}"))
        .await
        .unwrap();
    let sources = ctrl
        .get_kv_event_sources(oe::GetKvEventSourcesRequest {
            data_parallel_ranks: vec![0],
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(sources.sources.len(), 1);
    assert_eq!(sources.sources[0].transport, "grpc");
    assert_eq!(sources.sources[0].encoding, "protobuf");

    let mut kv_stream = ctrl
        .subscribe_kv_events(oe::SubscribeKvEventsRequest {
            data_parallel_ranks: vec![0],
            include_snapshot: true,
            start_sequence_number: 0,
        })
        .await
        .unwrap()
        .into_inner();

    handle.publish_kv_events(
        0,
        vec![KvCacheEvent::BlockStored {
            request_id: "live".into(),
            block_hashes: vec![vec![5, 6, 7, 8]],
            parent_block_hash: Some(vec![1, 2, 3, 4]),
            token_ids: (200..216).collect(),
            block_size: 16,
            medium: StorageMedium::Gpu,
            lora_id: 0,
            lora_name: None,
        }],
    );

    let snap_msg = kv_stream.message().await.unwrap().unwrap();
    let live_msg = kv_stream.message().await.unwrap().unwrap();
    match (snap_msg.event, live_msg.event) {
        (
            Some(oe::subscribe_kv_events_response::Event::Batch(snap)),
            Some(oe::subscribe_kv_events_response::Event::Batch(live)),
        ) => {
            assert_eq!(snap.sequence_number, 1);
            assert_eq!(snap.events.len(), 1);
            assert_eq!(live.sequence_number, 2);
            assert_eq!(live.events.len(), 1);
        }
        other => panic!("unexpected KV event pair: {other:?}"),
    }

    let mut inf = InferenceClient::connect(format!("http://{addr}"))
        .await
        .unwrap();
    let mut gen_stream = inf
        .generate(oe::GenerateRequest {
            request_id: "abort-me".into(),
            model: "Qwen/Qwen3-0.6B".into(),
            input: Some(oe::generate_request::Input::TokenIds(oe::TokenIds {
                ids: vec![1, 2, 3],
            })),
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();

    let scheduled = handle.recv().await.unwrap();
    assert_eq!(scheduled.request.request_id, "abort-me");
    scheduled.send_token(99);

    let abort_resp = ctrl
        .abort(oe::AbortRequest {
            target: Some(oe::abort_request::Target::RequestId("abort-me".into())),
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(abort_resp.status, oe::AbortStatus::Aborted as i32);
    assert!(scheduled.is_cancelled());
    scheduled.finish_async(FinishReason::Cancelled, None).await;

    let first = gen_stream.message().await.unwrap().unwrap();
    assert!(matches!(
        first.event,
        Some(oe::generate_response::Event::Token(_))
    ));
    let last = gen_stream.message().await.unwrap().unwrap();
    match last.event {
        Some(oe::generate_response::Event::Finished(f)) => {
            assert_eq!(f.reason, oe::FinishReason::Cancelled as i32);
        }
        other => panic!("expected Finished(Cancelled), got {other:?}"),
    }

    handle.shutdown();
    handle.wait().await.unwrap();
}

#[tokio::test]
async fn glm_keeps_reasoning_markers_but_excludes_terminal_eos() {
    use FinishReason::{Length, Stop};
    use dynamo_server::{FrontendState, ParsedEvent, SchedulerBridge, StopMatch};
    use dynamo_tokenizers::{HuggingFaceTokenizer, Tokenizer};

    let specials = ["<think>", "</think>", "<|user|>"]
        .iter()
        .enumerate()
        .map(|(i, token)| {
            json!({
                "id": i + 2, "content": token, "special": true, "normalized": false,
                "single_word": false, "lstrip": false, "rstrip": false,
            })
        })
        .collect::<Vec<_>>();
    let tokenizer = HuggingFaceTokenizer::from_json(json!({
        "model": {"type": "BPE", "vocab": {"why": 0, "answer": 1}, "merges": []},
        "decoder": {"type": "Fuse"},
        "added_tokens": specials,
    }))
    .unwrap();
    let tokenizer = Arc::new(Tokenizer::from(Arc::new(tokenizer)));
    let eos = Some(StopMatch::Eos(4));
    let with_marker = "answer<|user|>";
    for (family, reason, stop_match, include, expected) in [
        ("glm47", Stop, None, false, "answer"),
        ("glm45", Stop, eos.clone(), false, "answer"),
        ("glm47", Length, None, false, with_marker),
        ("glm47", Stop, None, true, with_marker),
    ] {
        let mut info = EngineInfo::new("scripted", "glm", 4096);
        info.eos_token_ids = vec![4];
        let (engine, mut rx, _handle) = SchedulerBridge::new(info, 1);
        let state = FrontendState::new(engine, Some(tokenizer.clone()), None, Some(family.into()));
        let mut request = GenerateRequest::from_tokens("test", "glm", vec![]);
        request.stopping.include_stop_in_output = include;
        let mut stream = state
            .generate_parsed("chat", request, &[], true)
            .await
            .unwrap();
        let req = rx.recv().await.unwrap();
        assert!(req.send_chunk(GenerateOutput::tokens(vec![2, 0])));
        assert!(req.send_chunk(GenerateOutput {
            token_ids: vec![3, 1, 4],
            stop_match: stop_match.clone(),
            ..GenerateOutput::finished(reason.clone(), None)
        }));
        assert!(matches!(stream.next().await, Some(ParsedEvent::Reasoning(s)) if s == "why"));
        assert!(matches!(stream.next().await, Some(ParsedEvent::Text(s)) if s == expected));
        let Some(ParsedEvent::Finished {
            finish_reason,
            usage,
            stop_match: matched,
            ..
        }) = stream.next().await
        else {
            panic!("expected terminal event");
        };
        assert_eq!(finish_reason, reason);
        assert_eq!(matched, stop_match);
        assert_eq!(usage.completion_tokens, 5);
        assert!(stream.next().await.is_none());
    }

    // Unmatched stop_strings holdback must still flush when terminal EOS is stripped.
    let mut info = EngineInfo::new("scripted", "glm", 4096);
    info.eos_token_ids = vec![4];
    let (engine, mut rx, _handle) = SchedulerBridge::new(info, 1);
    let state = FrontendState::new(engine, Some(tokenizer), None, Some("glm47".into()));
    let mut request = GenerateRequest::from_tokens("test", "glm", vec![]);
    request.stopping.stop_strings = vec!["</answer>".into()];
    let mut stream = state
        .generate_parsed("chat", request, &[], true)
        .await
        .unwrap();
    let req = rx.recv().await.unwrap();
    assert!(req.send_chunk(GenerateOutput::tokens(vec![2, 0])));
    assert!(req.send_chunk(GenerateOutput {
        token_ids: vec![3, 1, 4],
        stop_match: eos.clone(),
        ..GenerateOutput::finished(Stop, None)
    }));
    assert!(matches!(stream.next().await, Some(ParsedEvent::Reasoning(s)) if s == "why"));
    assert!(matches!(stream.next().await, Some(ParsedEvent::Text(s)) if s == "answer"));
    assert!(matches!(
        stream.next().await,
        Some(ParsedEvent::Finished {
            finish_reason: Stop,
            stop_match,
            usage,
            ..
        }) if stop_match == eos && usage.completion_tokens == 5
    ));
    assert!(stream.next().await.is_none());

    // Trailing ByteFallback token buffered in DecodeStream must flush when EOS is stripped.
    let bf_tokenizer = HuggingFaceTokenizer::from_json(json!({
        "model": {"type": "BPE", "vocab": {"why": 0, "<0x61>": 1}, "merges": []},
        "decoder": {"type": "Sequence", "decoders": [{"type": "ByteFallback"}, {"type": "Fuse"}]},
        "added_tokens": specials,
    }))
    .unwrap();
    let bf_tokenizer = Arc::new(Tokenizer::from(Arc::new(bf_tokenizer)));
    let mut info = EngineInfo::new("scripted", "glm", 4096);
    info.eos_token_ids = vec![4];
    let (engine, mut rx, _handle) = SchedulerBridge::new(info, 1);
    let state = FrontendState::new(engine, Some(bf_tokenizer), None, Some("glm47".into()));
    let request = GenerateRequest::from_tokens("test", "glm", vec![]);
    let mut stream = state
        .generate_parsed("chat", request, &[], true)
        .await
        .unwrap();
    let req = rx.recv().await.unwrap();
    assert!(req.send_chunk(GenerateOutput::tokens(vec![2, 0])));
    assert!(req.send_chunk(GenerateOutput {
        token_ids: vec![3, 1, 4],
        stop_match: eos.clone(),
        ..GenerateOutput::finished(Stop, None)
    }));
    assert!(matches!(stream.next().await, Some(ParsedEvent::Reasoning(s)) if s == "why"));
    assert!(matches!(stream.next().await, Some(ParsedEvent::Text(s)) if s == "a"));
    assert!(matches!(
        stream.next().await,
        Some(ParsedEvent::Finished {
            finish_reason: Stop,
            stop_match,
            usage,
            ..
        }) if stop_match == eos && usage.completion_tokens == 5
    ));
    assert!(stream.next().await.is_none());
}
