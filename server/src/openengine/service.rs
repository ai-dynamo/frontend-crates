// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Implementation of `openengine.v1.Inference` and `openengine.v1.Control`.
//!
//! Satisfies the OpenEngine v1 wire contract expected by Dynamo's `dynamo-trtllm`,
//! `dynamo-lpx`, and generic OpenEngine engine plugins:
//! - `Inference.Generate` (token IDs or text prompt, sampling/stopping/guided/KV options,
//!   incremental `TokenOutput`, terminal `GenerationFinished` + cumulative `Usage`, or `EngineError`)
//! - `Control.GetServerInfo`, `GetModelInfo`, `GetLoad`, `Health` (with optional inference probe),
//!   `Abort`, `Shutdown` (instance-id fenced & idempotent), `GetKvEventSources`, `SubscribeKvEvents`
//!   (backed by the frontend's [`KvLedger`] with cursor replay & exact-cut snapshots!).

use std::collections::HashMap;
use std::pin::Pin;
use std::time::{SystemTime, UNIX_EPOCH};

use futures::{Stream, StreamExt};
use openengine::v1 as pb;
use openengine::v1::control_server::{Control, ControlServer};
use openengine::v1::inference_server::{Inference, InferenceServer};
use prost_types::value::Kind as ProtoKind;
use tonic::{Request, Response, Status};

use crate::engine::{
    EngineError, EngineErrorCode, EngineRole, FinishReason, GenerateRequest, GuidedDecoding,
    HealthStatus, KvCacheEvent, KvEventBatch, KvParams, LogprobParams, PromptInput, SamplingParams,
    StopMatch, StoppingParams, StorageMedium,
};
use crate::kv_ledger::KvSubscribeError;
use crate::pipeline::{FrontendState, RawGeneration};

/// Default gRPC max message size (64 MiB) matching SGLang/Dynamo sidecars.
pub const DEFAULT_GRPC_MAX_MESSAGE_SIZE: usize = 64 * 1024 * 1024;

/// Shared OpenEngine gRPC service implementing both `openengine.v1.Inference` and `openengine.v1.Control`.
#[derive(Clone)]
pub struct OpenEngineService {
    state: FrontendState,
    /// Optional advertised routable address for `Control.GetKvEventSources`.
    advertised_grpc_addr: Option<(String, u32)>,
}

impl OpenEngineService {
    pub fn new(state: FrontendState) -> Self {
        Self {
            state,
            advertised_grpc_addr: None,
        }
    }

    pub fn with_advertised_addr(mut self, host: impl Into<String>, port: u16) -> Self {
        self.advertised_grpc_addr = Some((host.into(), u32::from(port)));
        self
    }

    pub fn into_inference_server(self) -> InferenceServer<Self> {
        InferenceServer::new(self)
            .max_decoding_message_size(DEFAULT_GRPC_MAX_MESSAGE_SIZE)
            .max_encoding_message_size(DEFAULT_GRPC_MAX_MESSAGE_SIZE)
    }

    pub fn into_control_server(self) -> ControlServer<Self> {
        ControlServer::new(self)
            .max_decoding_message_size(DEFAULT_GRPC_MAX_MESSAGE_SIZE)
            .max_encoding_message_size(DEFAULT_GRPC_MAX_MESSAGE_SIZE)
    }
}

pub fn openengine_inference_server(
    service: OpenEngineService,
) -> InferenceServer<OpenEngineService> {
    service.into_inference_server()
}

pub fn openengine_control_server(service: OpenEngineService) -> ControlServer<OpenEngineService> {
    service.into_control_server()
}

type GenerateRpcStream =
    Pin<Box<dyn Stream<Item = Result<pb::GenerateResponse, Status>> + Send + 'static>>;
type KvEventsRpcStream =
    Pin<Box<dyn Stream<Item = Result<pb::SubscribeKvEventsResponse, Status>> + Send + 'static>>;

#[tonic::async_trait]
impl Inference for OpenEngineService {
    type GenerateStream = GenerateRpcStream;

    async fn generate(
        &self,
        request: Request<pb::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        if !self.state.observer.is_ready() {
            return Err(Status::unavailable("engine is shutting down"));
        }

        let priority = request
            .metadata()
            .get("openengine-priority")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse::<i32>().ok());
        let target_dp_rank = request
            .metadata()
            .get("openengine-target-dp-rank")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse::<u32>().ok());

        let req = request.into_inner();
        let request_id = if req.request_id.trim().is_empty() {
            uuid::Uuid::new_v4().to_string()
        } else {
            req.request_id.clone()
        };

        let model = if req.model.trim().is_empty() {
            self.state.info.served_model_name.clone()
        } else {
            req.model.clone()
        };
        if !self.state.info.matches_model(&model) {
            return Err(Status::not_found(format!("model not found: {model}")));
        }

        let input = match req.input {
            Some(pb::generate_request::Input::TokenIds(t)) => {
                if t.ids.is_empty() {
                    return Err(Status::invalid_argument("token_ids must not be empty"));
                }
                PromptInput::Tokens(t.ids)
            }
            Some(pb::generate_request::Input::Prompt(prompt)) => {
                if let Some(ids) = self.state.encode(&prompt) {
                    PromptInput::Tokens(ids)
                } else {
                    PromptInput::Text(prompt)
                }
            }
            None => {
                return Err(Status::invalid_argument(
                    "GenerateRequest.input is required",
                ));
            }
        };

        if let Some(sampling) = req.sampling.as_ref()
            && let Some(n) = sampling.num_sequences
            && n > 1
        {
            return Err(Status::unimplemented("num_sequences > 1 is not supported"));
        }

        let sampling = req
            .sampling
            .map(|s| SamplingParams {
                temperature: s.temperature,
                top_p: s.top_p,
                top_k: s.top_k,
                min_p: s.min_p,
                frequency_penalty: s.frequency_penalty,
                presence_penalty: s.presence_penalty,
                repetition_penalty: s.repetition_penalty,
                seed: s.seed,
            })
            .unwrap_or_default();

        let mut stop_token_ids = self.state.info.eos_token_ids.clone();
        let mut stop_strings = Vec::new();
        let stopping = match req.stopping {
            Some(st) => {
                for cond in st.conditions {
                    match cond.condition {
                        Some(pb::stop_condition::Condition::StopTokenId(id)) => {
                            stop_token_ids.push(id);
                        }
                        Some(pb::stop_condition::Condition::StopText(text)) => {
                            stop_strings.push(text);
                        }
                        None => {}
                    }
                }
                StoppingParams {
                    max_tokens: st.max_tokens,
                    min_tokens: st.min_tokens,
                    stop_token_ids,
                    stop_strings,
                    ignore_eos: st.ignore_eos.unwrap_or(false),
                    include_stop_in_output: st.include_stop_in_output.unwrap_or(false),
                }
            }
            None => StoppingParams {
                stop_token_ids,
                ..Default::default()
            },
        };

        let logprobs = req
            .response
            .map(|r| {
                let top_logprobs = r.output_candidates.and_then(|c| match c.selection {
                    Some(pb::candidate_token_selection::Selection::TopN(n)) => Some(n),
                    _ => None,
                });
                LogprobParams {
                    return_output_logprobs: r.return_output_logprobs.unwrap_or(false),
                    top_logprobs,
                }
            })
            .unwrap_or_default();

        let kv = req
            .kv
            .map(|k| KvParams {
                cache_salt: k.cache_salt,
                bypass_prefix_cache: k.bypass_prefix_cache.unwrap_or(false),
            })
            .unwrap_or_default();

        let guided = req.guided.and_then(|g| match g.guide {
            Some(pb::guided_decoding::Guide::JsonSchema(s)) => Some(GuidedDecoding::JsonSchema(s)),
            Some(pb::guided_decoding::Guide::Regex(r)) => Some(GuidedDecoding::Regex(r)),
            Some(pb::guided_decoding::Guide::EbnfGrammar(e)) => {
                Some(GuidedDecoding::EbnfGrammar(e))
            }
            Some(pb::guided_decoding::Guide::StructuralTag(s)) => {
                Some(GuidedDecoding::StructuralTag(s))
            }
            Some(pb::guided_decoding::Guide::Choice(c)) => Some(GuidedDecoding::Choice(c.choices)),
            Some(pb::guided_decoding::Guide::JsonObject(_)) => Some(GuidedDecoding::JsonObject),
            None => None,
        });

        let extra = req.extra.map(proto_struct_to_map).unwrap_or_default();

        let gen_req = GenerateRequest {
            request_id: request_id.clone(),
            model,
            input,
            sampling,
            stopping,
            logprobs,
            kv,
            guided,
            priority,
            target_dp_rank,
            lora_name: (!req.lora_name.is_empty()).then_some(req.lora_name),
            extra,
        };

        let RawGeneration {
            stream: raw_stream, ..
        } = self
            .state
            .generate_raw("openengine_generate", gen_req)
            .await
            .map_err(|err| engine_error_to_status(&err))?;

        let tokenizer = self.state.tokenizer.clone();

        let out_stream = async_stream::stream! {
            tokio::pin!(raw_stream);

            while let Some(item) = raw_stream.next().await {
                match item {
                    Ok(chunk) => {
                        if !chunk.token_ids.is_empty()
                            || chunk.text.as_deref().is_some_and(|s| !s.is_empty())
                        {
                            let tokens: Vec<pb::TokenInfo> = chunk
                                .token_ids
                                .iter()
                                .enumerate()
                                .map(|(idx, &tid)| {
                                    let lp = chunk.logprobs.get(idx);
                                    let token_text = lp
                                        .and_then(|l| l.token.clone())
                                        .or_else(|| {
                                            tokenizer
                                                .as_ref()
                                                .and_then(|tk| tk.decode(&[tid], false).ok())
                                                .map(String::from)
                                        })
                                        .unwrap_or_default();
                                    pb::TokenInfo {
                                        token_id: tid,
                                        token: token_text,
                                        logprob: lp.map(|l| l.logprob),
                                        rank: lp.and_then(|l| l.rank),
                                        candidates: lp
                                            .map(|l| {
                                                l.top_candidates
                                                    .iter()
                                                    .map(|c| pb::LogProb {
                                                        token_id: c.token_id,
                                                        logprob: c.logprob,
                                                        token: c.token.clone().unwrap_or_default(),
                                                        rank: c.rank,
                                                    })
                                                    .collect()
                                            })
                                            .unwrap_or_default(),
                                    }
                                })
                                .collect();
                            let text = chunk.text.unwrap_or_default();
                            yield Ok(pb::GenerateResponse {
                                request_id: request_id.clone(),
                                event: Some(pb::generate_response::Event::Token(pb::TokenOutput {
                                    output_index: Some(0),
                                    tokens,
                                    text,
                                })),
                                usage: None,
                            });
                        }

                        if let Some(reason) = chunk.finish_reason {
                            yield Ok(pb::GenerateResponse {
                                request_id: request_id.clone(),
                                event: Some(pb::generate_response::Event::Finished(
                                    pb::GenerationFinished {
                                        output_index: Some(0),
                                        reason: map_finish_reason(reason) as i32,
                                        message: String::new(),
                                        stop_match: chunk.stop_match.map(map_stop_match),
                                    },
                                )),
                                usage: chunk.usage.map(|u| pb::Usage {
                                    prompt_tokens: u.prompt_tokens,
                                    completion_tokens: u.completion_tokens,
                                    total_tokens: u.total_tokens(),
                                    cached_prompt_tokens: u.cached_prompt_tokens,
                                    reasoning_tokens: None,
                                }),
                            });
                            return;
                        }
                    }
                    Err(err) => {
                        yield Ok(pb::GenerateResponse {
                            request_id: request_id.clone(),
                            event: Some(pb::generate_response::Event::Error(
                                engine_error_to_proto(&err),
                            )),
                            usage: None,
                        });
                        return;
                    }
                }
            }
        };

        Ok(Response::new(Box::pin(out_stream)))
    }
}

#[tonic::async_trait]
impl Control for OpenEngineService {
    type SubscribeKvEventsStream = KvEventsRpcStream;

    async fn get_server_info(
        &self,
        _request: Request<pb::GetServerInfoRequest>,
    ) -> Result<Response<pb::ServerInfo>, Status> {
        let info = &self.state.info;
        let mut supported_models = vec![info.served_model_name.clone()];
        supported_models.extend(info.served_model_aliases.iter().cloned());

        let cap = &info.capacity;
        let capacity = Some(pb::DeploymentCapacity {
            kv_block_size: cap.kv_block_size,
            total_kv_blocks: cap.total_kv_blocks,
            max_running_requests: cap.max_running_requests,
            max_batched_tokens: cap.max_batched_tokens,
            max_loras: cap.max_loras,
        });

        Ok(Response::new(pb::ServerInfo {
            engine_name: info.engine_name.clone(),
            engine_version: info.engine_version.clone(),
            engine_role: map_engine_role(info.role) as i32,
            instance_id: self.state.instance_id.clone(),
            supported_models,
            parallelism: Some(pb::ParallelismInfo {
                tensor_parallel_size: Some(info.tensor_parallel_size.max(1)),
                pipeline_parallel_size: Some(info.pipeline_parallel_size.max(1)),
                data_parallel_size: Some(info.data_parallel_size.max(1)),
                data_parallel_rank: Some(0),
                data_parallel_start_rank: Some(0),
                decode_context_parallel_size: Some(1),
            }),
            kv_connector: None,
            schema_revision: openengine::SCHEMA_REVISION,
            minimum_client_revision: 1,
            schema_release: openengine::SCHEMA_RELEASE.to_string(),
            capacity,
            extra: None,
        }))
    }

    async fn get_model_info(
        &self,
        request: Request<pb::GetModelInfoRequest>,
    ) -> Result<Response<pb::ModelInfo>, Status> {
        let requested = request.into_inner().model;
        if !self.state.info.matches_model(&requested) {
            return Err(Status::not_found(format!("model not found: {requested}")));
        }

        let info = &self.state.info;
        Ok(Response::new(pb::ModelInfo {
            model_id: info.model_id.clone(),
            served_model_name: info.served_model_name.clone(),
            served_model_aliases: info.served_model_aliases.clone(),
            max_context_length: Some(info.max_context_length.max(1)),
            max_output_tokens: info.max_output_tokens,
            tokenizer_modes: if self.state.tokenizer.is_some() {
                vec!["auto".to_string()]
            } else {
                Vec::new()
            },
            supports_text_input: Some(self.state.tokenizer.is_some() || info.supports_text_input),
            supports_token_ids_input: Some(info.supports_token_ids_input),
            generation: Some(pb::GenerationCapabilities {
                prompt_logprobs: None,
                output_logprobs: None,
                guided_decoding: None,
                max_num_sequences: Some(1),
                supports_priority: Some(true),
                supports_stop_in_output: Some(true),
                supports_cache_salt: Some(true),
                supports_prefix_cache_bypass: Some(true),
            }),
            supports_lora: Some(false),
            supports_multimodal: Some(false),
            reasoning_parser: info.reasoning_parser.clone().unwrap_or_default(),
            tool_call_parser: info.tool_call_parser.clone().unwrap_or_default(),
            extra: None,
        }))
    }

    async fn get_load(
        &self,
        request: Request<pb::GetLoadRequest>,
    ) -> Result<Response<pb::LoadInfo>, Status> {
        let include_per_rank = request.into_inner().include_per_rank;
        let load = self.state.engine.load().await.unwrap_or_default();

        // Only report KV block counters when positive kv_block_size and total_kv_blocks exist
        // (Dynamo's OpenEngine clients require positive capacity whenever KV block load is emitted).
        let has_kv_cap = self
            .state
            .info
            .capacity
            .kv_block_size
            .is_some_and(|v| v > 0)
            && self
                .state
                .info
                .capacity
                .total_kv_blocks
                .is_some_and(|v| v > 0);
        let total_kv_blocks = has_kv_cap
            .then_some(
                load.total_kv_blocks.filter(|&v| v > 0).or(self
                    .state
                    .info
                    .capacity
                    .total_kv_blocks),
            )
            .flatten();
        // When KV capacity is advertised, always pair total_kv_blocks with a bounded
        // used_kv_blocks counter (defaulting to 0 at idle before the engine reports load)
        // so OpenEngine clients like Dynamo's LPX backend accept the rank snapshot.
        let used_kv_blocks =
            total_kv_blocks.map(|total| load.used_kv_blocks.unwrap_or(0).min(total));

        let ranks = if include_per_rank {
            if load.ranks.is_empty() {
                vec![pb::RankLoadInfo {
                    data_parallel_rank: Some(0),
                    running_requests: Some(load.running_requests),
                    queued_requests: Some(load.queued_requests),
                    used_kv_blocks,
                    total_kv_blocks,
                    prefill_batch_size: load.prefill_batch_size,
                    decode_batch_size: load.decode_batch_size,
                }]
            } else {
                load.ranks
                    .into_iter()
                    .map(|r| {
                        let rank_total = has_kv_cap
                            .then_some(r.total_kv_blocks.filter(|&v| v > 0).or(total_kv_blocks))
                            .flatten();
                        let rank_used =
                            rank_total.map(|total| r.used_kv_blocks.unwrap_or(0).min(total));
                        pb::RankLoadInfo {
                            data_parallel_rank: Some(r.data_parallel_rank),
                            running_requests: Some(r.running_requests),
                            queued_requests: Some(r.queued_requests),
                            used_kv_blocks: rank_used,
                            total_kv_blocks: rank_total,
                            prefill_batch_size: r.prefill_batch_size,
                            decode_batch_size: r.decode_batch_size,
                        }
                    })
                    .collect()
            }
        } else {
            Vec::new()
        };

        Ok(Response::new(pb::LoadInfo {
            instance_id: self.state.instance_id.clone(),
            timestamp_unix_nanos: Some(now_unix_nanos()),
            running_requests: Some(load.running_requests),
            queued_requests: Some(load.queued_requests),
            active_kv_sessions: load.active_kv_sessions,
            used_kv_blocks,
            total_kv_blocks,
            running_tokens: load.running_tokens,
            waiting_tokens: load.waiting_tokens,
            prefill_batch_size: load.prefill_batch_size,
            decode_batch_size: load.decode_batch_size,
            ranks,
            attributes: None,
        }))
    }

    async fn health(
        &self,
        request: Request<pb::HealthRequest>,
    ) -> Result<Response<pb::HealthResponse>, Status> {
        let req = request.into_inner();
        let mut checks = Vec::new();
        let mut overall = if self.state.observer.is_ready() {
            pb::HealthState::Ready
        } else {
            pb::HealthState::NotReady
        };

        checks.push(pb::HealthCheck {
            name: "grpc".to_string(),
            state: overall as i32,
            message: if overall == pb::HealthState::Ready {
                "ready".to_string()
            } else {
                "draining".to_string()
            },
        });

        let eng_health = self.state.engine.health().await;
        let eng_state = map_health_status(eng_health.status);
        if eng_state != pb::HealthState::Ready {
            overall = eng_state;
        }
        for c in eng_health.checks {
            checks.push(pb::HealthCheck {
                name: c.name,
                state: map_health_status(c.status) as i32,
                message: c.message,
            });
        }

        if req.include_inference_probe && overall == pb::HealthState::Ready {
            let probe_model = if req.model.is_empty() {
                self.state.info.served_model_name.clone()
            } else {
                req.model
            };
            let mut probe_req = GenerateRequest::from_tokens(
                format!("health-probe-{}", uuid::Uuid::new_v4()),
                probe_model,
                vec![1],
            );
            probe_req.stopping.max_tokens = Some(1);
            let cancel = self.state.shutdown.child_token();
            match self.state.engine.generate(probe_req, cancel).await {
                Ok(mut stream) => {
                    while let Some(item) = stream.next().await {
                        if let Err(err) = item {
                            overall = pb::HealthState::NotReady;
                            checks.push(pb::HealthCheck {
                                name: "inference_probe".to_string(),
                                state: pb::HealthState::NotReady as i32,
                                message: err.message,
                            });
                            break;
                        }
                    }
                    if overall == pb::HealthState::Ready {
                        checks.push(pb::HealthCheck {
                            name: "inference_probe".to_string(),
                            state: pb::HealthState::Ready as i32,
                            message: "ok".to_string(),
                        });
                    }
                }
                Err(err) => {
                    overall = pb::HealthState::NotReady;
                    checks.push(pb::HealthCheck {
                        name: "inference_probe".to_string(),
                        state: pb::HealthState::NotReady as i32,
                        message: err.message,
                    });
                }
            }
        }

        Ok(Response::new(pb::HealthResponse {
            state: overall as i32,
            checks,
        }))
    }

    async fn abort(
        &self,
        request: Request<pb::AbortRequest>,
    ) -> Result<Response<pb::AbortResponse>, Status> {
        match request.into_inner().target {
            Some(pb::abort_request::Target::RequestId(request_id)) => {
                if request_id.trim().is_empty() {
                    return Err(Status::invalid_argument("request_id must not be empty"));
                }
                let aborted = self.state.abort_request(&request_id).await;
                let status = if aborted {
                    pb::AbortStatus::Aborted
                } else {
                    pb::AbortStatus::AlreadyFinished
                };
                Ok(Response::new(pb::AbortResponse {
                    status: status as i32,
                    message: String::new(),
                }))
            }
            Some(pb::abort_request::Target::AllRequests(_)) => {
                let count = self.state.abort_all().await;
                let status = if count > 0 {
                    pb::AbortStatus::Aborted
                } else {
                    pb::AbortStatus::AlreadyFinished
                };
                Ok(Response::new(pb::AbortResponse {
                    status: status as i32,
                    message: format!("aborted {count} requests"),
                }))
            }
            Some(pb::abort_request::Target::KvSession(_)) => {
                Err(Status::unimplemented("kv_session abort is not supported"))
            }
            None => Err(Status::invalid_argument("AbortRequest.target is required")),
        }
    }

    async fn shutdown(
        &self,
        request: Request<pb::ShutdownRequest>,
    ) -> Result<Response<pb::ShutdownResponse>, Status> {
        let expected = request.into_inner().expected_instance_id;
        if expected.trim().is_empty() {
            return Err(Status::invalid_argument(
                "expected_instance_id must not be empty",
            ));
        }
        if expected != self.state.instance_id {
            return Err(Status::failed_precondition(format!(
                "instance_id mismatch: expected '{}', actual '{}'",
                expected, self.state.instance_id
            )));
        }

        let started = self.state.request_shutdown();
        let status = if started {
            pb::ShutdownStatus::Accepted
        } else {
            pb::ShutdownStatus::AlreadyStopping
        };
        Ok(Response::new(pb::ShutdownResponse {
            status: status as i32,
            instance_id: self.state.instance_id.clone(),
        }))
    }

    async fn load_lora(
        &self,
        _request: Request<pb::LoadLoraRequest>,
    ) -> Result<Response<pb::LoadLoraResponse>, Status> {
        Err(Status::unimplemented("LoRA management is not supported"))
    }

    async fn unload_lora(
        &self,
        _request: Request<pb::UnloadLoraRequest>,
    ) -> Result<Response<pb::UnloadLoraResponse>, Status> {
        Err(Status::unimplemented("LoRA management is not supported"))
    }

    async fn list_loras(
        &self,
        _request: Request<pb::ListLorasRequest>,
    ) -> Result<Response<pb::ListLorasResponse>, Status> {
        Ok(Response::new(pb::ListLorasResponse {
            adapters: Vec::new(),
        }))
    }

    async fn get_kv_event_sources(
        &self,
        request: Request<pb::GetKvEventSourcesRequest>,
    ) -> Result<Response<pb::GetKvEventSourcesResponse>, Status> {
        if !self.state.info.supports_kv_events {
            return Ok(Response::new(pb::GetKvEventSourcesResponse {
                sources: Vec::new(),
            }));
        }
        let dp_size = self.state.info.data_parallel_size.max(1);
        let req_ranks = request.into_inner().data_parallel_ranks;
        let ranks: Vec<u32> = if req_ranks.is_empty() {
            (0..dp_size).collect()
        } else {
            req_ranks
        };

        let endpoint_addr = self.advertised_grpc_addr.as_ref().map(|(host, port)| {
            let routable_host = match host.as_str() {
                "0.0.0.0" | "::" | "*" | "" => "127.0.0.1".to_string(),
                other => other.to_string(),
            };
            pb::KvEndpoint {
                host: routable_host,
                port: *port,
                protocol: "grpc".to_string(),
            }
        });

        let sources = ranks
            .into_iter()
            .map(|rank| pb::KvEventSource {
                transport: "grpc".to_string(),
                endpoint_addr: endpoint_addr.clone(),
                topic: format!("kv-events-dp-{rank}"),
                replay_endpoint: String::new(),
                data_parallel_rank: Some(rank),
                encoding: "protobuf".to_string(),
                schema_version: Some(1),
                buffer_steps: None,
                hwm: None,
                max_queue_size: None,
            })
            .collect();

        Ok(Response::new(pb::GetKvEventSourcesResponse { sources }))
    }

    async fn subscribe_kv_events(
        &self,
        request: Request<pb::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        if !self.state.info.supports_kv_events {
            return Err(Status::unimplemented(
                "KV events are not enabled on this engine",
            ));
        }
        let req = request.into_inner();
        let sub = self
            .state
            .kv_ledger
            .subscribe(
                &req.data_parallel_ranks,
                req.include_snapshot,
                req.start_sequence_number,
            )
            .map_err(|err| match err {
                KvSubscribeError::OutOfRange { .. } => Status::out_of_range(err.to_string()),
                KvSubscribeError::DataLoss { .. } => Status::data_loss(err.to_string()),
            })?;

        let shutdown = self.state.shutdown.child_token();
        let stream = async_stream::stream! {
            tokio::pin!(sub);
            loop {
                tokio::select! {
                    biased;
                    _ = shutdown.cancelled() => return,
                    item = sub.next() => {
                        match item {
                            Some(Ok(batch)) => {
                                yield Ok(pb::SubscribeKvEventsResponse {
                                    event: Some(pb::subscribe_kv_events_response::Event::Batch(
                                        kv_batch_to_proto(batch),
                                    )),
                                });
                            }
                            Some(Err(err)) => {
                                yield Err(match err {
                                    KvSubscribeError::OutOfRange { .. } => Status::out_of_range(err.to_string()),
                                    KvSubscribeError::DataLoss { .. } => Status::data_loss(err.to_string()),
                                });
                                return;
                            }
                            None => return,
                        }
                    }
                }
            }
        };

        Ok(Response::new(Box::pin(stream)))
    }
}

fn kv_batch_to_proto(batch: KvEventBatch) -> pb::KvEventBatch {
    pb::KvEventBatch {
        sequence_number: batch.sequence_number,
        timestamp_unix_nanos: batch.timestamp_unix_nanos,
        data_parallel_rank: batch.data_parallel_rank,
        events: batch
            .events
            .into_iter()
            .map(|ev| match ev {
                KvCacheEvent::BlockStored {
                    request_id,
                    block_hashes,
                    parent_block_hash,
                    token_ids,
                    block_size,
                    medium,
                    lora_id,
                    lora_name,
                } => pb::KvEvent {
                    request_id,
                    kv_session: None,
                    event: Some(pb::kv_event::Event::BlockStored(pb::BlockStored {
                        block_hashes: block_hashes
                            .into_iter()
                            .map(|value| pb::KvBlockHash {
                                value,
                                encoding: "bytes".to_string(),
                            })
                            .collect(),
                        parent_block_hash: parent_block_hash.map(|value| pb::KvBlockHash {
                            value,
                            encoding: "bytes".to_string(),
                        }),
                        token_ids,
                        block_size,
                        lora_id,
                        lora_name: lora_name.unwrap_or_default(),
                        medium: map_storage_medium(medium) as i32,
                        extra_keys: Vec::new(),
                        group_idx: 0,
                        kv_cache_spec_kind: String::new(),
                        kv_cache_spec_sliding_window: 0,
                    })),
                },
                KvCacheEvent::BlockRemoved {
                    request_id,
                    block_hashes,
                    medium,
                } => pb::KvEvent {
                    request_id,
                    kv_session: None,
                    event: Some(pb::kv_event::Event::BlockRemoved(pb::BlockRemoved {
                        block_hashes: block_hashes
                            .into_iter()
                            .map(|value| pb::KvBlockHash {
                                value,
                                encoding: "bytes".to_string(),
                            })
                            .collect(),
                        medium: map_storage_medium(medium) as i32,
                        group_idx: 0,
                    })),
                },
                KvCacheEvent::AllBlocksCleared => pb::KvEvent {
                    request_id: String::new(),
                    kv_session: None,
                    event: Some(pb::kv_event::Event::AllBlocksCleared(
                        pb::AllBlocksCleared {},
                    )),
                },
            })
            .collect(),
    }
}

fn map_storage_medium(medium: StorageMedium) -> pb::StorageMedium {
    match medium {
        StorageMedium::Gpu => pb::StorageMedium::Gpu,
        StorageMedium::CpuPinned => pb::StorageMedium::CpuPinned,
        StorageMedium::Disk => pb::StorageMedium::Disk,
        StorageMedium::External => pb::StorageMedium::External,
    }
}

fn map_engine_role(role: EngineRole) -> pb::EngineRole {
    match role {
        EngineRole::Aggregated => pb::EngineRole::Aggregated,
        EngineRole::Prefill => pb::EngineRole::Prefill,
        EngineRole::Decode => pb::EngineRole::Decode,
        EngineRole::Encoder => pb::EngineRole::Encoder,
    }
}

fn map_health_status(status: HealthStatus) -> pb::HealthState {
    match status {
        HealthStatus::Starting => pb::HealthState::Starting,
        HealthStatus::Ready => pb::HealthState::Ready,
        HealthStatus::Degraded => pb::HealthState::Degraded,
        HealthStatus::NotReady => pb::HealthState::NotReady,
    }
}

fn map_finish_reason(reason: FinishReason) -> pb::FinishReason {
    match reason {
        FinishReason::Stop => pb::FinishReason::Stop,
        FinishReason::Length => pb::FinishReason::Length,
        FinishReason::Cancelled => pb::FinishReason::Cancelled,
    }
}

fn map_stop_match(m: StopMatch) -> pb::StopMatch {
    let inner = match m {
        StopMatch::TokenId(id) => pb::stop_match::Match::StopTokenId(id),
        StopMatch::Text(t) => pb::stop_match::Match::StopText(t),
        StopMatch::Eos(id) => pb::stop_match::Match::EosTokenId(id),
    };
    pb::StopMatch {
        r#match: Some(inner),
    }
}

fn engine_error_to_status(err: &EngineError) -> Status {
    match err.code {
        EngineErrorCode::InvalidArgument => Status::invalid_argument(&err.message),
        EngineErrorCode::UnsupportedFeature => Status::unimplemented(&err.message),
        EngineErrorCode::ModelNotFound => Status::not_found(&err.message),
        EngineErrorCode::Overloaded => Status::resource_exhausted(&err.message),
        EngineErrorCode::Cancelled => Status::cancelled(&err.message),
        EngineErrorCode::Internal => Status::internal(&err.message),
    }
}

fn engine_error_to_proto(err: &EngineError) -> pb::EngineError {
    let code = match err.code {
        EngineErrorCode::InvalidArgument => pb::ErrorCode::InvalidArgument,
        EngineErrorCode::UnsupportedFeature => pb::ErrorCode::UnsupportedFeature,
        EngineErrorCode::ModelNotFound => pb::ErrorCode::ModelNotFound,
        EngineErrorCode::Overloaded => pb::ErrorCode::Overloaded,
        EngineErrorCode::Cancelled => pb::ErrorCode::Cancelled,
        EngineErrorCode::Internal => pb::ErrorCode::Internal,
    };
    pb::EngineError {
        code: code as i32,
        message: err.message.clone(),
        retryable: err.retryable,
    }
}

fn proto_struct_to_map(s: prost_types::Struct) -> HashMap<String, serde_json::Value> {
    s.fields
        .into_iter()
        .map(|(k, v)| (k, proto_value_to_json(v)))
        .collect()
}

fn proto_value_to_json(v: prost_types::Value) -> serde_json::Value {
    match v.kind {
        None | Some(ProtoKind::NullValue(_)) => serde_json::Value::Null,
        Some(ProtoKind::NumberValue(n)) => serde_json::Number::from_f64(n)
            .map(serde_json::Value::Number)
            .unwrap_or(serde_json::Value::Null),
        Some(ProtoKind::StringValue(s)) => serde_json::Value::String(s),
        Some(ProtoKind::BoolValue(b)) => serde_json::Value::Bool(b),
        Some(ProtoKind::StructValue(st)) => serde_json::Value::Object(
            st.fields
                .into_iter()
                .map(|(k, v)| (k, proto_value_to_json(v)))
                .collect(),
        ),
        Some(ProtoKind::ListValue(l)) => {
            serde_json::Value::Array(l.values.into_iter().map(proto_value_to_json).collect())
        }
    }
}

fn now_unix_nanos() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}
