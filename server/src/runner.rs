// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Unified [`FrontendServer`] builder and single-handle [`ServerHandle`] / [`EngineServerHandle`]
//! coordinating HTTP/1.1 + HTTP/2, OpenEngine v1 gRPC, and frontend KV events.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use dynamo_renderer::PromptFormatter;
use dynamo_tokenizers::Tokenizer;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::bridge::{BridgeHandle, ScheduledRequest, SchedulerBridge};
use crate::engine::{EngineInfo, EngineLoad, InferenceEngine, KvCacheEvent};
use crate::grpc::{
    GrpcServer, GrpcServerConfig, merge_grpc_into_http_router, spawn_health_status_watcher,
};
use crate::http::{HttpServer, HttpServerConfig, build_router};
use crate::pipeline::{
    FrontendState, fetch_hf_assets, load_formatter_from_file, load_tokenizer_from_file,
};

/// Transport and model asset configuration for [`FrontendServer`].
#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub host: String,
    /// HTTP port (`None` disables HTTP). Use `Some(0)` for an ephemeral port.
    pub http_port: Option<u16>,
    /// Standalone OpenEngine v1 gRPC port (`None` disables a separate gRPC listener).
    pub grpc_port: Option<u16>,
    /// When `true` (and `http_port` is `Some`), mount OpenEngine v1 + `grpc.health.v1.Health`
    /// directly onto the HTTP listener so HTTP/1.1, HTTP/2 REST, and gRPC share ONE port.
    pub multiplex_grpc_on_http: bool,
    pub listen_backlog: u32,
    pub write_idle_timeout: Duration,
    pub graceful_shutdown_timeout: Duration,
    pub grpc_initial_connection_window_size: Option<u32>,
    pub grpc_initial_stream_window_size: Option<u32>,
    pub tls_cert_path: Option<PathBuf>,
    pub tls_key_path: Option<PathBuf>,
    pub parser_family: Option<String>,
    pub tokenizer_path: Option<PathBuf>,
    pub chat_template_config_path: Option<PathBuf>,
    pub hf_model: Option<(String, String)>,
    pub scheduler_queue_capacity: usize,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "0.0.0.0".to_string(),
            http_port: Some(8000),
            grpc_port: Some(50051),
            multiplex_grpc_on_http: false,
            listen_backlog: 4096,
            write_idle_timeout: Duration::from_secs(120),
            graceful_shutdown_timeout: Duration::from_secs(30),
            grpc_initial_connection_window_size: None,
            grpc_initial_stream_window_size: None,
            tls_cert_path: None,
            tls_key_path: None,
            parser_family: None,
            tokenizer_path: None,
            chat_template_config_path: None,
            hf_model: None,
            scheduler_queue_capacity: 256,
        }
    }
}

impl ServerConfig {
    /// Single-port config serving HTTP/1.1 + HTTP/2 REST + OpenEngine v1 gRPC on one port.
    pub fn single_port(host: impl Into<String>, port: u16) -> Self {
        Self {
            host: host.into(),
            http_port: Some(port),
            grpc_port: None,
            multiplex_grpc_on_http: true,
            ..Default::default()
        }
    }
}

/// Ergonomic builder for starting HTTP and OpenEngine v1 gRPC servers over any [`InferenceEngine`].
pub struct FrontendServerBuilder {
    engine: Arc<dyn InferenceEngine>,
    config: ServerConfig,
    tokenizer: Option<Arc<Tokenizer>>,
    formatter: Option<PromptFormatter>,
}

/// Entrypoint for constructing and running a production frontend server.
pub struct FrontendServer;

impl FrontendServer {
    pub fn builder(engine: Arc<dyn InferenceEngine>) -> FrontendServerBuilder {
        FrontendServerBuilder {
            engine,
            config: ServerConfig::default(),
            tokenizer: None,
            formatter: None,
        }
    }
}

impl FrontendServerBuilder {
    pub fn config(mut self, config: ServerConfig) -> Self {
        self.config = config;
        self
    }

    pub fn host(mut self, host: impl Into<String>) -> Self {
        self.config.host = host.into();
        self
    }

    pub fn http_port(mut self, port: Option<u16>) -> Self {
        self.config.http_port = port;
        self
    }

    pub fn grpc_port(mut self, port: Option<u16>) -> Self {
        self.config.grpc_port = port;
        self
    }

    /// Multiplex HTTP/1.1, HTTP/2 REST, and OpenEngine v1 gRPC onto the HTTP port.
    pub fn multiplex_grpc_on_http(mut self, enabled: bool) -> Self {
        self.config.multiplex_grpc_on_http = enabled;
        self
    }

    pub fn parser_family(mut self, family: impl Into<String>) -> Self {
        self.config.parser_family = Some(family.into());
        self
    }

    pub fn tokenizer(mut self, tokenizer: Arc<Tokenizer>) -> Self {
        self.tokenizer = Some(tokenizer);
        self
    }

    pub fn tokenizer_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.config.tokenizer_path = Some(path.into());
        self
    }

    pub fn formatter(mut self, formatter: PromptFormatter) -> Self {
        self.formatter = Some(formatter);
        self
    }

    pub fn chat_template_config_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.config.chat_template_config_path = Some(path.into());
        self
    }

    pub fn hf_model(mut self, repo_id: impl Into<String>, revision: impl Into<String>) -> Self {
        self.config.hf_model = Some((repo_id.into(), revision.into()));
        self
    }

    pub fn tls(mut self, cert_path: impl Into<PathBuf>, key_path: impl Into<PathBuf>) -> Self {
        self.config.tls_cert_path = Some(cert_path.into());
        self.config.tls_key_path = Some(key_path.into());
        self
    }

    pub fn graceful_shutdown_timeout(mut self, timeout: Duration) -> Self {
        self.config.graceful_shutdown_timeout = timeout;
        self
    }

    /// Bind all configured listeners, spawn server tasks, and return a unified [`ServerHandle`].
    pub async fn start(mut self) -> Result<ServerHandle> {
        let (hf_tok, hf_cfg) = match &self.config.hf_model {
            Some((repo, rev))
                if self.tokenizer.is_none() && self.config.tokenizer_path.is_none() =>
            {
                let (t, c) = fetch_hf_assets(repo, rev).await?;
                (Some(t), c)
            }
            _ => (None, None),
        };

        let tokenizer = match self.tokenizer.take() {
            Some(tk) => Some(tk),
            None => match self.config.tokenizer_path.as_ref().or(hf_tok.as_ref()) {
                Some(path) => Some(load_tokenizer_from_file(path)?),
                None => None,
            },
        };

        let formatter = match self.formatter.take() {
            Some(f) => Some(f),
            None => self
                .config
                .chat_template_config_path
                .as_ref()
                .or(hf_cfg.as_ref())
                .and_then(|p| load_formatter_from_file(p)),
        };

        let state = FrontendState::new(
            self.engine.clone(),
            tokenizer,
            formatter,
            self.config.parser_family.clone(),
        );

        let kv_relay = state.spawn_kv_relay();
        let mut tasks: Vec<JoinHandle<Result<()>>> = Vec::new();
        let mut http_addr: Option<SocketAddr> = None;
        let mut grpc_addr: Option<SocketAddr> = None;

        // 1. Standalone OpenEngine v1 gRPC port (when configured).
        if let Some(g_port) = self.config.grpc_port {
            let grpc_cfg = GrpcServerConfig {
                host: self.config.host.clone(),
                port: g_port,
                listen_backlog: self.config.listen_backlog,
                initial_connection_window_size: self.config.grpc_initial_connection_window_size,
                initial_stream_window_size: self.config.grpc_initial_stream_window_size,
                graceful_shutdown_timeout: self.config.graceful_shutdown_timeout,
                tls_cert_path: self.config.tls_cert_path.clone(),
                tls_key_path: self.config.tls_key_path.clone(),
            };
            let grpc_server = GrpcServer::prepare(state.clone(), grpc_cfg, None)?;
            grpc_addr = Some(grpc_server.local_addr()?);
            let cancel = state.shutdown.child_token();
            tasks.push(tokio::spawn(async move { grpc_server.serve(cancel).await }));
        }

        // 2. HTTP server (optionally multiplexing OpenEngine v1 gRPC onto the same port).
        if let Some(h_port) = self.config.http_port {
            let mut router = build_router(state.clone());
            let bind_addr = crate::http::listen_socket_addr(&self.config.host, h_port)?;
            let listener = crate::http::bind_listener(bind_addr, self.config.listen_backlog)?;
            let actual_addr = listener.local_addr()?;

            if self.config.multiplex_grpc_on_http && grpc_addr.is_none() {
                let adv_host = if matches!(self.config.host.as_str(), "0.0.0.0" | "::") {
                    "127.0.0.1".to_string()
                } else {
                    self.config.host.clone()
                };
                let (merged, reporter) = merge_grpc_into_http_router(
                    router,
                    state.clone(),
                    Some((adv_host, actual_addr.port())),
                );
                router = merged;
                spawn_health_status_watcher(reporter, state.shutdown.child_token());
                grpc_addr = Some(actual_addr);
            }

            let http_cfg = HttpServerConfig {
                host: self.config.host.clone(),
                port: actual_addr.port(),
                listen_backlog: self.config.listen_backlog,
                write_idle_timeout: self.config.write_idle_timeout,
                graceful_shutdown_timeout: self.config.graceful_shutdown_timeout,
                tls_cert_path: self.config.tls_cert_path.clone(),
                tls_key_path: self.config.tls_key_path.clone(),
            };
            let http_server = HttpServer::prepare(router, http_cfg, Some(listener))?;
            http_addr = Some(http_server.local_addr()?);
            let observer = state.observer.clone();
            let cancel = state.shutdown.child_token();
            tasks.push(tokio::spawn(async move {
                http_server.serve(observer, cancel).await
            }));
        }

        if tasks.is_empty() {
            anyhow::bail!("no HTTP or gRPC listeners were enabled");
        }

        tracing::info!(
            instance_id = %state.instance_id,
            model = %state.info.served_model_name,
            http = ?http_addr,
            grpc = ?grpc_addr,
            tokenizer = state.tokenizer.is_some(),
            renderer = state.formatter.is_some(),
            parser = ?state.parser_family,
            "dynamo-server started"
        );

        Ok(ServerHandle {
            state,
            http_addr,
            grpc_addr,
            tasks,
            kv_relay,
        })
    }

    /// Start all configured servers, install Ctrl-C/SIGTERM handlers, and wait for clean shutdown.
    pub async fn serve(self) -> Result<()> {
        let handle = self.start().await?;
        let shutdown = handle.shutdown_token();
        tokio::spawn(async move {
            wait_for_os_signal().await;
            tracing::info!("received termination signal; initiating graceful shutdown");
            shutdown.cancel();
        });
        handle.wait().await
    }
}

/// Unified handle controlling all running HTTP and OpenEngine v1 gRPC listeners.
pub struct ServerHandle {
    state: FrontendState,
    http_addr: Option<SocketAddr>,
    grpc_addr: Option<SocketAddr>,
    tasks: Vec<JoinHandle<Result<()>>>,
    kv_relay: Option<JoinHandle<()>>,
}

impl ServerHandle {
    pub fn http_addr(&self) -> Option<SocketAddr> {
        self.http_addr
    }

    pub fn grpc_addr(&self) -> Option<SocketAddr> {
        self.grpc_addr
    }

    pub fn instance_id(&self) -> &str {
        &self.state.instance_id
    }

    pub fn state(&self) -> &FrontendState {
        &self.state
    }

    pub fn shutdown_token(&self) -> CancellationToken {
        self.state.shutdown.clone()
    }

    /// Initiate graceful two-phase drain across every transport (idempotent).
    pub fn shutdown(&self) {
        self.state.request_shutdown();
    }

    /// Wait for every transport to finish draining and invoke [`InferenceEngine::shutdown`].
    pub async fn wait(self) -> Result<()> {
        for task in self.tasks {
            task.await??;
        }
        if let Some(relay) = self.kv_relay {
            relay.abort();
        }
        self.state.engine.shutdown().await;
        Ok(())
    }
}

/// Single unified handle for a custom scheduler loop (SGLang Rust server style).
///
/// Behind this ONE handle sit HTTP/1.1 + HTTP/2 (OpenAI/Anthropic), OpenEngine v1 gRPC
/// (for Dynamo direct/sidecar), and the frontend KV ledger (snapshots + cursor replay).
pub struct EngineServerHandle {
    server: ServerHandle,
    request_rx: mpsc::Receiver<ScheduledRequest>,
    bridge: BridgeHandle,
}

impl EngineServerHandle {
    /// Start the full frontend server (HTTP + OpenEngine gRPC) backed by a
    /// [`SchedulerBridge`], returning one handle for your scheduler thread or async task.
    pub async fn spawn(info: EngineInfo, config: ServerConfig) -> Result<Self> {
        let queue_cap = config.scheduler_queue_capacity;
        let (engine, request_rx, bridge) = SchedulerBridge::new(info, queue_cap);
        let server = FrontendServer::builder(engine)
            .config(config)
            .start()
            .await?;
        Ok(Self {
            server,
            request_rx,
            bridge,
        })
    }

    pub fn http_addr(&self) -> Option<SocketAddr> {
        self.server.http_addr()
    }

    pub fn grpc_addr(&self) -> Option<SocketAddr> {
        self.server.grpc_addr()
    }

    pub fn instance_id(&self) -> &str {
        self.server.instance_id()
    }

    /// Blocking receive for synchronous GPU scheduler threads. Returns `None` on shutdown.
    pub fn recv_blocking(&mut self) -> Option<ScheduledRequest> {
        self.request_rx.blocking_recv()
    }

    /// Non-blocking drain for polling inside a step loop.
    pub fn try_recv(&mut self) -> Option<ScheduledRequest> {
        self.request_rx.try_recv().ok()
    }

    /// Async receive for async scheduler tasks.
    pub async fn recv(&mut self) -> Option<ScheduledRequest> {
        self.request_rx.recv().await
    }

    /// Update live scheduling/KV load reported by `/metrics` and OpenEngine `Control.GetLoad`.
    pub fn update_load(&self, load: EngineLoad) {
        self.bridge.update_load(load);
    }

    /// Publish raw KV cache events into the frontend ledger (supports snapshots & cursor replay).
    pub fn publish_kv_events(&self, data_parallel_rank: u32, events: Vec<KvCacheEvent>) {
        self.bridge.publish_kv_events(data_parallel_rank, events);
    }

    /// Update readiness reported by `/ready` and OpenEngine `Control.Health`.
    pub fn set_ready(&self, ready: bool) {
        self.bridge.set_ready(ready);
    }

    pub fn is_shutting_down(&self) -> bool {
        self.server.shutdown_token().is_cancelled()
    }

    pub fn shutdown(&self) {
        self.server.shutdown();
    }

    pub async fn wait(self) -> Result<()> {
        self.server.wait().await
    }
}

async fn wait_for_os_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}
