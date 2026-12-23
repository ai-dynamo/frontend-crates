// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Production Tonic 0.14 gRPC server with HTTP/2 tuning, `TCP_NODELAY`, optional TLS,
//! `grpc.health.v1.Health` (`tonic-health`), OpenEngine v1 (`Inference` + `Control`),
//! and single-port HTTP+gRPC Axum router composition.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result};
use axum::Router;
use tokio::net::TcpListener;
use tokio_stream::wrappers::TcpListenerStream;
use tokio_util::sync::CancellationToken;
use tonic::service::Routes;
use tonic::transport::{Identity, Server, ServerTlsConfig};
use tonic_health::ServingStatus;

use crate::http::server::{bind_listener, listen_socket_addr};
use crate::openengine::service::OpenEngineService;
use crate::pipeline::FrontendState;

/// HTTP/2 and transport tuning for [`GrpcServer`].
#[derive(Debug, Clone)]
pub struct GrpcServerConfig {
    pub host: String,
    pub port: u16,
    pub listen_backlog: u32,
    pub initial_connection_window_size: Option<u32>,
    pub initial_stream_window_size: Option<u32>,
    pub graceful_shutdown_timeout: Duration,
    pub tls_cert_path: Option<PathBuf>,
    pub tls_key_path: Option<PathBuf>,
}

impl Default for GrpcServerConfig {
    fn default() -> Self {
        Self {
            host: "0.0.0.0".to_string(),
            port: 50051,
            listen_backlog: 4096,
            initial_connection_window_size: None,
            initial_stream_window_size: None,
            graceful_shutdown_timeout: Duration::from_secs(30),
            tls_cert_path: None,
            tls_key_path: None,
        }
    }
}

/// Build Tonic [`Routes`] containing `grpc.health.v1.Health`, `openengine.v1.Inference`,
/// and `openengine.v1.Control`.
///
/// The returned `Routes` can be served standalone via [`GrpcServer`] or merged directly into
/// an Axum HTTP router via [`merge_grpc_into_http_router`] so HTTP/1.1, HTTP/2 REST, and
/// OpenEngine v1 gRPC share a single listener.
pub fn build_grpc_routes(
    state: FrontendState,
    advertised_addr: Option<(String, u16)>,
) -> (Routes, tonic_health::server::HealthReporter) {
    let (health_reporter, health_service) = tonic_health::server::health_reporter();

    let mut oe = OpenEngineService::new(state);
    if let Some((host, port)) = advertised_addr {
        oe = oe.with_advertised_addr(host, port);
    }

    let mut builder = Routes::builder();
    builder.add_service(health_service);
    builder.add_service(oe.clone().into_inference_server());
    builder.add_service(oe.into_control_server());

    (builder.routes(), health_reporter)
}

/// Merge OpenEngine v1 and `grpc.health.v1.Health` directly onto an Axum [`Router`]
/// so a single HTTP/1.1 + HTTP/2 port serves both REST and gRPC cleanly.
pub fn merge_grpc_into_http_router(
    http_router: Router,
    state: FrontendState,
    advertised_addr: Option<(String, u16)>,
) -> (Router, tonic_health::server::HealthReporter) {
    let (routes, reporter) = build_grpc_routes(state, advertised_addr);
    let grpc_axum = routes.into_axum_router();
    (http_router.merge(grpc_axum), reporter)
}

/// Spawn a task marking standard gRPC health services `SERVING` and flipping them to
/// `NOT_SERVING` as soon as `shutdown` fires (two-phase drain).
pub fn spawn_health_status_watcher(
    reporter: tonic_health::server::HealthReporter,
    shutdown: CancellationToken,
) {
    tokio::spawn(async move {
        reporter
            .set_service_status("", ServingStatus::Serving)
            .await;
        reporter
            .set_service_status("openengine.v1.Inference", ServingStatus::Serving)
            .await;
        reporter
            .set_service_status("openengine.v1.Control", ServingStatus::Serving)
            .await;

        shutdown.cancelled().await;
        reporter
            .set_service_status("", ServingStatus::NotServing)
            .await;
        reporter
            .set_service_status("openengine.v1.Inference", ServingStatus::NotServing)
            .await;
        reporter
            .set_service_status("openengine.v1.Control", ServingStatus::NotServing)
            .await;
    });
}

/// Bound standalone Tonic gRPC server serving OpenEngine v1 and `grpc.health.v1.Health`.
pub struct GrpcServer {
    state: FrontendState,
    config: GrpcServerConfig,
    listener: TcpListener,
    tls: Option<ServerTlsConfig>,
}

impl GrpcServer {
    pub fn prepare(
        state: FrontendState,
        config: GrpcServerConfig,
        listener: Option<TcpListener>,
    ) -> Result<Self> {
        let tls = match (&config.tls_cert_path, &config.tls_key_path) {
            (Some(cert), Some(key)) => {
                let cert_pem = std::fs::read(cert)
                    .with_context(|| format!("failed to read gRPC TLS cert: {}", cert.display()))?;
                let key_pem = std::fs::read(key)
                    .with_context(|| format!("failed to read gRPC TLS key: {}", key.display()))?;
                Some(ServerTlsConfig::new().identity(Identity::from_pem(cert_pem, key_pem)))
            }
            (None, None) => None,
            _ => anyhow::bail!("both tls_cert_path and tls_key_path must be set to enable TLS"),
        };

        let listener = match listener {
            Some(l) => l,
            None => {
                let addr = listen_socket_addr(&config.host, config.port)?;
                bind_listener(addr, config.listen_backlog).with_context(|| {
                    format!(
                        "failed to bind gRPC server on {}:{}",
                        config.host, config.port
                    )
                })?
            }
        };

        tracing::info!(
            address = %listener.local_addr()?,
            tls = tls.is_some(),
            "OpenEngine gRPC server bound"
        );

        Ok(Self {
            state,
            config,
            listener,
            tls,
        })
    }

    pub fn local_addr(&self) -> std::io::Result<SocketAddr> {
        self.listener.local_addr()
    }

    /// Serve until `cancel` fires, flipping gRPC health to `NOT_SERVING` and draining inflight RPCs.
    pub async fn serve(self, cancel: CancellationToken) -> Result<()> {
        let local_addr = self.listener.local_addr()?;
        let advertised_host = if matches!(self.config.host.as_str(), "0.0.0.0" | "::") {
            "127.0.0.1".to_string()
        } else {
            self.config.host.clone()
        };
        let (routes, health_reporter) = build_grpc_routes(
            self.state.clone(),
            Some((advertised_host, local_addr.port())),
        );
        spawn_health_status_watcher(health_reporter, cancel.child_token());

        let mut builder = Server::builder().tcp_nodelay(true);
        if let Some(win) = self.config.initial_connection_window_size {
            builder = builder.initial_connection_window_size(win);
        }
        if let Some(win) = self.config.initial_stream_window_size {
            builder = builder.initial_stream_window_size(win);
        }
        if let Some(tls) = self.tls {
            builder = builder.tls_config(tls)?;
        }

        let observer = self.state.observer.clone();
        let drain_timeout = self.config.graceful_shutdown_timeout;
        let shutdown_fut = async move {
            cancel.cancelled().await;
            observer.start_draining();
            tracing::info!("gRPC server shutdown requested; draining inflight RPCs");
            if !observer.wait_inflight_zero_or_timeout(drain_timeout).await {
                tracing::warn!(
                    inflight_requests = observer.inflight_count(),
                    "gRPC drain timeout elapsed with inflight requests remaining"
                );
            }
        };

        let incoming = TcpListenerStream::new(self.listener);
        builder
            .add_routes(routes)
            .serve_with_incoming_shutdown(incoming, shutdown_fut)
            .await
            .context("gRPC server exited with error")?;

        Ok(())
    }
}
