// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Production HTTP/1.1 + HTTP/2 accept loop with TLS, `TCP_NODELAY`, listen backlog,
//! connection write-idle timeouts, and two-phase graceful shutdown.
//!
//! Adapted from Dynamo's `dynamo-http-server`.

use std::fs::File;
use std::future::Future;
use std::io::BufReader;
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::pin::pin;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use axum::Router;
use hyper_util::rt::{TokioExecutor, TokioIo};
use hyper_util::server::conn::auto::Builder;
use hyper_util::service::TowerToHyperService;
use rustls::pki_types::CertificateDer;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::{TcpListener, TcpStream};
use tokio_rustls::TlsAcceptor;
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;

use crate::http::write_timeout::{ConnectionDeadline, ConnectionService, WriteTimeoutIo};
use crate::lifecycle::ServiceObserver;

const TLS_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
const DEFAULT_LISTEN_BACKLOG: u32 = 4096;
const DEFAULT_WRITE_IDLE_TIMEOUT: Duration = Duration::from_secs(120);

/// Configuration for [`HttpServer`].
#[derive(Debug, Clone)]
pub struct HttpServerConfig {
    pub host: String,
    pub port: u16,
    pub listen_backlog: u32,
    pub write_idle_timeout: Duration,
    pub graceful_shutdown_timeout: Duration,
    pub tls_cert_path: Option<PathBuf>,
    pub tls_key_path: Option<PathBuf>,
}

impl Default for HttpServerConfig {
    fn default() -> Self {
        Self {
            host: "0.0.0.0".to_string(),
            port: 8000,
            listen_backlog: DEFAULT_LISTEN_BACKLOG,
            write_idle_timeout: DEFAULT_WRITE_IDLE_TIMEOUT,
            graceful_shutdown_timeout: Duration::from_secs(30),
            tls_cert_path: None,
            tls_key_path: None,
        }
    }
}

/// Build a rustls [`TlsAcceptor`] supporting HTTP/2 and HTTP/1.1 from PEM cert & key files.
pub fn build_tls_acceptor(cert_path: &Path, key_path: &Path) -> Result<TlsAcceptor> {
    let cert_file = File::open(cert_path)
        .with_context(|| format!("failed to open TLS cert: {}", cert_path.display()))?;
    let certs: Vec<CertificateDer<'static>> = rustls_pemfile::certs(&mut BufReader::new(cert_file))
        .collect::<std::result::Result<_, _>>()
        .with_context(|| format!("failed to parse TLS certs: {}", cert_path.display()))?;
    if certs.is_empty() {
        anyhow::bail!("no certificates found in {}", cert_path.display());
    }

    let key_file = File::open(key_path)
        .with_context(|| format!("failed to open TLS key: {}", key_path.display()))?;
    let key = rustls_pemfile::private_key(&mut BufReader::new(key_file))
        .with_context(|| format!("failed to parse TLS private key: {}", key_path.display()))?
        .ok_or_else(|| anyhow::anyhow!("no private key found in {}", key_path.display()))?;

    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let mut server_config = rustls::ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .context("failed to select TLS protocol versions")?
        .with_no_client_auth()
        .with_single_cert(certs, key)
        .context("invalid TLS cert/key pair")?;
    server_config.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
    Ok(TlsAcceptor::from(Arc::new(server_config)))
}

/// Build a [`SocketAddr`] from an IP literal (brackets optional for IPv6).
pub fn listen_socket_addr(host: &str, port: u16) -> Result<SocketAddr> {
    let literal = host.trim();
    let literal = literal
        .strip_prefix('[')
        .and_then(|inner| inner.strip_suffix(']'))
        .unwrap_or(literal);
    let ip: IpAddr = literal
        .parse()
        .map_err(|e| anyhow::anyhow!("invalid listen address '{host}:{port}': {e}"))?;
    Ok(SocketAddr::new(ip, port))
}

/// Bind a TCP listener with `SO_REUSEADDR` and a production listen backlog (default 4096).
pub fn bind_listener(addr: SocketAddr, backlog: u32) -> std::io::Result<TcpListener> {
    let socket = if addr.is_ipv4() {
        tokio::net::TcpSocket::new_v4()?
    } else {
        tokio::net::TcpSocket::new_v6()?
    };
    socket.set_reuseaddr(true)?;
    socket.bind(addr)?;
    socket.listen(backlog.clamp(1, i32::MAX as u32))
}

/// Bound production HTTP(S) server ready to serve.
pub struct HttpServer {
    router: Router,
    listener: TcpListener,
    tls: Option<TlsAcceptor>,
    write_idle_timeout: Duration,
    graceful_shutdown_timeout: Duration,
    protocol: &'static str,
}

impl HttpServer {
    pub fn prepare(
        router: Router,
        config: HttpServerConfig,
        listener: Option<TcpListener>,
    ) -> Result<Self> {
        let tls = match (&config.tls_cert_path, &config.tls_key_path) {
            (Some(cert), Some(key)) => Some(build_tls_acceptor(cert, key)?),
            (None, None) => None,
            _ => anyhow::bail!("both tls_cert_path and tls_key_path must be set to enable TLS"),
        };
        let protocol = if tls.is_some() { "HTTPS" } else { "HTTP" };
        let listener = match listener {
            Some(l) => l,
            None => {
                let addr = listen_socket_addr(&config.host, config.port)?;
                bind_listener(addr, config.listen_backlog).with_context(|| {
                    format!(
                        "failed to bind {protocol} server on {}:{}",
                        config.host, config.port
                    )
                })?
            }
        };
        tracing::info!(
            protocol,
            address = %listener.local_addr()?,
            "{protocol} server bound"
        );
        Ok(Self {
            router,
            listener,
            tls,
            write_idle_timeout: config.write_idle_timeout,
            graceful_shutdown_timeout: config.graceful_shutdown_timeout,
            protocol,
        })
    }

    pub fn local_addr(&self) -> std::io::Result<SocketAddr> {
        self.listener.local_addr()
    }

    /// Serve until `cancel` fires, draining inflight requests via `observer` before closing.
    pub async fn serve(
        self,
        observer: Arc<ServiceObserver>,
        cancel: CancellationToken,
    ) -> Result<()> {
        let protocol = self.protocol;
        let timeout = self.graceful_shutdown_timeout;
        let shutdown = async {
            cancel.cancelled().await;
            observer.start_draining();
            tracing::info!("{protocol} server shutdown requested; draining inflight requests");
            let drain_started = tokio::time::Instant::now();
            if !observer.wait_inflight_zero_or_timeout(timeout).await {
                tracing::warn!(
                    inflight_requests = observer.inflight_count(),
                    "{protocol} drain timeout elapsed with inflight requests remaining"
                );
            }
            timeout.saturating_sub(drain_started.elapsed())
        };
        serve_loop(
            self.listener,
            self.tls,
            self.router,
            self.write_idle_timeout,
            shutdown,
        )
        .await;
        observer.start_stopping();
        Ok(())
    }
}

/// Core accept loop supporting HTTP/1.1 + HTTP/2, `TCP_NODELAY`, `WriteTimeoutIo`, and bounded drain.
pub async fn serve_loop(
    listener: TcpListener,
    tls: Option<TlsAcceptor>,
    router: Router,
    write_idle_timeout: Duration,
    shutdown: impl Future<Output = Duration>,
) {
    let router = router.with_state(());
    let graceful = CancellationToken::new();
    let hard = CancellationToken::new();
    let _close_connections = hard.clone().drop_guard();
    let connections = TaskTracker::new();

    let mut shutdown = pin!(shutdown);
    let grace_period = loop {
        let stream = tokio::select! {
            biased;
            grace_period = &mut shutdown => break grace_period,
            stream = accept(&listener) => stream,
        };
        let connection = serve_connection(
            stream,
            tls.clone(),
            router.clone(),
            write_idle_timeout,
            graceful.child_token(),
        );
        connections.spawn(hard.child_token().run_until_cancelled_owned(connection));
    };

    drop(listener);
    graceful.cancel();
    connections.close();
    let _ = tokio::time::timeout(grace_period, connections.wait()).await;
}

async fn accept(listener: &TcpListener) -> TcpStream {
    loop {
        match listener.accept().await {
            Ok((stream, _)) => {
                if let Err(error) = stream.set_nodelay(true) {
                    tracing::debug!(%error, "failed to set TCP_NODELAY");
                }
                return stream;
            }
            Err(error) => {
                tracing::debug!(%error, "failed to accept HTTP connection");
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        }
    }
}

async fn serve_connection(
    stream: TcpStream,
    tls: Option<TlsAcceptor>,
    router: Router,
    write_idle_timeout: Duration,
    graceful: CancellationToken,
) {
    let Some(tls) = tls else {
        return serve_io(stream, router, write_idle_timeout, graceful).await;
    };
    match tokio::time::timeout(TLS_HANDSHAKE_TIMEOUT, tls.accept(stream)).await {
        Ok(Ok(stream)) => serve_io(stream, router, write_idle_timeout, graceful).await,
        Ok(Err(error)) => tracing::debug!(%error, "TLS handshake failed"),
        Err(_) => tracing::debug!("TLS handshake timed out"),
    }
}

async fn serve_io<I>(
    io: I,
    router: Router,
    write_idle_timeout: Duration,
    graceful: CancellationToken,
) where
    I: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    let deadline = ConnectionDeadline::default();
    let io = TokioIo::new(WriteTimeoutIo::new(
        io,
        write_idle_timeout,
        deadline.clone(),
    ));
    let service = TowerToHyperService::new(ConnectionService::new(router, deadline));
    let builder = Builder::new(TokioExecutor::new());
    let mut connection = pin!(builder.serve_connection_with_upgrades(io, service));
    if graceful
        .run_until_cancelled(connection.as_mut())
        .await
        .is_none()
    {
        connection.as_mut().graceful_shutdown();
        let _ = connection.await;
    }
}
