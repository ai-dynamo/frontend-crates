// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `dynamo-demo-server` — runnable production HTTP + OpenEngine v1 gRPC server
//! wired to [`dynamo_server::EchoEngine`].
//!
//! Swap [`EchoEngine`] for your own [`dynamo_server::InferenceEngine`] implementation
//! (or [`dynamo_server::EngineServerHandle::spawn`] for a synchronous GPU scheduler loop).

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use clap::Parser;
use dynamo_server::pipeline::{
    fetch_hf_assets, load_formatter_from_file, load_tokenizer_from_file,
};
use dynamo_server::{EchoEngine, EngineCapacity, EngineInfo, FrontendServer, ServerConfig};

#[derive(Parser, Debug)]
#[command(version, about)]
struct Cli {
    /// HuggingFace repo id to fetch tokenizer.json + tokenizer_config.json from
    /// (e.g. "Qwen/Qwen3-0.6B"). Mutually exclusive with --tokenizer.
    #[arg(long, env = "MODEL")]
    model: Option<String>,

    /// HF revision (branch/tag/sha). Defaults to "main".
    #[arg(long, env = "MODEL_REVISION", default_value = "main")]
    revision: String,

    /// Public served model name advertised via /v1/models and OpenEngine.
    #[arg(long, env = "SERVED_MODEL_NAME")]
    served_model_name: Option<String>,

    /// Path to a local tokenizer.json (or .model / .tiktoken). Mutually exclusive with --model.
    #[arg(long, env = "TOKENIZER_PATH")]
    tokenizer: Option<PathBuf>,

    /// Path to a local tokenizer_config.json carrying a `chat_template`.
    #[arg(long, env = "CHAT_TEMPLATE_CONFIG")]
    chat_template_config: Option<PathBuf>,

    /// Optional dynamo-parsers-v2 unified parser family (e.g. "qwen3", "hermes", "deepseek_v4").
    #[arg(long, env = "PARSER_FAMILY")]
    parser_family: Option<String>,

    /// Maximum context length advertised to Dynamo / OpenEngine.
    #[arg(long, env = "CONTEXT_LENGTH", default_value_t = 8192)]
    context_length: u32,

    /// Host to bind.
    #[arg(long, env = "HOST", default_value = "0.0.0.0")]
    host: String,

    /// HTTP port to listen on.
    #[arg(long, env = "HTTP_PORT", default_value_t = 3000)]
    http_port: u16,

    /// OpenEngine v1 gRPC port (ignored with --single-port or --no-grpc).
    #[arg(long, env = "GRPC_PORT", default_value_t = 50051)]
    grpc_port: u16,

    /// Serve HTTP/1.1, HTTP/2 REST, and OpenEngine v1 gRPC on --http-port alone.
    #[arg(long, env = "SINGLE_PORT", default_value_t = false)]
    single_port: bool,

    /// Disable HTTP server.
    #[arg(long, default_value_t = false)]
    no_http: bool,

    /// Disable OpenEngine v1 gRPC server.
    #[arg(long, default_value_t = false)]
    no_grpc: bool,

    /// Optional TLS certificate PEM path (applied to both HTTP and gRPC).
    #[arg(long, env = "TLS_CERT_PATH")]
    tls_cert: Option<PathBuf>,

    /// Optional TLS private key PEM path.
    #[arg(long, env = "TLS_KEY_PATH")]
    tls_key: Option<PathBuf>,

    /// Graceful drain timeout in seconds on SIGINT/SIGTERM/Control.Shutdown.
    #[arg(long, env = "GRACEFUL_SHUTDOWN_SECS", default_value_t = 30)]
    graceful_shutdown_secs: u64,

    /// Per-token synthetic delay (ms) for the echo backend (0 for max speed).
    #[arg(long, env = "ECHO_TOKEN_DELAY_MS", default_value_t = 5)]
    echo_delay_ms: u64,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();

    let cli = Cli::parse();
    if cli.model.is_some() && cli.tokenizer.is_some() {
        anyhow::bail!("--model and --tokenizer are mutually exclusive");
    }

    let (hf_tok, hf_cfg) = match &cli.model {
        Some(repo) => {
            let (t, c) = fetch_hf_assets(repo, &cli.revision).await?;
            (Some(t), c)
        }
        None => (None, None),
    };
    let tokenizer_path = cli.tokenizer.as_ref().or(hf_tok.as_ref());
    let chat_cfg_path = cli.chat_template_config.as_ref().or(hf_cfg.as_ref());

    let tokenizer = match tokenizer_path {
        Some(p) => Some(load_tokenizer_from_file(p)?),
        None => None,
    };
    let formatter = chat_cfg_path.and_then(|p| load_formatter_from_file(p));

    let model_id = cli.model.clone().unwrap_or_else(|| "echo".to_string());
    let mut info = EngineInfo::new("dynamo-echo", model_id, cli.context_length);
    if let Some(served) = cli.served_model_name {
        info.served_model_name = served;
    }
    info.capacity = EngineCapacity {
        kv_block_size: Some(16),
        total_kv_blocks: Some(1024),
        max_running_requests: Some(256),
        max_batched_tokens: Some(8192),
        max_loras: None,
    };
    info.tool_call_parser = cli.parser_family.clone();
    info.reasoning_parser = cli.parser_family.clone();
    info.unified_parser_family = cli.parser_family.clone();

    let mut engine =
        EchoEngine::new(info).with_token_delay(Duration::from_millis(cli.echo_delay_ms));
    if let Some(tk) = tokenizer.clone() {
        engine = engine.with_tokenizer(tk);
    }

    let config = ServerConfig {
        host: cli.host,
        http_port: (!cli.no_http).then_some(cli.http_port),
        grpc_port: (!cli.single_port && !cli.no_grpc).then_some(cli.grpc_port),
        multiplex_grpc_on_http: cli.single_port && !cli.no_grpc,
        graceful_shutdown_timeout: Duration::from_secs(cli.graceful_shutdown_secs),
        tls_cert_path: cli.tls_cert,
        tls_key_path: cli.tls_key,
        parser_family: cli.parser_family,
        ..Default::default()
    };

    let mut builder = FrontendServer::builder(Arc::new(engine)).config(config);
    if let Some(tk) = tokenizer {
        builder = builder.tokenizer(tk);
    }
    if let Some(f) = formatter {
        builder = builder.formatter(f);
    }

    builder.serve().await
}
