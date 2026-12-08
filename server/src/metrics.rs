// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Lightweight Prometheus metrics for HTTP and OpenEngine gRPC endpoints.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use parking_lot::RwLock;

use crate::engine::EngineLoad;

const LATENCY_BUCKETS: &[f64] = &[
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0,
];

#[derive(Default)]
struct Histogram {
    counts: Vec<AtomicU64>,
    inf: AtomicU64,
    sum_micros: AtomicU64,
}

impl Histogram {
    fn new() -> Self {
        Self {
            counts: LATENCY_BUCKETS.iter().map(|_| AtomicU64::new(0)).collect(),
            inf: AtomicU64::new(0),
            sum_micros: AtomicU64::new(0),
        }
    }

    fn observe(&self, d: Duration) {
        let secs = d.as_secs_f64();
        let micros = d.as_micros().min(u64::MAX as u128) as u64;
        self.sum_micros.fetch_add(micros, Ordering::Relaxed);
        self.inf.fetch_add(1, Ordering::Relaxed);
        for (idx, bound) in LATENCY_BUCKETS.iter().enumerate() {
            if secs <= *bound {
                self.counts[idx].fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn render(&self, name: &str, help: &str, out: &mut String) {
        let _ = writeln!(out, "# HELP {name} {help}");
        let _ = writeln!(out, "# TYPE {name} histogram");
        for (idx, bound) in LATENCY_BUCKETS.iter().enumerate() {
            let count = self.counts[idx].load(Ordering::Relaxed);
            let _ = writeln!(out, "{name}_bucket{{le=\"{bound}\"}} {count}");
        }
        let inf = self.inf.load(Ordering::Relaxed);
        let sum = self.sum_micros.load(Ordering::Relaxed) as f64 / 1_000_000.0;
        let _ = writeln!(out, "{name}_bucket{{le=\"+Inf\"}} {inf}");
        let _ = writeln!(out, "{name}_sum {sum:.6}");
        let _ = writeln!(out, "{name}_count {inf}");
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct RequestKey {
    endpoint: &'static str,
    status: &'static str,
}

/// Shared server-wide Prometheus metrics.
pub struct ServerMetrics {
    inflight: AtomicU64,
    disconnects: AtomicU64,
    prompt_tokens_total: AtomicU64,
    completion_tokens_total: AtomicU64,
    requests: RwLock<BTreeMap<RequestKey, u64>>,
    request_duration: Histogram,
    ttft: Histogram,
    itl: Histogram,
}

impl Default for ServerMetrics {
    fn default() -> Self {
        Self::new()
    }
}

impl ServerMetrics {
    pub fn new() -> Self {
        Self {
            inflight: AtomicU64::new(0),
            disconnects: AtomicU64::new(0),
            prompt_tokens_total: AtomicU64::new(0),
            completion_tokens_total: AtomicU64::new(0),
            requests: RwLock::new(BTreeMap::new()),
            request_duration: Histogram::new(),
            ttft: Histogram::new(),
            itl: Histogram::new(),
        }
    }

    pub fn inc_inflight(&self) {
        self.inflight.fetch_add(1, Ordering::Relaxed);
    }

    pub fn dec_inflight(&self) {
        self.inflight.fetch_sub(1, Ordering::Relaxed);
    }

    pub fn inflight(&self) -> u64 {
        self.inflight.load(Ordering::Relaxed)
    }

    pub fn record_request(&self, endpoint: &'static str, status: &'static str, duration: Duration) {
        *self
            .requests
            .write()
            .entry(RequestKey { endpoint, status })
            .or_insert(0) += 1;
        self.request_duration.observe(duration);
    }

    pub fn record_disconnect(&self) {
        self.disconnects.fetch_add(1, Ordering::Relaxed);
    }

    pub fn disconnect_count(&self) -> u64 {
        self.disconnects.load(Ordering::Relaxed)
    }

    pub fn observe_ttft(&self, duration: Duration) {
        self.ttft.observe(duration);
    }

    pub fn observe_itl(&self, duration: Duration) {
        self.itl.observe(duration);
    }

    pub fn add_tokens(&self, prompt: u32, completion: u32) {
        self.prompt_tokens_total
            .fetch_add(u64::from(prompt), Ordering::Relaxed);
        self.completion_tokens_total
            .fetch_add(u64::from(completion), Ordering::Relaxed);
    }

    /// Render all metrics in Prometheus text exposition format (0.0.4).
    pub fn render_prometheus(&self, engine_load: Option<&EngineLoad>) -> String {
        let mut out = String::with_capacity(2048);

        let _ = writeln!(
            out,
            "# HELP dynamo_frontend_inflight_requests Currently inflight inference requests"
        );
        let _ = writeln!(out, "# TYPE dynamo_frontend_inflight_requests gauge");
        let _ = writeln!(
            out,
            "dynamo_frontend_inflight_requests {}",
            self.inflight.load(Ordering::Relaxed)
        );

        let _ = writeln!(
            out,
            "# HELP dynamo_frontend_disconnected_clients_total Total client disconnects during generation"
        );
        let _ = writeln!(
            out,
            "# TYPE dynamo_frontend_disconnected_clients_total counter"
        );
        let _ = writeln!(
            out,
            "dynamo_frontend_disconnected_clients_total {}",
            self.disconnects.load(Ordering::Relaxed)
        );

        let _ = writeln!(
            out,
            "# HELP dynamo_frontend_prompt_tokens_total Total prompt tokens processed"
        );
        let _ = writeln!(out, "# TYPE dynamo_frontend_prompt_tokens_total counter");
        let _ = writeln!(
            out,
            "dynamo_frontend_prompt_tokens_total {}",
            self.prompt_tokens_total.load(Ordering::Relaxed)
        );

        let _ = writeln!(
            out,
            "# HELP dynamo_frontend_completion_tokens_total Total completion tokens generated"
        );
        let _ = writeln!(
            out,
            "# TYPE dynamo_frontend_completion_tokens_total counter"
        );
        let _ = writeln!(
            out,
            "dynamo_frontend_completion_tokens_total {}",
            self.completion_tokens_total.load(Ordering::Relaxed)
        );

        let _ = writeln!(
            out,
            "# HELP dynamo_frontend_requests_total Total inference requests by endpoint and status"
        );
        let _ = writeln!(out, "# TYPE dynamo_frontend_requests_total counter");
        for (key, count) in self.requests.read().iter() {
            let _ = writeln!(
                out,
                "dynamo_frontend_requests_total{{endpoint=\"{}\",status=\"{}\"}} {count}",
                key.endpoint, key.status
            );
        }

        self.request_duration.render(
            "dynamo_frontend_request_duration_seconds",
            "End-to-end request duration in seconds",
            &mut out,
        );
        self.ttft.render(
            "dynamo_frontend_time_to_first_token_seconds",
            "Time to first generated token in seconds",
            &mut out,
        );
        self.itl.render(
            "dynamo_frontend_inter_token_latency_seconds",
            "Inter-token latency in seconds",
            &mut out,
        );

        if let Some(load) = engine_load {
            let _ = writeln!(
                out,
                "# HELP dynamo_engine_running_requests Engine running requests"
            );
            let _ = writeln!(out, "# TYPE dynamo_engine_running_requests gauge");
            let _ = writeln!(
                out,
                "dynamo_engine_running_requests {}",
                load.running_requests
            );

            let _ = writeln!(
                out,
                "# HELP dynamo_engine_queued_requests Engine queued requests"
            );
            let _ = writeln!(out, "# TYPE dynamo_engine_queued_requests gauge");
            let _ = writeln!(
                out,
                "dynamo_engine_queued_requests {}",
                load.queued_requests
            );

            if let Some(used) = load.used_kv_blocks {
                let _ = writeln!(
                    out,
                    "# HELP dynamo_engine_kv_blocks_used Engine used KV cache blocks"
                );
                let _ = writeln!(out, "# TYPE dynamo_engine_kv_blocks_used gauge");
                let _ = writeln!(out, "dynamo_engine_kv_blocks_used {used}");
            }
            if let Some(total) = load.total_kv_blocks {
                let _ = writeln!(
                    out,
                    "# HELP dynamo_engine_kv_blocks_total Engine total KV cache blocks"
                );
                let _ = writeln!(out, "# TYPE dynamo_engine_kv_blocks_total gauge");
                let _ = writeln!(out, "dynamo_engine_kv_blocks_total {total}");
            }
        }

        out
    }
}

/// RAII guard tracking inflight requests and request latency/status in [`ServerMetrics`].
pub struct MetricsGuard {
    metrics: Arc<ServerMetrics>,
    endpoint: &'static str,
    started: std::time::Instant,
    status: &'static str,
}

impl MetricsGuard {
    pub fn start(metrics: Arc<ServerMetrics>, endpoint: &'static str) -> Self {
        metrics.inc_inflight();
        Self {
            metrics,
            endpoint,
            started: std::time::Instant::now(),
            status: "cancelled",
        }
    }

    pub fn mark_ok(&mut self) {
        self.status = "ok";
    }

    pub fn mark_error(&mut self) {
        self.status = "error";
    }
}

impl Drop for MetricsGuard {
    fn drop(&mut self) {
        self.metrics.dec_inflight();
        self.metrics
            .record_request(self.endpoint, self.status, self.started.elapsed());
    }
}
