# dynamo-demo-server

A runnable production HTTP/1.1 + HTTP/2 and OpenEngine v1 gRPC server powered by [`dynamo-server`](../../server/) and backed by [`EchoEngine`](../../server/src/echo.rs).

Swap `EchoEngine` for your own [`InferenceEngine`](../../server/src/engine.rs) implementation — or call [`EngineServerHandle::spawn`](../../server/src/runner.rs) to bridge a synchronous GPU scheduler loop (e.g., `resin-core` + `cutile`) in ~25 lines of Rust.

## Build

```bash
cargo build -p dynamo-demo-server --release
```

## Run

```bash
# HTTP on :3000 + OpenEngine v1 gRPC (+ grpc.health.v1) on :50051
cargo run -p dynamo-demo-server --release -- --model Qwen/Qwen3-0.6B --parser-family qwen3

# Single-port mode: HTTP/1.1, HTTP/2 REST, and OpenEngine v1 gRPC on :3000
cargo run -p dynamo-demo-server --release -- --single-port --http-port 3000

# Local tokenizer + chat template
cargo run -p dynamo-demo-server --release -- \
  --tokenizer /path/to/tokenizer.json \
  --chat-template-config /path/to/tokenizer_config.json \
  --parser-family qwen3
```

## Endpoints

### HTTP (`/v1/*`, `/health`, `/ready`, `/metrics`)

- `POST /v1/chat/completions` — OpenAI Chat Completions (streaming SSE + unary, `dynamo-renderer` templates, `dynamo-parsers-v2` unified reasoning & tool calling, `stream_options.include_usage`)
- `POST /v1/completions` — OpenAI Completions (streaming SSE + unary, string or token-ID prompts)
- `POST /v1/responses` — OpenAI Responses API (streaming SSE + unary)
- `POST /v1/messages` — Anthropic Messages API (streaming SSE + unary, thinking/text/tool_use blocks)
- `GET /v1/models` — served model catalog
- `POST /v1/tokenize`, `POST /v1/detokenize`, `POST /v1/render`, `POST /v1/tool-parse`, `POST /v1/reasoning-parse`
- `GET /health` (liveness), `GET /ready` (two-phase drain readiness), `GET /metrics` (Prometheus text exposition)

### OpenEngine v1 gRPC (Tonic 0.14 + `grpc.health.v1.Health`)

- **`openengine.v1.Inference`**: `Generate` (shared core inference path with HTTP)
- **`openengine.v1.Control`**: `GetServerInfo`, `GetModelInfo`, `GetLoad`, `Health` (with optional inference probe), `Abort`, `Shutdown` (instance-ID fenced & idempotent), `GetKvEventSources`, `SubscribeKvEvents` (frontend KV ledger with exact-cut parent-first snapshots and bounded cursor replay)

## Smoke Test

```bash
examples/dynamo-demo-server/scripts/smoke.sh http://127.0.0.1:3000
```
