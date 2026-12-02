<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# OpenPI wire fixtures

Frames for `dynamo_protocols::experimental::openpi`, read by `protocols/tests/openpi.rs`.

Every `*.msgpack` file is one binary WebSocket frame exchanged with a vLLM-Omni server running `nvidia/Cosmos3-Nano-Policy-DROID` at `WS /v1/realtime/robot/openpi`. Requests were encoded by a standalone Python client (`msgspec` with the openpi-client NumPy markers, or the legacy vLLM markers where the name says `legacy`); replies are the server's bytes, unmodified. Request images are 8x8 instead of the policy's 540x640 to keep the files small; the server accepted them.

| File | Frame |
|---|---|
| `handshake.msgpack` | First server frame: the policy server config. |
| `infer_openpi.request.msgpack`, `.reply.msgpack` | Inference with openpi-client markers, `session_id`, `seed` and `sampling_params.num_inference_steps`; reply is a `float32` `(32, 8)` array. |
| `infer_legacy.request.msgpack`, `.reply.msgpack` | The same observation with legacy markers. |
| `infer_no_endpoint.request.msgpack` | No `endpoint`, `session_id` or `seed` key. The server answered with actions. |
| `infer_unknown_endpoint.request.msgpack` | `endpoint: "something-else"`. The server answered with actions. |
| `infer_openpi_scalar_seed.request.msgpack`, `infer_legacy_scalar_seed.request.msgpack` | `seed` sent as a NumPy `int64` scalar marker. The server's replies were byte-identical to the reply for the plain integer seed. |
| `reset.request.msgpack`, `.reply.msgpack` | Reset. |
| `error_invalid_payload.request.msgpack`, `.reply.msgpack` | A top-level array, and the `Invalid request payload` reply. |
| `error_internal.request.msgpack`, `.reply.msgpack` | A request with no observation, and the `Internal inference error` reply. |
| `error_num_samples.request.msgpack` | `sampling_params.n = 2`; the single-stage policy answered with the same `Internal inference error` reply. |

`policy_unavailable.text.json` is not a capture. It is the JSON text frame a server without a robot policy sends, written out from the literal in vLLM-Omni's `api_server.py` using the compact separators Starlette's `send_json` produces.
