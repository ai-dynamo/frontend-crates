<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# OpenPI wire conformance

A differential corpus for `dynamo_protocols::experimental::openpi`, the Rust decoder for the OpenPI robot-policy WebSocket protocol that vLLM-Omni serves at `WS /v1/realtime/robot/openpi`. The goal is that the Rust decoder and vLLM-Omni make the same decision about every request frame.

This corpus is separate from the Unified parser corpus. Its cases are binary MessagePack frames, not model text, and its observations are a verdict and four resolved request fields, not an event stream, so it uses a separate corpus and report from Unified.

## Files

| File | Role |
|---|---|
| `inputs.jsonl` | Authored request frames, one per line: `id`, and `frame` (hex) or `frame_spec` for frames too large to store. Inputs only; no expectations. Written by `../utils/src/openpi_cases.py`. |
| `vllm_omni.jsonl` | The recorded peer observation. Line 1 is the provenance header: producer name and version, the NumPy, msgspec, Python and Unicode versions that shape its behavior, and the SHA-256 of the `inputs.jsonl` it was recorded for. Each following line is one case. Written by `../utils/src/capture_openpi_vllm_omni.py`. |
| `server-frames.jsonl` | Frames a running vLLM-Omni server sent: the handshake, an action reply, the reset reply, and both error replies. Written by the capture script's `--live` mode. |
| `known-differences.yaml` | Every case where the Rust decoder deliberately differs, each with its class and the exact Rust outcome. |

## What an observation records

Each frame is handed to vLLM-Omni's own `RobotRealtimeConnection.handle_connection` and `ServingRealtimeRobotOpenPI`, on a fake socket and a fake engine. Nothing below the serving layer runs.

- `verdict`: `ignored` (no reply), `invalid_payload` or `internal_error` (the two error replies), `reset`, or `infer` (the serving layer handed a request to the engine).
- For `infer`: `session_id` on a fresh connection, `session_id_after_prev` on a connection whose current session is `prev`, `seed` (decimal, or `null` when the request set none), `n`, and `num_inference_steps` (`null` when the request set none).
- `frame_fnv1a64`: a hash of the exact frame, so an observation cannot be replayed against a different input.
- `live`, when captured with `--live`: the reply class of a running server for the same frame. It is informational.

## Decode level and policy level

The comparison covers what vLLM-Omni decides before the engine is called: `connection.py`, and the request building in `serving.py` that does not depend on the deployed model. That is the level the Rust decoder reproduces.

What the deployed policy then does with an accepted request is out of scope and is not compared. The `policy/` cases show the boundary: the serving layer accepts all of them, and the Cosmos3 Nano DROID policy on the live reference answered some with actions and some (`n = 2`, a missing prompt, missing images) with `Internal inference error`. Those replies are in the `live` field only. One rule of that kind lives in the serving layer itself, the rejection of `n > 1` for single-stage deployments; the capture script lets it through and records `n`, so the corpus does not encode it.

## Replay

```bash
cargo test --locked -p dynamo-conformance-fixtures-v2 --test openpi_reference
```

`tests/openpi_reference.rs` runs every frame through `RequestEnvelope::decode` and fails on any difference from the recorded observation that is not listed in `known-differences.yaml`. The list is exact in both directions: an unlisted difference fails, and a listed case that agrees fails as stale. The same test checks that `RequestEnvelope::peek` gives the same answer as the full decode on every frame, except where the frame fails only on a NumPy marker or nesting budget inside a value that `peek` steps over. The workspace test run in `tools/rust.sh` includes it; it needs no Python.

## Optional HTML report

From the repository root, run:

```bash
python3 conformance/utils/src/openpi_report.py
```

Open `conformance/CONFORMANCE_OpenPI.html`. The standalone page shows each request case, both observed results, the reason for any known difference, and the live server result where available. The same Rust replay classifies the rows and returns a failing exit status for unexpected differences. Use `--output` to choose a different destination.

In GitHub Actions, run **OpenPI conformance report** manually and download the `openpi-conformance` artifact. The regular CI replay and GitHub Pages publication do not generate this report.

## Recapture

Run the capture script with the interpreter of an environment that has the vLLM-Omni release to record. It needs no GPU.

```bash
/path/to/venv/bin/python conformance/utils/src/capture_openpi_vllm_omni.py
git diff --stat conformance/fixtures-openpi/vllm_omni.jsonl
cargo test --locked -p dynamo-conformance-fixtures-v2 --test openpi_reference
```

The diff of `vllm_omni.jsonl` is the behavior change between releases. Change the Rust decoder to follow it, or record a justified entry in `known-differences.yaml`.

Add `--live ws://HOST:PORT/v1/realtime/robot/openpi` to also replay against a running server and rewrite `server-frames.jsonl`. Only frames the serving layer rejects, plus the `policy/` cases, are sent: an accepted frame would run the policy on arbitrary input.

To add or change cases, edit `conformance/utils/src/openpi_cases.py`, run it, and recapture. `openpi_cases.py --check` fails when `inputs.jsonl` is stale.

## Limits that belong to the interpreter

Two of the reference's limits are not in its code. They come from the Python interpreter and depend on the depth of the call stack the request arrives on:

| Limit | Code driven directly (the capture) | Running server | Rust constant |
|---|---|---|---|
| Arrays nested inside a value of the request map, followed by the NumPy-marker pass | 975 accepted, 990 rejected | 968 accepted, 969 rejected | `UNPACK_FRAME_BUDGET = 970` Python frames |
| Arrays nested inside a key of the request map, decoded by msgspec | 9993 accepted, 9994 rejected | 9993 accepted, 9994 rejected | `MAX_NESTING = 9994` containers |

The first differs between a capture and a running server. The Rust decoder uses the running server's value; the cases that sit between the two are listed under `interpreter_limit`, and for those the test compares against the recorded `live` reply.

A running server also sits behind a WebSocket transport with its own message limit. uvicorn's default is 16 MiB, below vLLM-Omni's own 64 MiB check, and it closes the socket with code 1009 instead of replying. The Rust decoder models vLLM-Omni's limit; the transport's is the deployment's.
