#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Record what vLLM-Omni does with every OpenPI conformance input.

Reads the authored frames in ``conformance/fixtures-openpi/inputs.jsonl`` and
writes ``conformance/fixtures-openpi/vllm_omni.jsonl``: a provenance header
followed by one observation per case.

Each frame is handed to vLLM-Omni's own ``RobotRealtimeConnection`` and
``ServingRealtimeRobotOpenPI``, driven through a fake socket and a fake engine
that records the request the serving layer builds. Nothing below the serving
layer runs, so no model or GPU is needed. Run it with the interpreter of an
environment that has the vLLM-Omni release to capture:

    /path/to/venv/bin/python conformance/utils/src/capture_openpi_vllm_omni.py
    /path/to/venv/bin/python conformance/utils/src/capture_openpi_vllm_omni.py \\
        --live ws://HOST:PORT/v1/realtime/robot/openpi

One method of the serving object is replaced: ``_stage_sampling_params_list``,
which rejects ``sampling_params.n > 1`` when the deployment has a single stage.
That rule belongs to the deployed policy, so ``n`` is recorded and let through.

``--live`` additionally replays frames against a running server. It records the
server's reply class per case (informational, labelled ``live``) and writes the
server's frames to ``server-frames.jsonl``. Frames the serving layer accepts
would run the policy on arbitrary input, so of those only the ``policy/`` cases
are sent.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import hashlib
import json
import logging
import struct
import sys
import unicodedata
import warnings
from pathlib import Path
from typing import Any

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures-openpi"
STAGE_DEFAULT = "__stage_default__"
PRIMED_SESSION = "prev"


def frame_bytes(entry: dict[str, Any]) -> bytes:
    spec = entry.get("frame_spec")
    if spec is None:
        return bytes.fromhex(entry["frame"])
    if spec["kind"] == "zeros":
        return bytes(spec["len"])
    if spec["kind"] == "padded_map":
        # {"x": <bin32 of zeros>} padded to exactly `len` bytes.
        body = spec["len"] - 8
        return b"\x81\xa1x\xc6" + struct.pack(">I", body) + bytes(body)
    if spec["kind"] == "repeat":
        return bytes.fromhex(spec["prefix"]) + bytes.fromhex(spec["unit"]) * spec["count"] + bytes.fromhex(spec["suffix"])
    raise ValueError(spec)


def fnv1a64(data: bytes) -> str:
    """Binds an observation to the exact frame it was recorded for."""
    value = 0xCBF29CE484222325
    for byte in data:
        value = ((value ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{value:016x}"


def make_oracle():
    import numpy as np
    from vllm_omni.entrypoints.openpi.connection import RobotRealtimeConnection, _unpack
    from vllm_omni.entrypoints.openpi.serving import ServingRealtimeRobotOpenPI
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    class Output:
        multimodal_output = {"actions": np.zeros((1, 1), np.float32)}

    class Engine:
        model_config = {"policy_server_config": {"image_resolution": [2, 2]}}
        stage_configs: list = []

        def __init__(self) -> None:
            self.default_sampling_params_list = [OmniDiffusionSamplingParams()]
            self.calls: list[dict[str, Any]] = []

        async def generate(self, prompt, request_id, sampling_params_list):
            params = sampling_params_list[0]
            self.calls.append({
                "session_id": params.extra_args["session_id"],
                "seed": params.seed,
                "num_inference_steps": params.num_inference_steps,
            })
            yield Output()

    class Socket:
        def __init__(self, frames: list[bytes]) -> None:
            self.frames = list(frames)
            self.sent: list[bytes] = []

        async def accept(self) -> None:
            pass

        async def close(self) -> None:
            pass

        async def send_bytes(self, data: bytes) -> None:
            self.sent.append(data)

        async def receive(self) -> dict[str, Any]:
            if self.frames:
                return {"type": "websocket.receive", "bytes": self.frames.pop(0)}
            return {"type": "websocket.disconnect"}

    def run(frames: list[bytes]) -> tuple[list[Any], list[dict[str, Any]], list[int]]:
        engine = Engine()
        serving = ServingRealtimeRobotOpenPI(engine, "oracle")
        samples: list[int] = []

        def record_samples(params, num_samples=1):
            samples.append(num_samples)
            return [params]

        serving._stage_sampling_params_list = record_samples
        # Sentinels show whether the request, not a stage default, set each field.
        defaults = engine.default_sampling_params_list[0]
        defaults.seed = STAGE_DEFAULT
        defaults.num_inference_steps = STAGE_DEFAULT
        socket = Socket(frames)
        connection = RobotRealtimeConnection(socket, serving, idle_timeout=None)
        asyncio.run(connection.handle_connection())
        return [_unpack(frame) for frame in socket.sent[1:]], engine.calls, samples

    return run


def is_unicode_text(text: str) -> bool:
    """Whether a Python string is text that UTF-8, and so JSON, can carry.

    A NumPy string scalar can hold lone surrogates and code units above
    U+10FFFF, which make a ``str`` that is not. Such a string cannot even be
    iterated, so it is examined as UTF-32 code units.
    """
    try:
        units = text.encode("utf-32-le", "surrogatepass")
    except Exception:  # noqa: BLE001
        return False
    for (unit,) in struct.iter_unpack("<I", units):
        if unit > 0x10FFFF or 0xD800 <= unit <= 0xDFFF:
            return False
    return True


def describe_steps(value: Any) -> Any:
    """``num_inference_steps`` as the request set it; ``None`` when it did not."""
    if isinstance(value, str) and value == STAGE_DEFAULT:
        return None
    if value is None:
        return {"type": "nil"}
    if type(value) is bool:
        return {"type": "bool", "value": value}
    if type(value) is int:
        return {"type": "int", "value": str(value)}
    if type(value) is float:
        return {"type": "float", "bits": struct.pack(">d", value).hex()}
    if type(value) is str:
        return {"type": "str", "value": value}
    if type(value) is bytes:
        return {"type": "bin", "hex": value.hex()}
    return {"type": "other", "python": type(value).__name__}


def classify(reply: Any) -> str:
    if isinstance(reply, dict) and reply.get("type") == "error":
        return {"Invalid request payload": "invalid_payload", "Internal inference error": "internal_error"}[reply["message"]]
    if isinstance(reply, dict) and reply == {"status": "reset successful"}:
        return "reset"
    return "infer"


def observe(entry: dict[str, Any], run) -> dict[str, Any]:
    frame = frame_bytes(entry)
    out: dict[str, Any] = {"id": entry["id"], "frame_fnv1a64": fnv1a64(frame)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        replies, calls, samples = run([frame])
        if not replies:
            out["verdict"] = "ignored"
            return out
        out["verdict"] = classify(replies[0])
        if out["verdict"] != "infer":
            return out
        # The same frame on a connection whose current session is already set.
        primer = b"\x81\xaasession_id\xa4" + PRIMED_SESSION.encode()
        _, primed, _ = run([primer, frame])
    call = calls[0]
    session_id, primed_session_id = call["session_id"], primed[1]["session_id"]
    if " object at 0x" in session_id:
        # str() of an object without a custom repr embeds its memory address.
        out["session_id_is_address"] = True
    elif not is_unicode_text(session_id):
        out["session_id_is_not_unicode_text"] = True
    else:
        out["session_id"] = session_id
        out["session_id_after_prev"] = primed_session_id
    seed = call["seed"]
    out["seed"] = None if isinstance(seed, str) and seed == STAGE_DEFAULT else str(seed)
    out["n"] = samples[0]
    out["num_inference_steps"] = describe_steps(call["num_inference_steps"])
    return out


def observe_all(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    logging.disable(logging.CRITICAL)
    run = make_oracle()
    return [observe(entry, run) for entry in entries]


def live_safe(observation: dict[str, Any]) -> bool:
    """Frames the serving layer accepts would run the policy on arbitrary input."""
    return observation["verdict"] != "infer" or observation["id"].startswith("policy/")


async def capture_live(url: str, entries: list[dict[str, Any]], observations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Adds ``live`` to each replayed observation and returns the server frames worth keeping."""
    import numpy as np
    import websockets
    from vllm_omni.entrypoints.openpi.connection import _unpack

    kept: dict[str, dict[str, Any]] = {}
    for entry, observation in zip(entries, observations):
        if not live_safe(observation):
            continue
        frame = frame_bytes(entry)
        if not frame:
            observation["live"] = "ignored"
            continue
        try:
            async with websockets.connect(url, max_size=None) as socket:
                handshake = await socket.recv()
                kept.setdefault("handshake", {"kind": "handshake", "frame": handshake.hex()})
                await socket.send(frame)
                reply = await asyncio.wait_for(socket.recv(), 600)
        except websockets.exceptions.ConnectionClosed as closed:
            # The transport in front of vLLM-Omni refused the frame, for
            # example uvicorn's 16 MiB WebSocket message limit.
            observation["live"] = f"closed:{closed.rcvd.code if closed.rcvd else 'abnormal'}"
            continue
        value = _unpack(reply)
        kind = "actions" if isinstance(value, np.ndarray) else classify(value)
        if kind == "infer":
            kind = "actions_map"
        observation["live"] = kind
        name = {"invalid_payload": "error_invalid_payload", "internal_error": "error_internal"}.get(kind, kind)
        kept.setdefault(name, {"kind": name, "request": entry["id"], "frame": reply.hex()})
    return [kept[name] for name in sorted(kept)]


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as out:
        for record in records:
            out.write(json.dumps(record, sort_keys=True, ensure_ascii=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", type=Path, default=FIXTURES / "inputs.jsonl")
    parser.add_argument("--output", type=Path, default=FIXTURES / "vllm_omni.jsonl")
    parser.add_argument("--live", metavar="WS_URL", help="also replay against a running server")
    parser.add_argument("--server-frames", type=Path, default=FIXTURES / "server-frames.jsonl")
    args = parser.parse_args()

    raw = args.inputs.read_bytes()
    entries = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line]
    observations = observe_all(entries)

    import msgspec
    import numpy
    import vllm_omni

    producer = {
        "name": "vllm-omni", "version": vllm_omni.__version__, "numpy": numpy.__version__,
        "msgspec": msgspec.__version__, "python": sys.version.split()[0],
        "unicode": unicodedata.unidata_version, "int_max_str_digits": sys.get_int_max_str_digits(),
        "recursion_limit": sys.getrecursionlimit(),
    }
    header = {
        "producer": producer, "inputs_sha256": hashlib.sha256(raw).hexdigest(), "cases": len(entries),
        "captured": datetime.date.today().isoformat(), "live": bool(args.live),
    }
    if args.live:
        frames = asyncio.run(capture_live(args.live, entries, observations))
        write_jsonl(args.server_frames, [{"producer": producer, "captured": header["captured"]}, *frames])
        disagreements = [o["id"] for o in observations if "live" in o and not o["id"].startswith("policy/")
                         and o["live"] != o["verdict"]]
        header["live_disagreements"] = disagreements
    write_jsonl(args.output, [header, *observations])

    counts: dict[str, int] = {}
    for observation in observations:
        counts[observation["verdict"]] = counts.get(observation["verdict"], 0) + 1
    print(f"{len(observations)} cases from vllm-omni {producer['version']}: {counts}")
    if args.live:
        print(f"live disagreements: {header['live_disagreements']}")


if __name__ == "__main__":
    main()
