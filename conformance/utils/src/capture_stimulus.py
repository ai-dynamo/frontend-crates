# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A reused case ID does not prove that a historical capture ran today's input."""

import argparse
import hashlib
import json
from pathlib import Path
import yaml
from fixture_disposition import (
    canonical_unified_record_key,
    canonicalize_unified_inputs,
)
from impls import PEER_IMPL_KEYS, UNIFIED_BATCH_IMPLS
from capture_versions import UNIFIED_VERSION_RE, capture_release_sort_key, provenance_release_version
from viewer_codec import typed_equal
from unified_taxonomy import V1_SPLIT_SCENARIOS
from pathlib import Path, PurePosixPath
import re


REQUEST_KEYS = {"input", "init", "finish_reason", "tools", "chunks"}


_UNAVAILABLE_CATEGORIES = {
    **dict.fromkeys(
        (
            "peer_request_unsupported",
            "peer_finish_unsupported",
            "peer_termination_unsupported",
            "peer_chunk_schedule_unsupported",
            "vllm_chunk_schedule_unsupported",
            "vllm_tool_schema_unsupported",
            "vllm_rust_guided_json_unsupported",
            "vllm_rust_named_tool_unsupported",
            "vllm_rust_starting_state_unsupported",
        ),
        "unsupported_request_mode",
    ),
    **dict.fromkeys(
        (
            "peer_detector_unavailable",
            "vllm_parser_not_registered",
            "vllm_rust_parser_not_registered",
        ),
        "unsupported_family",
    ),
}


def capture_failure_detail(payload: dict) -> object:
    return payload.get("detail", payload.get("message", payload.get("code")))


def capture_failure_text(payload: dict) -> str:
    detail = capture_failure_detail(payload)
    text = detail if isinstance(detail, str) else payload.get("code")
    if not isinstance(text, str):
        raise ValueError("capture failure needs string detail, message, or code")
    return text


def normalize_unavailable(record: dict) -> dict:
    """Project typed limitations without changing stored observations or error kinds."""
    if "unavailable" not in record:
        return record
    result = dict(record)
    typed = ((record.get("capture_observation") or {}).get("unavailable")
             or (record.get("capture_stimulus") or {}).get("unavailable") or {})
    if isinstance(record["unavailable"], dict):
        if not typed:
            typed = record["unavailable"]
            result["capture_observation"] = {**(record.get("capture_observation") or {}), "unavailable": dict(typed)}
        result["unavailable"] = capture_failure_text(typed)
    code = typed.get("code") or record.get("unavailable_code")
    if code is not None:
        result["unavailable_code"] = _UNAVAILABLE_CATEGORIES.get(code, code)
    return result


def validate_family_scoped_cases(cases: list[dict]) -> None:
    """Reject jobs whose normalized IDs could collide across families."""
    families = {case.get("family") for case in cases}
    if len(families) > 1:
        raise ValueError(
            "Unified peer capture jobs must contain exactly one family; "
            f"received {sorted(families)!r}"
        )
    ids = [case.get("id") for case in cases]
    duplicates = sorted({case_id for case_id in ids if ids.count(case_id) > 1})
    if duplicates:
        raise ValueError(f"duplicate peer capture case IDs: {duplicates!r}")


def capture_input(record: dict) -> dict:
    request = {
        "input": record.get("input", ""),
        "init": record.get("init") or {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
        "finish_reason": record.get("finish_reason") or "stop",
        "tools": record.get("tools"),
        "chunks": [{key: value for key, value in row.items() if key in {"delta_text", "token_ids", "admitted_pieces", "finish_reason"}}
                   for row in record.get("chunks", [])],
    }
    validate_token_input(request)
    return request


def unavailable_result(
    code: str,
    detail: str,
    *,
    capture: dict | None = None,
    observation: bool = False,
) -> dict:
    """Describe a peer limitation and retain the request that was not executed."""
    field = "capture_observation" if observation else "capture_stimulus"
    result = {
        "unavailable": detail,
        field: {"unavailable": {"code": code, "detail": detail}},
    }
    if capture is not None:
        result["capture_input"] = capture
    return result


def requires_native_tool_policy(init: dict) -> bool:
    return init.get("reject_malformed_tool_calls") is True or init.get("finish_at_eos") is True


def capture_peer_results(
    cases: list[dict],
    families,
    capture,
    *,
    tools,
    supports_finish=False,
    supports_init=False,
    supports_tools=False,
    unsupported_reason=None,
) -> dict:
    """Bind supported peer executions; unsupported requests never run."""
    validate_family_scoped_cases(cases)
    ready, results, bindings = [], {}, {}
    for case in cases:
        if case["family"] not in families:
            continue
        key = case["id"]
        if key in bindings:
            raise ValueError(f"duplicate peer capture case: {key}")
        requested_tokens = request_for_case({**case, "tools": case.get("tools", tools)})
        if validate_token_input(requested_tokens, family=case["family"]):
            results[key] = unavailable_result(
                "peer_request_unsupported",
                "This peer adapter does not consume model-bound admitted token pieces.",
                capture=requested_tokens,
            )
            continue
        chunks = case.get("chunks") or []
        if not isinstance(chunks, list) or any(not isinstance(chunk, str) for chunk in chunks):
            raise ValueError(f"peer capture needs literal string chunks: {key}")
        actual = capture_input({"input": case["input"], "tools": tools, "chunks": [{"delta_text": chunk} for chunk in chunks]})
        terminal_step = bool(chunks and chunks[-1] == "‹finish›" and "".join(chunks[:-1]) == case["input"])
        requested = capture_input({**case, "chunks": actual["chunks"]})

        def unavailable(code: str, detail: str) -> dict:
            return unavailable_result(code, detail, capture=requested)

        if requested["init"].get("structural_tag") is not None:
            results[key] = unavailable("unsupported_request_mode", "Parser-only peer capture does not execute structural-tag generation constraints.")
            continue
        if requires_native_tool_policy(requested["init"]):
            results[key] = unavailable("unsupported_request_mode", "This peer adapter cannot apply native Reject or confirmed EOS.")
            continue

        reason = unsupported_reason(case) if unsupported_reason is not None else None
        if reason is not None:
            if key in results:
                raise ValueError(f"duplicate peer capture case: {key}")
            code, detail = reason
            results[key] = unavailable(code, detail)
            continue
        unsupported = []
        if not supports_init and not typed_equal(requested["init"], actual["init"]):
            unsupported.append("init")
        if not supports_finish and requested["finish_reason"] != actual["finish_reason"]:
            unsupported.append("finish_reason")
        if not supports_tools and "tools" in case and not typed_equal(case["tools"], tools):
            unsupported.append("tools")
        if unsupported:
            if key in results:
                raise ValueError(f"duplicate peer capture case: {key}")
            detail = "Peer harness supports only native/default initialization and stop termination; unsupported request: " + ", ".join(unsupported)
            results[key] = unavailable("peer_request_unsupported", detail)
        elif terminal_step and not supports_finish:
            if key in results:
                raise ValueError(f"duplicate peer capture case: {key}")
            actual["chunks"] = actual["chunks"][:-1]
            results[key] = unavailable(
                "peer_finish_unsupported",
                "Peer detector harness has no explicit finish operation; authored terminal-step schedules cannot be captured by this harness.",
            )
        elif not terminal_step and "".join(chunks) != case["input"]:
            # A display-only finish row is not text delivered to the parser. Do not
            # invent a finish call or silently drop that row to manufacture parity.
            if key in results:
                raise ValueError(f"duplicate peer capture case: {key}")
            results[key] = unavailable(
                "peer_chunk_schedule_unsupported",
                "Peer chunk text differs from input; synthetic finish rows require an explicit engine finish operation and are not literal input.",
            )
        else:
            bindings[key] = requested if supports_init or supports_finish or supports_tools else actual
            ready.append({**case, "chunks": chunks[:-1] if terminal_step else chunks, "terminal_step": terminal_step})
    if ready:
        captured = capture(ready)
        expected = {case["id"] for case in ready}
        if captured.keys() != expected:
            raise ValueError(f"peer capture results differ from executed request: missing={sorted(expected - captured.keys())}, extra={sorted(captured.keys() - expected)}")
        for result in captured.values():
            if "error" in result and "capture_observation" not in result:
                result["capture_observation"] = {
                    "error": {
                        "code": "peer_parser_error",
                        "detail": result["error"],
                    }
                }
        results.update(captured)
    return {
        key: ({**result, "capture_input": bindings[key]} if key in bindings else result)
        for key, result in results.items()
    }


def read_bindings(directory: Path) -> dict:
    path = directory / "capture-inputs.json"
    if not path.exists():
        return {}
    doc = json.loads(path.read_text())
    if type(doc.get("schema_version")) is not int or doc["schema_version"] != 1 or not isinstance(doc.get("records"), dict):
        raise ValueError(f"invalid capture input bindings: {path}")
    return doc["records"]


def original_capture_input(record: dict, raw: bytes, relative: str, bindings: dict) -> dict | None:
    original = record.get("capture_input")
    if original is None and relative in bindings:
        binding = bindings[relative]
        if binding["capture_sha256"] != hashlib.sha256(raw).hexdigest():
            raise ValueError(f"capture input binding does not match capture bytes: {relative}")
        original = binding["capture_input"]
    return original


def _without_synthetic_finish_step(request: dict) -> dict:
    chunks = request.get("chunks")
    input_text = request.get("input")
    if not isinstance(chunks, list) or not chunks or not isinstance(input_text, str):
        return request
    if (
        chunks[-1] == {"delta_text": "‹finish›"}
        and "".join(chunk.get("delta_text", "") for chunk in chunks[:-1]) == input_text
    ):
        return {**request, "chunks": chunks[:-1]}
    return request


def unified_record_contract(implementation: str, document: dict) -> str:
    if implementation not in UNIFIED_BATCH_IMPLS:
        return "stream"
    origin = document.get("capture_origin", {})
    adapter = origin.get("adapter_sha256")
    job = origin.get("job_sha256")
    if adapter or job:
        if not adapter or not job:
            raise ValueError("adapter-backed batch observation needs adapter and job identities")
        return "batch"
    return "batch" if "batch_final" in document.get("record_metadata", {}) else "legacy-stream"


def validate_token_input(request, where: str = "capture input", *, family: str | None = None) -> bool:
    """Validate model-bound admitted bytes without reconstructing token text."""
    init = request.get("init")
    chunks = request.get("chunks", [])
    has_context = isinstance(init, dict) and "model_context" in init
    has_pieces = isinstance(chunks, list) and any(
        isinstance(chunk, dict) and "admitted_pieces" in chunk
        for chunk in chunks
    )
    if not has_context:
        if family == "ergo":
            raise ValueError(f"{where} Ergo requests require model_context")
        if has_pieces:
            raise ValueError(f"{where} token chunks require model_context")
        return False
    context = init["model_context"]
    if (not isinstance(context, dict)
            or set(context) != {"kind", "input_mode", "protocol", "parse_tool_calls"}
            or context["kind"] != "ergo"
            or context["input_mode"] != "admitted_pieces"
            or type(context["parse_tool_calls"]) is not bool):
        raise ValueError(f"{where} has invalid admitted-pieces model_context")
    if family is not None and family != "ergo":
        raise ValueError(f"{where} Ergo model_context belongs only to the ergo family")
    protocol = context["protocol"]
    names = {"interaction_open", "interaction_close", "reasoning_open", "reasoning_close",
             "tool_call_open", "tool_call_close", "eos"}
    def u32(value):
        return type(value) is int and 0 <= value <= 0xFFFFFFFF
    if (not isinstance(protocol, dict) or set(protocol) != names
            or not all(u32(value) for value in protocol.values())
            or len(set(protocol.values())) != len(names)):
        raise ValueError(f"{where} protocol needs seven distinct u32 control IDs")
    if not isinstance(chunks, list):
        raise ValueError(f"{where} token chunks must be a list")
    admitted = []
    for index, chunk in enumerate(chunks):
        if chunk == {"delta_text": "‹finish›"} and index == len(chunks) - 1:
            continue
        if (not isinstance(chunk, dict)
                or set(chunk) != {"delta_text", "token_ids", "admitted_pieces"}
                or not isinstance(chunk["delta_text"], str)):
            raise ValueError(f"{where} token chunk needs delta_text, token_ids and admitted_pieces")
        ids, pieces = chunk["token_ids"], chunk["admitted_pieces"]
        if (not isinstance(ids, list) or not isinstance(pieces, list) or not ids
                or len(ids) != len(pieces) or not all(u32(token) for token in ids)
                or any(piece is not None and not isinstance(piece, str) for piece in pieces)):
            raise ValueError(f"{where} token IDs and admitted pieces must be nonempty aligned arrays")
        text = "".join(piece for piece in pieces if piece is not None)
        if text != chunk["delta_text"]:
            raise ValueError(f"{where} token chunk delta_text differs from admitted pieces")
        admitted.append(text)
    if "".join(admitted) != request.get("input"):
        raise ValueError(f"{where} input differs from its admitted token chunks")
    return True


def validate_capture_input(request, where: str = "capture input", *, family: str | None = None) -> None:
    if not isinstance(request, dict):
        raise ValueError(f"{where} must be a mapping")
    missing = REQUEST_KEYS - request.keys()
    unknown = request.keys() - REQUEST_KEYS
    if missing:
        raise ValueError(f"{where} is missing required fields: {sorted(missing)}")
    if unknown:
        raise ValueError(f"{where} has unknown fields: {sorted(unknown)}")
    if not isinstance(request["input"], str):
        raise ValueError(f"{where}.input must be a string")
    if not isinstance(request["init"], dict):
        raise ValueError(f"{where}.init must be a mapping")
    if not isinstance(request["finish_reason"], str):
        raise ValueError(f"{where}.finish_reason must be a string")
    if not isinstance(request["tools"], list):
        raise ValueError(f"{where}.tools must be a list")
    if not isinstance(request["chunks"], list) or any(
        not isinstance(chunk, dict) for chunk in request["chunks"]
    ):
        raise ValueError(f"{where}.chunks must be a list of mappings")
    validate_token_input(request, where, family=family)



def _validate_verified_recapture(recapture: dict, *, batch: bool) -> None:
    if not isinstance(recapture, dict) or set(recapture) != {"result", "provenance", "resolution"}:
        raise ValueError("invalid verified recapture")
    provenance = recapture["provenance"]
    if not isinstance(provenance, dict) or not isinstance(provenance.get("version"), str) or not provenance["version"]:
        raise ValueError("verified recapture has invalid provenance")
    for key in ("source_sha256", "adapter_sha256", "job_sha256"):
        digest = provenance.get(key)
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError(f"verified recapture has invalid {key}")
    if not isinstance(recapture["resolution"], str) or recapture["resolution"] not in {
        "historical_request_not_retained", "historical_adapter_unsupported", "fresh_execution",
    }:
        raise ValueError("unresolved historical recapture disagreement")
    result = recapture["result"]
    if not isinstance(result, dict):
        raise ValueError("verified recapture has invalid result")
    validate_capture_input(result.get("capture_input"), "verified recapture request")
    states = sum(key in result for key in ("error", "unavailable", "assembled" if batch else "chunks"))
    if states != 1:
        raise ValueError("verified recapture must carry exactly one result state")
    for key in ("chunks", "partial_chunks"):
        if key in result:
            validate_chunks(result[key])
    if "assembled" in result:
        validate_events(result["assembled"], allow_abandoned=True)
    if batch and ("chunks" in result or ("assembled" in result and not typed_equal(
            result["assembled"], batch_final_events(result.get("batch_final", {}))))):
        raise ValueError("invalid verified batch final fields")


def validate_recapture_archive(metadata: dict, *, implementation: str) -> None:
    if "verified_recaptures" not in metadata:
        return
    archive = metadata["verified_recaptures"]
    if not isinstance(archive, list):
        raise ValueError("verified recaptures archive must be a list")
    for recapture in archive:
        # Archives retain earlier requests and producers, independently of today's selection.
        _validate_verified_recapture(recapture, batch=implementation in UNIFIED_BATCH_IMPLS)


def select_peer_observation(record: dict, current: dict, *, implementation: str, version: str) -> dict:
    """Use a bound recapture while retaining the original historical observation."""
    validate_recapture_archive(record, implementation=implementation)
    recapture = record.get("verified_recapture")
    if recapture is None:
        return record
    batch = implementation in UNIFIED_BATCH_IMPLS
    if implementation not in (*PEER_IMPL_KEYS, "dynamo_v2") and not batch:
        raise ValueError("verified recapture requires a supported peer implementation")
    _validate_verified_recapture(recapture, batch=batch)
    provenance = recapture["provenance"]
    if implementation != "sglang_python" and provenance.get("implementation") != implementation:
        raise ValueError("verified recapture implementation differs from candidate")
    if provenance.get("version") != version:
        raise ValueError("verified recapture version differs from candidate")
    resolution = recapture["resolution"]
    if resolution == "historical_request_not_retained":
        if not typed_equal(record.get("capture_stimulus"), {"unavailable": {"code": "original_request_not_retained"}}):
            raise ValueError("verified recapture requires an unbound historical peer observation")
    elif resolution == "fresh_execution":
        if provenance.get("implementation") != implementation:
            raise ValueError("verified recapture implementation differs from candidate")
    elif resolution == "historical_adapter_unsupported" and implementation != "sglang_python":
        if "unavailable" not in record or not typed_equal(record.get("capture_input"), capture_input(current)):
            raise ValueError("adapter recapture requires a bound historical unavailable result")
    else:
        raise ValueError("unresolved historical recapture disagreement")
    result = recapture["result"]
    if not isinstance(result, dict) or not typed_equal(result.get("capture_input"), capture_input(current)):
        raise ValueError("verified recapture request differs from displayed request")
    if batch or implementation == "dynamo_v2" or resolution == "fresh_execution":
        result = {**result, "producer_origin": {"crate_version": version, **provenance}}
    if resolution == "fresh_execution":
        if "unavailable" in result:
            return {**result, "historical_capture_note": "The displayed request remains unavailable in this capture; the original observation and origin remain preserved in YAML."}
        return {**result, "historical_capture_note": "Fresh execution of the displayed request; the original observation and origin remain preserved in YAML."}
    if resolution == "historical_adapter_unsupported" and "unavailable" in result:
        return {**result, "historical_capture_note": (
            "This comparison uses the recapture adapter's verified request compatibility "
            "classification; the unsupported request was not executed. The original "
            "unavailable result from the earlier capture adapter is preserved in YAML."
        )}
    if resolution == "historical_adapter_unsupported":
        return {**result, "historical_capture_note": (
            "This comparison uses a verified execution of the displayed request. The original "
            "unavailable result from the earlier capture adapter is preserved in YAML."
        )}
    return {**result, "historical_capture_note": (
        "This comparison uses a verified recapture of the displayed request. The original "
        "observation is preserved in YAML; its request was not retained, so output differences "
        "cannot establish a parser change."
    )}


def comparison_failure(record: dict, current: dict, raw: bytes, relative: str, bindings: dict) -> str | None:
    original = original_capture_input(record, raw, relative, bindings)
    if original is None:
        return "Capture stimulus unavailable: original input, initialization, and chunk schedule were not retained; this output cannot be compared to the displayed request."
    expected = capture_input(current)
    if isinstance(original, dict) and ("tools" not in original or original["tools"] is None):
        return "Capture stimulus unavailable: original tool schema was not retained; this output cannot be compared to the displayed request."
    if expected["tools"] is None:
        return "Capture stimulus unavailable: displayed request tool schema was not retained; request equality cannot be verified."
    if not isinstance(original, dict) or original.keys() != expected.keys():
        raise ValueError(f"incomplete capture input binding: {relative}")
    original = _without_synthetic_finish_step(original)
    expected = _without_synthetic_finish_step(expected)
    changed = [key for key in expected if not typed_equal(original[key], expected[key])]
    if changed:
        return f"Capture stimulus mismatch ({', '.join(changed)}): historical output belongs to a different request and is not scored against this input."
    return None


def _effective_capture_records(directory: Path, input_aliases: dict, families: set[str] | None = None) -> dict:
    captures = {}
    bindings = read_bindings(directory)
    for path in sorted(directory.glob("*/*.yaml")):
        if families is not None and path.parent.name not in families:
            continue
        raw = path.read_bytes()
        doc = yaml.safe_load(raw)
        if doc["family"] != path.parent.name:
            raise ValueError(f"capture family differs from its directory: {path}")
        if families is not None and doc["family"] not in families:
            continue
        for key, record in doc["cases"].items():
            ident = canonical_unified_record_key(doc["family"], key, input_aliases)
            if ident in captures and not typed_equal(captures[ident][0], record):
                raise ValueError(f"conflicting current capture aliases: {ident}")
            captures[ident] = (record, raw, str(path.relative_to(directory)), bindings, doc.get("captured_with", {}).get("dynamo_v2"))
    return captures


def validated_current_capture_docs(
    directory: Path, input_dirs: list[Path], families: set[str] | None = None,
) -> list[dict]:
    """Return the effective records checked here so Rust cannot reread a different layer."""
    raw_inputs = {}
    for input_dir in input_dirs:
        for path in sorted(input_dir.glob("*/*.yaml")):
            doc = yaml.safe_load(path.read_bytes())
            if families is not None and doc["family"] not in families:
                continue
            for key, record in doc["cases"].items():
                raw_inputs[(doc["family"], key)] = record
    inputs, input_aliases = canonicalize_unified_inputs(raw_inputs)
    input_keys = {}
    for (family, key), record in raw_inputs.items():
        ident = canonical_unified_record_key(family, key, input_aliases)
        if typed_equal(inputs.get(ident), record):
            input_keys[ident] = key
    intentionally_v1_only = {
        ident for ident, record in inputs.items()
        if directory.name.startswith("dynamo_v2-") and record.get("scenario") in V1_SPLIT_SCENARIOS
    }
    checked_inputs = {ident: record for ident, record in inputs.items() if ident not in intentionally_v1_only}
    captures = _effective_capture_records(directory, input_aliases, families)
    if not inputs or checked_inputs.keys() != captures.keys():
        raise ValueError(f"current capture/input sets differ: missing={sorted(checked_inputs.keys() - captures.keys())}, extra={sorted(captures.keys() - checked_inputs.keys())}")
    for ident, current in checked_inputs.items():
        if not isinstance(current.get("tools"), list):
            raise ValueError(f"current input has no executable tool schema: {ident}")
        record, raw, relative, bindings, document_version = captures[ident]
        implementation, separator, version = directory.name.partition("-")
        origin_version = record.get("producer_origin", {}).get("version", document_version)
        if (implementation == "dynamo_v2" and separator and UNIFIED_VERSION_RE.fullmatch(version)
                and origin_version is not None and record.get("verified_recapture") is None
                and capture_release_sort_key(provenance_release_version(origin_version)) < capture_release_sort_key(version)):
            # A derived release view deliberately drops the active receipt. Live replay
            # can still compare a retained execution, under its actual producer version.
            validate_recapture_archive(record, implementation=implementation)
            executions = [candidate for candidate in reversed(record.get("verified_recaptures", []))
                          if candidate["resolution"] == "fresh_execution"
                          and candidate["provenance"].get("implementation") == implementation
                          and capture_release_sort_key(provenance_release_version(origin_version))
                          <= capture_release_sort_key(provenance_release_version(candidate["provenance"]["version"]))
                          <= capture_release_sort_key(version)
                          and typed_equal(candidate["result"].get("capture_input"), capture_input(current))]
            if executions:
                execution = max(executions, key=lambda candidate: capture_release_sort_key(provenance_release_version(candidate["provenance"]["version"])))
                record = select_peer_observation({**record, "verified_recapture": execution}, current,
                                                 implementation=implementation, version=execution["provenance"]["version"])
                captures[ident] = (record, raw, relative, bindings, document_version)
        if record.get("verified_recapture") is not None:
            implementation, separator, version = directory.name.partition("-")
            if not separator:
                raise ValueError("verified recapture requires an engine/version directory")
            record = select_peer_observation(record, current, implementation=implementation, version=version)
            captures[ident] = (record, raw, relative, bindings, document_version)
        failure = comparison_failure(record, current, raw, relative, bindings)
        if failure:
            raise ValueError(f"{ident}: {failure}")
        if "unavailable" in record:
            raise ValueError(f"current capture did not succeed: {ident}")
        if "error" in record:
            # Parser errors are observations; the live replay must reproduce them.
            if (not isinstance(record["error"], str)
                    or not record["error"].startswith(("native push: ", "native finish: ", "native finish_at_eos: "))
                    or not record["error"].partition(":")[2].strip() or "assembled" in record or "chunks" in record):
                raise ValueError(f"current capture has invalid error output: {ident}")
    families = {}
    for (family, key), (record, _raw, _relative, _bindings, _document_version) in sorted(captures.items()):
        families.setdefault(family, {})[input_keys[(family, key)]] = record
    return [{"family": family, "cases": records} for family, records in families.items()]


def validate_current_capture(
    directory: Path, input_dirs: list[Path], families: set[str] | None = None,
) -> int:
    return sum(len(doc["cases"]) for doc in validated_current_capture_docs(directory, input_dirs, families))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-current", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, nargs="+")
    parser.add_argument("--families", nargs="+", help="restrict validation to these explicitly applicable families")
    parser.add_argument("--format", choices=("count", "json"), default="count")
    args = parser.parse_args()
    if not args.inputs:
        parser.error("--validate-current requires --inputs")
    families = set(args.families) if args.families is not None else None
    if args.format == "json":
        print(json.dumps(validated_current_capture_docs(args.validate_current, args.inputs, families)))
    else:
        print(validate_current_capture(args.validate_current, args.inputs, families))


def batch_final_events(final: dict) -> list[dict]:
    """Project final message fields without inventing their lost interleaving."""
    if set(final) != {"reasoning_text", "normal_text", "calls"}:
        raise ValueError("batch final fields must contain reasoning_text, normal_text, calls")
    if not isinstance(final["reasoning_text"], str) or not isinstance(final["normal_text"], str) or not isinstance(final["calls"], list):
        raise ValueError("invalid batch final field types")
    events = []
    if final["reasoning_text"]:
        events.append({"kind": "reasoning", "text": final["reasoning_text"]})
    if final["normal_text"]:
        events.append({"kind": "text", "text": final["normal_text"]})
    for call in final["calls"]:
        if set(call) != {"name", "arguments"} or not isinstance(call["name"], str):
            raise ValueError("invalid batch tool call")
        events.append({"kind": "tool_call", **call})
    return events


def request_for_case(case):
    if "request" in case:
        return case["request"]
    return capture_input({**case, "chunks": [chunk if isinstance(chunk, dict) else {"delta_text": chunk}
                                            for chunk in case["chunks"]]})


def validate_adapter_bundle(root, manifest):
    """Recheck retained producer bytes in their original receipt hash order."""
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("frozen adapter bundle must be a regular directory")
    files = manifest.get("files")
    support = manifest.get("support_files", [])
    if not isinstance(files, list) or not files or not isinstance(support, list):
        raise ValueError("invalid frozen adapter bundle files")
    seen = set()
    hashed = []
    for entries, include in ((files, True), (support, False)):
        for entry in entries:
            if not isinstance(entry, dict) or set(entry) != {"path", "sha256"}:
                raise ValueError("invalid frozen adapter file")
            relative = entry["path"]
            if not isinstance(relative, str) or not relative or "\\" in relative or PurePosixPath(relative).is_absolute() or any(part in {"", ".", ".."} for part in relative.split("/")) or relative in seen:
                raise ValueError("unsafe or duplicate frozen adapter path")
            seen.add(relative)
            path = root / relative
            if any((root / Path(*PurePosixPath(relative).parts[:index])).is_symlink() for index in range(1, len(PurePosixPath(relative).parts) + 1)) or not path.is_file():
                raise ValueError("frozen adapter file is missing or symbolic")
            contents = path.read_bytes()
            if not isinstance(entry["sha256"], str) or re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]) is None or hashlib.sha256(contents).hexdigest() != entry["sha256"]:
                raise ValueError("frozen adapter file hash mismatch")
            if include:
                hashed.append(contents)
    return hashlib.sha256(b"".join(hashed)).hexdigest()


def validate_dynamo_sglang_runtime(document: dict, receipt: dict) -> None:
    runtime = receipt.get("runtime")
    if (not isinstance(runtime, dict) or set(runtime) != {"image_id", "sglang_version"}
            or not isinstance(runtime["image_id"], str)
            or re.fullmatch(r"sha256:[0-9a-f]{64}", runtime["image_id"]) is None
            or not isinstance(runtime["sglang_version"], str)
            or UNIFIED_VERSION_RE.fullmatch(runtime["sglang_version"]) is None
            or document.get("sglang_version") != runtime["sglang_version"]):
        raise ValueError("Dynamo SGLang capture differs from the runtime receipt")


def validate_execution(document, job, job_bytes, implementation, version, *, expected_adapter_sha256=None):
    version_field = {"sglang_python": "sglang_version", "vllm_python": "vllm_version",
                     "vllm_rust": "vllm_rust_version",
                     "dynamo_sglang_python": "dynamo_sglang_version"}.get(implementation, "version")
    receipt = document["provenance"]
    for key in ("source_sha256", "adapter_sha256", "job_sha256", "results_sha256"):
        if not isinstance(receipt.get(key), str) or re.fullmatch(r"[0-9a-f]{64}", receipt[key]) is None:
            raise ValueError(f"coverage receipt has invalid {key}")
    if expected_adapter_sha256 is not None and receipt["adapter_sha256"] != expected_adapter_sha256:
        raise ValueError("coverage adapter differs from frozen producer bundle")
    if document.get(version_field) != version or receipt["implementation"] != implementation or receipt["version"] != version:
        raise ValueError("coverage producer identity mismatch")
    if implementation == "dynamo_sglang_python":
        validate_dynamo_sglang_runtime(document, receipt)
    if receipt["job_sha256"] != hashlib.sha256(job_bytes).hexdigest():
        raise ValueError("coverage request receipt mismatch")
    digest = hashlib.sha256(json.dumps(document["results"], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    if receipt["results_sha256"] != digest:
        raise ValueError("coverage result receipt mismatch")
    ids = [case["id"] for case in job["cases"]]
    if len(set(ids)) != len(ids) or set(document["results"]) != set(ids):
        raise ValueError("coverage results differ from frozen cases")
    for case in job["cases"]:
        if not typed_equal(document["results"][case["id"]].get("capture_input"), request_for_case(case)):
            raise ValueError("coverage result request mismatch")


def execution_outcome(record, mode):
    failed = [key for key in ("error", "unavailable") if key in record]
    if len(failed) > 1 or ("unavailable" in record and any(key in record for key in ("assembled", "chunks", "batch_final"))):
        raise ValueError("coverage result must have exactly one outcome")
    if failed:
        if mode == "batch" and any(key in record for key in ("assembled", "chunks", "batch_final")):
            raise ValueError("failed batch capture contains successful output")
        for field in ("chunks", "partial_chunks"):
            if field in record:
                validate_chunks(record[field])
        if "assembled" in record:
            validate_events(record["assembled"], allow_abandoned=True)
        status = "parser_error" if failed == ["error"] else "unsupported_capability"
        detail = record.get("capture_observation", {}).get("unavailable", {}).get("code")
        detail = detail or record.get("capture_stimulus", {}).get("unavailable", {}).get("code")
        if detail == "source_unavailable":
            status = "source_build_blocker"
        return status, detail
    if mode == "stream":
        if "batch_final" in record:
            raise ValueError("executed stream lacks chunk emissions")
        validate_chunks(record.get("chunks"))
    elif mode == "batch":
        if "assembled" not in record or "chunks" in record or not typed_equal(record["assembled"], batch_final_events(record.get("batch_final", {}))):
            raise ValueError("executed batch differs from final fields")
    else:
        raise ValueError("unknown execution mode")
    if "assembled" in record:
        validate_events(record["assembled"], allow_abandoned=True)
    return "executed", None


def validate_chunks(chunks):
    if not isinstance(chunks, list):
        raise ValueError("executed stream lacks chunk emissions")
    for row in chunks:
        if isinstance(row, dict) and set(row) == {"expected"}:
            validate_events(row["expected"], allow_abandoned=True)
        elif isinstance(row, list):
            validate_events(row, allow_abandoned=True)
        else:
            raise ValueError("executed stream lacks chunk emissions")


def validate_events(events, *, allow_abandoned=False):
    if not isinstance(events, list):
        raise ValueError("capture events must be a list")
    valid_kinds = {"text", "reasoning", "tool_call", "message_start", "message_end"}
    if allow_abandoned:
        valid_kinds.add("tool_call_abandoned")
    for event in events:
        if not isinstance(event, dict) or event.get("kind") not in valid_kinds:
            raise ValueError("capture event has an invalid kind")
        if event["kind"] == "message_start" and (not isinstance(event.get("phase"), str) or event["phase"] not in {"commentary", "final_answer"}):
            raise ValueError("capture message start needs a valid phase")
        if event["kind"] in {"text", "reasoning"} and not isinstance(event.get("text"), str):
            raise ValueError("capture text event needs string text")
        if event["kind"] == "tool_call" and event.get("name") is not None and not isinstance(event["name"], str):
            raise ValueError("capture tool name must be a string or null")
        if event["kind"] == "tool_call_abandoned" and (
            type(event.get("tool_index")) is not int or event["tool_index"] < 0
        ):
            raise ValueError("abandoned tool call needs a non-negative integer tool index")


def assemble_stream(chunk_deltas: list, *, recorded_assembly: list | None = None) -> list:
    """Build stream output without replacing its order with a batch assembly."""
    events: list = []
    cur_tool = None
    for deltas in chunk_deltas:
        for delta in deltas or []:
            kind = delta.get("kind")
            if kind in ("reasoning", "text"):
                cur_tool = None
                if events and events[-1]["kind"] == kind:
                    events[-1]["text"] += delta.get("text") or ""
                else:
                    events.append({"kind": kind, "text": delta.get("text") or ""})
            elif kind == "tool_call":
                name, arguments = delta.get("name"), delta.get("arguments")
                if name:
                    events.append({
                        "kind": "tool_call",
                        "name": name,
                        "_raw": arguments or "",
                        "_complete": delta.get("complete", True),
                    })
                    cur_tool = len(events) - 1
                elif cur_tool is not None and arguments:
                    previous = events[cur_tool].get("_raw", "")
                    if isinstance(previous, str) and isinstance(arguments, str):
                        events[cur_tool]["_raw"] = previous + arguments
                    else:
                        # A complete structured fragment supersedes earlier raw text.
                        events[cur_tool]["_raw"] = arguments
                if cur_tool is not None and delta.get("complete", True):
                    events[cur_tool]["_complete"] = True
    events = [event for event in events if event.get("kind") != "tool_call" or event.get("_complete", True)]
    malformed = set()
    for position, event in enumerate(events):
        if event["kind"] == "tool_call":
            raw = event.pop("_raw", "")
            event.pop("_complete", None)
            if isinstance(raw, (dict, list)):
                event["arguments"] = raw
            elif not (raw or "").strip():
                event["arguments"] = {}
            else:
                try:
                    event["arguments"] = json.loads(raw)
                except (ValueError, TypeError):
                    malformed.add(position)
                    event["arguments"] = raw
    if malformed and recorded_assembly is not None:
        calls = [(position, event) for position, event in enumerate(events) if event["kind"] == "tool_call"]
        recorded = [event for event in recorded_assembly if event["kind"] == "tool_call"]
        # Batch fallback is safe only when the complete call sequence aligns.
        if len(calls) == len(recorded) and all(
            event["name"] == observed["name"] and (
                event["arguments"] == observed["arguments"]
                or position in malformed and observed["arguments"] == {}
            ) for (position, event), observed in zip(calls, recorded)
        ):
            for (position, event), observed in zip(calls, recorded):
                if position in malformed:
                    event["arguments"] = observed["arguments"]
    return events


if __name__ == "__main__":
    main()
