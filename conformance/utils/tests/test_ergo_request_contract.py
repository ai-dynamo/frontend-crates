# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ergo requests retain token identity and exact admitted bytes through captures."""

import copy

import pytest

import capture_dynamo_unified
import capture_stimulus
import capture_unified_job
import explode_unified_fixtures
import normalized_yaml
import unified_history
from viewer_codec import typed_equal


def request():
    # Ordinary IDs are opaque synthetic identities, never encodings of marker
    # spellings. Admitted pieces are the exact bytes handed to the real parser.
    return {
        "input": "Before.Think.After.",
        "init": {
            "starting_state": "Response", "tool_output_mode": "Native", "named_tool": None,
            "model_context": {
                "kind": "ergo", "input_mode": "admitted_pieces", "parse_tool_calls": True,
                "protocol": {"interaction_open": 7, "interaction_close": 248,
                             "reasoning_open": 8, "reasoning_close": 9,
                             "tool_call_open": 10, "tool_call_close": 11, "eos": 1},
            },
        },
        "finish_reason": "stop", "tools": [],
        "chunks": [
            {"delta_text": "Before.", "token_ids": [1000, 8], "admitted_pieces": ["Before.", None]},
            {"delta_text": "Think.", "token_ids": [1001, 9], "admitted_pieces": ["Think.", ""]},
            {"delta_text": "After.", "token_ids": [1002, 248], "admitted_pieces": ["After.", None]},
            {"delta_text": "‹finish›"},
        ],
    }


def case(body):
    return {"lifecycle": "active", "scenario": "ergo_probe", "description": "admitted pieces",
            "display_id": "UNIFIED.ergo-probe", "historical_ids": [], "policy": [],
            "request": body, "golden": {"assembled": []}}


def test_token_request_roundtrips_normalized_storage_capture_and_job():
    body = request()
    family = {"input_document": {"family": "ergo"}, "golden_document": {"family": "ergo"},
              "cases": {"ergo_probe": case(body)}}
    encoded = normalized_yaml.encode_family(family)
    expanded = normalized_yaml.expand_family(encoded)
    assert typed_equal(expanded, family)
    stored = next(iter(encoded["requests"].values()))
    assert "chunks" in stored and "chunk_sizes" not in stored
    assert stored["chunks"][0]["admitted_pieces"] == ["Before.", None]
    assert typed_equal(capture_stimulus.capture_input(body), body)
    for mode in ("unified", "stream", "batch"):
        job = capture_unified_job._case_job("ergo", "ergo_probe", case(body), mode=mode)
        assert typed_equal(job["request"], body)
        assert typed_equal(job["chunks"], body["chunks"])
        assert typed_equal(capture_stimulus.request_for_case(job), body)
    origin = {"crate_version": "0.1.0", "source_sha256": "a" * 64}
    snapshot = {"schema_version": 2, "provenance": {"status": "captured", "origin": origin},
                "document": {"mode": "unified"}, "records": {"ergo_probe": {
                    "member": "ergo/0.1.0.yaml", "value": {
                        "case_key": "UNIFIED.ergo-probe",
                        "document": {"captured_with": {"dynamo_v2": "0.1.0"}, "capture_origin": origin},
                        "stimulus": {"inline": body, "semantic_sha256": normalized_yaml.request_digest(body)},
                        "observation": {"value": {"assembled": [], "chunks": []}},
                    }}}}
    compact = normalized_yaml.encode_snapshot(snapshot, encoded)
    assert typed_equal(normalized_yaml.expand_snapshot(compact, encoded), snapshot)


@pytest.mark.parametrize("dimension", ["protocol", "parse_tools", "token_ids", "null_piece", "schedule"])
def test_every_token_input_dimension_changes_request_identity(dimension):
    before = request()
    after = copy.deepcopy(before)
    if dimension == "protocol":
        after["init"]["model_context"]["protocol"]["interaction_open"] = 17
    elif dimension == "parse_tools":
        after["init"]["model_context"]["parse_tool_calls"] = False
    elif dimension == "token_ids":
        after["chunks"][0]["token_ids"][0] = 2000
    elif dimension == "null_piece":
        after["chunks"][0]["admitted_pieces"][1] = ""
    else:
        first = after["chunks"].pop(0)
        after["chunks"][0:0] = [
            {"delta_text": "Before.", "token_ids": first["token_ids"][:1], "admitted_pieces": first["admitted_pieces"][:1]},
            {"delta_text": "", "token_ids": first["token_ids"][1:], "admitted_pieces": first["admitted_pieces"][1:]},
        ]
    capture_stimulus.validate_capture_input(after, family="ergo")
    assert normalized_yaml.request_digest(before) != normalized_yaml.request_digest(after)
    assert "stimulus mismatch" in capture_stimulus.comparison_failure(
        {"capture_input": before}, after, b"", "case.yaml", {}
    )


@pytest.mark.parametrize("mutation", [
    lambda r: r["init"].pop("model_context"),
    lambda r: r["init"].update(model_context=None),
    lambda r: r["init"]["model_context"].update(kind="qwen3"),
    lambda r: r["init"]["model_context"].update(input_mode="raw_ids"),
    lambda r: r["init"]["model_context"].update(parse_tool_calls=1),
    lambda r: r["init"]["model_context"].update(unused=True),
    lambda r: r["init"]["model_context"]["protocol"].update(eos=7),
    lambda r: r["init"]["model_context"]["protocol"].update(eos=True),
    lambda r: r["init"]["model_context"]["protocol"].update(eos=2**32),
    lambda r: r["chunks"][0].pop("admitted_pieces"),
    lambda r: r["chunks"][0].pop("token_ids"),
    lambda r: r["chunks"][0].update(token_ids=[]),
    lambda r: r["chunks"][0].update(token_ids=[True, 8]),
    lambda r: r["chunks"][0].update(token_ids=[-1, 8]),
    lambda r: r["chunks"][0].update(admitted_pieces=["Before."]),
    lambda r: r["chunks"][0].update(admitted_pieces=["Before.", 1]),
    lambda r: r["chunks"][0].update(delta_text="regenerated text"),
    lambda r: r.update(input="regenerated input"),
    lambda r: r["chunks"].insert(0, {"delta_text": "‹finish›"}),
])
def test_malformed_or_cross_mode_token_metadata_is_rejected(mutation):
    body = request()
    mutation(body)
    with pytest.raises(ValueError):
        capture_stimulus.validate_capture_input(body, family="ergo")


def test_context_rejects_other_family_but_legacy_text_metadata_stays_unchanged():
    with pytest.raises(ValueError, match="only to the ergo family"):
        capture_stimulus.validate_capture_input(request(), family="qwen3")
    legacy = {"input": "text", "init": {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None}, "tools": [], "finish_reason": "stop",
              "chunks": [{"delta_text": "text", "token_ids": [42], "finish_reason": "stop"}]}
    capture_stimulus.validate_capture_input(legacy)
    capture_stimulus.validate_capture_input(legacy, family="qwen3")
    assert capture_stimulus.capture_input(legacy) == legacy
    with pytest.raises(ValueError, match="only to the ergo family"):
        unified_history._validate_stimulus({"inline": request()}, case(legacy), "capture", family="qwen3")


@pytest.mark.parametrize("chunks", [[], [{"delta_text": "text"}], [{"delta_text": "text", "token_ids": [42]}]])
def test_ergo_requires_context_even_when_all_admitted_pieces_are_removed(chunks):
    legacy = {"input": "text", "init": {}, "tools": [], "finish_reason": "stop", "chunks": chunks}
    with pytest.raises(ValueError, match="require.*model_context"):
        capture_stimulus.validate_capture_input(legacy, family="ergo")
    for stimulus in ({"inline": legacy}, {"ref": "current"}):
        with pytest.raises(ValueError, match="require.*model_context"):
            unified_history._validate_stimulus(stimulus, case(legacy), "capture", family="ergo")


def test_control_piece_can_release_bytes_and_literal_finish_is_not_terminal():
    body = request()
    body["input"] = "released‹finish›"
    body["chunks"] = [
        {"delta_text": "released", "token_ids": [8], "admitted_pieces": ["released"]},
        {"delta_text": "‹finish›", "token_ids": [1000], "admitted_pieces": ["‹finish›"]},
        {"delta_text": "‹finish›"},
    ]
    capture_stimulus.validate_capture_input(body, family="ergo")
    assert capture_stimulus._without_synthetic_finish_step(body)["chunks"] == body["chunks"][:-1]


def test_authoring_materialization_keeps_mapping_chunks(monkeypatch):
    body = request()
    monkeypatch.setattr(explode_unified_fixtures, "_case_key", lambda _key: ("UNIFIED.ergo-probe", "ergo", "ergo_probe"))
    rows = explode_unified_fixtures._split_only_cases("ergo", {"family": "ergo", "cases": {"probe": {
        **{key: body[key] for key in ("input", "init", "finish_reason", "tools")},
        "input_chunks": body["chunks"], "golden": [],
    }}})
    assert rows["UNIFIED.ergo-probe"]["request"] == body


def test_text_only_peer_reports_bound_unsupported_without_execution():
    body = request()
    job = capture_unified_job._case_job("ergo", "ergo_probe", case(body), mode="unified")
    calls = []
    result = capture_stimulus.capture_peer_results([job], {"ergo"}, calls.append, tools=[])
    assert calls == []
    observation = result[job["id"]]
    assert observation["capture_input"] == body
    assert observation["capture_stimulus"]["unavailable"]["code"] == "peer_request_unsupported"


@pytest.mark.parametrize("symbols,supported", [(None, False), ("pub fn from_decoded_pieces", False),
                                               ("pub fn from_decoded_pieces pub fn parse_token_piece_into", True)])
def test_historical_producer_probe_checks_real_token_api(tmp_path, symbols, supported):
    path = tmp_path / "src/unified/ergo.rs"
    if symbols is not None:
        path.parent.mkdir(parents=True)
        path.write_text(symbols)
        path.with_name("mod.rs").write_text("pub mod ergo;")
    assert capture_dynamo_unified.ergo_token_cfg(tmp_path) == ([] if supported else ["conformance_no_ergo_tokens"])


def test_historical_probe_rejects_private_token_module(tmp_path):
    path = tmp_path / "src/unified/ergo.rs"
    path.parent.mkdir(parents=True)
    path.write_text("pub fn from_decoded_pieces pub fn parse_token_piece_into")
    path.with_name("mod.rs").write_text("mod ergo;")
    assert capture_dynamo_unified.ergo_token_cfg(tmp_path) == ["conformance_no_ergo_tokens"]
