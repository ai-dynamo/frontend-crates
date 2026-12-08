# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A first current native capture needs no fabricated predecessor or history write."""

import copy
from contextlib import contextmanager

import pytest
import yaml

import capture_sources as sources
import explode_unified_fixtures as explode
import normalized_yaml
import unified_history
from test_capture_sources import split_evidence  # noqa: F401
from test_ergo_request_contract import request as token_request


@pytest.mark.parametrize("failure", [None, "missing_case", "stale_origin", "stale_request", "foreign_family", "undeclared", "race", "registry_race", "authored_race"])
def test_first_native_capture_is_bound_and_changes_only_its_new_latest(split_evidence, monkeypatch, failure):
    root, history, _source, old_latest = split_evidence
    old_native = root / sources.STORE / "families/gemma4/dynamo_v2.yaml"
    old_native.write_text("document: {mode: unified}\nschema_version: 3\ncontexts: {}\nrecord_defaults: {}\nrecords: {}\n")
    body = token_request()
    store_root = root / sources.STORE
    old_family = unified_history.load_authored_store(store_root).families["gemma4"]
    authored = copy.deepcopy(old_family.document)
    authored["input_document"]["family"] = authored["golden_document"]["family"] = "ergo"
    authored["cases"]["text_only"]["request"] = body
    authored["cases"]["text_only"]["golden"] = {"assembled": []}
    directory = store_root / "families/ergo"
    directory.mkdir()
    authored_path = directory / "inputs_and_golden.yaml"
    authored_path.write_text(unified_history.dump_yaml(normalized_yaml.encode_family(authored)))
    registry = root / "conformance/utils/src/parser_families.yaml"
    registry.parent.mkdir(parents=True)
    registry.write_text("unified:\n  ergo: {native: true}\n")
    if failure == "undeclared":
        registry.write_text("unified:\n  ergo: {native: false}\n")
    target = directory / "dynamo_v2.yaml"
    row = {**copy.deepcopy(body), "id": "UNIFIED.text_only.ergo", "family": "ergo", "parser_path": "unified", "dynamo": []}
    for chunk in row["chunks"]:
        chunk["dynamo"] = []
    feed = {"capture_provenance": {"crate_version": "0.5.3", "source_sha256": "a" * 64}, "cases": [row]}
    if failure == "missing_case":
        row["id"] = "UNIFIED.tool_only.ergo"
    elif failure == "stale_origin":
        feed["capture_provenance"]["source_sha256"] = "b" * 64
    elif failure == "stale_request":
        row["chunks"][0]["token_ids"][0] = 2000
    elif failure == "foreign_family":
        row["family"] = "gemma4"

    monkeypatch.setattr(explode, "REPO", root)
    monkeypatch.setattr(explode, "CONF", root / "conformance")
    monkeypatch.setattr(explode, "source_fingerprint", lambda _root: "a" * 64)
    monkeypatch.setattr(explode, "_historical_finish_chunk", lambda *_args: True)
    if failure in {"race", "registry_race", "authored_race"}:
        original_lock = explode.capture_lock

        @contextmanager
        def racing_lock(*args):
            if failure == "race":
                target.write_bytes(b"concurrent capture must survive\n")
            elif failure == "registry_race":
                registry.write_text("unified:\n  ergo: {native: false}\n")
            else:
                authored_path.write_text(authored_path.read_text() + "\n")
            with original_lock(*args):
                yield

        monkeypatch.setattr(explode, "capture_lock", racing_lock)
    before_latest = (root / old_latest).read_bytes()
    before_native = old_native.read_bytes()
    before_authored = authored_path.read_bytes()
    before_history = {p.relative_to(history): p.read_bytes() for p in history.rglob("*") if p.is_file()}
    if failure is None:
        assert explode.write_native_latest(feed, "0.5.3") == 1
        saved = yaml.safe_load(target.read_bytes())
        assert not {sources.SELECTION, "provenance", "origins", "producers"} & saved.keys()
        stored_request = saved["records"]["text_only"]["request"]
        assert stored_request == normalized_yaml.request_digest(body)
        native = next(row for row in sources.current(root)["captures"] if row["family"] == "ergo")
        assert native["version"] == normalized_yaml.NATIVE_LATEST_LABEL
        assert native["source"] == target.relative_to(root).as_posix()
        assert "verified_recapture" not in str(saved)
    else:
        with pytest.raises(ValueError):
            explode.write_native_latest(feed, "0.5.3")
        if failure == "race":
            assert target.read_bytes() == b"concurrent capture must survive\n"
        else:
            assert not target.exists()
    assert (root / old_latest).read_bytes() == before_latest
    assert old_native.read_bytes() == before_native
    assert authored_path.read_bytes() == before_authored + (b"\n" if failure == "authored_race" else b"")
    assert {p.relative_to(history): p.read_bytes() for p in history.rglob("*") if p.is_file()} == before_history
