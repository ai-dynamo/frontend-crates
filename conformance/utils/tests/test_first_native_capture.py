# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A first current native capture needs no fabricated predecessor or history write."""

import copy
from types import SimpleNamespace

import pytest

import capture_sources as sources
import normalized_yaml
import publish_current_capture
import unified_history
from test_capture_sources import split_evidence  # noqa: F401
from test_ergo_request_contract import request as token_request


@pytest.mark.parametrize("failure", [None, "missing_case", "stale_origin", "stale_request", "foreign_member", "undeclared", "race"])
def test_first_native_capture_is_bound_and_changes_only_its_new_latest(split_evidence, monkeypatch, failure):
    root, history, _source, old_latest = split_evidence
    body = token_request()
    origin = {"crate_version": "0.5.3", "source_sha256": "a" * 64}
    store_root = root / sources.STORE
    old_family = unified_history.load_authored_store(store_root).families["gemma4"]
    authored = copy.deepcopy(old_family.document)
    authored["input_document"]["family"] = authored["golden_document"]["family"] = "ergo"
    authored["cases"]["text_only"]["request"] = body
    authored["cases"]["text_only"]["golden"] = {"assembled": []}
    directory = store_root / "families/ergo"
    directory.mkdir()
    (directory / "inputs_and_golden.yaml").write_text(unified_history.dump_yaml(normalized_yaml.encode_family(authored)))
    registry = root / "conformance/utils/src/parser_families.yaml"
    registry.parent.mkdir(parents=True)
    registry.write_text("unified:\n  ergo: {native: true}\n")
    if failure == "undeclared":
        registry.write_text("unified:\n  ergo: {native: false}\n")
    target = directory / "dynamo_v2.yaml"
    version = origin["crate_version"]
    logical = f"{sources.STORE}/families/ergo/dynamo_v2-{version}.yaml"
    record = {
        "case_key": authored["cases"]["text_only"]["display_id"],
        "document": {"family": "ergo", "mode": "unified", "captured_with": {"dynamo_v2": version}, "capture_origin": origin},
        "stimulus": {"ref": "current", "semantic_sha256": unified_history._request_digest(body)},
        "observation": {"value": {"assembled": [], "chunks": [{"expected": []} for _ in body["chunks"]]}},
    }
    snapshot = {"schema_version": 2, "provenance": {"status": "captured", "origin": origin},
                "document": {"family": "ergo", "mode": "unified"},
                "records": {"text_only": {"member": logical, "value": record}}}
    if failure == "stale_origin":
        record["document"]["capture_origin"] = {**origin, "source_sha256": "b" * 64}
    elif failure == "stale_request":
        record["stimulus"]["semantic_sha256"] = "b" * 64
    elif failure == "foreign_member":
        snapshot["records"]["text_only"]["member"] = logical.replace(version, "0.5.2")
    records = {} if failure == "missing_case" else {"text_only": record}

    def ingest(store, _temporary, **_options):
        store.histories["ergo", "dynamo_v2"] = SimpleNamespace(
            resolve=lambda _selection: records,
            complete_snapshot=lambda _selection: copy.deepcopy(snapshot),
        )

    monkeypatch.setattr(publish_current_capture.dynamo_version, "validate_capture_provenance", lambda *_args: origin)
    monkeypatch.setattr(unified_history, "_update_from_loose", ingest)
    if failure == "race":
        original_lock = publish_current_capture.capture_lock

        @publish_current_capture.contextmanager
        def racing_lock(*args):
            target.write_bytes(b"concurrent capture must survive\n")
            with original_lock(*args):
                yield

        monkeypatch.setattr(publish_current_capture, "capture_lock", racing_lock)
    loose = root / "loose"
    (loose / f"dynamo_v2-{version}/ergo").mkdir(parents=True)
    before_latest = (root / old_latest).read_bytes()
    before_authored = (directory / "inputs_and_golden.yaml").read_bytes()
    before_history = {p.relative_to(history): p.read_bytes() for p in history.rglob("*") if p.is_file()}
    if failure is None:
        result = publish_current_capture.refresh_unpublished_latest(root, loose, {"kind": "unpublished"})
        assert result == [{"family": "ergo", "implementation": "dynamo_v2", "version": version, "refreshed_latest": True}]
        saved = unified_history.load_yaml(target)
        selection = saved.pop(sources.SELECTION)
        assert selection["source"] == logical
        assert [item["path"] for item in selection["lineage"]] == [logical]
        assert saved["records"]["text_only"]["value"]["document"]["capture_origin"] == origin
        assert "verified_recapture" not in str(saved)
        assert {row["family"] for row in sources.current(root)["captures"]} == {"gemma4", "ergo"}
    else:
        with pytest.raises(ValueError):
            publish_current_capture.refresh_unpublished_latest(root, loose, {"kind": "unpublished"})
        if failure == "race":
            assert target.read_bytes() == b"concurrent capture must survive\n"
        else:
            assert not target.exists()
    assert (root / old_latest).read_bytes() == before_latest
    assert (directory / "inputs_and_golden.yaml").read_bytes() == before_authored
    assert {p.relative_to(history): p.read_bytes() for p in history.rglob("*") if p.is_file()} == before_history
