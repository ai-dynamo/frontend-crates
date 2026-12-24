# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json
from dataclasses import replace
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import ci_coverage
import ci_plan
import ci_publication_cache
import unified_history
import verify_ci_selection
import viewer_catalog


@pytest.mark.parametrize("path", [
    "conformance/fixtures-unified-v2/versions/dynamo-0.7.18.tar.gz",
    "conformance/viewer/model.js", "conformance/viewer/values.js", "conformance/viewer/app.js",
    "conformance/viewer/data.js", "conformance/viewer/yaml_data.js",
    "conformance/publisher/src/yaml.rs", "conformance/utils/src/viewer_catalog.py",
    "conformance/utils/src/ci_coverage.py", "conformance/parser_families.yaml",
    "conformance/fixtures-manifest.json", ".gitattributes", "Cargo.lock", "unknown-file",
])
def test_evidence_readers_and_unclassified_changes_require_exhaustive(path):
    assert ci_coverage.classify(["index.html", path]) == "exhaustive"
    assert ci_coverage.classify([]) == "exhaustive"
    assert ci_coverage.classify(["index.html"]) == "latest-two"


@pytest.mark.parametrize("status", ["A", "D", "T", "U", "R100", "C100"])
def test_structural_changes_cannot_select_the_smaller_profile(status):
    assert ci_coverage.classify_changes(f"{status}\0index.html\0") == "exhaustive"
    assert ci_coverage.classify_changes("R100\0conformance/viewer/model.js\0index.html\0") == "exhaustive"
    assert ci_coverage.classify_changes("M\0index.html\0") == "latest-two"


@pytest.mark.parametrize("profile", ["exhaustive", "latest-two"])
@pytest.mark.parametrize("shard_count", [4, sum(item["lane"] == "qualification" for item in ci_plan.plan())])
def test_capture_shards_have_exact_disjoint_union_and_newest_versions(profile, shard_count):
    rows = [{"path": f"{implementation}/{mode}/{family}/{version}", "implementation": implementation,
             "mode": mode, "family": family, "version": version}
            for implementation in ("dynamo_v2", "sglang") for mode in ("unified", "batch")
            for family in ("a", "muse_spark") for version in ("0.7.9", "0.7.10", "0.7.18")]
    whole = ci_coverage.select_resources(rows, profile=profile, shard=0, shards=1)
    shards = [ci_coverage.select_resources(rows, profile=profile, shard=index, shards=shard_count) for index in range(shard_count)]
    paths = [row["path"] for shard in shards for row in shard]
    assert len(paths) == len(set(paths))
    assert sorted(paths) == sorted(row["path"] for row in whole)
    assert len(whole) == (24 if profile == "exhaustive" else 16)
    if profile == "latest-two":
        assert {row["version"] for row in whole} == {"0.7.10", "0.7.18"}


def test_authored_reader_does_not_open_historical_archives(tmp_path, monkeypatch):
    family_path = tmp_path / "families/sample/inputs_and_golden.yaml"
    family_path.parent.mkdir(parents=True)
    family_path.write_text(yaml.safe_dump({"input_document": {"family": "sample"},
                                         "golden_document": {"family": "sample"}, "cases": {}}))
    monkeypatch.setattr(unified_history, "_load_store_unlocked", lambda *_, **_kwargs: pytest.fail("full store loaded"))
    versions = tmp_path / "versions"
    versions.mkdir()
    (versions / "dynamo-0.7.18.tar.gz").write_bytes(b"must never be opened")
    store = unified_history.load_authored_store(tmp_path)
    assert set(store.families) == {"sample"}
    assert not store.histories


@pytest.mark.parametrize("linked", ["families", "family", "document"])
def test_authored_reader_rejects_links_in_selected_inputs(tmp_path, linked):
    root = tmp_path / "store"
    family = root / "families/sample"
    family.mkdir(parents=True)
    source = family / "inputs_and_golden.yaml"
    source.write_text("input_document: {family: sample}\ngolden_document: {family: sample}\ncases: {}\n")
    target = {"families": root / "families", "family": family, "document": source}[linked]
    outside = tmp_path / "outside"
    target.rename(outside)
    target.symlink_to(outside, target_is_directory=linked != "document")
    with pytest.raises(ValueError):
        unified_history.load_authored_store(root)


def test_cache_miss_hit_corruption_and_identity_invalidation(tmp_path):
    assert not ci_publication_cache.valid(tmp_path, "source-reader-policy")
    for name in ci_publication_cache.FILES:
        (tmp_path / name).write_bytes(name.encode())
    ci_publication_cache.seal(tmp_path, "source-reader-policy")
    assert ci_publication_cache.valid(tmp_path, "source-reader-policy")
    for identity in ("changed-source", "changed-reader", "changed-authored", "changed-policy"):
        assert not ci_publication_cache.valid(tmp_path, identity)
    (tmp_path / ci_publication_cache.FILES[0]).write_bytes(b"corrupt")
    assert not ci_publication_cache.valid(tmp_path, "source-reader-policy")


def test_cache_key_tracks_publication_inputs_but_reuses_unrelated_changes(tmp_path, monkeypatch):
    monkeypatch.delenv("CONFORMANCE_PUBLICATION_CONTEXT", raising=False)
    paths = [
        "conformance/fixtures-unified-v2/families/sample/dynamo_v2.yaml",
        "conformance/viewer/app.js",
        "conformance/utils/src/viewer_catalog.py",
        "conformance/utils/publication-requirements.in",
        ".gitattributes",
        "conformance/README.md",
        "conformance/utils/src/unified_history.py",
        "conformance/utils/src/ci_plan.py",
        "conformance/utils/ci-requirements.in",
        "conformance/utils/ci-lanes.json",
        ".github/workflows/ci.yml",
        "README.md",
        "conformance/utils/tests/test_ci_coverage.py",
        "conformance/viewer-catalog.json",
        "conformance/CONFORMANCE_v2.html",
        "conformance/fixtures-unified-v2/families/sample/dynamo_v2-0.8.0.yaml",
        "conformance/fixtures-unified-v2/versions/dynamo_v2-0.7.18.tar.gz",
    ]
    untracked = ["conformance/fixtures-unified-v2/families/other/dynamo_v2.yaml"]
    for path in paths:
        source = tmp_path / path
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b"original")
    for path in untracked:
        source = tmp_path / path
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b"original")

    tag_refs = ["refs/tags/dynamo-parsers-v2-v0.7.18 release-tag"]

    def run(arguments, **kwargs):
        if arguments[:2] == ["git", "ls-files"]:
            selected = untracked if "--others" in arguments else paths
            output = "\0".join(selected).encode() + b"\0"
        elif arguments[:2] == ["git", "for-each-ref"]:
            pattern = arguments[-1]
            output = "\n".join(
                ref for ref in tag_refs if ci_publication_cache.fnmatch.fnmatchcase(ref.split(maxsplit=1)[0], pattern)
            ).encode()
        elif arguments == ["node", "--version"]:
            output = b"node identity"
        else:
            assert arguments == ["rustc", "--version"]
            output = b"rustc identity"
        return SimpleNamespace(stdout=output, returncode=0)

    monkeypatch.setattr(ci_publication_cache.subprocess, "run", run)
    original = ci_publication_cache.cache_key(tmp_path, "native-full-v1")
    assert ci_publication_cache.cache_key(tmp_path, "native-full-v2") != original
    tag_refs.append("refs/tags/dynamo-engine-v1 unrelated-tag")
    assert ci_publication_cache.cache_key(tmp_path, "native-full-v1") == original
    tag_refs[0] = "refs/tags/dynamo-parsers-v2-v0.7.18 changed-release-tag"
    assert ci_publication_cache.cache_key(tmp_path, "native-full-v1") != original
    tag_refs[0] = "refs/tags/dynamo-parsers-v2-v0.7.18 release-tag"
    node_version = ci_publication_cache.subprocess.run
    monkeypatch.setattr(ci_publication_cache.subprocess, "run", lambda arguments, **kwargs: (
        SimpleNamespace(stdout=b"other node identity", returncode=0)
        if arguments == ["node", "--version"] else node_version(arguments, **kwargs)
    ))
    assert ci_publication_cache.cache_key(tmp_path, "native-full-v1") != original
    monkeypatch.setattr(ci_publication_cache.subprocess, "run", node_version)
    python_version = platform.python_version
    monkeypatch.setattr(ci_publication_cache.platform, "python_version", lambda: "test-runtime")
    assert ci_publication_cache.cache_key(tmp_path, "native-full-v1") != original
    monkeypatch.setattr(ci_publication_cache.platform, "python_version", python_version)
    for path in paths[:9]:
        source = tmp_path / path
        source.write_bytes(b"changed")
        assert ci_publication_cache.cache_key(tmp_path, "native-full-v1") != original
        source.write_bytes(b"original")
        assert ci_publication_cache.cache_key(tmp_path, "native-full-v1") == original
    source = tmp_path / untracked[0]
    source.write_bytes(b"changed")
    assert ci_publication_cache.cache_key(tmp_path, "native-full-v1") != original
    source.write_bytes(b"original")
    for path in paths[9:]:
        source = tmp_path / path
        source.write_bytes(b"changed")
        assert ci_publication_cache.cache_key(tmp_path, "native-full-v1") == original


@pytest.fixture
def publication_root(tmp_path):
    (tmp_path / "conformance").mkdir()
    return tmp_path


def test_cache_stamp_updates_source_revision_without_rewriting_generation_provenance(publication_root):
    old_revision = "a" * 40
    revision = "b" * 40
    publication = {
        "schema": 1,
        "revision": old_revision,
        "generated_revision": old_revision,
        "catalog_revision": "catalog-revision",
        "generated_on": "old time",
        "command": f"conformance-publish --root /old/workspace --output /old/pages --revision {old_revision}",
        "output": "/old/pages",
    }
    encoded = json.dumps(publication, separators=(",", ":"))
    (publication_root / "conformance/viewer-publication.json").write_text(encoded)
    (publication_root / "index.html").write_text(
        f'<head><script type="application/json" id="conformance-publication">{encoded}</script></head>'
    )
    report_path = publication_root / "conformance/CONFORMANCE_v2.html"
    report_path.write_bytes((publication_root / "index.html").read_bytes())
    payload_path = publication_root / "payload.bin"
    payload_path.write_bytes(b"\x00untouched published bytes\xff")

    ci_publication_cache.stamp(publication_root, revision)
    first_stamp = (publication_root / "conformance/viewer-publication.json").read_bytes()
    first_index = (publication_root / "index.html").read_bytes()
    ci_publication_cache.stamp(publication_root, revision)
    assert (publication_root / "conformance/viewer-publication.json").read_bytes() == first_stamp
    assert (publication_root / "index.html").read_bytes() == first_index
    ci_publication_cache.stamp(publication_root, "c" * 40)
    revision = "c" * 40

    expected = json.loads((publication_root / "conformance/viewer-publication.json").read_bytes())
    assert expected == {**publication, "revision": revision, "source_commit_sha": revision}
    assert report_path.read_bytes() == (publication_root / "index.html").read_bytes()
    assert payload_path.read_bytes() == b"\x00untouched published bytes\xff"
    assert expected["revision"] == revision
    assert expected["generated_revision"] == old_revision
    assert expected["generated_on"] == "old time"
    assert expected["output"] == "/old/pages"
    assert expected["command"] == publication["command"]
    index = (publication_root / "index.html").read_text()
    embedded = index.split('id="conformance-publication">', 1)[1].split("</script>", 1)[0]
    assert json.loads(embedded) == expected


@pytest.mark.parametrize("history", [False, True])
@pytest.mark.parametrize("origin", ["a", "e"])
@pytest.mark.parametrize("standalone", [False, True])
def test_cache_stamp_keeps_bootstrap_independent_of_sidecar_policy(publication_root, history, origin, standalone):
    identity = {"schema": 1, "revision": "a" * 40,
                "catalog_revision": "b" * 64, "resolved_catalog_revision": "b" * 64}
    identity["revision"] = origin * 40
    publication = {**identity, "generated_revision": origin * 40, "command": f"conformance-publish --revision {origin * 40}",
                   "generation_mode": "history" if history else "latest", "output": "site"}
    if history:
        publication["resolved_catalog_revision"] = "c" * 64
    metadata = publication_root / "conformance/viewer-publication.json"
    if not standalone:
        metadata.write_text(json.dumps(publication))
    page = publication_root / "index.html"
    page.write_text('<script type="application/json" id="conformance-publication">' + json.dumps(identity) + '</script>')
    ci_publication_cache.stamp(publication_root, "d" * 40)
    expected = {**identity, "revision": "d" * 40, "source_commit_sha": "d" * 40}
    actual = page.read_text().split('id="conformance-publication">', 1)[1].split('</script>', 1)[0]
    assert json.loads(actual) == expected
    if standalone:
        assert [path.relative_to(publication_root).as_posix() for path in publication_root.rglob("*") if path.is_file()] == ["index.html"]
    else:
        assert json.loads(metadata.read_bytes())["resolved_catalog_revision"] == publication["resolved_catalog_revision"]
    ci_publication_cache.stamp(publication_root, "d" * 40)
    assert json.loads(page.read_text().split('id="conformance-publication">', 1)[1].split('</script>', 1)[0]) == expected


def test_cache_stamp_preserves_legacy_metadata_without_generated_revision(publication_root):
    revision = "a" * 40
    publication = {
        "schema": 1,
        "revision": revision,
        "command": f"conformance-publish --revision {revision}",
    }
    encoded = json.dumps(publication)
    publication_path = publication_root / "conformance/viewer-publication.json"
    index_path = publication_root / "index.html"
    publication_path.write_text(encoded)
    index_path.write_text(
        f'<head><script type="application/json" id="conformance-publication">{encoded}</script></head>'
    )

    ci_publication_cache.stamp(publication_root, "b" * 40)

    updated = json.loads(publication_path.read_bytes())
    assert updated["revision"] == "b" * 40
    assert updated["generated_revision"] == revision
    embedded = index_path.read_text().split('id="conformance-publication">', 1)[1].split("</script>", 1)[0]
    assert json.loads(embedded) == updated
    ci_publication_cache.stamp(publication_root, "b" * 40)
    assert json.loads(publication_path.read_bytes()) == updated


@pytest.mark.parametrize("has_generated_revision", [False, True])
def test_cache_stamp_rejects_command_revision_mismatch(publication_root, has_generated_revision):
    revision = "a" * 40
    publication = {
        "schema": 1,
        "revision": revision,
        "generated_on": "old time",
        "command": f"conformance-publish --revision {'b' * 40}",
    }
    if has_generated_revision:
        publication["revision"] = "b" * 40
        publication["generated_revision"] = revision
    encoded = json.dumps(publication)
    (publication_root / "conformance/viewer-publication.json").write_text(encoded)
    (publication_root / "index.html").write_text(
        f'<head><script type="application/json" id="conformance-publication">{encoded}</script></head>'
    )

    with pytest.raises(ValueError, match="does not match its source revision"):
        ci_publication_cache.stamp(publication_root, "c" * 40)


@pytest.mark.parametrize("generated_revision", [None, 42, "not-a-commit", "A" * 40, "a" * 39])
def test_cache_stamp_rejects_malformed_generated_revision_before_writing(publication_root, generated_revision):
    revision = "a" * 40
    publication = {
        "schema": 1,
        "revision": revision,
        "generated_revision": generated_revision,
        "generated_on": "old time",
        "command": f"conformance-publish --revision {revision}",
    }
    encoded = json.dumps(publication)
    publication_path = publication_root / "conformance/viewer-publication.json"
    index_path = publication_root / "index.html"
    publication_path.write_text(encoded)
    index_path.write_text(
        f'<head><script type="application/json" id="conformance-publication">{encoded}</script></head>'
    )

    with pytest.raises(ValueError, match="generated revision"):
        ci_publication_cache.stamp(publication_root, "b" * 40)

    assert publication_path.read_text() == encoded
    assert f'>{encoded}</script>' in index_path.read_text()


@pytest.mark.parametrize("schema", [True, 1.0])
def test_cache_stamp_rejects_malformed_schema_before_writing(publication_root, schema):
    revision = "a" * 40
    publication = {"schema": schema, "revision": revision,
                   "command": f"conformance-publish --revision {revision}"}
    encoded = json.dumps(publication)
    publication_path = publication_root / "conformance/viewer-publication.json"
    index_path = publication_root / "index.html"
    publication_path.write_text(encoded)
    index = f'<script type="application/json" id="conformance-publication">{encoded}</script>'
    index_path.write_text(index)

    with pytest.raises(ValueError, match="unsupported publication metadata"):
        ci_publication_cache.stamp(publication_root, "b" * 40)

    assert publication_path.read_text() == encoded
    assert index_path.read_text() == index


@pytest.mark.parametrize("attached_revision", ["a" * 40, "b" * 40])
def test_cache_stamp_rejects_duplicate_attached_revision_before_writing(publication_root, attached_revision):
    revision = "a" * 40
    publication = {"schema": 1, "revision": revision, "generated_revision": revision,
                   "command": f"conformance-publish --revision {revision} --revision={attached_revision}"}
    encoded = json.dumps(publication)
    publication_path = publication_root / "conformance/viewer-publication.json"
    index_path = publication_root / "index.html"
    publication_path.write_text(encoded)
    index = f'<script type="application/json" id="conformance-publication">{encoded}</script>'
    index_path.write_text(index)

    with pytest.raises(ValueError, match="does not match its source revision"):
        ci_publication_cache.stamp(publication_root, "c" * 40)

    assert publication_path.read_text() == encoded
    assert index_path.read_text() == index


def test_cache_stamp_cli_uses_native_publication_layout(publication_root):
    revision = "a" * 40
    metadata = {"schema": 1, "revision": revision, "generated_revision": revision,
                "command": f"conformance-publish --root /source --output /pages --revision {revision}"}
    publication_path = publication_root / "conformance/viewer-publication.json"
    publication_path.write_text(json.dumps(metadata))
    index_path = publication_root / "index.html"
    index_path.write_text(f'<head><script type="application/json" id="conformance-publication">{json.dumps(metadata)}</script></head>')
    payload_path = publication_root / "conformance/payload.bin"
    payload_path.write_bytes(b"unchanged generated payload")
    script = Path(ci_publication_cache.__file__)

    for target in ["b" * 40, "b" * 40, "c" * 40]:
        subprocess.run([sys.executable, str(script), "stamp", "--directory", str(publication_root),
                        "--revision", target], check=True, capture_output=True, text=True)
        expected = {**metadata, "revision": target, "source_commit_sha": target}
        assert json.loads(publication_path.read_bytes()) == expected
        embedded = index_path.read_text().split('id="conformance-publication">', 1)[1].split("</script>", 1)[0]
        assert json.loads(embedded) == expected
        assert payload_path.read_bytes() == b"unchanged generated payload"
        assert not (publication_root / "viewer-publication.json").exists()


def test_cache_identity_does_not_follow_tracked_directory_links(tmp_path):
    outside = tmp_path / "external"
    outside.mkdir()
    link = tmp_path / "skills"
    link.symlink_to(outside, target_is_directory=True)
    before = ci_publication_cache.input_identity(link)
    (outside / "unrelated.yaml").write_bytes(b"not a publication input")
    assert ci_publication_cache.input_identity(link) == before
    link.unlink()
    link.symlink_to(tmp_path / "different", target_is_directory=True)
    assert ci_publication_cache.input_identity(link) != before


def test_qualification_matrix_installs_the_bundler_before_execution():
    root = Path(__file__).resolve().parents[3]
    workflow = yaml.safe_load((root / ".github/workflows/ci.yml").read_text())
    steps = workflow["jobs"]["conformance-check"]["steps"]
    installation = next(index for index, step in enumerate(steps)
                        if step.get("uses") == "./.github/actions/conformance-viewer-build")
    execution = next(index for index, step in enumerate(steps)
                     if "--run" in step.get("run", ""))
    assert installation < execution
    assert "matrix.bundler" in steps[installation]["if"]


def test_release_runs_full_cargo_checks_before_publishing_without_cache_restore() -> None:
    root = Path(__file__).resolve().parents[3]
    jobs = yaml.safe_load((root / ".github/workflows/release.yml").read_text())["jobs"]
    validation = jobs["validate-release"]
    release = jobs["release"]
    ci_rust = yaml.safe_load((root / ".github/workflows/ci.yml").read_text())["jobs"]["rust"]
    cargo_tools = next(step for step in validation["steps"] if step.get("name") == "Install cargo tools")
    rust_cargo_tools = next(step for step in ci_rust["steps"] if step.get("name") == "Install cargo tools")
    full_cargo = next(step for step in validation["steps"] if step.get("name") == "Full Cargo tests before publishing (no cache)")
    assert release["needs"] == "validate-release"
    assert release["if"] == "github.ref == 'refs/heads/main'"
    assert validation["permissions"] == {"contents": "read"}
    assert "environment" not in validation
    assert validation["timeout-minutes"] > release["timeout-minutes"]
    assert "chore: release" in validation["if"]
    assert release["timeout-minutes"] == 60
    assert cargo_tools["uses"] == rust_cargo_tools["uses"]
    assert cargo_tools["with"] == rust_cargo_tools["with"]
    load_versions = 'cat tools/cargo-tools.env >> "$GITHUB_ENV"'
    for job, install in ((validation, cargo_tools), (ci_rust, rust_cargo_tools)):
        job_steps = job["steps"]
        load = job_steps[job_steps.index(install) - 1]
        assert load["run"] == load_versions
        assert load.get("if") == install.get("if")
    assert full_cargo["run"] == "tools/rust.sh full"
    assert full_cargo.get("continue-on-error") is not True
    assert not any(step.get("uses", "").startswith("actions/cache") for step in validation["steps"])
    assert validation["steps"][0]["with"]["persist-credentials"] is False
    assert all("secrets." not in str(step) for step in validation["steps"])
    assert release["environment"] == "automated-release"
    assert release["steps"][0]["name"] == "Generate release app token"


@pytest.mark.parametrize("include_history", [False, True])
@pytest.mark.parametrize("scope", ["fixtures", "publication"])
def test_browser_collection_declares_latest_and_history_dependencies(tmp_path, include_history, scope):
    root = Path(__file__).resolve().parents[3]
    command = [sys.executable, "-m", "pytest", "conformance/utils/tests/test_browser_viewer.py",
               "--collect-only", "-q", "--conformance-scope", scope]
    if include_history:
        command.append("--include-history")
    result = subprocess.run(command, cwd=root, capture_output=True, text=True,
                            env={"PATH": os.environ["PATH"], "CONFORMANCE_INCLUDE_HISTORY": "false",
                                 "CONFORMANCE_SELECTION_DIR": str(tmp_path),
                                 "PYTHONPATH": os.environ.get("PYTHONPATH", "")})
    assert result.returncode in (0, 5), result.stdout + result.stderr
    receipts = list(tmp_path.glob("*.json"))
    assert len(receipts) == 1
    receipt = json.loads(receipts[0].read_bytes())
    assert receipt["include_history"] is include_history
    assert receipt["coverage"] == "exhaustive"
    selected = {node.split("::")[-1] for node in receipt["selected"]}
    latest = {"test_original_yaml_view_and_blob_download_preserve_source_bytes",
              "test_muse_spark_popup_preserves_message_phases"}
    history = {"test_historical_yaml_view_and_blob_download_preserve_source_bytes",
               "test_historical_muse_spark_popup_preserves_message_phases"}
    assert selected.intersection(latest) == (latest if scope == "publication" else set())
    assert selected.intersection(history) == (history if scope == "publication" and include_history else set())


@pytest.mark.parametrize("node", [
    "test_capture_sources.py::test_history_generation_pairs_latest_readers_without_ci_copy",
    "test_generation_workers.py::test_serial_parallel_store_and_bundle_bytes",
    "test_check_dev_dependencies.py::test_dev_dependency_on_a_workspace_crate_must_have_only_a_path",
    "test_ci_coverage.py::test_publication_context_survives_tag_creation_and_rejects_tampering",
    "test_viewer_publication.py::test_publication_source_integrity_and_revision",
    "test_viewer_snapshot_parity.py::test_compact_snapshot_parity_uses_validated_capture_reader",
])
def test_rust_publisher_tests_are_owned_by_publication_scope(tmp_path, node):
    root = Path(__file__).resolve().parents[3]
    selected_by_scope = {}
    for scope in ("fixtures", "publication"):
        selection_dir = tmp_path / scope
        result = subprocess.run(
            [sys.executable, "-m", "pytest", f"conformance/utils/tests/{node}",
             "--collect-only", "-q", "--conformance-scope", scope],
            cwd=root, capture_output=True, text=True,
            env={**os.environ, "CONFORMANCE_INCLUDE_HISTORY": "false",
                 "CONFORMANCE_SELECTION_DIR": str(selection_dir)},
        )
        assert result.returncode in (0, 5), result.stdout + result.stderr
        receipts = list(selection_dir.glob("*.json"))
        assert len(receipts) == 1
        selected = json.loads(receipts[0].read_bytes())["selected"]
        selected_by_scope[scope] = any(
            item.split("::")[-1].split("[")[0] == node.split("::")[-1]
            for item in selected
        )
    assert selected_by_scope == {"fixtures": False, "publication": True}, node


def test_workflow_publishes_before_qualification_and_requires_every_lane():
    root = Path(__file__).resolve().parents[3]
    workflow = yaml.safe_load((root / ".github/workflows/ci.yml").read_text())
    jobs = workflow["jobs"]
    assert jobs["conformance-table"]["if"] == "${{ always() && needs.prepare.outputs.conformance != 'false' }}"
    skipped_for_multimodal = ("pages-build", "conformance-fixtures")
    for name in skipped_for_multimodal:
        assert jobs[name]["if"] == "${{ needs.prepare.outputs.conformance != 'false' }}", name
    for name, job in jobs.items():
        if name not in {"conformance-table", "deploy-pages", "finalize-publication", "pages-build", "conformance-fixtures", "rust", "report-nightly-failure", "structural-tag-compat"}:
            assert "if" not in job, name
    assert workflow["env"] == {"CONFORMANCE_INCLUDE_HISTORY": "true", "CONFORMANCE_COVERAGE": "exhaustive"}
    assert jobs["conformance-fixtures"]["needs"] == "prepare"
    assert jobs["rust"]["needs"] == "prepare"
    assert "if" not in jobs["rust"]
    assert jobs["rust"]["steps"][0]["name"] == "Report unchanged Cargo inputs"
    assert jobs["rust"]["steps"][0]["if"] == "${{ needs.prepare.outputs.rust == 'false' }}"
    matrix = jobs["conformance-check"]
    assert set(matrix["needs"]) == {"prepare", "pages-build"}
    assert matrix["strategy"]["fail-fast"] is False
    assert matrix["strategy"]["matrix"] == {"include": "${{ fromJSON(needs.prepare.outputs.validation_matrix) }}"}
    assert matrix["runs-on"] == "ubuntu-24.04"
    assert matrix["permissions"] == {"contents": "read", "actions": "read"}
    assert "conformance-check" in jobs["conformance-table"]["needs"]
    assert all("strategy.job-total" not in step.get("run", "") for step in matrix["steps"])
    execute = next(step for step in matrix["steps"] if "--run" in step.get("run", ""))
    assert execute["env"] == {f"PLAN_{name.upper()}": "${{ matrix." + name + " }}" for name in ("lane", "index", "count")}
    assert all(f'"$PLAN_{name.upper()}"' in execute["run"] for name in ("lane", "index", "count"))
    prepare = jobs["prepare"]
    assert any("ci_plan.py --matrix" in step.get("run", "") for step in prepare["steps"])
    scope = next(step for step in prepare["steps"] if step.get("id") == "scope")
    assert scope["run"] == "tools/bazel/ci.sh scope"
    assert scope["env"]["CI_PUSH_BEFORE"] == "${{ github.event.before || '' }}"
    assert scope["env"]["CI_PREVIOUS_RUST_SUCCESS"] == "${{ steps.previous-results.outputs.rust }}"
    assert scope["env"]["CI_PREVIOUS_CONFORMANCE_SUCCESS"] == "${{ steps.previous-results.outputs.conformance }}"
    assert scope["env"]["CI_PREVIOUS_COMPAT_SUCCESS"] == "${{ steps.previous-results.outputs.structural_tag_compat }}"
    previous_results = next(step for step in prepare["steps"] if step.get("id") == "previous-results")
    assert previous_results["run"] == "tools/bazel/ci.sh previous-results"
    assert previous_results["if"] == "${{ github.event_name == 'push' && startsWith(github.ref, 'refs/heads/pull-request/') }}"
    assert previous_results["env"]["GH_TOKEN"] == "${{ github.token }}"
    assert prepare["permissions"] == {"actions": "read", "contents": "read"}
    assert prepare["outputs"]["rust"] == "${{ steps.scope.outputs.rust }}"
    assert prepare["outputs"]["structural_tag_compat"] == "${{ steps.scope.outputs.structural_tag_compat }}"
    compat = jobs["structural-tag-compat"]
    assert compat["needs"] == "prepare"
    assert compat["steps"][0]["if"] == "${{ needs.prepare.outputs.structural_tag_compat == 'false' }}"
    assert all(step["if"] == "${{ needs.prepare.outputs.structural_tag_compat != 'false' }}"
               for step in compat["steps"][1:])
    publication = json.dumps(jobs["pages-build"])
    assert "snapshot_parity" not in publication
    # Source-owned phases can evolve; GitHub continues to own cache transfer order.
    steps = jobs["pages-build"]["steps"]
    phase = lambda name: next(index for index, step in enumerate(steps)
                             if f"ci_publication.py {name}" in step.get("run", ""))
    assert phase("configure") < phase("identify") < phase("restore") < phase("stamp") < phase("package") < phase("seal")
    conversion = next(index for index, step in enumerate(steps)
                      if step.get("name") == "Restore compatible family conversion fragments")
    assert conversion < phase("catalog") < phase("publish") < phase("verify")


def test_bazel_multimodal_feature_repositories_use_workspace_cargo_checksums():
    root = Path(__file__).resolve().parents[3]
    cargo = tomllib.loads((root / "Cargo.lock").read_text())
    checksums = {(pkg["name"], pkg["version"]): pkg["checksum"]
                 for pkg in cargo["package"] if "checksum" in pkg}
    lock = json.loads((root / "MODULE.bazel.lock").read_text())
    variants = {"multimodal_feature_deps", "reqwest_native_tls", "reqwest_both_tls"}
    verified = set()
    for extension, platforms in lock["moduleExtensions"].items():
        if not extension.endswith("%crate"):
            continue
        for platform_build in platforms.values():
            for repo, spec in platform_build["generatedRepoSpecs"].items():
                variant, separator, _ = repo.partition("__")
                if not separator or variant not in variants:
                    continue
                attributes = spec["attributes"]
                url = attributes["urls"][0]
                registry, package, version, filename = url.rsplit("/", 3)
                assert (registry, filename) == ("https://static.crates.io/crates", "download"), repo
                assert checksums[package, version] == attributes["sha256"], repo
                verified.add(variant)
    assert verified == variants


@pytest.mark.parametrize(("paths", "conformance", "rust", "compat", "options"), [
    ([".github/CODEOWNERS"], False, False, False, {}),
    (["README.md"], False, False, False, {}),
    (["docs/x.md"], False, False, False, {}),
    (["AGENTS.md"], False, False, False, {}),
    (["LICENSE"], False, False, False, {}),
    (["deny.toml"], False, True, False, {}),
    (["parsers/v2/CUSTOM_PARSERS.md"], True, True, False, {}),
    (["conformance/README.md"], True, False, False, {}),
    (["multimodal/src/x.rs"], False, False, False, {}),
    (["multimodal/Cargo.toml"], False, True, False, {}),
    (["server/src/x.rs"], False, False, False, {}),
    (["multimodal/examples/x.rs"], False, True, False, {}),
    (["parsers/v2/src/lib.rs"], True, True, True, {}),
    ([".github/workflows/ci.yml"], True, True, True, {}),
    (["Cargo.lock"], True, True, True, {}),
    (["tools/rust.sh"], True, True, False, {}),
    (["tools/check_dev_dependencies.py"], True, True, False, {}),
    (["tools/bazel/ci.sh"], True, True, True, {}),
    (["tools/bazel/BUILD.bazel"], True, True, True, {}),
    (["tools/bazel/requirements.txt"], False, False, False, {}),
    (["tools/bazel/rust.bzl"], False, False, False, {}),
    (["parsers/v2/README.md"], True, True, False, {}),
    (["MODULE.bazel"], True, True, True, {}),
    (["README.md"], True, True, True, {"ref": "refs/heads/main"}),
    (["README.md"], True, True, True, {"ref": "refs/heads/main", "prior_change": True}),
    (["parsers/v2/src/tool_calling/qwen3_coder.rs"], True, True, True, {"ref": "refs/heads/main"}),
    (["README.md"], True, True, True, {"ref": "refs/heads/main", "before": ""}),
    (["README.md"], True, True, True, {"ref": "refs/heads/main", "before": "0" * 40}),
    (["README.md"], True, True, True, {"ref": "refs/heads/main", "before": "unrelated"}),
    (["README.md"], True, True, True, {"event": "schedule"}),
    (["README.md"], True, True, True, {"event": "workflow_dispatch"}),
    (["README.md"], True, True, True, {"diff_error": True}),
    (["README.md"], True, True, True, {"query_error": "sources"}),
    (["Cargo.lock"], True, True, True, {"query_error": "rdeps"}),
    (["Cargo.lock"], True, True, True, {"before": "missing-before-object", "previous_success": True}),
    (["README.md"], False, False, False, {"before": "0" * 40}),
    ([], True, True, True, {}),
    (["README.md"], True, False, True, {"prior_change": True, "previous_success": True}),
    (["README.md"], False, False, False, {"prior_graph": True, "previous_success": True,
                                           "previous_conformance": True, "previous_compat": True}),
    (["README.md"], False, True, False, {"prior_graph": True, "previous_conformance": True,
                                          "previous_compat": True}),
    (["README.md"], True, True, True, {"prior_graph": True, "delta_delete": True, "previous_success": True,
                                         "previous_conformance": True, "previous_compat": True}),
    (["README.md"], True, True, True, {"prior_change": True}),
    (["README.md"], True, True, True, {"prior_change": True, "previous_conformance": False}),
    (["README.md"], False, True, True, {"prior_change": True, "previous_conformance": True}),
    (["README.md"], False, False, False, {"prior_change": True, "previous_success": True,
                                           "previous_conformance": True, "previous_compat": True}),
    (["parsers/v2/src/lib.rs"], True, True, True, {"prior_parser_delta": True, "previous_success": True,
                                                  "previous_conformance": True, "previous_compat": True}),
    (["README.md"], True, True, True, {"prior_change": True, "empty_push": True, "previous_success": True}),
])
def test_bazel_scope_uses_task_dependencies_and_fails_closed(tmp_path, paths, conformance, rust, compat, options):
    root = Path(__file__).resolve().parents[3]
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "--initial-branch=main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "ci@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "CI"], cwd=repo, check=True)
    (repo / "baseline.txt").write_text("baseline\n")
    if options.get("prior_graph"):
        for path in ("BUILD.bazel", "MODULE.bazel", "deleted-earlier.md"):
            (repo / path).write_text("base version\n")
    for path in paths:
        target = repo / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("changed\n")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "base"], cwd=repo, check=True, capture_output=True)
    before = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True,
                            capture_output=True, text=True).stdout.strip()
    subprocess.run(["git", "update-ref", "refs/remotes/origin/main", "HEAD"], cwd=repo, check=True)
    subprocess.run(["git", "checkout", "-b", "change"], cwd=repo, check=True, capture_output=True)
    if options.get("prior_graph"):
        for path in ("BUILD.bazel", "MODULE.bazel"):
            (repo / path).write_text("graph changes on this branch\n")
        (repo / "deleted-earlier.md").unlink()
        subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-m", "prior graph changes"], cwd=repo, check=True, capture_output=True)
        before = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    if options.get("prior_change") or options.get("prior_parser_delta"):
        prior = repo / "parsers/v2/src/lib.rs"
        prior.parent.mkdir(parents=True, exist_ok=True)
        prior.write_text("prior Rust change\n")
        subprocess.run(["git", "add", "."], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-m", "prior change"], cwd=repo, check=True, capture_output=True)
        before = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    if options.get("delta_delete"):
        (repo / "baseline.txt").unlink()
    elif not options.get("empty_push"):
        for path in paths:
            (repo / path).write_text("changed again\n")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "--allow-empty", "-m", "push"], cwd=repo, check=True, capture_output=True)
    event_before = options.get("before", before)
    if event_before == "unrelated":
        event_before = subprocess.check_output(
            ["git", "commit-tree", "-m", "unrelated", "HEAD^{tree}"], cwd=repo, text=True,
        ).strip()

    output = tmp_path / "github-output"
    commands = tmp_path / "commands"
    commands.mkdir()
    bazel = commands / "bazel"
    bazel.write_text(
        "#!/usr/bin/env python3\n"
        "import os, sys\n"
        "query = sys.argv[-1]\n"
        "common = {'//:.github/workflows/ci.yml', '//:Cargo.lock', '//tools/bazel:ci.sh'}\n"
        "parser = '//:parsers/v2/src/lib.rs'\n"
        "qwen = '//:parsers/v2/src/tool_calling/qwen3_coder.rs'\n"
        "doc = '//:parsers/v2/CUSTOM_PARSERS.md'\n"
        "corpus = '//:conformance/README.md'\n"
        "tasks = {\n"
        "    'cargo_rust': common | {parser, qwen, doc, '//:deny.toml', '//:parsers/v2/README.md', '//:tools/rust.sh', '//:multimodal/Cargo.toml', '//:tools/check_dev_dependencies.py', '//:multimodal/examples/x.rs'},\n"
        "    'conformance': common | {parser, qwen, corpus, doc, '//:parsers/v2/README.md', '//:tools/rust.sh', '//:tools/check_dev_dependencies.py'},\n"
        "    'structural_tag_compat': common | {parser, qwen},\n"
        "}\n"
        "if 'kind(' in query:\n"
        "    if os.environ.get('FAKE_SCOPE_ERROR') == 'sources': sys.exit(7)\n"
        "    print(*sorted(set.union(*tasks.values())), sep='\\n')\n"
        "elif 'rdeps(' in query:\n"
        "    if os.environ.get('FAKE_SCOPE_ERROR') == 'rdeps': sys.exit(7)\n"
        "    changed = set(query.rsplit('set(', 1)[1].rstrip(')').split())\n"
        "    assert changed <= set.union(*tasks.values()), changed\n"
        "    print(*({'//conformance:conformance_ci' if task == 'conformance' else f'//tools/bazel:{task}' for task, labels in tasks.items() if labels & changed}), sep='\\n')\n"
        "else:\n"
        "    sys.exit(8)\n"
    )
    bazel.chmod(0o755)
    environment = {**os.environ, "GITHUB_EVENT_NAME": options.get("event", "push"),
                   "CI_PUSH_BEFORE": event_before,
                   "CI_PREVIOUS_RUST_SUCCESS": str(options.get("previous_success", False)).lower(),
                   "CI_PREVIOUS_CONFORMANCE_SUCCESS": str(options.get("previous_conformance", False)).lower(),
                   "CI_PREVIOUS_COMPAT_SUCCESS": str(options.get("previous_compat", False)).lower(),
                   "GITHUB_REF": options.get("ref", "refs/heads/pull-request/123"),
                   "GITHUB_ACTIONS": "false",
                   "GITHUB_OUTPUT": str(output),
                   "FAKE_SCOPE_ERROR": options.get("query_error", ""),
                   "PATH": str(commands) + os.pathsep + os.environ["PATH"]}
    if options.get("diff_error"):
        real_git = shutil.which("git")
        assert real_git
        git = commands / "git"
        git.write_text(f'#!/bin/sh\nif [ "$3" = diff ]; then exit 2; fi\nexec {real_git} "$@"\n')
        git.chmod(0o755)
    result = subprocess.run(["bash", str(root / "tools/bazel/ci.sh"), "scope"], cwd=repo,
                            env=environment,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert output.read_text().splitlines() == [
        f"conformance={str(conformance).lower()}", f"rust={str(rust).lower()}",
        f"structural_tag_compat={str(compat).lower()}",
    ]


def test_ci_task_graph_matches_repository_readers():
    bazel = os.environ.get("CI_SCOPE_TEST_BAZEL")
    if not bazel:
        pytest.skip("Set CI_SCOPE_TEST_BAZEL to the Bazel 9.3.2 executable to audit the real graph")
    root = Path(__file__).resolve().parents[3]

    def sources(target):
        result = subprocess.run(
            [bazel, "--host_jvm_args=-XX:ActiveProcessorCount=8", "--nohome_rc", "--nosystem_rc",
             "query", "--output=label", f'filter("^//", kind("source file", deps({target})))'],
            cwd=root, text=True, capture_output=True, check=True, timeout=120,
        )
        return {label[2:].replace(":", "/", 1).lstrip("/") for label in result.stdout.splitlines()}

    tracked = set(subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode().split("\0")) - {""}
    publication = {path for path in tracked if ci_publication_cache.is_publication_input(path)}
    assert sources("//:publication_inputs") & tracked == publication
    replay = {path for path in tracked
              if any(path == item or path.startswith(item + "/") for item in ci_plan.REPLAY_INPUTS)}
    cargo = sources("//tools/bazel:cargo_rust")
    conformance = sources("//conformance:conformance_ci")
    compat = sources("//tools/bazel:structural_tag_compat")
    assert (publication | replay) <= conformance
    for path in sorted(cargo & tracked):
        reader = Path(path)
        if reader.suffix != ".rs":
            continue
        source = re.sub(r"(?m)^\s*//.*$", "", (root / reader).read_text())
        for relative in re.findall(r'include_(?:str|bytes)!\(\s*"([^"\n]+)"', source):
            declared = os.path.normpath(reader.parent / relative)
            if declared in tracked:
                assert declared in cargo, f"{path} reads {declared}, missing from cargo_rust"
    assert {"deny.toml", "tools/rust.sh", "tools/cargo-tools.env", "conformance/utils/src/gen_unified_golden.py",
            "conformance/utils/src/report_capture_verification.py", "conformance/utils/structural-tag-requirements.in",
            "conformance/utils/src/parser_families.yaml", "parsers/v2/CUSTOM_PARSERS.md",
            "parsers/v2-py/Cargo.toml", "multimodal/Cargo.toml"} <= cargo
    assert "multimodal/src/lib.rs" not in cargo
    # Bazel builds the example it declares; undeclared ones select Cargo.
    assert "multimodal/examples/audio_preprocess.rs" not in cargo
    # Published crates' sources select the publish dry run; unpublished ones select nothing.
    assert "decisions/src/lib.rs" in cargo
    assert not {"examples/dynamo-demo-server/src/main.rs", "server/src/lib.rs"} & cargo
    assert {"examples/dynamo-demo-server/Cargo.toml", "server/Cargo.toml"} <= cargo
    # The Cargo compatibility job builds dynamo-parsers, which reads these manifests.
    assert {"parsers/v1/Cargo.toml", "protocols/Cargo.toml"} <= compat
    # The publication lane runs the checker's own tests.
    assert "tools/check_dev_dependencies.py" in conformance
    assert {"parsers/v2/tests/check_structural_tag_xgrammar.py", "conformance/utils/structural-tag-requirements.in",
            "parsers/v2/src/tool_calling/qwen3_coder.rs"} <= compat
    xgrammar_inputs = {"parsers/v2/tests/check_structural_tag_xgrammar.py",
                       "conformance/utils/structural-tag-requirements.in"}
    for target in ("parsers_v1_unit_test", "parsers_v2_structural_tag_xgrammar",
                   "parsers_v2_xgrammar_structural_tag_xgrammar",
                   "parsers_v2_xgrammar_0_2_7_structural_tag_xgrammar"):
        assert xgrammar_inputs <= sources(f"//:{target}"), target
    assert {"parsers/v2/CUSTOM_PARSERS.md"} <= sources("//:parsers_v2_vendor_parser_example")
    reasoning = "parsers/v1/src/reasoning/"
    families = ("gemma4", "granite", "minimax_append_think")
    implementations = {reasoning + family + "_parser.rs" for family in families}
    for family in families:
        private_inputs = sources(f"//:parsers_v1_reasoning_{family}")
        assert private_inputs & implementations == {reasoning + family + "_parser.rs"}
        assert reasoning + "contract.rs" in private_inputs
        assert reasoning + "mod.rs" not in private_inputs
    quote_policy = "parsers/v2/tests/shared/quote_policy.rs"
    for target in ("hermes", "shared", "unit_test", "arbitrary_precision_unit_test"):
        assert quote_policy in sources(f"//:parsers_v2_{target}"), target
    assert "parsers/v2/tests/shared/native_text_allocations.rs" not in sources("//:parsers_v2_hermes")
    assert "parsers/v2/tests/gpt_oss/harmony_continuation_allocations.rs" not in sources("//:parsers_v2_gpt_oss")
    assert "deny.toml" not in conformance | compat
    assert not (cargo | conformance | compat) & {
        ".github/CODEOWNERS", "AGENTS.md", "LICENSE", "README.md",
    }
    assert {"tools/bazel/ci.sh", "tools/bazel/BUILD.bazel"} <= cargo & conformance & compat
    # The CI-coverage tests in the fixture targets read these files.
    assert {"tools/rust.sh", "tools/cargo-tools.env", "parsers/v2/README.md",
            "parsers/v2/CUSTOM_PARSERS.md"} <= conformance
    assert "tools/rust.sh" not in compat
    assert "parsers/v2/README.md" in cargo
    assert {"tools/bazel/requirements.txt"} <= conformance
    assert not {"tools/bazel/requirements-xgrammar-0.2.7.txt",
                "tools/bazel/linux_sandbox_canary.sh", "tools/bazel/tool_test.sh"} & (cargo | conformance | compat)
    assert "multimodal/src/lib.rs" not in conformance


@pytest.mark.parametrize(("run_status", "jobs_ok", "api_error", "expected"), [
    ("missing", True, "", (False, False, False)),
    ("in_progress", True, "", (False, False, False)),
    ("wrong_sha", True, "", (False, False, False)),
    ("completed", False, "", (False, False, False)),
    ("completed", True, "", (True, True, True)),
    ("completed", True, "runs", (False, False, False)),
    ("completed", True, "jobs", (False, False, False)),
])
def test_bazel_previous_results_require_actual_success(tmp_path, run_status, jobs_ok, api_error, expected):
    root = Path(__file__).resolve().parents[3]
    gh = tmp_path / "gh"
    gh.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "query = sys.argv[-1]\n"
        "if '/workflows/ci.yml/runs?' in query:\n"
        "    if os.environ['FAKE_API_ERROR'] == 'runs': sys.exit(1)\n"
        "    status = os.environ['FAKE_RUN_STATUS']\n"
        "    run = dict(id=123, run_attempt=2, run_number=1, head_branch='pull-request/678', event='push',\n"
        "               head_sha=os.environ['CI_PUSH_BEFORE'] if status != 'wrong_sha' else 'b' * 40,\n"
        "               status='completed' if status == 'wrong_sha' else status, conclusion='success')\n"
        "    print(json.dumps({'workflow_runs': [] if status == 'missing' else [run]}))\n"
        "elif '/actions/runs/123/attempts/2/jobs?' in query:\n"
        "    if os.environ['FAKE_API_ERROR'] == 'jobs': sys.exit(1)\n"
        "    outcome = os.environ['FAKE_JOB_OUTCOME']\n"
        "    rust = [dict(name=n, conclusion=outcome) for n in ('Rust checks',)]\n"
        "    print(json.dumps({'jobs': [dict(name='rust', conclusion='success', steps=rust),\n"
        "         dict(name='structural-tag-compat', conclusion='success',\n"
        "              steps=[dict(name='Execute structural-tag contracts', conclusion=outcome)]),\n"
        "         dict(name='conformance-table', conclusion=outcome)]}))\n"
        "else: sys.exit(2)\n"
    )
    gh.chmod(0o755)
    output = tmp_path / "github-output"
    environment = {**os.environ, "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
                   "GITHUB_OUTPUT": str(output), "GITHUB_REPOSITORY": "ai-dynamo/frontend-crates",
                   "GITHUB_REF_NAME": "pull-request/678", "CI_PUSH_BEFORE": "a" * 40,
                   "FAKE_RUN_STATUS": run_status, "FAKE_JOB_OUTCOME": "success" if jobs_ok else "skipped",
                   "FAKE_API_ERROR": api_error}
    result = subprocess.run(["bash", str(root / "tools/bazel/ci.sh"), "previous-results"],
                            cwd=tmp_path, env=environment, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert output.read_text().splitlines() == [
        f"{job}={str(ok).lower()}" for job, ok in zip(("rust", "conformance", "structural_tag_compat"), expected, strict=True)
    ]


@pytest.mark.parametrize(("ref", "pr_number", "expected_save"), [
    ("refs/heads/main", "", "true"),
    ("refs/heads/pull-request/678", "678", "true"),
    ("refs/heads/feature", "", "false"),
])
def test_bazel_cache_plan_separates_main_and_pr_namespaces(tmp_path, ref, pr_number, expected_save):
    root = Path(__file__).resolve().parents[3]
    commands = tmp_path / "commands"
    commands.mkdir()
    curl = commands / "curl"
    curl.write_text(
        "#!/usr/bin/env bash\n"
        "while (($#)); do\n"
        "  if [[ $1 == -o ]]; then output=$2; shift 2; else shift; fi\n"
        "done\n"
        "printf '#!/usr/bin/env bash\\nexit 0\\n' > \"$output\"\n"
    )
    curl.chmod(0o755)
    sha256sum = commands / "sha256sum"
    sha256sum.write_text(
        "#!/usr/bin/env bash\n"
        "if [[ $1 == -c ]]; then read -r expected file; printf '%s: OK\\n' \"$file\"; else /usr/bin/sha256sum \"$@\"; fi\n"
    )
    sha256sum.chmod(0o755)
    runner_temp = tmp_path / "runner"
    runner_temp.mkdir()
    output = tmp_path / "github-output"
    environment = {
        **os.environ,
        "PATH": f"{commands}{os.pathsep}{os.defpath}",
        "RUNNER_TEMP": str(runner_temp),
        "RUNNER_OS": "Linux",
        "GITHUB_EVENT_NAME": "push",
        "GITHUB_REF": ref,
        "GITHUB_SHA": "a" * 40,
        "GITHUB_PATH": str(tmp_path / "github-path"),
        "GITHUB_ENV": str(tmp_path / "github-env"),
        "GITHUB_OUTPUT": str(output),
    }
    result = subprocess.run(["bash", str(root / "tools/bazel/ci.sh"), "plan"], cwd=root,
                            env=environment, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    values = dict(line.split("=", 1) for line in output.read_text().splitlines() if "=" in line)
    assert values["save"] == expected_save
    assert values["main-key"].endswith(f"-main-{'a' * 40}")
    main_prefix = values["main-key"][: -len("a" * 40)]
    version_prefix = "-".join(main_prefix.split("-")[:4]) + "-"
    output_text = output.read_text()
    assert f"main-restore-prefix<<PREFIXES\n{main_prefix}\n{version_prefix}\nPREFIXES" in output_text
    assert values["pr-number"] == pr_number
    if pr_number:
        assert values["pr-key"].endswith(f"-pr-{pr_number}-{'a' * 40}")
        pr_prefix = values["pr-key"][: -len("a" * 40)]
        assert f"pr-restore-prefix<<PREFIXES\n{pr_prefix}\n{version_prefix}\nPREFIXES" in output_text
    else:
        assert values["pr-key"] == ""
        assert values["pr-restore-prefix"] == ""


@pytest.mark.parametrize(("mode", "entries", "deleted"), [
    ("latest", "2026-12-06T10:00:00Z\t101\n2026-12-06T09:00:00Z\t100\n", ["100"]),
    ("all", "2026-12-06T10:00:00Z\t101\n2026-12-06T09:00:00Z\t100\n", ["101", "100"]),
    ("latest", "", []),
])
def test_bazel_pr_cache_cleanup_is_scoped_and_keeps_latest_entry(tmp_path, mode, entries, deleted):
    root = Path(__file__).resolve().parents[3]
    commands = tmp_path / "commands"
    commands.mkdir()
    gh = commands / "gh"
    gh.write_text(
        "#!/usr/bin/env bash\n"
        "printf '%s\\0' \"$@\" >> \"$GH_ARGS\"\n"
        "if [[ \"$*\" == *'--paginate'* ]]; then printf '%s' \"$CACHE_ENTRIES\"; fi\n"
    )
    gh.chmod(0o755)
    args_path = tmp_path / "gh-args"
    environment = {
        **os.environ,
        "PATH": f"{commands}{os.pathsep}{os.defpath}",
        "GH_ARGS": str(args_path),
        "GITHUB_REPOSITORY": "ai-dynamo/frontend-crates",
        "CACHE_ENTRIES": entries,
    }
    result = subprocess.run(["bash", str(root / "tools/bazel/ci.sh"), "prune-pr-cache", "678", mode], cwd=root,
                            env=environment, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    args = args_path.read_bytes().decode().split("\0")
    assert "repos/ai-dynamo/frontend-crates/actions/caches?ref=refs/heads/pull-request/678&per_page=100" in args
    query = args[args.index("--jq") + 1]
    assert 'contains("-pr-678-")' in query
    assert "[.created_at, .id] | @tsv" in query
    assert [argument.rsplit("/", 1)[-1] for argument in args if argument.startswith("repos/ai-dynamo/frontend-crates/actions/caches/")] == deleted


def test_bazel_pr_cache_cleanup_rejects_invalid_scope_and_mode():
    root = Path(__file__).resolve().parents[3]
    for pr_number, mode in (("678;rm", "latest"), ("678", "all-but-one")):
        result = subprocess.run(["bash", str(root / "tools/bazel/ci.sh"), "prune-pr-cache", pr_number, mode],
                                cwd=root, env={**os.environ, "GITHUB_REPOSITORY": "ai-dynamo/frontend-crates"},
                                capture_output=True, text=True)
        assert result.returncode == 2


def test_bazel_main_cache_cleanup_keeps_three_current_version_main_entries(tmp_path):
    root = Path(__file__).resolve().parents[3]
    commands = tmp_path / "commands"
    commands.mkdir()
    gh = commands / "gh"
    gh.write_text(
        "#!/usr/bin/env bash\n"
        "printf '%s\\0' \"$@\" >> \"$GH_ARGS\"\n"
        "if [[ \"$*\" == *'--paginate'* ]]; then\n"
        "  query=''\n"
        "  while (($#)); do if [[ $1 == --jq ]]; then query=$2; shift 2; else shift; fi; done\n"
        "  printf '%s' \"$CACHE_RESPONSE\" | jq -r \"$query\"\n"
        "else\n"
        "  printf '%s\\n' \"${!#}\" >> \"$DELETED_CACHE_IDS\"\n"
        "fi\n"
    )
    gh.chmod(0o755)
    bazel_entries = [
        {"id": 105, "key": "bazel-v3-Linux-9.3.2-lock-main-105", "created_at": "2026-12-08T10:00:00Z"},
        {"id": 104, "key": "bazel-v3-Linux-9.3.2-lock-main-104", "created_at": "2026-12-08T09:00:00Z"},
        {"id": 103, "key": "bazel-v3-Linux-9.3.2-lock-main-103", "created_at": "2026-12-08T08:00:00Z"},
        {"id": 102, "key": "bazel-v3-Linux-9.3.2-lock-main-102", "created_at": "2026-12-08T07:00:00Z"},
        {"id": 101, "key": "bazel-v3-Linux-9.3.2-lock-main-101", "created_at": "2026-12-08T06:00:00Z"},
        {"id": 100, "key": "bazel-v2-Linux-9.3.2-lock-main-old", "created_at": "2026-12-08T05:00:00Z"},
        {"id": 99, "key": "cargo-v3-Linux-main-old", "created_at": "2026-12-08T04:00:00Z"},
        {"id": 98, "key": "bazel-v3-Linux-9.3.2-lock-pr-678-old", "created_at": "2026-12-08T03:00:00Z"},
    ]
    args_path = tmp_path / "gh-args"
    deleted = tmp_path / "deleted-cache-ids"
    environment = {
        **os.environ,
        "PATH": f"{commands}{os.pathsep}{os.defpath}",
        "GH_ARGS": str(args_path),
        "DELETED_CACHE_IDS": str(deleted),
        "GITHUB_REPOSITORY": "ai-dynamo/frontend-crates",
        "CACHE_RESPONSE": json.dumps({"actions_caches": bazel_entries}),
    }
    result = subprocess.run(["bash", str(root / "tools/bazel/ci.sh"), "prune-main-cache"], cwd=root,
                            env=environment, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    args = args_path.read_bytes().decode().split("\0")
    assert "repos/ai-dynamo/frontend-crates/actions/caches?ref=refs/heads/main&per_page=100" in args
    query = args[args.index("--jq") + 1]
    assert 'startswith("bazel-v3-")' in query
    assert 'contains("-main-")' in query
    assert [line.rsplit("/", 1)[-1] for line in deleted.read_text().splitlines()] == ["102", "101"]


def test_bazel_cache_workflow_restores_main_before_pr_and_keeps_cache_failures_nonfatal():
    root = Path(__file__).resolve().parents[3]
    workflow = yaml.safe_load((root / ".github/workflows/ci.yml").read_text())
    job = workflow["jobs"]["bazel-rust"]
    assert job.get("permissions", workflow["permissions"]) == {"contents": "read"}
    assert job["concurrency"] == {"group": "bazel-cache-${{ github.ref }}", "cancel-in-progress": False}
    steps = job["steps"]
    main_restore = next(index for index, step in enumerate(steps) if step.get("id") == "main-cache")
    pr_restore = next(index for index, step in enumerate(steps) if step.get("id") == "pr-cache")
    build_test = next(index for index, step in enumerate(steps) if step.get("name") == "Build and test with Bazel")
    save = next(step for step in steps if step.get("id") == "save-cache")
    assert main_restore < pr_restore < build_test
    assert steps[main_restore]["continue-on-error"] is True
    assert steps[pr_restore]["continue-on-error"] is True
    assert save["continue-on-error"] is True
    assert steps.index(save) > build_test
    assert not any("prune-pr-cache" in step.get("run", "") for step in steps)
    assert not any(job.get("permissions", {}).get("actions") == "write" for job in workflow["jobs"].values())

    cleanup_workflow = yaml.load((root / ".github/workflows/cleanup-bazel-pr-cache.yml").read_text(), Loader=yaml.BaseLoader)
    assert cleanup_workflow["on"]["pull_request"] == {"types": ["closed"]}
    assert cleanup_workflow["on"]["workflow_run"] == {"workflows": ["ci"], "types": ["completed"]}
    assert cleanup_workflow["permissions"] == {"contents": "read"}
    cleanup_job = cleanup_workflow["jobs"]["cleanup"]
    assert cleanup_job["permissions"] == {"actions": "write", "contents": "read"}
    checkout, prune = cleanup_job["steps"]
    assert checkout["with"] == {"ref": "${{ github.workflow_sha }}", "persist-credentials": "false"}
    assert "pull-request/" in cleanup_job["if"] and "main" in cleanup_job["if"]
    assert prune["env"]["GH_TOKEN"] == "${{ github.token }}"
    assert 'mode=all' in prune["run"] and 'mode=latest' in prune["run"]
    assert 'HEAD_BRANCH" == main' in prune["run"]
    assert "prune-main-cache" in prune["run"]
    assert prune["run"].strip().endswith('tools/bazel/ci.sh prune-pr-cache "$PR_NUMBER" "$mode"')


def test_bazel_cargo_machete_version_matches_workflow_pin():
    root = Path(__file__).resolve().parents[3]
    pins = dict(line.split("=", 1) for line in (root / "tools/cargo-tools.env").read_text().splitlines())
    module = (root / "MODULE.bazel").read_text()
    archive = re.search(r'^http_archive\(\n    name = "cargo_machete",\n(.*?)^\)', module, re.S | re.M)
    assert archive is not None
    assert f"/releases/download/v{pins['CARGO_MACHETE_VERSION']}/" in archive[1]


def test_bazel_explicit_tests_match_cargo_test_targets():
    import tomllib
    root = Path(__file__).resolve().parents[3]
    build = (root / "BUILD.bazel").read_text()
    named = {name: body for name, body in re.findall(r"^(\w+) = \{(.*?)\n\}", build, flags=re.S | re.M)}
    for call in re.findall(r"workspace_crate\((.*?)\n\)", build, flags=re.S):
        path = re.search(r'path = "([^"]+)"', call).group(1)
        literal = re.search(r"explicit_tests = \{(.*?)\}", call, flags=re.S)
        reference = re.search(r"explicit_tests = (\w+),", call)
        manifest = tomllib.loads((root / path / "Cargo.toml").read_text())
        cargo = {test["name"]: test["path"] for test in manifest.get("test", [])}
        if literal is None and reference is None:
            assert not cargo or re.search(r"main_only = True", call), path
            continue
        body = literal.group(1) if literal else named[reference.group(1)] if reference else ""
        bazel = dict(re.findall(r'"([^"]+)": "([^"]+)"', body))
        assert bazel == cargo, path


def test_bazel_feature_variants_match_cargo_manifests():
    root = Path(__file__).resolve().parents[3]
    build = (root / "BUILD.bazel").read_text()
    expected = {
        ("tokenizers", "_minimal"): set(),
        ("tokenizers", "_hf"): {"hf"},
        ("parsers/v2", "_minimal"): set(),
        ("parsers/v2", "_minimal_cli"): set(),
    }
    expected_excluded_deps = {
        ("tokenizers", "_minimal"): {"basetenkenizer", "fastokens", "rayon", "tokenizers"},
        ("tokenizers", "_hf"): {"basetenkenizer", "fastokens", "rayon"},
        ("parsers/v2", "_minimal"): {"openai-harmony"},
        ("parsers/v2", "_minimal_cli"): set(),
    }
    expected_excluded_tests = {
        ("tokenizers", "_minimal"): {"kimi_chunked_exactness"},
        ("tokenizers", "_hf"): {"kimi_chunked_exactness"},
        ("parsers/v2", "_minimal"): {"harmony_continuation_allocations"},
        ("parsers/v2", "_minimal_cli"): set(),
    }
    lock = tomllib.loads((root / "Cargo.lock").read_text())
    locked_versions = {
        package["name"]: package["version"]
        for package in lock["package"]
        if package["name"] in {dep for deps in expected_excluded_deps.values() for dep in deps}
    }
    variants = {}
    for call in re.findall(r"workspace_crate\((.*?)\n\)", build, flags=re.S):
        path_match = re.search(r'path = "([^"]+)"', call)
        suffix_match = re.search(r'suffix = "([^"]+)"', call)
        if path_match is None or suffix_match is None:
            continue
        key = (path_match.group(1), suffix_match.group(1))
        if key not in expected:
            continue
        feature_match = re.search(r"crate_features = \[([^\]]*)\]", call)
        features = set(re.findall(r'"([^"]+)"', feature_match.group(1))) if feature_match else set()
        variants[key] = {
            "call": call,
            "features": features,
            "manifest": tomllib.loads((root / key[0] / "Cargo.toml").read_text()),
        }
    assert set(variants) == set(expected)
    for key, expected_features in expected.items():
        variant = variants[key]
        assert variant["features"] == expected_features, key
        cargo_features = set(variant["manifest"].get("features", {})) - {"default"}
        assert expected_features <= cargo_features, key
        excluded = re.search(r"crate_deps_exclude = \[([^\]]*)\]", variant["call"])
        actual_excluded = set(re.findall(r'"([^\"]+)"', excluded.group(1))) if excluded else set()
        expected_labels = {
            f"@@rules_rust++crate+crates//{dep}-{locked_versions[dep]}:{dep}-{locked_versions[dep]}"
            for dep in expected_excluded_deps[key]
        }
        assert actual_excluded == expected_labels, key
        test_selection = re.search(r"tests = \[([^\]]*)\]", variant["call"])
        if key == ("parsers/v2", "_minimal_cli"):
            assert test_selection is not None and not test_selection.group(1).strip(), key
            assert re.search(r"main_only = True", variant["call"]), key
        else:
            assert test_selection is None, key
        test_exclusion = re.search(r"test_exclude = \[([^\]]*)\]", variant["call"])
        actual_excluded_tests = set(re.findall(r'"([^"]+)"', test_exclusion.group(1))) if test_exclusion else set()
        assert actual_excluded_tests == expected_excluded_tests[key], key
        separate_variants = {
            ("tokenizers", "_minimal"),
            ("parsers/v2", "_minimal"),
            ("parsers/v2", "_minimal_cli"),
        }
        if key in separate_variants:
            assert re.search(r"separate_library = True", variant["call"]), key
        if key == ("parsers/v2", "_minimal"):
            assert re.search(
                r'test_binary_env = \{"list_parsers_cli": \{"dynamo-parsers-v2": "parsers_v2_minimal_cli"\}\}',
                variant["call"],
            ), key
            featureless_excluded = {
                test["name"] for test in variant["manifest"].get("test", [])
                if not set(test.get("required-features", [])) <= expected_features
            }
            assert actual_excluded_tests == featureless_excluded, key
            assert "doc_test = False" not in variant["call"], key


def test_cargo_only_conformance_tests_run_in_cargo():
    root = Path(__file__).resolve().parents[3]
    build = (root / "conformance/BUILD.bazel").read_text()
    cargo_only = set(re.findall(r'"(\w+)"', re.search(r"_CARGO_ONLY_TESTS = \[(.*?)\]", build).group(1)))
    script = (root / "tools/rust.sh").read_text()
    cargo_tests = set(re.findall(r"--test (\w+)", re.search(r"cargo_tests=\((.*?)\)", script, re.S).group(1)))
    assert cargo_only and cargo_only <= cargo_tests


def test_bazel_scheduled_and_dispatched_tests_ignore_test_result_cache(tmp_path, linux_ci_commands):
    root = Path(__file__).resolve().parents[3]
    commands = linux_ci_commands
    bazel = commands / "bazel"
    bazel.write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"$*\" == *\"info bazel-testlogs\"* ]]; then printf '%s\\n' \"$BAZEL_TESTLOGS\"; exit 0; fi\n"
        "printf '%s\\n' \"$@\" > \"$BAZEL_ARGS\"\n"
        "printf 'INFO: 1 processes\\nINFO: Elapsed time: 1.0s, Critical Path: 0.1s\\n'\n"
        "printf 'Build completed successfully\\nExecuted 2 out of 5 tests: 2 tests pass.\\n'\n"
    )
    bazel.chmod(0o755)
    runner_temp = tmp_path / "runner"
    runner_temp.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    for event, expected in (("schedule", True), ("workflow_dispatch", True), ("push", False)):
        arguments = tmp_path / f"{event}-arguments"
        environment = {
            **os.environ,
            "PATH": f"{commands}{os.pathsep}{os.defpath}",
            "GITHUB_ACTIONS": "false",
            "GITHUB_EVENT_NAME": event,
            "GITHUB_REF": "refs/heads/pull-request/678",
            "HOME": str(home),
            "RUNNER_TEMP": str(runner_temp),
            "GITHUB_STEP_SUMMARY": str(tmp_path / f"{event}-summary"),
            "BAZEL_ARGS": str(arguments),
            "BAZEL_TESTLOGS": str(tmp_path / "testlogs"),
            "BAZEL_COVERAGE_ARGS": str(tmp_path / f"{event}-coverage-args"),
        }
        result = subprocess.run(["bash", str(root / "tools/bazel/ci.sh"), "test"], cwd=root,
                                env=environment, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
        assert ("--nocache_test_results" in arguments.read_text().splitlines()) is expected
        assert "Ran 2 of 5 test targets; the remaining 3 were unaffected and reused cached results." in (
            tmp_path / f"{event}-summary").read_text()


@pytest.fixture
def linux_ci_commands(tmp_path):
    commands = tmp_path / "commands"
    commands.mkdir()
    sudo = commands / "sudo"
    sudo.write_text("#!/usr/bin/env bash\nprintf '%s\\0' '--CALL--' \"$@\" >> \"$SUDO_ARGS\"\n")
    sudo.chmod(0o755)
    sysctl = commands / "sysctl"
    sysctl.write_text("#!/usr/bin/env bash\nprintf '1\\n'\n")
    sysctl.chmod(0o755)
    readlink = commands / "readlink"
    readlink.write_text("#!/usr/bin/env bash\nprintf 'net:[12345]\\n'\n")
    readlink.chmod(0o755)
    python = commands / "python3"
    python.write_text("#!/usr/bin/env bash\nprintf '%s\\0' \"$@\" >> \"$BAZEL_COVERAGE_ARGS\"\n")
    python.chmod(0o755)
    return commands


def test_bazel_ci_requires_linux_sandbox_and_runs_the_isolation_canary(tmp_path, linux_ci_commands):
    root = Path(__file__).resolve().parents[3]
    commands = linux_ci_commands
    bazel = commands / "bazel"
    bazel.write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"$*\" == *\"info bazel-testlogs\"* ]]; then printf '%s\\n' \"$BAZEL_TESTLOGS\"; exit 0; fi\n"
        "printf '%s\\0' '--CALL--' \"$@\" >> \"$BAZEL_ARGS\"\n"
        "if [[ \"$*\" == *linux_sandbox_canary_test* ]]; then\n"
        "  printf 'INFO: 1 process: 1 linux-sandbox.\\nINFO: Elapsed time: 0.1s, Critical Path: 0.1s\\nBuild completed successfully\\nExecuted 1 out of 1 tests: 1 test passes.\\nlinux-sandbox isolation canary passed\\n'\n"
        "else\n"
        "  printf 'INFO: 1 processes: 1 linux-sandbox.\\nINFO: Elapsed time: 1.0s, Critical Path: 0.1s\\nBuild completed successfully\\nExecuted 2 out of 5 tests: 2 tests pass.\\n'\n"
        "fi\n"
    )
    bazel.chmod(0o755)
    runner_temp = tmp_path / "runner"
    runner_temp.mkdir()
    args_path = tmp_path / "bazel-args"
    environment = {
        **os.environ,
        "PATH": f"{commands}{os.pathsep}{os.defpath}",
        "GITHUB_ACTIONS": "true",
        "GITHUB_WORKSPACE": str(root),
        "GITHUB_EVENT_NAME": "push",
        "GITHUB_REF": "refs/heads/pull-request/678",
        "GITHUB_REPOSITORY": "ai-dynamo/frontend-crates",
        "RUNNER_TEMP": str(runner_temp),
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
        "BAZEL_ARGS": str(args_path),
        "BAZEL_TESTLOGS": str(tmp_path / "testlogs"),
        "BAZEL_COVERAGE_ARGS": str(tmp_path / "coverage-args"),
        "SUDO_ARGS": str(tmp_path / "sudo-args"),
    }
    result = subprocess.run(["bash", str(root / "tools/bazel/ci.sh"), "test"], cwd=root,
                            env=environment, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert b"verify_bazel_fixture_coverage.py\0--testlogs\0" in (tmp_path / "coverage-args").read_bytes()
    sudo_calls = (tmp_path / "sudo-args").read_bytes().decode().split("--CALL--\0")[1:]
    assert [call.split("\0")[:-1] for call in sudo_calls] == [
        ["sysctl", "-w", "kernel.apparmor_restrict_unprivileged_userns=0"],
        ["sysctl", "-w", "kernel.apparmor_restrict_unprivileged_userns=1"],
    ]
    calls = args_path.read_bytes().decode().split("--CALL--\0")[1:]
    assert len(calls) == 2
    for call in calls:
        args = call.split("\0")[:-1]
        assert "--config=hermetic-linux" in args
        assert not any(argument.startswith("--sandbox_block_path=") for argument in args)
    config = (root / ".bazelrc").read_text().splitlines()
    assert "test:hermetic-linux --spawn_strategy=linux-sandbox" in config
    assert "test:hermetic-linux --experimental_use_hermetic_linux_sandbox" in config
    assert "//tools/bazel:linux_sandbox_canary_test" in calls[1]
    assert "--nocache_test_results" in calls[1].split("\0")
    assert any(argument.startswith("--test_env=BAZEL_HOST_TMP_PROBE=") for argument in calls[1].split("\0"))
    assert "--test_env=BAZEL_HOST_NETNS=net:[12345]" in calls[1].split("\0")
    assert f"--test_env=BAZEL_CHECKOUT_PROBE={root / 'README.md'}" in calls[1].split("\0")
    summary = (tmp_path / "summary").read_text()
    assert "Ran 2 of 5 test targets; the remaining 3 were unaffected and reused cached results." in summary
    assert "### Linux sandbox isolation canary" in summary


@pytest.mark.parametrize("summary", ["3 processes: 3 processwrapper-sandbox.", "1 process: 1 processwrapper-sandbox."])
def test_bazel_ci_fails_when_linux_sandbox_falls_back_to_processwrapper(tmp_path, linux_ci_commands, summary):
    root = Path(__file__).resolve().parents[3]
    commands = linux_ci_commands
    bazel = commands / "bazel"
    bazel.write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"$*\" == *\"info bazel-testlogs\"* ]]; then printf '%s\\n' \"$BAZEL_TESTLOGS\"; exit 0; fi\n"
        f"printf 'INFO: {summary}\\n'\n"
        "printf 'INFO: Elapsed time: 0.1s, Critical Path: 0.1s\\nBuild completed successfully\\nExecuted 1 out of 1 tests: 1 test passes.\\nlinux-sandbox isolation canary passed\\n'\n"
    )
    bazel.chmod(0o755)
    runner_temp = tmp_path / "runner"
    runner_temp.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    environment = {
        **os.environ,
        "PATH": f"{commands}{os.pathsep}{os.defpath}",
        "GITHUB_ACTIONS": "true",
        "GITHUB_WORKSPACE": str(root),
        "GITHUB_EVENT_NAME": "push",
        "GITHUB_REF": "refs/heads/pull-request/678",
        "GITHUB_REPOSITORY": "ai-dynamo/frontend-crates",
        "HOME": str(home),
        "RUNNER_TEMP": str(runner_temp),
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
        "BAZEL_TESTLOGS": str(tmp_path / "testlogs"),
        "BAZEL_COVERAGE_ARGS": str(tmp_path / "coverage-args"),
        "SUDO_ARGS": str(tmp_path / "sudo-args"),
    }
    result = subprocess.run(["bash", str(root / "tools/bazel/ci.sh"), "test"], cwd=root,
                            env=environment, capture_output=True, text=True)
    assert result.returncode != 0, result.stdout + result.stderr
    assert "Bazel used processwrapper-sandbox in CI" in result.stderr


def test_bazel_pr_run_prunes_old_action_cache_entries_and_keeps_hits(tmp_path, linux_ci_commands):
    root = Path(__file__).resolve().parents[3]
    commands = linux_ci_commands
    bazel = commands / "bazel"
    bazel.write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"$*\" == *\"info bazel-testlogs\"* ]]; then printf '%s\\n' \"$BAZEL_TESTLOGS\"; exit 0; fi\n"
        "mkdir -p \"$HOME/.cache/frontend-crates-bazel/actions/ac\" \"$HOME/.cache/frontend-crates-bazel/actions/cas\"\n"
        "printf hit > \"$HOME/.cache/frontend-crates-bazel/actions/ac/new-hit\"\n"
        "printf 'INFO: 1 processes\\nINFO: Elapsed time: 1.0s, Critical Path: 0.1s\\n'\n"
        "printf 'Build completed successfully\\nExecuted 2 out of 5 tests: 2 tests pass.\\n'\n"
    )
    bazel.chmod(0o755)
    home = tmp_path / "home"
    cache_root = home / ".cache/frontend-crates-bazel/actions"
    (cache_root / "ac").mkdir(parents=True)
    (cache_root / "cas").mkdir(parents=True)
    old_ac = cache_root / "ac/old-entry"
    old_cas = cache_root / "cas/old-entry"
    old_ac.write_text("old")
    old_cas.write_text("old")
    runner_temp = tmp_path / "runner"
    runner_temp.mkdir()
    environment = {
        **os.environ,
        "PATH": f"{commands}{os.pathsep}{os.defpath}",
        "GITHUB_ACTIONS": "false",
        "HOME": str(home),
        "RUNNER_TEMP": str(runner_temp),
        "GITHUB_EVENT_NAME": "push",
        "GITHUB_REF": "refs/heads/pull-request/678",
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
        "BAZEL_TESTLOGS": str(tmp_path / "testlogs"),
        "BAZEL_COVERAGE_ARGS": str(tmp_path / "coverage-args"),
    }
    result = subprocess.run(["bash", str(root / "tools/bazel/ci.sh"), "test"], cwd=root,
                            env=environment, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert not old_ac.exists()
    assert not old_cas.exists()
    assert (cache_root / "ac/new-hit").read_text() == "hit"


def test_bazel_affected_reports_reverse_dependencies_for_local_changes(tmp_path):
    root = Path(__file__).resolve().parents[3]
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "--initial-branch=main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "ci@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "CI"], cwd=repo, check=True)
    source = repo / "src.rs"
    source.write_text("before\n")
    subprocess.run(["git", "add", "src.rs"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "base"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "update-ref", "refs/remotes/origin/main", "HEAD"], cwd=repo, check=True)
    source.write_text("after\n")

    commands = tmp_path / "commands"
    commands.mkdir()
    bazel = commands / "bazel"
    bazel.write_text(
        "#!/usr/bin/env bash\n"
        "query=\"${@: -1}\"\n"
        "case \"$query\" in\n"
        "  *'source file'*) printf '//:src.rs\\n' ;;\n"
        "  *rdeps*) printf '//:src_test\\n' ;;\n"
        "  *) exit 3 ;;\n"
        "esac\n"
    )
    bazel.chmod(0o755)
    result = subprocess.run(["bash", str(root / "tools/bazel/ci.sh"), "affected"], cwd=repo,
                            env={**os.environ, "PATH": f"{commands}{os.pathsep}{os.defpath}"},
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.splitlines() == ["//:src_test"]


@pytest.mark.parametrize("arguments", [[], ["--baseline", "."], ["--shard-matrix", "--selections", "."]])
def test_ci_accounting_cli_rejects_incomplete_or_mixed_modes(arguments):
    result = subprocess.run([sys.executable, verify_ci_selection.__file__, *arguments],
                            capture_output=True, text=True)
    assert result.returncode == 2
    assert not result.stdout


@pytest.mark.parametrize("fault", [None, "missing", "duplicate", "missing-shard", "extra"])
def test_ci_accounting_rejects_lost_tests_and_incomplete_qualification(fault):
    qualification = sorted(ci_plan.qualification_nodes())
    baseline = [{"selected": ["fixture", "browser", *qualification]}]
    assignments = [{"selected": ["fixture"]}, {"selected": ["browser"]}]
    assignments.extend({"selected": qualification} for _ in range(sum(item["lane"] == "qualification" for item in ci_plan.plan())))
    junit_assignments = []
    for document in assignments:
        cases = "".join(
            f'<testcase><properties><property name="nodeid" value="{node}" /></properties></testcase>'
            for node in document["selected"]
        )
        junit_assignments.append({**document, "junit_xml": f"<testsuite>{cases}</testsuite>"})
    if fault == "missing":
        assignments.pop(0)
        junit_assignments.pop(0)
    elif fault == "duplicate":
        assignments.append({"selected": ["browser"]})
        junit_assignments.append({"selected": ["browser"],
                                  "junit_xml": '<testsuite><testcase><properties><property name="nodeid" value="browser" /></properties></testcase></testsuite>'})
    elif fault == "missing-shard":
        assignments.pop()
        junit_assignments.pop()
    elif fault == "extra":
        assignments.append({"selected": ["uncollected"]})
        junit_assignments.append({"selected": ["uncollected"],
                                  "junit_xml": '<testsuite><testcase><properties><property name="nodeid" value="uncollected" /></properties></testcase></testsuite>'})
    if fault:
        with pytest.raises(ValueError, match="CI selection mismatch"):
            verify_ci_selection.verify(baseline, assignments)
        with pytest.raises(ValueError, match="CI selection mismatch"):
            verify_ci_selection.verify(baseline, junit_assignments)
    else:
        assert verify_ci_selection.verify(baseline, assignments)["unique_tests"] == 2 + len(qualification)
        shards = sum(item["lane"] == "qualification" for item in ci_plan.plan())
        assert verify_ci_selection.verify(baseline, junit_assignments)["passed_tests"] == 2 + shards * len(qualification)
        failed = {"selected": ["fixture"], "junit_xml":
                  '<testsuite><testcase><properties><property name="nodeid" value="fixture" /></properties>'
                  '<failure message="failed" /></testcase></testsuite>'}
        with pytest.raises(ValueError, match="did not succeed"):
            verify_ci_selection.assignment_nodes(failed)


def test_ci_accounting_accepts_bazel_owned_fixture_tests_but_rejects_unowned_tests():
    fixture_node = "conformance/utils/tests/test_sample.py::test_bazel"
    remainder = list(ci_plan.BAZEL_FIXTURE_REMAINDER)
    expected = [fixture_node, "browser", *remainder]
    baseline = [{"selected": expected, "bazel_owned": [fixture_node]}]
    assignments = [{"selected": ["browser", *remainder]}]
    result = verify_ci_selection.verify(baseline, assignments)
    assert result["unique_tests"] == len(expected)
    assert result["test_assignments"] == len(assignments[0]["selected"])

    baseline[0]["selected"].append("conformance/utils/tests/test_sample.py::test_unowned")
    with pytest.raises(ValueError, match="CI selection mismatch"):
        verify_ci_selection.verify(baseline, assignments)

    baseline[0]["selected"].pop()
    assignments[0]["selected"].append(fixture_node)
    with pytest.raises(ValueError, match="also appear in CI assignments"):
        verify_ci_selection.verify(baseline, assignments)


def test_publication_gate_rejects_missing_skipped_failed_or_unrequired_jobs():
    root = Path(__file__).resolve().parents[3]
    jobs = yaml.safe_load((root / ".github/workflows/ci.yml").read_text())["jobs"]
    results = {name: {"result": "success"} for name in jobs["conformance-table"]["needs"]}
    assert set(verify_ci_selection.verify_jobs(results, jobs)["validation_jobs"]) == set(results)
    for name in results:
        for status in ("skipped", "failure", "cancelled", None):
            with pytest.raises(ValueError, match="did not succeed"):
                verify_ci_selection.verify_jobs({**results, name: {"result": status}}, jobs)
        with pytest.raises(ValueError, match="every validation job"):
            verify_ci_selection.verify_jobs({key: value for key, value in results.items() if key != name}, jobs)
        altered = json.loads(json.dumps(jobs))
        altered["conformance-table"]["needs"].remove(name)
        with pytest.raises(ValueError, match="every validation job"):
            verify_ci_selection.verify_jobs(results, altered)


def _plan_receipts():
    # Synthetic test IDs exercise accounting without depending on live model or
    # release counts. Resource tests retain their real IDs to test that contract.
    revision = "a" * 40
    entries = [ci_plan.entry("fixtures", 0, 1), *ci_plan.plan()]
    inventory = {item["lane"]: ([*ci_plan.qualification_nodes()] if item["lane"] == "qualification"
                                 else [f"{item['lane']}::test_{index}" for index in range(5)])
                 for item in entries}
    for name, nodes in inventory.items():
        nodes.extend(f"{ci_plan.TESTS}/{key}" for key in ci_plan.lane_config(name).test_seconds)
    mode = {"include_history": True, "coverage": "exhaustive", "revision": revision}
    whole = sorted({node for nodes in inventory.values() for node in nodes})
    baseline = [{**mode, "scope": None, "group": None, "eligible": whole, "selected": whole}]
    assignments = []
    for item in entries:
        eligible = inventory[item["lane"]]
        group = ci_plan.test_group(item)
        selected = (ci_plan.select_test_group(eligible, item["index"], item["count"], ci_plan.lane_config(item["lane"]))
                    if group else sorted(eligible))
        assignments.append({**mode, "eligible": eligible, "selected": selected, "group": group,
                            "resource_shard": ci_plan.resource_shard(item),
                            "plan": {"id": ci_plan.plan_digest(), "entry": item["id"], "lane": item["lane"],
                                     "index": item["index"], "count": item["count"]}})
    return revision, baseline, assignments


@pytest.mark.parametrize("partition", ["tests", "resources"])
def test_source_owned_group_counts_change_execution_and_accounting_without_workflow_edits(monkeypatch, partition):
    workflow = Path(__file__).resolve().parents[3] / ".github/workflows/ci.yml"
    before_workflow = workflow.read_bytes()
    before_plan = ci_plan.plan()
    before_digest = ci_plan.plan_digest()
    lane = next(lane for lane in ci_plan.LANES if lane.partition == partition)
    monkeypatch.setattr(ci_plan, "LANES", tuple(replace(item, count=item.count + 1) if item == lane else item
                                              for item in ci_plan.LANES))
    assert len(ci_plan.plan()) == len(before_plan) + 1
    assert ci_plan.plan_digest() != before_digest
    revision, baseline, assignments = _plan_receipts()
    result = verify_ci_selection.verify(baseline, assignments, require_history=True, revision=revision)
    assert result["unique_tests"] == len(baseline[0]["selected"])
    assert workflow.read_bytes() == before_workflow
    if partition == "tests":
        nodes = [f"{ci_plan.TESTS}/test_sample.py::test_{index}" for index in range(4)]
        weighted = replace(lane, default_seconds=2, test_seconds={
            "test_sample.py::test_0": 12, "test_sample.py::test_2": 8})
        assert ci_plan.select_test_group(reversed(nodes), 0, 2, weighted) == [nodes[0]]
        assert ci_plan.select_test_group(nodes, 1, 2, weighted) == [nodes[2], nodes[1], nodes[3]]
        assert ci_plan.select_test_group(nodes, 0, 2) == [nodes[0], nodes[2]]
        viewer = ci_plan.lane_config("viewer")
        stale_key = "viewer::test_0[stale-parameter]"
        monkeypatch.setattr(ci_plan, "LANES", tuple(
            replace(item, test_seconds={**item.test_seconds, stale_key: 1}) if item is viewer else item
            for item in ci_plan.LANES
        ))
        digest = ci_plan.plan_digest()
        for document in assignments:
            document["plan"]["id"] = digest
        with pytest.warns(UserWarning, match=r"viewer.*stale-parameter"):
            result = verify_ci_selection.verify(baseline, assignments, require_history=True, revision=revision)
        assert result["unique_tests"] == len(baseline[0]["selected"])


@pytest.mark.parametrize("fault", [None, "latest", "missing-mode", "reduced", "filtered-baseline", "scoped-baseline", "grouped-baseline"])
def test_publication_accounting_requires_complete_exhaustive_history(fault):
    revision, baseline, assignments = _plan_receipts()
    if fault == "latest":
        assignments[0]["include_history"] = False
    elif fault == "missing-mode":
        del baseline[0]["include_history"]
    elif fault == "reduced":
        assignments[0]["coverage"] = "latest-two"
    elif fault == "filtered-baseline":
        baseline[0]["eligible"] = [*baseline[0]["eligible"], "omitted"]
    elif fault == "scoped-baseline":
        baseline[0]["scope"] = "publication"
    elif fault == "grouped-baseline":
        baseline[0]["group"] = "0/2"
    if fault:
        with pytest.raises(ValueError, match="publication"):
            verify_ci_selection.verify(baseline, assignments, require_history=True, revision=revision)
    else:
        assert verify_ci_selection.verify(baseline, assignments, require_history=True, revision=revision)["unique_tests"] == len(baseline[0]["selected"])


@pytest.mark.parametrize("fault", ["missing-entry", "duplicate-entry", "unknown-entry", "stale-plan", "wrong-revision",
                                  "repeat-resource-shard", "wrong-resource-count", "wrong-test-group", "incomplete-group",
                                  "omitted-test", "missing-qualification", "boolean-coordinate"])
def test_publication_plan_rejects_incomplete_or_misidentified_execution(fault):
    revision, baseline, assignments = _plan_receipts()
    qualification = [item for item in assignments if item["plan"]["lane"] == "qualification"]
    grouped = next(item for item in assignments if item["group"])
    if fault == "missing-entry":
        assignments.pop()
    elif fault == "duplicate-entry":
        assignments.append(assignments[0])
    elif fault == "unknown-entry":
        assignments[0]["plan"]["entry"] = "unknown"
    elif fault == "stale-plan":
        assignments[0]["plan"]["id"] = "stale"
    elif fault == "wrong-revision":
        assignments[0]["revision"] = "b" * 40
    elif fault == "repeat-resource-shard":
        # The old counter admitted shard zero repeated once per planned worker.
        for item in qualification:
            item["resource_shard"] = {"index": 0, "count": len(qualification)}
    elif fault == "wrong-resource-count":
        qualification[0]["resource_shard"]["count"] += 1
    elif fault == "wrong-test-group":
        grouped["group"] = "0/999"
    elif fault == "incomplete-group":
        grouped["selected"].pop()
    elif fault == "omitted-test":
        baseline[0]["eligible"] = [*baseline[0]["eligible"], "newly_collected::test_unassigned"]
        baseline[0]["selected"] = baseline[0]["eligible"]
    elif fault == "boolean-coordinate":
        qualification[1]["resource_shard"]["index"] = True
    elif fault == "missing-qualification":
        qualification[0]["eligible"].pop()
        qualification[0]["selected"].pop()
    with pytest.raises(ValueError, match="publication|CI selection mismatch"):
        verify_ci_selection.verify(baseline, assignments, require_history=True, revision=revision)


@pytest.mark.parametrize("fault", [None, "wrong-commit", "latest", "missing-mode", "short-revision"])
def test_publication_gate_binds_history_artifact_to_current_commit(monkeypatch, fault):
    revision = "a" * 40
    metadata = {"revision": revision, "generated_revision": "b" * 40}
    catalog = {"capture_generation": {"mode": "history"}}
    if fault == "wrong-commit":
        metadata["revision"] = "c" * 40
    elif fault == "latest":
        catalog["capture_generation"]["mode"] = "latest"
    elif fault == "missing-mode":
        catalog.clear()
    elif fault == "short-revision":
        revision = "main"
    monkeypatch.setattr(verify_ci_selection, "publication_metadata", lambda _site: metadata)
    monkeypatch.setattr(verify_ci_selection, "runtime_catalog", lambda _site: catalog)
    if fault:
        with pytest.raises(ValueError, match="publication"):
            verify_ci_selection.verify_publication(Path("unused"), revision)
    else:
        assert verify_ci_selection.verify_publication(Path("unused"), revision)["source_revision"] == revision


def _context_repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    cargo = root / "parsers/v2/Cargo.toml"
    cargo.parent.mkdir(parents=True)
    cargo.write_text('[package]\nname="parser"\nversion="1.2.3"\n')
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "add", "parsers"], check=True)
    subprocess.run(["git", "-C", str(root), "-c", "user.name=Fixture", "-c", "user.email=fixture@example.com",
                    "-c", "commit.gpgsign=false", "commit", "-qm", "fixture"], check=True)
    return root


def _commit_context_source(root):
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    subprocess.run(["git", "-C", str(root), "-c", "user.name=Fixture", "-c", "user.email=fixture@example.com",
                    "-c", "commit.gpgsign=false", "commit", "-qm", "updated source"], check=True)


@pytest.mark.parametrize("include_history", [False, True])
def test_publication_context_survives_tag_creation_and_rejects_tampering(tmp_path, monkeypatch, include_history):
    root = _context_repo(tmp_path)
    context = ci_publication_cache.freeze_context(root, include_history=include_history)
    assert context["producer"]["kind"] == "unpublished"
    path = root / ci_publication_cache.CONTEXT
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(context))
    monkeypatch.setenv("CONFORMANCE_PUBLICATION_CONTEXT", str(path))
    # The history inventory has its own existing admission proofs; isolate tag transport here.
    original_output = subprocess.check_output
    monkeypatch.setattr(subprocess, "check_output", lambda command, **kwargs:
        '{}' if "--verify-history" in command else original_output(command, **kwargs))
    before = ci_publication_cache.cache_key(root, "policy", include_history=include_history)
    payload = tmp_path / "payload"
    payload.mkdir()
    catalog = root / "conformance/viewer-catalog.json"
    catalog.write_text(json.dumps({"metadata": {"dynamo_v2_producer": {key: context["producer"][key] for key in ("kind", "crate_version")}}}))
    with tarfile.open(payload / "source-catalogs.tar", "w") as archive:
        for name in (ci_publication_cache.CONTEXT, "conformance/viewer-catalog.json"):
            archive.add(root / name, arcname=name)
    (payload / "native-pages.tar").write_bytes(b"standalone HTML")
    (payload / "conformance-publish").write_bytes(b"matching publisher")
    ci_publication_cache.seal(payload, before)
    assert ci_publication_cache.valid(payload, before)
    subprocess.run(["git", "-C", str(root), "-c", "tag.gpgsign=false", "tag", "dynamo-parsers-v2-v1.2.3"], check=True)
    assert ci_publication_cache.dynamo_version.dynamo_v2_provenance(root)["kind"] == "release"
    assert ci_publication_cache.read_context(root) == context
    assert viewer_catalog._dynamo_v2_display_producer(root) == {"crate_version": "1.2.3", "kind": "unpublished"}
    assert ci_publication_cache.dynamo_version.dynamo_v2_provenance(root, release_refs=context["tags"])["kind"] == "unpublished"
    assert ci_publication_cache.cache_key(root, "policy", include_history=include_history) == before
    restored = tmp_path / "restored"
    subprocess.run(["git", "clone", "-q", "--no-hardlinks", str(root), str(restored)], check=True)
    with tarfile.open(payload / "source-catalogs.tar") as archive:
        archive.extractall(restored, filter="data")
    restored_context = restored / ci_publication_cache.CONTEXT
    assert ci_publication_cache.read_context(restored, path=restored_context) == context
    monkeypatch.setenv("CONFORMANCE_PUBLICATION_CONTEXT", str(restored_context))
    assert ci_publication_cache.cache_key(restored, "policy", include_history=include_history) == before
    original_archive = (payload / "source-catalogs.tar").read_bytes()
    for name in (ci_publication_cache.CONTEXT, "conformance/viewer-catalog.json"):
        target = restored / name
        original_bytes = target.read_bytes()
        target.write_bytes(original_bytes + b"tampered")
        with tarfile.open(payload / "source-catalogs.tar", "w") as archive:
            for member in (ci_publication_cache.CONTEXT, "conformance/viewer-catalog.json"):
                archive.add(restored / member, arcname=member)
        assert not ci_publication_cache.valid(payload, before)
        target.write_bytes(original_bytes)
    (payload / "source-catalogs.tar").write_bytes(original_archive)
    assert ci_publication_cache.valid(payload, before)
    monkeypatch.setenv("CONFORMANCE_PUBLICATION_CONTEXT", str(path))
    with pytest.raises(ValueError, match="generation mode differs"):
        ci_publication_cache.cache_key(root, "policy", include_history=not include_history)
    context["producer"]["kind"] = "release"
    path.write_text(json.dumps(context))
    with pytest.raises(ValueError, match="context identity is invalid"):
        ci_publication_cache.read_context(root)
    context["producer"]["kind"] = "unpublished"
    path.write_text(json.dumps(context))
    cargo = root / "parsers/v2/Cargo.toml"
    cargo.write_text(cargo.read_text() + "# altered source\n")
    with pytest.raises(ValueError, match="context (parser source|sources) changed"):
        ci_publication_cache.read_context(root)


@pytest.mark.parametrize("include_history", [False, True])
def test_local_ci_wrapper_delegates_to_the_shared_runner(tmp_path, include_history):
    root = Path(__file__).resolve().parents[3]
    binary = tmp_path / "python3"
    binary.write_text('#!/bin/sh\nprintf "%s\\n" "$@" >> "$PROBE"\nexit 23\n')
    binary.chmod(0o700)
    environment = {**os.environ, "PATH": str(tmp_path) + ":" + os.environ["PATH"],
                   "PROBE": str(tmp_path / "arguments.json"), "CONFORMANCE_CI_SHARD": "core",
                   "CONFORMANCE_INCLUDE_HISTORY": str(include_history).lower()}
    result = subprocess.run(["bash", str(root / "conformance/utils/check.sh"), "ci"], env=environment)
    assert result.returncode == 23
    arguments = (tmp_path / "arguments.json").read_text().splitlines()
    assert arguments == [str(root / "conformance/utils/src/ci_plan.py"), "--run", "core"]


@pytest.mark.parametrize("command", ["rustc", "rev-parse", "cat-file"])
def test_publication_identity_surfaces_subprocess_diagnostics(tmp_path: Path, command: str) -> None:
    root = _context_repo(tmp_path)
    utils = root / "conformance/utils"
    utils.mkdir(parents=True)
    (utils / "src").symlink_to(Path(__file__).resolve().parents[1] / "src", target_is_directory=True)
    if command == "cat-file":
        subprocess.run(["git", "-c", "tag.gpgsign=false", "tag", "dynamo-parsers-v2-v1.2.3"], cwd=root, check=True)
    diagnostic = f"publication {command} failed"
    script = f"  echo {shlex.quote(diagnostic)} >&2\n  exit 1\n"
    executable = tmp_path / "rustc"
    if command != "rustc":
        git = shutil.which("git")
        assert git is not None
        executable = tmp_path / "git"
        script = (
            f'if [ "$1" = "-C" ] && [ "$3" = {shlex.quote(command)} ]; then\n'
            f"{script}fi\n"
            f'exec {shlex.quote(git)} "$@"\n'
        )
    executable.write_text("#!/bin/sh\n" + script)
    executable.chmod(0o700)
    output = tmp_path / "output"
    environment = {
        **os.environ,
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_WORKSPACE": str(root),
        "GITHUB_OUTPUT": str(output),
        "CONFORMANCE_INCLUDE_HISTORY": "true",
        "CONFORMANCE_PUBLICATION_CONTEXT": str(tmp_path / "context.json"),
    }
    result = subprocess.run([sys.executable, "conformance/utils/src/ci_publication.py", "identify"],
                            cwd=root, env=environment, capture_output=True, text=True)
    assert result.returncode == 1
    assert diagnostic in result.stderr
    assert not output.exists()


def test_only_history_can_replace_public_main_site():
    root = Path(__file__).resolve().parents[3]
    workflow = yaml.safe_load((root / ".github/workflows/ci.yml").read_text())
    assert workflow["env"]["CONFORMANCE_INCLUDE_HISTORY"] == "true"
    assert workflow["env"]["CONFORMANCE_COVERAGE"] == "exhaustive"
    jobs = workflow["jobs"]
    deployment_guard = "${{ github.ref == 'refs/heads/main' }}"
    assert jobs["deploy-pages"]["if"] == deployment_guard
    for step in jobs["conformance-table"]["steps"]:
        if "Pages" in step.get("name", ""):
            assert step["if"] == deployment_guard
    gate_steps = jobs["conformance-table"]["steps"]
    restore = next(i for i, step in enumerate(gate_steps) if step.get("uses") == "./.github/actions/conformance-publication")
    accounting = next(i for i, step in enumerate(gate_steps) if "--baseline" in step.get("run", ""))
    upload = next(i for i, step in enumerate(gate_steps) if "Upload GitHub Pages artifact" == step.get("name"))
    assert restore < accounting < upload
    assert all(flag in gate_steps[accounting]["run"] for flag in ("--require-history", "--publication", "--revision"))
    deploy_steps = jobs["deploy-pages"]["steps"]
    deployment = next(i for i, step in enumerate(deploy_steps) if step.get("id") == "deployment")
    smoke = next(i for i, step in enumerate(deploy_steps) if "ci_publication.py delivery" in step.get("run", ""))
    admission = next(i for i, step in enumerate(deploy_steps) if "ci_publication.py current" in step.get("run", ""))
    assert admission < deployment < smoke
    for index in (deployment, smoke):
        assert deploy_steps[index]["if"] == "${{ steps.current.outputs.current == 'true' }}"
    evidence = deploy_steps[-1]
    assert evidence["if"] == "${{ always() }}"
    assert evidence["with"]["if-no-files-found"] == "error"
    assert deploy_steps[smoke]["env"]["PUBLICATION_URL"] == "${{ steps.deployment.outputs.page_url }}"
    assert deploy_steps[smoke]["env"]["CONFORMANCE_DELIVERY_REPORT"] == "${{ runner.temp }}/conformance-delivery.json"
    assert jobs["deploy-pages"]["concurrency"]["cancel-in-progress"] is False
    for job_name, target in (("pages-build", "ci_publication.py identify"), ("conformance-table", "--job-results")):
        steps = jobs[job_name]["steps"]
        install = next(i for i, step in enumerate(steps) if "ci_plan.py --setup" in step.get("run", ""))
        invocation = next(i for i, step in enumerate(steps) if target in step.get("run", ""))
        assert install < invocation


@pytest.mark.parametrize("script,phase", [("ci_publication_cache.py", "identify"), ("ci_publication_finalize.py", "collect")])
def test_publication_tools_bootstrap_without_site_packages(script, phase):
    root = Path(__file__).resolve().parents[3]
    result = subprocess.run([sys.executable, "-S", f"conformance/utils/src/{script}", "--help"],
                            cwd=root, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert phase in result.stdout


def test_sealed_release_context_qualifies_a_shallow_checkout(tmp_path):
    root = _context_repo(tmp_path)
    subprocess.run(["git", "-C", str(root), "-c", "tag.gpgsign=false", "tag", "dynamo-parsers-v2-v1.2.3"], check=True)
    context = ci_publication_cache.freeze_context(root)
    assert context["producer"]["kind"] == "release"
    (root / "unrelated.json").write_bytes(b"{}\n")
    subprocess.run(["git", "-C", str(root), "add", "unrelated.json"], check=True)
    subprocess.run(["git", "-C", str(root), "-c", "user.name=Fixture", "-c", "user.email=fixture@example.com",
                    "-c", "commit.gpgsign=false", "commit", "-qm", "documentation"], check=True)
    restored = tmp_path / "shallow"
    subprocess.run(["git", "clone", "-q", "--depth=1", root.as_uri(), str(restored)], check=True)
    missing = subprocess.run(["git", "-C", str(restored), "cat-file", "-e", context["producer"]["release_commit"]], capture_output=True)
    assert missing.returncode != 0
    path = restored / ci_publication_cache.CONTEXT
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(context))
    assert ci_publication_cache.read_context(restored, path=path) == context


@pytest.mark.parametrize("workspace_path", [None, "Cargo.toml", "Cargo.lock"])
def test_capture_provenance_distinguishes_release_from_exact_current_source(tmp_path, workspace_path):
    root = _context_repo(tmp_path)
    subprocess.run(["git", "-C", str(root), "-c", "tag.gpgsign=false", "tag", "dynamo-parsers-v2-v1.2.3"], check=True)
    version = ci_publication_cache.dynamo_version
    released = version.dynamo_v2_provenance(root)
    assert released["kind"] == "release"
    if workspace_path:
        (root / workspace_path).write_text("# changed workspace build input\n")
        _commit_context_source(root)
    recorded = version.dynamo_v2_provenance(root)
    assert recorded["kind"] == ("unpublished" if workspace_path else "release")
    assert version.validate_capture_provenance(root, recorded) == version.compact_capture_origin(recorded)
    if workspace_path:
        with pytest.raises(ValueError, match="source does not match release tag"):
            version.validate_capture_provenance(root, released)


@pytest.mark.parametrize("source_path", [
    "parsers/v1/src/lib.rs",
    "parsers/v2/src/lib.rs",
    "protocols/src/lib.rs",
    "parsers/v2/Cargo.toml",
])
def test_capture_provenance_rejects_changed_released_parser_source(tmp_path, monkeypatch, source_path):
    root = _context_repo(tmp_path)
    subprocess.run(["git", "-C", str(root), "-c", "tag.gpgsign=false", "tag", "dynamo-parsers-v2-v1.2.3"], check=True)
    source = root / source_path
    source.parent.mkdir(parents=True, exist_ok=True)
    comment = "//" if source.suffix == ".rs" else "#"
    source.write_text((source.read_text() if source.exists() else "") + f"\n{comment} changed parser source\n")
    _commit_context_source(root)
    monkeypatch.setenv("CONFORMANCE_DYNAMO_V2_LABEL", "current")
    version = ci_publication_cache.dynamo_version
    recorded = version.dynamo_v2_provenance(root)
    assert recorded["kind"] == "unpublished"
    with pytest.raises(ValueError, match="already released with different source"):
        version.validate_capture_provenance(root, recorded)
    manifest = root / "parsers/v2/Cargo.toml"
    manifest.write_text(manifest.read_text().replace('version="1.2.3"', 'version="1.2.4"'))
    _commit_context_source(root)
    bumped = version.dynamo_v2_provenance(root)
    assert version.validate_capture_provenance(root, bumped) == version.compact_capture_origin(bumped)


@pytest.mark.parametrize("field,value", [
    ("source_sha256", "0" * 64),
    ("git_head_tree", "0" * 40),
    ("kind", "release"),
])
def test_unpublished_capture_provenance_rejects_tampering(tmp_path, field, value):
    root = _context_repo(tmp_path)
    subprocess.run(["git", "-C", str(root), "-c", "tag.gpgsign=false", "tag", "dynamo-parsers-v2-v1.2.3"], check=True)
    (root / "Cargo.lock").write_text("version = 4\n")
    version = ci_publication_cache.dynamo_version
    recorded = version.dynamo_v2_provenance(root)
    assert recorded["kind"] == "unpublished"
    recorded[field] = value
    with pytest.raises(ValueError, match="source identity"):
        version.validate_capture_provenance(root, recorded)


@pytest.mark.parametrize("source_path", ["parsers/v2/src/lib.rs", "parsers/v2/Cargo.toml", "Cargo.lock"])
def test_capture_provenance_binds_fingerprint_to_producing_commit(tmp_path, source_path):
    root = _context_repo(tmp_path)
    version = ci_publication_cache.dynamo_version
    source = root / source_path
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text((source.read_text() if source.exists() else "") + "\n# changed source\n")
    recorded = version.dynamo_v2_provenance(root)
    assert recorded["source_sha256"] == version.source_fingerprint(root)
    with pytest.raises(ValueError, match="Git commit/source fingerprint mismatch"):
        version.validate_capture_provenance(root, recorded)
    _commit_context_source(root)
    # Even after committing, the valid digest cannot be paired with the old revision.
    with pytest.raises(ValueError, match="Git commit/source fingerprint mismatch"):
        version.validate_capture_provenance(root, recorded)
    committed = version.dynamo_v2_provenance(root)
    assert version.validate_capture_provenance(root, committed) == version.compact_capture_origin(committed)
