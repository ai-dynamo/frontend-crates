# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Isolated checkout identity for synthetic fixture-extraction tests."""

from pathlib import Path
import base64
import copy
import gzip
import json
import re
import shutil
import subprocess
from types import SimpleNamespace
from urllib.parse import urlsplit
import capture_sources
import extract_fixtures
import unified_archives
import unified_history
import viewer_catalog
import hashlib
import os
import tempfile
from functools import lru_cache
import migrate_capture_sources
from verify_publication_transport import Decoder, read_index, runtime_catalog
from capture_versions import capture_release_sort_key
from normalized_yaml import NATIVE_LATEST_LABEL
from verify_publication_transport import runtime_catalog
from collections import defaultdict
from unified_tools import unified_tools


REPO = Path(__file__).resolve().parents[3]


def copy_publication_modules(root):
    tools = Path(capture_sources.__file__).parent
    # Status subprocesses need the eager validator dependencies before selecting a source mode.
    for name in (
        'capture_sources.py',
        'normalized_yaml.py',
        'ci_publication_cache.py',
        'dynamo_version.py',
        'capture_versions.py',
        'verify_publication_transport.py',
        'yaml_fast.py',
        'unified_archives.py',
        'execution_manifests.py',
        'capture_stimulus.py',
        'fixture_disposition.py',
        'unified_taxonomy.py',
        'null_cases.py',
        'schema_cases.py',
        'glm47_schema_cases.json',
        'numeric_cases.py',
        'markers.py',
        'impls.py',
        'viewer_codec.py',
        'parser_families.yaml',
    ):
        target = root / "conformance/utils/src" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(tools / name, target)


def prepare_isolated_publication(root, history, view, monkeypatch, publisher, *, mode, metadata=None,
                                 retained_history_only=False):
    """Exercise both source modes against the same tiny, verified synthetic dataset."""
    copy_publication_modules(root)
    (root / "index.html").write_bytes(b"<head></head><body></body>")
    (root / "conformance/CONFORMANCE_v2.html").write_bytes(b'<a href="../">Viewer</a>')
    (root / "conformance/fixtures-manifest.json").write_bytes(b'{"shards":[]}\n')
    subprocess.run(["git", "init", str(root)], check=True, capture_output=True)
    original_run = subprocess.run
    view.mkdir()

    def build_catalog(command, **kwargs):
        if any(str(value).endswith("viewer_catalog.py") for value in command):
            generation = json.loads((view / "conformance/capture-generation.json").read_bytes())
            if not unified_archives.paths(view / capture_sources.STORE):
                unified_archives.pack(view / capture_sources.STORE, unified_history.CAPTURE_DIRECTORY_RE,
                                      unified_history._capture_release_sort_key)
            versions = ["0.5.0", "0.5.2"] if mode == "history" else ["0.5.2"]
            manifest_path = view / "conformance/fixtures-manifest.json"
            manifest_bytes = manifest_path.read_bytes()
            manifest = json.loads(manifest_bytes)
            archives = []
            catalog = fixture_catalog(view, {"capture_generation": generation,
                "metadata": copy.deepcopy(metadata or {"unified_capture_policy": {"vllm_rust": {"mode": "stream"}}}),
                "sources": {"archives": archives, "lineage": generation["lineage"], "candidates": [
                    {"mode": "unified", "implementation": "vllm_rust", "version": version,
                     "capture_families": ["gemma4"], "native_unified_families": ["gemma4"],
                     "has_captured_results": True} for version in versions]}})
            if (view / capture_sources.DATASETS).is_file():
                _inventory, _documents, indexed = viewer_catalog._native_catalog_document_index(view / capture_sources.STORE)
                catalog["sources"]["history_datasets"] = viewer_catalog._history_dataset_sources(
                    view, catalog["sources"]["unified"], indexed, catalog["metadata"])
                (view / "conformance/viewer-catalog.json").write_bytes(capture_sources.encoded(catalog))
            manifest["shards"] = [row for row in manifest["shards"] if row.get("format") != "unified-history"]
            manifest_path.write_bytes(capture_sources.encoded(manifest))
            return SimpleNamespace(returncode=0)
        return original_run(command, **kwargs)

    with monkeypatch.context() as patch:
        # Supply synthetic catalog metadata; source discovery and admission stay real.
        patch.setattr(subprocess, "run", build_catalog)
        patch.delenv("CONFORMANCE_DOCUMENT_LOCK", raising=False)
        patch.delenv("CONFORMANCE_PUBLICATION_CONTEXT", raising=False)
        patch.setenv("CONFORMANCE_CONVERSION_CACHE", str(root / "build/conformance-cache"))
        capture_sources.prepare(root, view, include_history=mode == "history",
                                history_source=history if mode == "history" else None, publisher=str(publisher),
                                retained_history_only=retained_history_only)


def configure_extractor_root(root, monkeypatch, *, manifest_path=None):
    # ROOT selects current versus historical storage and supplies release metadata.
    # Partial path patches can accidentally materialize the real checkout instead.
    package = root / "parsers/v2/Cargo.toml"
    package.parent.mkdir(parents=True, exist_ok=True)
    package.write_bytes((REPO / "parsers/v2/Cargo.toml").read_bytes())
    conformance = root / "conformance"
    fixtures = conformance / "fixtures"
    history = conformance / "fixtures-unified-v2"
    fixtures.mkdir(parents=True, exist_ok=True)
    history.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(extract_fixtures, "ROOT", root)
    monkeypatch.setattr(extract_fixtures, "MANIFEST_PATH", manifest_path or conformance / "fixtures-manifest.json")
    monkeypatch.setattr(extract_fixtures, "FIXTURES_DIR", fixtures)
    monkeypatch.setattr(extract_fixtures, "HISTORY_DIR", history)


ROOT = Path(__file__).resolve().parents[3]


@lru_cache(maxsize=1)
def publisher_binary():
    configured = os.environ.get("CONFORMANCE_PUBLISHER")
    if configured:
        binary = Path(configured).resolve(strict=True)
    else:
        subprocess.run(["cargo", "build", "--locked", "--release", "-p", "conformance-publisher"], cwd=ROOT, check=True)
        binary = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target")) / "release/conformance-publish"
    return binary


def publish(root, destination, *, workers="auto", extra=(), check=True, revision="a" * 40):
    environment = dict(os.environ)
    if root.resolve() != ROOT:
        environment.pop("CONFORMANCE_PUBLICATION_CONTEXT", None)
    try:
        return subprocess.run([str(publisher_binary()), "--root", str(root), "--output", str(destination), "--revision", revision,
                              "--workers", str(workers), *extra], cwd=ROOT, env=environment, capture_output=True, text=True, check=check, timeout=4500)
    except subprocess.CalledProcessError as error:
        error.add_note(error.stderr)
        raise


def fixture_catalog(root, catalog):
    if root.resolve() == ROOT:
        raise ValueError("synthetic catalogs cannot replace maintained catalogs")
    store = root / "conformance/fixtures-unified-v2"
    if not unified_archives.paths(store):
        # Historical test builders remain sparse; publication fixtures use the permanent format.
        with tempfile.TemporaryDirectory(
            prefix="native-fixture-", dir=root.parent
        ) as temporary:
            sparse = Path(temporary) / "sparse"
            store.rename(sparse)
            migrate_capture_sources.convert_snapshots(sparse, store, Path(temporary))
    catalog = copy.deepcopy(catalog)
    catalog.setdefault("schema", 1)
    catalog.setdefault("snapshot", "fixture")
    catalog["sources"].setdefault("archives", [])
    catalog["sources"].setdefault("candidates", [])
    catalog["sources"]["unified"] = viewer_catalog._unified_records(root)
    catalog.setdefault("metadata", {}).setdefault("tabs", [])
    catalog["metadata"].setdefault("source_hashes", {})
    if "unified_aliases" not in catalog["metadata"]:
        aliases = {"canonical": {}, "owners": {}, "families": {}}
        for path in sorted(store.glob("families/*/inputs_and_golden.yaml")):
            for case in unified_history.load_yaml(path)["cases"].values():
                if case["lifecycle"] != "active":
                    continue
                scenario = case["scenario"]
                aliases["canonical"][scenario] = case["display_id"].removeprefix("UNIFIED.")
                for label in [case["display_id"], *case["historical_ids"]]:
                    owners = aliases["owners"].setdefault(label.removeprefix("UNIFIED."), [])
                    if scenario not in owners:
                        owners.append(scenario)
        catalog["metadata"]["unified_aliases"] = aliases

    catalog.pop("revision", None)
    catalog["revision"] = hashlib.sha256(
        json.dumps(catalog, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    conformance = root / "conformance"
    (root / "index.html").write_bytes(b"<head></head><body></body>")
    (conformance / "CONFORMANCE_v2.html").write_bytes(b'<a href="../">Viewer</a>')
    (conformance / "fixtures-manifest.json").write_text('{"shards":[]}\n')
    (conformance / "viewer-catalog.json").write_text(json.dumps(catalog))
    (conformance / "viewer-unified-catalog.json").write_text(
        json.dumps(viewer_catalog.unified_projection(catalog))
    )
    return catalog


def native_snapshots(root, destination, catalog, *, workers="auto"):
    root, destination = Path(root), Path(destination)
    if root.resolve() != ROOT:
        fixture_catalog(root, catalog)
    publish(root, destination, workers=workers)
    return proof_catalog(root, destination)


def proof_catalog(root, destination, *, source_resources=None):
    catalog = runtime_catalog(destination)
    if source_resources is None:
        source_catalog = (capture_sources.current_catalog(Path(root))
                          if catalog.get("capture_generation", {}).get("mode") == "latest" else
                          json.loads((Path(root) / "conformance/viewer-catalog.json").read_bytes()))
        source_resources = source_catalog["sources"]["unified"]
    catalog["proof_original_unified"] = source_resources
    return catalog


def snapshot_bytes(destination, resource, decoder=None):
    decoder = decoder or Decoder(Path(destination).resolve())
    recipe = read_index(Path(destination).resolve(), resource["recipe_index"])[resource["path"]]
    return decoder.reconstruct(recipe)


ROOT = Path(__file__).resolve().parents[3]


def latest_capture_version(versions):
    versions = set(versions)
    return NATIVE_LATEST_LABEL if NATIVE_LATEST_LABEL in versions else max(versions, key=capture_release_sort_key)


def capture_releases(site, family=None):
    catalog = runtime_catalog(site)
    versions = {}
    for resource in catalog['sources']['unified']:
        if (resource['kind'] == 'resolved-capture'
                and (family is None or resource.get('family') == family
                     or family in resource.get('families', []))):
            versions.setdefault(resource['implementation'], set()).add(resource['version'])
    return {implementation: sorted(releases - {NATIVE_LATEST_LABEL}, key=capture_release_sort_key)
            + ([NATIVE_LATEST_LABEL] if NATIVE_LATEST_LABEL in releases else [])
            for implementation, releases in versions.items()}


def history_request_contract(site, identities):
    """Return transport paths allowed for selected captures' non-embedded families."""
    site = Path(site)
    html = (site / "index.html").read_text()
    payload = json.loads(re.search(r'id="conformance-embedded">(.*?)</script>', html, re.S).group(1))
    embedded = json.loads(gzip.decompress(base64.b64decode(payload["catalog"]["bytes"])))
    catalog = json.loads(gzip.decompress((site / "conformance/viewer-resolved-catalog.json.gz").read_bytes()))
    current = embedded["capture_generation"]["current"]
    implementations = {capture["implementation"] for capture in current}
    embedded_ids = {f"{implementation}@{latest_capture_version(capture['version'] for capture in current if capture['implementation'] == implementation)}"
                    for implementation in implementations}
    # Native Latest embeds each family's current capture, which may span
    # several crate versions. Other producers retain their existing routing.
    embedded_ids.update(f"{capture['implementation']}@{capture['version']}"
                        for capture in current if capture["implementation"] == "dynamo_v2")
    embedded_families = {resource["family"] for resource in embedded["sources"]["unified"]
                         if resource["kind"] == "inputs-and-golden"}
    candidates = catalog["sources"]["candidates"]
    dynamo = {item["version"]: item for item in candidates if item["implementation"] == "dynamo_v2"}
    latest_dynamo = dynamo.get(latest_capture_version(dynamo)) if dynamo else None
    resources = catalog["sources"]["unified"]
    required_families = set()
    selected_resources = {}
    for identity in identities:
        implementation, version = identity.split("@", 1)
        if implementation == "dynamo":
            implementation = "dynamo_v2"
            identity = f"{implementation}@{version}"
        grouped = ((implementation in {"dynamo_v1", "dynamo_v1_jail"} and (version == "Latest" or version.endswith(".x")))
                   or (implementation == "dynamo_v2" and version == "Latest"))
        if grouped:
            family_versions = {}
            if version == "Latest":
                family_versions = {row["family"]: row["version"] for row in current if row["implementation"] == implementation}
            else:
                blockers = catalog["metadata"]["unified_capture_policy"][implementation]["source_blockers"]
                major_candidates = [item for item in candidates
                                    if item["implementation"] == implementation
                                    and item["version"].split(".")[0] == version.split(".")[0]]
                for item in sorted(major_candidates, key=lambda item: (
                    item["version"] not in blockers and not item.get("source_blocker")
                    and item.get("has_captured_results") is not False,
                    unified_history._capture_release_sort_key(item["version"]),
                )):
                    family_versions.update(dict.fromkeys(item["capture_families"], item["version"]))
            families = (set(family_versions) if implementation == "dynamo_v2" else
                        {family for item in resources if item["kind"] == "inputs-and-golden"
                         for family in item.get("families", [item.get("family")])})
        else:
            candidate = next(item for item in candidates
                             if item["implementation"] == implementation and item["version"] == version)
            families = set(candidate.get("capture_families") or ())
            if implementation == "dynamo_v2":
                families.intersection_update(latest_dynamo.get("native_unified_families") or ())
            family_versions = dict.fromkeys(families, version)
        for family in families:
            version = family_versions.get(family)
            if version is not None and f"{implementation}@{version}" in embedded_ids and family in embedded_families:
                continue
            required_families.add(family)
            input_resource = next((item for item in resources
                                   if item["kind"] == "inputs-and-golden" and item["family"] == family), None)
            if input_resource:
                selected_resources[input_resource["path"]] = input_resource
            if version is None:
                continue
            packed = next((item for item in resources if item["kind"] == "resolved-capture"
                           and item["implementation"] == implementation and item["version"] == version
                           and (item.get("family") == family or family in item.get("families", ()))), None)
            if packed is None and version != NATIVE_LATEST_LABEL:
                packed = next((item for item in sorted(
                    (item for item in resources if item["kind"] == "history" and item["family"] == family
                     and item["implementation"] == implementation
                     and unified_history._capture_release_sort_key(item["version"])
                     <= unified_history._capture_release_sort_key(version)),
                    key=lambda item: unified_history._capture_release_sort_key(item["version"]), reverse=True)), None)
            if packed:
                selected_resources[packed["path"]] = packed
    allowed_paths, required_indexes = set(), set()
    for resource in selected_resources.values():
        allowed_paths.add(resource["path"])
        recipe = resource.get("recipe_index")
        if not recipe:
            continue
        required_indexes.add(recipe["path"])
        allowed_paths.add(recipe["path"])
        index = json.loads(gzip.decompress((site / recipe["path"]).read_bytes()))
        packed_resource = index["resources"].get(resource["path"], {})
        for chunk in packed_resource.get("chunks", ()):
            pack = chunk.get("pack", {}).get("path")
            if pack:
                allowed_paths.add(pack)
    return required_families, allowed_paths, required_indexes


def assert_viewer_data_matches_history(site, requests, identities):
    families, allowed, required_indexes = history_request_contract(site, identities)
    actual = {urlsplit(path).path.split("/conformance/viewer-data/", 1)[-1]
              for path in requests if "/conformance/viewer-data/" in urlsplit(path).path}
    allowed_suffixes = {path.split("viewer-data/", 1)[-1] for path in allowed}
    required_suffixes = {path.split("viewer-data/", 1)[-1] for path in required_indexes}
    assert actual <= allowed_suffixes, {"unexpected": sorted(actual - allowed_suffixes), "allowed_families": sorted(families)}
    assert required_suffixes <= actual, {"missing_history_resources": sorted(required_suffixes - actual), "families": sorted(families)}
    return actual


def identity_for_key(catalog, key):
    if key.startswith("dynamo@"):
        implementation = catalog["metadata"]["selection_policy"]["unified"]["reference"]
        return f"{implementation}@{key.split('@', 1)[1]}"
    if "@" in key:
        return key
    if key != "dynamo":
        raise ValueError(f"unversioned selection key is not the Unified reference: {key}")
    implementation = catalog["metadata"]["selection_policy"]["unified"]["reference"]
    latest = latest_capture_version(item["version"] for item in catalog["sources"]["candidates"]
                                    if item["implementation"] == implementation)
    return f"{implementation}@{latest}"


def retained_source_bytes(store_root: Path, resource: dict) -> bytes:
    """Read a catalog resource through its checkout or store owner."""
    if resource["path"].startswith("conformance/"):
        data = historical_source_bytes(store_root.parent.parent, resource["path"])
    else:
        data = unified_archives.read_source(store_root, resource)
    if len(data) != resource["size"] or hashlib.sha256(data).hexdigest() != resource["sha256"]:
        raise ValueError("retained source identity mismatch")
    return data


def historical_source_bytes(root: Path, path: str) -> bytes:
    """Resolve original-member aliases from the verified history source."""
    if (root / path).is_file():
        return capture_sources.read(root, path)
    declaration = root / capture_sources.DATASETS
    if declaration.is_file():
        for dataset in reversed(json.loads(declaration.read_bytes())):
            candidate = capture_sources.relative(dataset["root"]) + "/" + capture_sources.relative(path)
            if (root / candidate).is_file():
                return capture_sources.read(root, candidate)
    # The session fixture verifies the evidence inventory once. Reuse that
    # member index, then let the shared reader verify the selected archive.
    inventory = capture_sources.verify(root)
    source_root = root
    member_path = (path.removeprefix(capture_sources.STORE + "/")
                   if path.startswith(capture_sources.STORE + "/") else path.removeprefix("conformance/"))
    if inventory["schema"] == 1:
        matches = [(archive, member) for archive in inventory["files"]
                   for member in archive.get("members", []) if member["path"] in {path, member_path}]
        if len(matches) != 1:
            raise ValueError(f"original resource must have one retained owner: {path}")
        archive, member = matches[0]
        archive_path = archive["path"]
        if archive_path.startswith(capture_sources.STORE + "/"):
            source_root = root / capture_sources.STORE
            archive_path = archive_path.removeprefix(capture_sources.STORE + "/")
        resource = {**member, "archive": {"path": archive_path,
                                           **{key: archive[key] for key in ("sha256", "size")}}}
    else:
        source_root = root / capture_sources.STORE
        resources = unified_archives.inventory(source_root)
        matches = [resource for resource in resources
                   if resource["path"] == member_path and "archive" in resource]
        if len(matches) != 1:
            raise ValueError(f"original resource must have one retained owner: {path}")
        resource = matches[0]
    return unified_archives.read_source(source_root, resource)


def run_node_contract(filename: str, *arguments: str) -> str:
    environment = {key: os.environ[key] for key in ("PATH", "LANG", "LC_ALL") if key in os.environ}
    result = subprocess.run(
        ["node", str(ROOT / "conformance/viewer" / filename), *arguments],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def colorize_markup(text: str, family: str, markers: dict) -> str:
    environment = {key: os.environ[key] for key in ("PATH", "LANG", "LC_ALL") if key in os.environ}
    driver = "const mc=require(process.argv[1]);const p=JSON.parse(require('fs').readFileSync(0,'utf8'));process.stdout.write(mc.colorizeMarkup(p.text,p.family,p.markers));"
    result = subprocess.run(
        ["node", "-e", driver, str(ROOT / "conformance/utils/src/assets/colorize.js")],
        input=json.dumps({"text": text, "family": family, "markers": markers}),
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout


def semantic_key(case):
    request = case.get("request", case)
    golden = case["golden"]
    if isinstance(golden, dict):
        golden = golden["assembled"]
    return json.dumps({
        "input": request["input"],
        "init": request["init"],
        "tools": request.get("tools") if request.get("tools") is not None else unified_tools(),
        "golden": golden,
        "chunks": request.get("chunks", case.get("input_chunks")),
        "finish_reason": request.get("finish_reason", "stop"),
    }, sort_keys=True)


def assert_unique_behaviour(family, cases, *, retained_archives=None):
    retained_archives = retained_archives or {}
    entries = list(cases.items()) if isinstance(cases, dict) else list(cases)
    seen_ids = set()
    seen_semantics = defaultdict(list)
    active_ids = set()
    retired_ids = []
    for case_id, case in entries:
        assert case_id not in seen_ids, f"{family}: reused authored case ID {case_id}"
        seen_ids.add(case_id)
        if case.get("lifecycle") == "retired":
            retired_ids.append(case_id)
            continue
        active_ids.add(case_id)
        seen_semantics[semantic_key(case)].append(case_id)
    assert set(retained_archives) <= active_ids, f"{family}: exception has no active authored case"
    for case_id, binding in retained_archives.items():
        assert all(binding.get(field) for field in ("purpose", "input_source", "capture_source", "version")), (
            f"{family}/{case_id}: retained archive exception requires source and version binding")
    duplicates = [names for names in seen_semantics.values() if len(names) > 1]
    for names in duplicates:
        canonical = [name for name in names if name not in retained_archives]
        assert len(canonical) <= 1, f"{family}: scenarios with identical behaviour: {names}"
    return {"family": family, "active_cases": len(active_ids), "retired_cases": retired_ids, "exact_duplicates": duplicates,
            "retained_archive_exceptions": retained_archives}
