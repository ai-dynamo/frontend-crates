# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Serve one native publication shared by browser workers."""
import fcntl
from collections import defaultdict, deque
import json
import os
import re
import shutil
import sys
import threading
import uuid
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import pytest

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "conformance/utils/src"
FAMILY_ROOT = REPO / "conformance/fixtures-unified-v2/families"
_CROSS_FAMILY_FIXTURE_TESTS = {
    "test_cross_family_contract_rejects_prose_only_recipient_case",
    "test_cross_family_contract_rejects_single_family_mutations",
    "test_dsml_eof_contract_rejects_invented_success_or_changed_body",
    "test_original_stores_validate_all_retained_yaml",
}
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(Path(__file__).parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent))
from fixture_test_support import publish
from verify_publication_transport import materialize_embedded, publication_metadata, runtime_catalog

import unified_history  # noqa: E402
import unified_archives
import capture_sources
import ci_plan


@pytest.fixture(scope="session")
def history_source():
    configured = os.environ.get("CONFORMANCE_HISTORY_SOURCE", str(capture_sources.default_history(REPO)))
    source = Path(configured).resolve(strict=True)
    pin = capture_sources.history_pin(REPO, source)
    capture_sources.verify(source, pin)
    return source


@pytest.fixture(scope="session")
def historical_unified_sources(history_source):
    with capture_sources.history_view(REPO, history_source) as view:
        root = view / capture_sources.STORE
        if (view / capture_sources.DATASETS).is_file():
            resources = json.loads((view / "conformance/viewer-catalog.json").read_bytes())["sources"]["unified"]
        else:
            resources = [{**row, **unified_history.source_identity(row["path"])}
                         for row in unified_archives.inventory(root)]
        yield root, resources


@pytest.fixture(scope="session")
def source_catalog():
    """Declare checkout catalog dependencies, including JavaScript subprocesses."""
    return capture_sources.current_catalog(REPO)


def _browser_publication(tmp_path_factory, history_source=None):
    include_history = history_source is not None
    mode = "history" if include_history else "latest"
    configured = os.environ.get("CONFORMANCE_HISTORY_SITE" if include_history else "CONFORMANCE_PUBLISHED_SITE")
    if include_history and not configured and os.environ.get("CONFORMANCE_PUBLISHED_SITE"):
        restored = Path(os.environ["CONFORMANCE_PUBLISHED_SITE"]).resolve(strict=True)
        catalog = runtime_catalog(restored)
        if catalog["capture_generation"]["mode"] == "history":
            configured = str(restored)
    embedded_source = None
    if configured:
        restored = Path(configured).resolve(strict=True)
        restored_mode = runtime_catalog(restored)["capture_generation"]["mode"]
        if restored_mode == mode:
            return restored
        if include_history:
            raise ValueError("history fixture requires a history publication")
        embedded_source = restored
    base = tmp_path_factory.getbasetemp()
    if os.environ.get("PYTEST_XDIST_WORKER"):
        base = base.parent
    parent = base / "native-browser-publication" / mode
    parent.mkdir(parents=True, exist_ok=True)
    site = parent / "published"
    expected = capture_sources.publication_inputs_digest(REPO, include_history=include_history, history_source=history_source)
    with (parent / ".native-build.lock").open("a+b") as lease:
        fcntl.flock(lease.fileno(), fcntl.LOCK_EX)
        receipt = parent / "publication-inputs.json"
        existing = json.loads(receipt.read_bytes()) if receipt.is_file() else {}
        if existing.get("publisher_inputs_sha256") != expected or not (site / "index.html").is_file():
            extra = ("--include-history", "--history-source", str(history_source)) if include_history else ()
            if embedded_source:
                site.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(embedded_source / "index.html", site / "index.html")
            else:
                publish(REPO, site, extra=extra)
            receipt.write_text(json.dumps({"publisher_inputs_sha256": expected}))
    return site


@pytest.fixture(scope="session")
def published_viewer(tmp_path_factory, source_catalog):
    site = _browser_publication(tmp_path_factory)
    catalog = runtime_catalog(site)
    assert catalog["capture_generation"]["mode"] == "latest"
    assert catalog.get("source_revision") == source_catalog["revision"]
    assert catalog["transport"]["schema"] == 2
    assert catalog["transport"]["raw_buckets"]
    assert not (site / "conformance/viewer-original-resources.json.gz").exists()
    return site


@pytest.fixture(scope="session")
def transport_published_viewer(published_viewer, tmp_path_factory):
    """Fault injection uses a private transport projection, never the published artifact."""
    if (published_viewer / "conformance/viewer-resolved-catalog.json.gz").is_file():
        return published_viewer
    return materialize_embedded(published_viewer, tmp_path_factory.mktemp("transport-parent") / "site")


@pytest.fixture(scope="session")
def historical_published_viewer(history_source, tmp_path_factory):
    """Frozen release journeys use verified bundled evidence by default."""
    site = _browser_publication(tmp_path_factory, history_source)
    catalog = runtime_catalog(site)
    publication = publication_metadata(site)
    assert publication["publisher_inputs_sha256"] == capture_sources.publication_inputs_digest(REPO, include_history=True, history_source=history_source)
    assert catalog["capture_generation"]["mode"] == "history"
    assert catalog["capture_generation"]["history_pin"] == capture_sources.history_pin(REPO, history_source)
    assert catalog["capture_generation"]["current"] == capture_sources.current_identities(capture_sources.current(REPO))
    return site


@pytest.fixture
def current_source_view(tmp_path):
    source = tmp_path / "current-source"
    capture_sources.stage_current_sources(REPO, source)
    shutil.copyfile(REPO / "index.html", source / "index.html")
    shutil.copytree(REPO / "conformance/viewer", source / "conformance/viewer",
                    ignore=shutil.ignore_patterns("node_modules"))
    shutil.copytree(REPO / "conformance/utils/src/assets", source / "conformance/utils/src/assets")
    shutil.copyfile(source / "conformance/viewer-catalog.json", source / "conformance/viewer-unified-catalog.json")
    return source


@pytest.fixture(scope="session")
def viewer_url(published_viewer):
    prefix = "/frontend-crates"

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(published_viewer), **kwargs)

        def translate_path(self, path):
            path = urlsplit(path).path
            if not path.startswith(prefix + "/"):
                return str(published_viewer / "__outside_prefix__")
            return super().translate_path(path[len(prefix):])

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}{prefix}/index.html"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def pytest_addoption(parser):
    parser.addoption("--include-history", action="store_true", default=os.environ.get("CONFORMANCE_INCLUDE_HISTORY") == "true",
                     help="qualify bundled sparse historical data explicitly")
    parser.addoption("--conformance-scope", choices=("fixtures", "publication"))
    parser.addoption("--conformance-group", help="disjoint test assignment I/N, zero-based")
    parser.addoption("--publication-url", help="verify the qualified artifact at its deployed HTTP URL")
    parser.addoption("--family", help="select parametrized conformance cases for one parser family")
    parser.addoption("--cross-family-only", action="store_true", help="select fixture tests without one family owner")


def pytest_configure(config):
    config.addinivalue_line("markers", "family(name): conformance parser family label")
    family = config.getoption("--family")
    if family is not None:
        if family not in {path.name for path in FAMILY_ROOT.iterdir() if path.is_dir()}:
            raise pytest.UsageError(f"unknown parser family: {family}")


def item_families(item, known):
    if item.name.partition("[")[0] in _CROSS_FAMILY_FIXTURE_TESTS:
        return set()
    values = set()
    callspec = getattr(item, "callspec", None)
    if callspec is not None:
        for name, value in callspec.params.items():
            if "family" not in name:
                continue
            if isinstance(value, str) and value in known:
                values.add(value)
    if not values:
        tokens = set(re.split(r"[^A-Za-z0-9_]+", item.nodeid))
        values.update(family for family in known if family in tokens)
    for family in sorted(values):
        item.add_marker(pytest.mark.family(family))
    return values


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    item.user_properties.append(("nodeid", item.nodeid))


def needs_publication(item):
    # Closure names include indirect dependencies (e.g. a browser driver).
    return (bool({"published_viewer", "historical_published_viewer", "source_catalog", "native_publisher"}.intersection(item.fixturenames))
            or item.path.name in {"test_unified_regeneration.py", "test_capture_split_browser.py",
                                  "test_viewer_publication.py", "test_viewer_snapshot_parity.py",
                                  "test_check_dev_dependencies.py"}
            or item.name.partition("[")[0] in {"test_reference_backfills_require_request_bound_version_receipts",
                                                "test_bundled_history_json_snapshots_match_original_yaml",
                                                "test_retained_unified_captures_cover_the_current_corpus",
                                                "test_history_generation_pairs_latest_readers_without_ci_copy",
                                                "test_serial_parallel_store_and_bundle_bytes",
                                                "test_rust_ci_full_mode_runs_the_pre_bazel_cargo_set_and_publishes_receipts",
                                                "test_publication_context_survives_tag_creation_and_rejects_tampering"})


@pytest.hookimpl(hookwrapper=True)
def pytest_collection_modifyitems(config, items):
    # xdist can change nodeid and therefore the pytest item's hash during collection.
    original_ids = {id(item): item.nodeid for item in items}
    yield
    scope = config.getoption("--conformance-scope")
    group = config.getoption("--conformance-group")
    family = config.getoption("--family")
    include_history = config.getoption("--include-history")
    eligible = [item for item in items
                if (include_history
                    or not {"history_source", "historical_unified_sources", "historical_published_viewer"}.intersection(item.fixturenames)
                    or (scope == "publication"
                        and item.name.partition("[")[0] == "test_history_generation_pairs_latest_readers_without_ci_copy"))
                and (not scope or needs_publication(item) == (scope == "publication"))]
    known = {path.name for path in FAMILY_ROOT.iterdir() if path.is_dir()}
    labels = {item: item_families(item, known) for item in eligible}
    if family is not None:
        eligible = [item for item in eligible if family in labels[item]]
    elif config.getoption("--cross-family-only"):
        eligible = [item for item in eligible if not labels[item]]
    lane_name = os.environ.get("CONFORMANCE_CI_LANE")
    lane = ci_plan.lane_config(lane_name) if lane_name else None
    by_id = defaultdict(deque)
    eligible_ids = [original_ids[id(item)] for item in eligible]
    for node, item in zip(eligible_ids, eligible):
        by_id[node].append(item)
    selected_ids = eligible_ids
    if group:
        index, count = map(int, group.split("/"))
        if not 0 <= index < count:
            raise pytest.UsageError("invalid conformance group")
        selected_ids = ci_plan.select_test_group(eligible_ids, index, count, lane)
    elif scope == "fixtures":
        # Preserve pytest's collection order for equal weights. Shard assignment ties by test ID.
        selected_ids = ci_plan.duration_order(eligible_ids, ci_plan.FIXTURES)
    selected = [by_id[node].popleft() for node in selected_ids]
    chosen = set(selected)
    config.hook.pytest_deselected(items=[item for item in items if item not in chosen])
    items[:] = selected
    directory = os.environ.get("CONFORMANCE_SELECTION_DIR")
    if directory and os.environ.get("PYTEST_XDIST_WORKER", "gw0") == "gw0":
        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=True)
        document = {"scope": scope, "group": group, "job": os.environ.get("GITHUB_JOB"),
                    "revision": os.environ.get("GITHUB_SHA"),
                    "plan": {"id": os.environ.get("CONFORMANCE_PLAN_ID"),
                             "entry": os.environ.get("CONFORMANCE_PLAN_ENTRY"),
                             "lane": os.environ.get("CONFORMANCE_CI_LANE"),
                             "index": int(os.environ["CONFORMANCE_PLAN_INDEX"]) if "CONFORMANCE_PLAN_INDEX" in os.environ else None,
                             "count": int(os.environ["CONFORMANCE_PLAN_COUNT"]) if "CONFORMANCE_PLAN_COUNT" in os.environ else None},
                    "resource_shard": {"index": int(os.environ.get("CONFORMANCE_PARITY_SHARD", "0")),
                                       "count": int(os.environ.get("CONFORMANCE_PARITY_SHARDS", "1"))},
                    "include_history": include_history, "coverage": os.environ.get("CONFORMANCE_COVERAGE", "exhaustive"),
                    **({"family": family} if family is not None else {}),
                    "eligible": sorted(eligible_ids),
                    "selected": sorted(selected_ids)}
        (destination / f"{uuid.uuid4().hex}.json").write_text(json.dumps(document, sort_keys=True))
    reporter = config.pluginmanager.get_plugin("terminalreporter")
    if reporter:
        reporter.write_line(f"conformance selection: {len(selected)}/{len(eligible)} eligible tests; scope={scope}; group={group}")
