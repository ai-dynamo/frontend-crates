# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
from http.client import BadStatusLine, IncompleteRead
from io import BytesIO
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

import pytest

import ci_coverage
import ci_plan
import refresh_ci_timings
import verify_ci_selection
from verify_bazel_fixture_coverage import fixture_target_specs


def _nested_collection_environment(environment):
    return {key: value for key, value in environment.items()
            if not key.startswith("CONFORMANCE_PLAN_")
            and key not in {"CONFORMANCE_SELECTION_DIR", "CONFORMANCE_CI_LANE"}}


def test_fixture_tests_are_owned_by_bazel_or_ci_remainder(tmp_path):
    outer_environment = os.environ.copy()
    selection_directory = tmp_path / "outer-selection"
    outer_environment.update({
        "CONFORMANCE_SELECTION_DIR": str(selection_directory),
        "CONFORMANCE_CI_LANE": "fixtures",
        "CONFORMANCE_PLAN_ID": "outer-plan",
        "CONFORMANCE_PLAN_ENTRY": "fixtures-0",
        "CONFORMANCE_PLAN_INDEX": "0",
        "CONFORMANCE_PLAN_COUNT": "1",
        "CONFORMANCE_INCLUDE_HISTORY": "true",
        "CONFORMANCE_COVERAGE": "exhaustive",
    })
    environment = _nested_collection_environment(outer_environment)
    environment.pop("PYTEST_ADDOPTS", None)
    environment.pop("PYTEST_XDIST_WORKER", None)
    assert environment["PATH"] == outer_environment["PATH"]
    assert environment["CONFORMANCE_INCLUDE_HISTORY"] == "true"
    assert environment["CONFORMANCE_COVERAGE"] == "exhaustive"
    inventory_path = tmp_path / "fixture-inventory.json"
    plugin_path = tmp_path / "fixture_inventory.py"
    plugin_path.write_text(
        "import json, os\n"
        "from pathlib import Path\n"
        "def pytest_collection_finish(session):\n"
        "    rows = [{\"nodeid\": item.nodeid, \"families\": [mark.args[0] for mark in item.iter_markers(\"family\") if mark.args]} for item in session.items]\n"
        "    Path(os.environ[\"CONFORMANCE_FIXTURE_INVENTORY\"]).write_text(json.dumps(rows))\n"
    )
    inherited_path = outer_environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = os.pathsep.join(filter(None, (str(tmp_path), inherited_path)))
    assert str(tmp_path) in environment["PYTHONPATH"].split(os.pathsep)
    environment["CONFORMANCE_FIXTURE_INVENTORY"] = str(inventory_path)
    command = [sys.executable, "-m", "pytest", ci_plan.TESTS, "--conformance-scope", "fixtures",
               "--include-history", "--collect-only", "-p", "fixture_inventory",
               *[f"--ignore={ci_plan.TESTS}/{name}"
                 for modules in ci_plan.BROWSER_MODULES.values() for name in modules]]
    result = subprocess.run(command, cwd=ci_plan.ROOT, env=environment, text=True,
                            capture_output=True, check=True)
    assert not list(selection_directory.glob("*.json")), result.stdout + result.stderr
    rows = json.loads(inventory_path.read_bytes())
    collected = {row["nodeid"]: set(row["families"]) for row in rows}
    assert collected, result.stdout

    target_deselected = {argument.removeprefix("--deselect=") for argument in ci_plan.bazel_fixture_deselections()}
    assert target_deselected == set(ci_plan.BAZEL_FIXTURE_REMAINDER)
    remainder_nodes = ci_plan.bazel_fixture_remainder_nodes(collected.keys())
    assert remainder_nodes <= collected.keys()
    assert any(node.startswith(
        f"{ci_plan.TESTS}/test_ci_coverage.py::test_bazel_cache_plan_separates_main_and_pr_namespaces["
    ) for node in remainder_nodes)

    family_root = ci_plan.ROOT / "conformance/fixtures-unified-v2/families"
    bazel_families = {
        path.parent.name for path in family_root.glob("*/inputs_and_golden.yaml")
    }
    assert bazel_families
    bazel_owned = {
        node for node, owners in collected.items()
        if node not in remainder_nodes and (not owners or owners.intersection(bazel_families))
    }
    assert collected.keys() == bazel_owned | remainder_nodes
    assert not bazel_owned.intersection(remainder_nodes)


def test_bazel_fixture_ownership_requires_every_ci_remainder_node():
    fixture_nodes = {*ci_plan.BAZEL_FIXTURE_REMAINDER, "conformance/utils/tests/test_sample.py::test_bazel"}
    assert ci_plan.bazel_owned_fixture_tests(fixture_nodes) == {"conformance/utils/tests/test_sample.py::test_bazel"}
    with pytest.raises(ValueError, match="remainder is absent"):
        ci_plan.bazel_owned_fixture_tests(fixture_nodes - {ci_plan.BAZEL_FIXTURE_REMAINDER[0]})


def test_bazel_fixture_remainder_matches_parameterized_nodes(monkeypatch):
    selector = "conformance/utils/tests/test_sample.py::test_bazel"
    monkeypatch.setattr(ci_plan, "BAZEL_FIXTURE_REMAINDER", (selector,))
    fixture_nodes = {
        selector,
        selector + "[first]",
        selector + "[second]",
        "conformance/utils/tests/test_sample.py::test_other",
    }
    assert ci_plan.bazel_fixture_remainder_nodes(fixture_nodes) == fixture_nodes - {
        "conformance/utils/tests/test_sample.py::test_other"
    }
    assert ci_plan.bazel_owned_fixture_tests(fixture_nodes) == {
        "conformance/utils/tests/test_sample.py::test_other"
    }


def test_bazel_fixture_guard_rejects_removed_target_missing_shard_and_deselection():
    remainder = list(ci_plan.BAZEL_FIXTURE_REMAINDER)
    family_node = "conformance/utils/tests/test_sample.py::test_family"
    cross_node = "conformance/utils/tests/test_sample.py::test_cross_family"
    inventory = [*remainder, family_node, cross_node]
    targets = [
        {"target": "fixture_family", "shards": 1, "arguments": ["--family=family"]},
        {"target": "fixture_cross_family", "shards": 2, "arguments": ["--cross-family-only"]},
    ]
    selections = [
        {"target": "fixture_family", "index": 0, "count": 1,
         "arguments": ["--family=family"], "selected": [family_node]},
        {"target": "fixture_cross_family", "index": 0, "count": 2,
         "arguments": ["--cross-family-only"], "selected": [cross_node]},
        {"target": "fixture_cross_family", "index": 1, "count": 2,
         "arguments": ["--cross-family-only"], "selected": []},
    ]
    expected_targets = {"fixture_family", "fixture_cross_family"}

    result = ci_plan.verify_bazel_fixture_coverage(inventory, targets, selections, expected_targets)
    assert result == {"fixture_tests": len(inventory), "bazel_tests": 2, "targets": 2, "shards": 3}

    with pytest.raises(ValueError, match="declared Bazel fixture targets differ"):
        ci_plan.verify_bazel_fixture_coverage(inventory, targets[1:], selections[1:], expected_targets)
    with pytest.raises(ValueError, match="Bazel fixture shards differ"):
        ci_plan.verify_bazel_fixture_coverage(inventory, targets, selections[:-1], expected_targets)
    with pytest.raises(ValueError, match="Bazel fixture selection differs"):
        ci_plan.verify_bazel_fixture_coverage(inventory, targets, [
            selections[0], {**selections[1], "selected": []}, selections[2],
        ], expected_targets)
    with pytest.raises(ValueError, match="inventory contains duplicate"):
        ci_plan.verify_bazel_fixture_coverage([*inventory, family_node], targets, selections, expected_targets)
    with pytest.raises(ValueError, match="shard contains duplicate"):
        ci_plan.verify_bazel_fixture_coverage(inventory, targets, [
            {**selections[0], "selected": [family_node, family_node]}, *selections[1:],
        ], expected_targets)


def test_bazel_fixture_guard_reads_declared_args_and_shards_from_query_output():
    output = '''py_test(
  name = "fixture_cross_family",
  shard_count = 8,
  args = ["--include-history", "--cross-family-only"],
)
py_test(
  name = "bazel_fixture_inventory",
  args = ["--emit-fixture-inventory"],
)'''
    assert fixture_target_specs(output) == [{
        "target": "fixture_cross_family", "shards": 8,
        "arguments": ["--include-history", "--cross-family-only"],
    }]


@pytest.mark.parametrize("filtered", [False, True])
def test_timing_refresh_requires_the_full_lane(tmp_path, monkeypatch, capsys, filtered):
    selections = tmp_path / "selections"
    selections.mkdir()
    all_ids = [f"{ci_plan.TESTS}/test_sample.py::{name}" for name in ("test_fast", "test_slow")]
    selected = all_ids[:1] if filtered else all_ids
    (selections / "fixtures.json").write_text(json.dumps({
        "plan": {"id": ci_plan.plan_digest(), "entry": "fixtures-0", "lane": "fixtures"},
        "revision": "a" * 40, "include_history": True, "coverage": "exhaustive",
        "eligible": selected, "selected": selected,
    }))
    cases = "".join(
        f'<testcase classname="conformance.utils.tests.test_sample" name="{node.split("::")[1]}" time="{duration}"/>'
        for node, duration in zip(selected, (1, 30))
    )
    (tmp_path / "fixtures-0.xml").write_text(f"<testsuite>{cases}</testsuite>")

    def collect_reference(command, *, cwd, env, **_):
        assert command == [sys.executable, "-m", "pytest", "--collect-only", *ci_plan.pytest_arguments("fixtures")]
        assert cwd == ci_plan.ROOT
        inherited_filters = {"PYTEST_ADDOPTS", "PYTEST_XDIST_WORKER"}.intersection(env)
        assert not inherited_filters
        inventory = Path(env["CONFORMANCE_SELECTION_DIR"]) / "fixtures.json"
        inventory.write_text(json.dumps({"eligible": all_ids}))

    monkeypatch.setenv("PYTEST_ADDOPTS", "-k test_fast")
    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw1")
    monkeypatch.setattr(refresh_ci_timings.subprocess, "run", collect_reference)
    monkeypatch.setattr(sys, "argv", ["refresh_ci_timings.py", "fixtures", str(selections), str(tmp_path)])

    if filtered:
        with pytest.raises(SystemExit) as error:
            refresh_ci_timings.main()
        assert error.value.code == 2
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "1 missing tests, 0 unexpected tests" in captured.err
    else:
        refresh_ci_timings.main()
        assert json.loads(capsys.readouterr().out) == {"test_sample.py::test_fast": 1, "test_sample.py::test_slow": 30}


@pytest.mark.parametrize("token,authorization", [(None, None), ("test-token", "Bearer test-token")])
def test_replay_actions_authenticates_when_a_token_is_available(monkeypatch, token, authorization):
    def open_request(request, *, timeout):
        assert request.full_url == "https://api.github.com/repos/ai-dynamo/frontend-crates/actions/runs/1/jobs"
        assert request.get_header("Authorization") == authorization
        assert timeout == 5
        return BytesIO(b'{"jobs": []}')

    monkeypatch.setattr(ci_plan, "urlopen", open_request)
    assert ci_plan._replay_actions("runs/1/jobs", token) == {"jobs": []}


@pytest.mark.parametrize("failures,expected", [
    ([TimeoutError("The read operation timed out")], {"jobs": []}),
    ([IncompleteRead(b"")], {"jobs": []}),
    ([TimeoutError("first"), TimeoutError("second")], TimeoutError),
    ([HTTPError("url", 403, "API rate limit exceeded", {}, None)], HTTPError),
])
def test_replay_actions_retries_one_transient_failure(monkeypatch, failures, expected):
    calls = []

    def open_request(request, *, timeout):
        calls.append(request.full_url)
        if len(calls) <= len(failures):
            raise failures[len(calls) - 1]
        return BytesIO(b'{"jobs": []}')

    monkeypatch.setattr(ci_plan, "urlopen", open_request)
    if isinstance(expected, dict):
        assert ci_plan._replay_actions("runs/1/jobs", None) == expected
        assert len(calls) == 2
    else:
        with pytest.raises(expected):
            ci_plan._replay_actions("runs/1/jobs", None)
        assert len(calls) == (1 if expected is HTTPError else 2)


def test_matrix_changes_group_count_without_workflow_changes(monkeypatch):
    before = ci_plan.plan()
    original = next(lane for lane in ci_plan.LANES if lane.name == "viewer")
    # Deliberately change the workload budget to prove no three-group protocol.
    count = original.count + 2
    monkeypatch.setattr(ci_plan, "LANES", tuple(replace(lane, count=count) if lane is original else lane
                                             for lane in ci_plan.LANES))
    after = ci_plan.plan()
    workers = [item for item in after if item["lane"] == original.name]
    assert [item["index"] for item in workers] == list(range(count))
    assert all(item["count"] == count for item in workers)
    assert all(ci_plan.test_group(item) == f"{item['index']}/{count}" for item in workers)
    assert [item for item in before if item["lane"] != original.name] == [
        item for item in after if item["lane"] != original.name]
    assert all(set(item) == {"id", "lane", "index", "count", "bundler"} for item in after)


@pytest.mark.parametrize("fault", ["empty", "duplicate", "zero", "negative", "processes", "partition", "name"])
def test_plan_rejects_invalid_execution_policy(fault):
    lane = ci_plan.LANES[0]
    lanes = [] if fault == "empty" else [lane, lane] if fault == "duplicate" else [
        replace(lane, **({"count": 0} if fault == "zero" else {"count": -1} if fault == "negative"
                        else {"processes": -1} if fault == "processes" else {"name": "bad'quoted-name"}
                        if fault == "name" else {"partition": "unknown"}))]
    with pytest.raises(ValueError, match="CI plan"):
        ci_plan.plan(lanes)


def test_plan_identity_includes_commands_and_worker_policy(monkeypatch):
    before = ci_plan.plan_digest()
    matrix = ci_plan.plan()
    # A command change cannot keep admitting receipts from the previous policy.
    monkeypatch.setattr(ci_plan, "QUALIFICATION_NODES", (*ci_plan.QUALIFICATION_NODES, "synthetic.py::test_extra"))
    assert ci_plan.plan() == matrix
    assert ci_plan.plan_digest() != before
    after = ci_plan.plan_digest()
    monkeypatch.setattr(ci_plan, "LANES", tuple(replace(lane, processes=lane.processes + 1)
                                             for lane in ci_plan.LANES))
    assert ci_plan.plan_digest() != after
    after = ci_plan.plan_digest()
    monkeypatch.setattr(ci_plan, "FIXTURES", replace(ci_plan.FIXTURES, test_seconds={"test_example.py::test_a": 7}))
    assert ci_plan.plan_digest() != after


@pytest.mark.parametrize("coordinate", ["negative", "outside", "wrong-count", "unknown"])
def test_entry_rejects_unknown_or_inconsistent_worker(coordinate):
    first = ci_plan.plan()[0]
    name = "unknown" if coordinate == "unknown" else first["lane"]
    index = -1 if coordinate == "negative" else first["count"] if coordinate == "outside" else 0
    count = first["count"] + 1 if coordinate == "wrong-count" else first["count"]
    with pytest.raises(ValueError, match="invalid coordinates"):
        ci_plan.entry(name, index, count)


def test_resource_coordinates_are_not_total_matrix_size():
    lane = next(lane for lane in ci_plan.LANES if lane.partition == "resources")
    item = ci_plan.entry(lane.name, lane.count - 1, lane.count)
    assert lane.count != len(ci_plan.plan())
    stale = str(len(ci_plan.plan()) + 1)
    environment = ci_plan.lane_environment(item, {"CONFORMANCE_PARITY_SHARD": stale, "CONFORMANCE_PARITY_SHARDS": stale})
    assert environment["CONFORMANCE_PARITY_SHARD"] == str(lane.count - 1)
    assert environment["CONFORMANCE_PARITY_SHARDS"] == str(lane.count)
    assert ci_plan.resource_shard(item) == {"index": lane.count - 1, "count": lane.count}
    for other in ci_plan.plan():
        if other["lane"] != lane.name:
            assert ci_plan.resource_shard(other) == {"index": 0, "count": 1}


@pytest.mark.parametrize("ci,full,expected_remainder", [
    (False, False, False),
    (True, False, True),
    (True, True, False),
])
def test_fixture_runner_uses_bazel_remainder_only_for_ordinary_ci(monkeypatch, ci, full, expected_remainder):
    calls = []
    if ci:
        monkeypatch.setenv("GITHUB_ACTIONS", "true")
    else:
        monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.setattr(ci_plan, "baseline", lambda *_args: None)
    monkeypatch.setattr(ci_plan, "replay_skip_reason", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(ci_plan.subprocess, "run", lambda args, **kwargs: calls.append((args, kwargs)))

    ci_plan.run_lane("fixtures", full_fixtures=full)

    expected = ci_plan.pytest_arguments("fixtures", bazel_remainder=expected_remainder)
    assert calls[0][0][3:3 + len(expected)] == expected


@pytest.mark.parametrize("history", [False, True])
def test_core_runner_preserves_local_history_and_user_pytest_options(monkeypatch, history):
    calls = []
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.setenv("CONFORMANCE_INCLUDE_HISTORY", str(history).lower())
    monkeypatch.setenv("PYTEST_ADDOPTS", "--maxfail=2")
    monkeypatch.setenv("GH_TOKEN", "test-token")
    monkeypatch.setattr(ci_plan.subprocess, "run", lambda args, **kwargs: calls.append((args, kwargs)))
    before = ci_plan.plan_digest()
    ci_plan.run_lane("core", family="kimi_k2")
    assert ci_plan.plan_digest() == before
    assert calls[0][0][1:] == [str(ci_plan.ROOT / "conformance/utils/src/viewer_catalog.py"), "--check",
                                   *(["--include-history"] if history else [])]
    command, options = calls[1]
    assert command[1:3] == ["-m", "pytest"]
    assert "--durations=25" in ci_plan.pytest_arguments("core")
    assert "-vv" in ci_plan.pytest_arguments("core")
    core = ci_plan.lane_config("core")
    monkeypatch.setattr(ci_plan, "LANES", tuple(replace(lane, processes=0) if lane is core else lane
                                              for lane in ci_plan.LANES))
    assert "--durations=25" not in ci_plan.pytest_arguments("core")
    assert "-vv" not in ci_plan.pytest_arguments("core")
    assert options["env"]["PYTEST_ADDOPTS"] == "--maxfail=2"
    assert options["env"]["CONFORMANCE_INCLUDE_HISTORY"] == str(history).lower()
    assert "GH_TOKEN" not in options["env"]
    assert "GH_TOKEN" not in os.environ
    family_index = command.index("--family")
    assert command[family_index:family_index + 2] == ["--family", "kimi_k2"]


def test_ci_runner_forces_history_and_clears_stale_resource_coordinates(monkeypatch):
    calls = []
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("CONFORMANCE_INCLUDE_HISTORY", "false")
    monkeypatch.setenv("CONFORMANCE_COVERAGE", "latest-two")
    stale = str(len(ci_plan.plan()) + 1)
    monkeypatch.setenv("CONFORMANCE_PARITY_SHARD", stale)
    monkeypatch.setenv("CONFORMANCE_PARITY_SHARDS", stale)
    monkeypatch.setattr(ci_plan.subprocess, "run", lambda args, **kwargs: calls.append((args, kwargs)))
    lane = next(lane for lane in ci_plan.LANES if lane.partition == "tests")
    item = ci_plan.entry(lane.name, lane.count - 1, lane.count)
    ci_plan.run_lane(item["lane"], item["index"], item["count"])
    command, options = calls[0]
    environment = options["env"]
    assert environment["CONFORMANCE_INCLUDE_HISTORY"] == "true"
    assert environment["CONFORMANCE_COVERAGE"] == "exhaustive"
    assert environment["CONFORMANCE_PARITY_SHARD"] == "0"
    assert environment["CONFORMANCE_PARITY_SHARDS"] == "1"
    assert environment["CONFORMANCE_PLAN_ID"] == ci_plan.plan_digest()
    assert environment["CONFORMANCE_PLAN_ENTRY"] == item["id"]
    assert f"--conformance-group={item['index']}/{item['count']}" in command


def test_fixture_baseline_is_unfiltered_and_has_no_worker_identity(tmp_path, monkeypatch):
    calls = []
    monkeypatch.delenv("GITHUB_REF", raising=False)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    monkeypatch.delenv("CONFORMANCE_BASELINE_DIR", raising=False)
    monkeypatch.setenv("PYTEST_ADDOPTS", "-k imaginary_subset")

    def collect(args, **kwargs):
        calls.append((args, kwargs))
        environment = kwargs["env"]
        selection_directory = environment.get("CONFORMANCE_SELECTION_DIR")
        if selection_directory is None:
            return
        destination = Path(selection_directory)
        destination.mkdir(parents=True, exist_ok=True)
        if "--conformance-scope" in args:
            nodes = [*ci_plan.BAZEL_FIXTURE_REMAINDER, "conformance/utils/tests/test_sample.py::test_bazel"]
            document = {"selected": nodes}
        else:
            document = {"selected": [*ci_plan.BAZEL_FIXTURE_REMAINDER, "conformance/utils/tests/test_sample.py::test_bazel",
                                      "conformance/utils/tests/test_sample.py::test_other"]}
        (destination / "selection.json").write_text(json.dumps(document))

    monkeypatch.setattr(ci_plan.subprocess, "run", collect)
    ci_plan.run_lane("fixtures")
    baseline_command, baseline_options = calls[0]
    assert baseline_command[1:] == ["-m", "pytest", "conformance/utils/tests", "--collect-only", "-q"]
    baseline_environment = baseline_options["env"]
    assert "PYTEST_ADDOPTS" not in baseline_environment
    assert "CONFORMANCE_CI_LANE" not in baseline_environment
    assert not any(name.startswith("CONFORMANCE_PLAN_") for name in baseline_environment)
    assert baseline_environment["CONFORMANCE_SELECTION_DIR"] == str(tmp_path / "baseline-selection")
    assert baseline_environment["CONFORMANCE_INCLUDE_HISTORY"] == "true"
    assert "GH_TOKEN" not in baseline_environment
    fixture_command, fixture_options = calls[1]
    assert fixture_command[1:] == ["-m", "pytest", *ci_plan.pytest_arguments("fixtures"), "--collect-only"]
    assert fixture_options["env"]["CONFORMANCE_SELECTION_DIR"].endswith("baseline-selection-fixture-scope")
    assert "GH_TOKEN" not in calls[2][1]["env"]
    assert calls[2][1]["env"]["CONFORMANCE_PLAN_ENTRY"] == ci_plan.entry("fixtures", 0, 1)["id"]
    baseline = json.loads(next((tmp_path / "baseline-selection").glob("*.json")).read_bytes())
    assert baseline["bazel_owned"] == ["conformance/utils/tests/test_sample.py::test_bazel"]


@pytest.mark.parametrize("case,expected_branch", [
    ("main_push", None), ("mirror_reuses_main", "main"), ("mirror_passed", "pull-request/123"),
    ("main_dispatch", None),
    ("mirror_dispatch", "pull-request/123"), ("changed", None), ("unrelated_history", None),
    ("failed", None), ("skipped", None), ("wrong_attempt", None), ("stale_checkout", None),
    ("network_error", None), ("incomplete_response", None), ("bad_status", None),
    ("rate_limit", None), ("local", None),
])
def test_replay_skips_only_for_inputs_from_a_successful_fixture_job(monkeypatch, case, expected_branch):
    head, main, upstream_run, mirror_run = [character * 40 for character in "abcd"]
    is_main = case.startswith("main")
    environment = {"GITHUB_ACTIONS": "false" if case == "local" else "true",
                   "GITHUB_REPOSITORY": "ai-dynamo/frontend-crates",
                   "GITHUB_EVENT_NAME": "workflow_dispatch" if case.endswith("dispatch") else "push",
                   "GITHUB_REF": f"refs/heads/{'main' if is_main else 'pull-request/123'}",
                   "GITHUB_SHA": main if case == "stale_checkout" else head}
    api_calls = []
    monkeypatch.delenv("GH_TOKEN", raising=False)

    def git(command, **kwargs):
        assert "GH_TOKEN" not in kwargs["env"]
        args = command[1:]
        if args == ["rev-parse", "HEAD"]:
            return subprocess.CompletedProcess(command, 0, f"{head}\n")
        if args == ["rev-parse", "--verify", "refs/remotes/origin/main^{commit}"]:
            assert not is_main
            return subprocess.CompletedProcess(command, 0, f"{main}\n")
        if args[:2] == ["merge-base", "--is-ancestor"]:
            base, tip = args[2:]
            assert tip == (main if base == upstream_run else head)
            return subprocess.CompletedProcess(command, int(case == "unrelated_history"))
        assert args[:5] == ["diff", "--quiet", "--no-ext-diff", "--no-textconv", "--no-renames"]
        base = args[5]
        assert args[6:] == ["--", *ci_plan.REPLAY_INPUTS]
        assert kwargs["check"] is False
        changed = case == "changed" or (base == upstream_run and case in {"mirror_passed", "mirror_dispatch"})
        return subprocess.CompletedProcess(command, int(changed))

    def actions(path, actions_token):
        assert actions_token == "test-token"
        api_calls.append(path)
        if case == "network_error":
            raise OSError("unreachable")
        if case == "incomplete_response":
            raise IncompleteRead(b"{}")
        if case == "bad_status":
            raise BadStatusLine("malformed response")
        if case == "rate_limit":
            raise HTTPError(path, 403, "API rate limit exceeded", {}, None)
        if path.startswith("workflows/"):
            branch, = parse_qs(urlsplit(path).query)["branch"]
            is_upstream = branch == "main"
            return {"workflow_runs": [{
                "path": ".github/workflows/ci.yml", "event": "push", "head_branch": branch,
                "head_repository": {"full_name": "ai-dynamo/frontend-crates"}, "status": "completed",
                "head_sha": upstream_run if is_upstream else mirror_run,
                "id": 1 if is_upstream else 2, "run_attempt": 3,
            }]}
        run_id = int(path.split("/")[1])
        assert path == f"runs/{run_id}/attempts/3/jobs?per_page=100"
        return {"jobs": [{
            "name": "conformance-fixtures", "head_sha": upstream_run if run_id == 1 else mirror_run,
            "run_id": run_id, "run_attempt": 2 if case == "wrong_attempt" else 3, "status": "completed",
            "conclusion": {"failed": "failure", "skipped": "skipped"}.get(case, "success"),
        }]}

    monkeypatch.setattr(ci_plan.subprocess, "run", git)
    monkeypatch.setattr(ci_plan, "_replay_actions", actions)
    reason = ci_plan.replay_skip_reason(environment, actions_token="test-token")
    if expected_branch:
        run_id, revision = (1, upstream_run) if expected_branch == "main" else (2, mirror_run)
        assert reason == f"Latest v1 replay inputs unchanged from successful conformance-fixtures run {run_id}, attempt 3 ({revision})"
    else:
        assert reason is None
    if case in {"main_push", "main_dispatch", "local", "stale_checkout"}:
        assert api_calls == []
    if case == "mirror_reuses_main":
        assert len(api_calls) == 2
        assert parse_qs(urlsplit(api_calls[0]).query)["branch"] == ["main"]
        assert api_calls[1] == "runs/1/attempts/3/jobs?per_page=100"
    if case in {"changed", "unrelated_history"}:
        assert all(path.startswith("workflows/") for path in api_calls)


def test_fixtures_receipt_counts_unchanged_replay_as_a_skip(tmp_path, monkeypatch):
    node = f"{ci_plan.TESTS}/test_replay_latest.py::test_latest_v1_replay_matches_committed_yaml"
    nested_runner = f"{ci_plan.TESTS}/test_ci_plan.py::test_all_keeps_local_full_suite_without_ci_partition"
    reason = f"Latest v1 replay inputs unchanged since {'a' * 40}"
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    monkeypatch.setenv("CONFORMANCE_SELECTION_DIR", str(tmp_path / "selections"))
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    monkeypatch.setattr(ci_plan, "pytest_arguments", lambda _lane, **_kwargs: [node, nested_runner])
    monkeypatch.setattr(ci_plan, "baseline", lambda *_args: None)
    monkeypatch.setenv("GH_TOKEN", "test-token")
    real_run = subprocess.run
    child_environments = []

    def run_child(args, **kwargs):
        child_environments.append(kwargs["env"])
        return real_run(args, **kwargs)

    monkeypatch.setattr(ci_plan.subprocess, "run", run_child)

    def select_replay(environment, *, actions_token):
        assert actions_token == "test-token"
        assert "GH_TOKEN" not in environment
        assert "GH_TOKEN" not in os.environ
        assert "GH_TOKEN" not in ci_plan.dynamo_version.git_subprocess_env()
        return reason

    monkeypatch.setattr(ci_plan, "replay_skip_reason", select_replay)

    ci_plan.run_lane("fixtures", python=sys.executable)

    receipt, = verify_ci_selection.read_assignments(tmp_path / "selections")
    assert "GH_TOKEN" not in os.environ
    assert child_environments
    assert all("GH_TOKEN" not in environment for environment in child_environments)
    assert receipt["selected"] == sorted([node, nested_runner])
    assert sorted(verify_ci_selection.assignment_nodes(receipt)) == receipt["selected"]
    assert receipt["junit_passed"] == 1
    assert reason in receipt["junit_xml"]


def test_matrix_cli_uses_same_plan():
    result = subprocess.run([sys.executable, ci_plan.__file__, "--matrix"], capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == ci_plan.plan()


def test_setup_leaves_git_facts_to_git_by_default(monkeypatch, tmp_path):
    runner = tmp_path / "runner"
    runner.mkdir()
    command_path = tmp_path / "github-path"
    command_env = tmp_path / "github-env"
    command_path.touch()
    command_env.touch()
    monkeypatch.setenv("RUNNER_TEMP", str(runner))
    monkeypatch.setenv("GITHUB_PATH", str(command_path))
    monkeypatch.setenv("GITHUB_ENV", str(command_env))
    monkeypatch.setenv("PATH", os.environ["PATH"])
    monkeypatch.setenv("CONFORMANCE_CI_PYTHON", os.environ.get("CONFORMANCE_CI_PYTHON", ""))
    monkeypatch.setenv("CONFORMANCE_CI_PYTHON", "previous-python")
    monkeypatch.delenv(ci_plan.dynamo_version.GIT_FACTS_ENV, raising=False)
    monkeypatch.setattr(ci_plan.dynamo_version, "git_facts", lambda _root: {"git_commit": "abc"})
    monkeypatch.setattr(ci_plan.subprocess, "run", lambda *_args, **_kwargs: None)

    ci_plan.setup()

    assert not (runner / "conformance-git-facts.json").exists()
    assert ci_plan.dynamo_version.GIT_FACTS_ENV not in command_env.read_text()
    assert ci_plan.dynamo_version.GIT_FACTS_ENV not in os.environ


def test_setup_exports_git_facts_only_when_requested(monkeypatch, tmp_path):
    runner = tmp_path / "runner"
    runner.mkdir()
    command_env = tmp_path / "github-env"
    command_env.touch()
    monkeypatch.setenv("RUNNER_TEMP", str(runner))
    monkeypatch.setenv("GITHUB_ENV", str(command_env))
    monkeypatch.setenv("PATH", os.environ["PATH"])
    monkeypatch.delenv(ci_plan.dynamo_version.GIT_FACTS_ENV, raising=False)
    monkeypatch.setattr(ci_plan.dynamo_version, "git_facts", lambda _root: {"git_commit": "abc"})
    monkeypatch.setattr(ci_plan.subprocess, "run", lambda *_args, **_kwargs: None)

    monkeypatch.setenv("CONFORMANCE_CI_PYTHON", os.environ.get("CONFORMANCE_CI_PYTHON", ""))
    ci_plan.setup(export_git_facts=True)

    facts = runner / "conformance-git-facts.json"
    assert json.loads(facts.read_text()) == {"git_commit": "abc"}
    assert f"{ci_plan.dynamo_version.GIT_FACTS_ENV}={facts}" in command_env.read_text().splitlines()
    assert os.environ[ci_plan.dynamo_version.GIT_FACTS_ENV] == str(facts)
    os.environ.pop(ci_plan.dynamo_version.GIT_FACTS_ENV, None)


def test_junit_xml_cli_passes_the_exact_path(monkeypatch, tmp_path):
    path = tmp_path / "reports" / "suite.xml"
    calls = []
    monkeypatch.setattr(sys, "argv", [ci_plan.__file__, "--run", "all", "--junit-xml", str(path)])
    monkeypatch.setattr(ci_plan, "run_lane", lambda *args, **kwargs: calls.append((args, kwargs)))
    ci_plan.main()
    assert calls == [(('all', None, None), {"python": None, "family": None,
                                             "junit_xml": path, "full_fixtures": False})]


def test_git_facts_cli_output_reuses_release_fingerprint(monkeypatch, tmp_path):
    path = tmp_path / "facts" / "git.json"
    subprocess.run([sys.executable, ci_plan.__file__, "--git-facts", str(path)], check=True)
    facts = json.loads(path.read_bytes())
    assert facts["repo_root"] == str(ci_plan.ROOT.resolve())
    monkeypatch.setenv(ci_plan.dynamo_version.GIT_FACTS_ENV, str(path))
    source_revisions = []
    source_fingerprint = ci_plan.dynamo_version.source_fingerprint

    def record_source_fingerprint(root, revision=None, **kwargs):
        source_revisions.append(revision)
        return source_fingerprint(root, revision=revision, **kwargs)

    monkeypatch.setattr(ci_plan.dynamo_version, "source_fingerprint", record_source_fingerprint)
    provenance = ci_plan.dynamo_version.dynamo_v2_provenance(ci_plan.ROOT)
    assert provenance["git_commit"] == facts["git_commit"]
    assert provenance["git_head_tree"] == facts["git_head_tree"]
    assert source_revisions == [None]


def test_stale_git_facts_do_not_label_replaced_parser_source(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    (root / "parsers/v2/src").mkdir(parents=True)
    (root / "parsers/v2/Cargo.toml").write_text('[package]\nname = "dynamo-parsers-v2"\nversion = "0.10.14"\n')
    source = root / "parsers/v2/src/lib.rs"
    source.write_text("pub fn parser() {}\n")
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    subprocess.run(["git", "-C", str(root), "-c", "user.name=Fixture", "-c", "user.email=fixture@example.com",
                    "commit", "-q", "-m", "release"], check=True)
    subprocess.run(["git", "-C", str(root), "-c", "user.name=Fixture", "-c", "user.email=fixture@example.com",
                    "tag", "-a", "dynamo-parsers-v2-v0.10.14", "-m", "release"], check=True)
    stale_facts = ci_plan.dynamo_version.git_facts(root)
    (root / "conformance-git-facts.json").write_text(json.dumps(stale_facts))
    source.write_text("pub fn parser() { changed(); }\n")
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    subprocess.run(["git", "-C", str(root), "-c", "user.name=Fixture", "-c", "user.email=fixture@example.com",
                    "commit", "-q", "-m", "changed parser source"], check=True)
    current_head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], check=True,
                                  capture_output=True, text=True).stdout.strip()
    monkeypatch.setenv(ci_plan.dynamo_version.GIT_FACTS_ENV, str(root / "conformance-git-facts.json"))

    provenance = ci_plan.dynamo_version.dynamo_v2_provenance(root)

    assert provenance["kind"] == "unpublished"
    assert provenance["label"] == f"0.10.14+source.{provenance['source_sha256']}"
    assert provenance["source_sha256"] != stale_facts["source_sha256"]
    assert provenance["git_commit"] == current_head


def test_all_keeps_local_full_suite_without_ci_partition(monkeypatch, tmp_path):
    calls = []
    real_run = subprocess.run
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.setenv("CONFORMANCE_INCLUDE_HISTORY", "false")
    stale = str(len(ci_plan.plan()) + 1)
    monkeypatch.setenv("CONFORMANCE_PARITY_SHARD", stale)
    monkeypatch.setenv("CONFORMANCE_PARITY_SHARDS", stale)
    monkeypatch.setenv("CONFORMANCE_PLAN_ENTRY", "stale")
    monkeypatch.setattr(ci_plan.subprocess, "run", lambda args, **kwargs: calls.append((args, kwargs)))
    ci_plan.run_lane("all")
    assert calls[1][0][1:5] == ["-m", "pytest", "conformance/utils/tests", "-q"]
    environment = calls[1][1]["env"]
    assert environment["CONFORMANCE_PARITY_SHARD"] == "0"
    assert environment["CONFORMANCE_PARITY_SHARDS"] == "1"
    assert "CONFORMANCE_PLAN_ENTRY" not in environment
    assert environment["CONFORMANCE_INCLUDE_HISTORY"] == "false"
    explicit_report = tmp_path / "reports" / "lane.xml"
    ci_plan.run_lane("all", junit_xml=explicit_report)
    assert calls[-1][0][-1] == str(explicit_report.resolve())
    selection = tmp_path / "selections-default"
    monkeypatch.setenv("CONFORMANCE_SELECTION_DIR", str(selection))
    monkeypatch.setenv("CONFORMANCE_JUNIT_DIR", str(tmp_path / "junit"))
    monkeypatch.setattr(ci_plan, "pytest_arguments", lambda _lane: [
        "conformance/utils/tests/test_argument_folding.py", "-q",
    ])
    monkeypatch.setattr(ci_plan, "baseline", lambda *_args: None)
    monkeypatch.setattr(ci_plan.subprocess, "run", real_run)
    ci_plan.run_lane("fixtures")
    default_receipt_path, = selection.glob("*.json")
    default_receipt = json.loads(default_receipt_path.read_bytes())
    assert "family" not in default_receipt
    assert "junit_xml" not in default_receipt

    selection = tmp_path / "selections-explicit"
    monkeypatch.setenv("CONFORMANCE_SELECTION_DIR", str(selection))
    explicit_report = tmp_path / "reports" / "fixtures.xml"
    ci_plan.run_lane("fixtures", junit_xml=explicit_report)
    assert explicit_report.is_file()
    receipts = list(selection.glob("*.json"))
    assert len(receipts) == 1
    receipt = json.loads(receipts[0].read_bytes())
    assert "family" not in receipt
    assert receipt["junit_xml"].count("<testcase") == 2
    assert 'name="nodeid"' in receipt["junit_xml"]


def test_local_qualification_covers_full_corpus_until_sharding_is_explicit(monkeypatch):
    calls = []
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.delenv("CONFORMANCE_PARITY_SHARD", raising=False)
    monkeypatch.delenv("CONFORMANCE_PARITY_SHARDS", raising=False)
    monkeypatch.setenv("CONFORMANCE_PLAN_ENTRY", "stale")
    monkeypatch.setattr(ci_plan.subprocess, "run", lambda args, **kwargs: calls.append(kwargs["env"]))
    lane = next(lane for lane in ci_plan.LANES if lane.partition == "resources")
    resources = [{"path": f"resource-{index}"} for index in range(2 * lane.count + 1)]

    def selected(environment):
        return ci_coverage.select_resources(resources, profile="exhaustive",
            shard=int(environment["CONFORMANCE_PARITY_SHARD"]),
            shards=int(environment["CONFORMANCE_PARITY_SHARDS"]))

    ci_plan.run_lane(lane.name)
    assert selected(calls[-1]) == sorted(resources, key=lambda row: row["path"])
    assert "CONFORMANCE_CI_LANE" not in calls[-1]
    assert not any(name.startswith("CONFORMANCE_PLAN_") for name in calls[-1])
    for ci in (False, True):
        monkeypatch.setenv("GITHUB_ACTIONS", str(ci).lower())
        ci_plan.run_lane(lane.name, lane.count - 1, lane.count)
        environment = calls[-1]
        assert environment["CONFORMANCE_PLAN_ENTRY"] == ci_plan.entry(lane.name, lane.count - 1, lane.count)["id"]
        assert environment["CONFORMANCE_PARITY_SHARD"] == str(lane.count - 1)
        assert environment["CONFORMANCE_PARITY_SHARDS"] == str(lane.count)
        assert 0 < len(selected(environment)) < len(resources)


def lane_params(lanes):
    groups = {}
    for lane in lanes:
        # Exercise native-browser under the existing viewer ID to preserve collection IDs.
        identifier = "viewer" if lane.name == "native-browser" else lane.name
        groups.setdefault(identifier, []).append(lane.name)
    return [pytest.param(names, id=identifier) for identifier, names in groups.items()]


@pytest.mark.parametrize("lanes", lane_params(lane for lane in ci_plan.LANES if lane.partition != "none"))
def test_local_partitioned_lanes_run_fully_unless_coordinates_are_explicit(monkeypatch, lanes):
    calls = []
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.delenv("CONFORMANCE_PARITY_SHARD", raising=False)
    monkeypatch.delenv("CONFORMANCE_PARITY_SHARDS", raising=False)
    monkeypatch.setattr(ci_plan.subprocess, "run", lambda args, **kwargs: calls.append((args, kwargs["env"])))
    for name in lanes:
        lane = ci_plan.lane_config(name)
        # Keep an operator-supplied subset option without adding a competing group.
        options = f"--conformance-group=0/{lane.count}" if lane.partition == "tests" else "--maxfail=2"
        monkeypatch.setenv("PYTEST_ADDOPTS", options)
        ci_plan.run_lane(lane.name)
        command, environment = calls[-1]
        assert not any(argument.startswith("--conformance-group") for argument in command)
        assert environment["PYTEST_ADDOPTS"] == options
        assert environment["CONFORMANCE_PARITY_SHARD"] == "0"
        assert environment["CONFORMANCE_PARITY_SHARDS"] == "1"
        assert not any(name.startswith("CONFORMANCE_PLAN_") for name in environment)
        assert "CONFORMANCE_CI_LANE" not in environment
        ci_plan.run_lane(lane.name, lane.count - 1, lane.count)
        command, environment = calls[-1]
        assert environment["CONFORMANCE_PLAN_ENTRY"] == ci_plan.entry(lane.name, lane.count - 1, lane.count)["id"]
        if lane.partition == "tests":
            assert f"--conformance-group={lane.count - 1}/{lane.count}" in command
        else:
            assert environment["CONFORMANCE_PARITY_SHARD"] == str(lane.count - 1)
            assert environment["CONFORMANCE_PARITY_SHARDS"] == str(lane.count)


@pytest.mark.parametrize("lanes", lane_params(lane for lane in ci_plan.LANES if lane.count > 1))
def test_multiworker_ci_requires_explicit_coordinates(monkeypatch, lanes):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.delenv("CONFORMANCE_PARITY_SHARD", raising=False)
    monkeypatch.delenv("CONFORMANCE_PARITY_SHARDS", raising=False)
    for name in lanes:
        with pytest.raises(ValueError, match="require explicit coordinates"):
            ci_plan.run_lane(name)


def test_local_resource_environment_preserves_unplanned_sharding(monkeypatch):
    calls = []
    lane = next(lane for lane in ci_plan.LANES if lane.partition == "resources")
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.setenv("CONFORMANCE_PARITY_SHARD", str(lane.count - 1))
    monkeypatch.setenv("CONFORMANCE_PARITY_SHARDS", str(lane.count))
    monkeypatch.setattr(ci_plan.subprocess, "run", lambda args, **kwargs: calls.append(kwargs["env"]))
    ci_plan.run_lane(lane.name)
    assert "CONFORMANCE_PLAN_ENTRY" not in calls[-1]
    assert calls[-1]["CONFORMANCE_PARITY_SHARD"] == str(lane.count - 1)
    assert calls[-1]["CONFORMANCE_PARITY_SHARDS"] == str(lane.count)
    monkeypatch.setenv("CONFORMANCE_PARITY_SHARDS", str(lane.count + 1))
    ci_plan.run_lane(lane.name)
    assert calls[-1]["CONFORMANCE_PARITY_SHARDS"] == str(lane.count + 1)


def test_setup_exposes_virtualenv_to_same_process_children(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    monkeypatch.setenv("GITHUB_PATH", str(tmp_path / "github-path"))
    monkeypatch.setenv("GITHUB_ENV", str(tmp_path / "github-env"))
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.setenv("PATH", os.environ["PATH"])
    monkeypatch.setenv("CONFORMANCE_CI_PYTHON", "previous-python")
    monkeypatch.setattr(ci_plan.dynamo_version, "git_facts", lambda _root: {"git_commit": "abc"})
    monkeypatch.setattr(ci_plan.subprocess, "run", lambda args, **kwargs: calls.append((args, kwargs)))
    monkeypatch.setenv(ci_plan.dynamo_version.GIT_FACTS_ENV, "")
    monkeypatch.setattr(sys, "argv", [ci_plan.__file__, "--setup", "--export-git-facts", "--run", "core"])
    ci_plan.main()
    binary = tmp_path / "conformance-ci-venv/bin"
    python = str(binary / "python3")
    for command, options in calls[-2:]:
        assert command[0] == python
        assert options["env"]["PATH"].split(os.pathsep)[0] == str(binary)
        assert options["env"]["CONFORMANCE_CI_PYTHON"] == python
    assert (tmp_path / "github-path").read_text().splitlines()[-1] == str(binary)
    assert (tmp_path / "github-env").read_text().splitlines() == [
        f"CONFORMANCE_CI_PYTHON={python}",
        f"{ci_plan.dynamo_version.GIT_FACTS_ENV}={tmp_path / 'conformance-git-facts.json'}",
    ]
    os.environ.pop(ci_plan.dynamo_version.GIT_FACTS_ENV, None)


@pytest.mark.parametrize("case", ["shard-only", "count-only", "custom", "negative-index", "outside", "zero-count", "negative-count"])
def test_local_resource_coordinate_defaults_and_validation(monkeypatch, case):
    calls = []
    lane = next(lane for lane in ci_plan.LANES if lane.partition == "resources")
    custom = lane.count + 1
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.delenv("CONFORMANCE_PARITY_SHARD", raising=False)
    monkeypatch.delenv("CONFORMANCE_PARITY_SHARDS", raising=False)
    monkeypatch.setattr(ci_plan.subprocess, "run", lambda args, **kwargs: calls.append(kwargs["env"]))
    index = 0 if case in {"shard-only", "count-only", "zero-count", "negative-count"} else custom - 1
    count = 1 if case == "shard-only" else custom
    if case == "negative-index":
        index = -1
    elif case == "outside":
        index = count
    elif case == "zero-count":
        count = 0
    elif case == "negative-count":
        count = -1
    if case != "count-only":
        monkeypatch.setenv("CONFORMANCE_PARITY_SHARD", str(index))
    if case != "shard-only":
        monkeypatch.setenv("CONFORMANCE_PARITY_SHARDS", str(count))
    if not 0 <= index < count:
        with pytest.raises(ValueError, match="invalid local resource"):
            ci_plan.run_lane(lane.name)
        assert not calls
        return
    ci_plan.run_lane(lane.name)
    assert calls[-1]["CONFORMANCE_PARITY_SHARD"] == str(index)
    assert calls[-1]["CONFORMANCE_PARITY_SHARDS"] == str(count)
    assert not any(name.startswith("CONFORMANCE_PLAN_") for name in calls[-1])


def test_custom_local_resource_partitions_cover_corpus_once(monkeypatch):
    calls = []
    lane = next(lane for lane in ci_plan.LANES if lane.partition == "resources")
    count = lane.count + 1
    resources = [{"path": f"resource-{index}"} for index in range(2 * count + 1)]
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.setenv("CONFORMANCE_PARITY_SHARDS", str(count))
    monkeypatch.setattr(ci_plan.subprocess, "run", lambda args, **kwargs: calls.append(kwargs["env"]))
    observed = []
    for index in range(count):
        monkeypatch.setenv("CONFORMANCE_PARITY_SHARD", str(index))
        ci_plan.run_lane(lane.name)
        environment = calls[-1]
        assert not any(name.startswith("CONFORMANCE_PLAN_") for name in environment)
        observed.extend(row["path"] for row in ci_coverage.select_resources(resources, profile="exhaustive",
            shard=int(environment["CONFORMANCE_PARITY_SHARD"]), shards=int(environment["CONFORMANCE_PARITY_SHARDS"])))
    assert sorted(observed) == sorted(row["path"] for row in resources)


@pytest.mark.parametrize("fault", ["unknown-field", "bad-count", "duplicate", "missing-fixtures", "partitioned-fixtures"])
def test_lane_file_uses_plan_validation(tmp_path, fault):
    rows = json.loads((ci_plan.ROOT / "conformance/utils/ci-lanes.json").read_bytes())
    if fault == "unknown-field":
        rows[0]["unknown"] = 1
    elif fault == "bad-count":
        rows[0]["count"] = True
    elif fault == "duplicate":
        rows.append(rows[0])
    elif fault == "missing-fixtures":
        rows.pop()
    else:
        rows[-1]["partition"] = "tests"
    path = tmp_path / "lanes.json"
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="CI plan"):
        ci_plan.load_lanes(path)


def test_lane_file_preserves_all_worker_defaults():
    lanes, fixtures = ci_plan.load_lanes()
    assert lanes == ci_plan.LANES
    assert fixtures == ci_plan.FIXTURES
    assert not any(item["lane"] == fixtures.name for item in ci_plan.plan())
    assert ci_plan.entry(fixtures.name)["id"] == "fixtures-0"


def test_comparison_browser_module_uses_sharded_viewer_lane():
    module = f"{ci_plan.TESTS}/test_browser_harry_comparison.py"
    for lane in ['core', 'fixtures']:
        assert f"--ignore={module}" in ci_plan.pytest_arguments(lane)
    assert module in ci_plan.pytest_arguments('viewer')
    assert module not in ci_plan.pytest_arguments('native-browser')


def test_all_browser_modules_have_explicit_noncore_ownership():
    modules = {path.name for path in (ci_plan.ROOT / ci_plan.TESTS).glob('test_*browser*.py')}
    routed = [argument for lane in ['browser', 'first-matrix', 'viewer', 'native-browser']
              for argument in ci_plan.pytest_arguments(lane)
              if argument.startswith(ci_plan.TESTS + '/test_') and '::' not in argument]
    for module in modules:
        path = f"{ci_plan.TESTS}/{module}"
        for lane in ['core', 'fixtures']:
            assert f"--ignore={path}" in ci_plan.pytest_arguments(lane), module
        assert routed.count(path) == (2 if module == 'test_browser_smoke.py' else 1), module
