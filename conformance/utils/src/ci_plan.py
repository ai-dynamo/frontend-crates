# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Own conformance CI assignments and commands independently of GitHub orchestration."""
import argparse
from dataclasses import asdict, dataclass, field
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import uuid

import dynamo_version


ROOT = Path(__file__).resolve().parents[3]
TESTS = "conformance/utils/tests"

REPLAY_SKIP_REASON = "CONFORMANCE_V1_REPLAY_SKIP_REASON"
REPLAY_REPOSITORY = "ai-dynamo/frontend-crates"
REPLAY_WORKFLOW = ".github/workflows/ci.yml"
REPLAY_INPUTS = (
    "conformance/utils/src",  # Includes the release lockfile, registry and both Rust probes.
    f"{TESTS}/test_replay_latest.py", f"{TESTS}/conftest.py", f"{TESTS}/fixture_test_support.py",
    "conformance/utils/ci-requirements.in", "conformance/utils/publication-requirements.in",
    "conformance/dynamo-capture-inventory.yaml",
    "conformance/fixtures-unified-v2/families", "conformance/captures",
    REPLAY_WORKFLOW, ".gitattributes", ".cargo", "rust-toolchain", "rust-toolchain.toml",
)

# These are the full test identities whose resource corpus is partitioned across
# qualification runners. Other tests execute once, rather than once per shard.
QUALIFICATION_NODES = (
    f"{TESTS}/test_viewer_snapshot_parity.py::test_bundled_history_json_snapshots_match_original_yaml",
    f"{TESTS}/test_viewer_snapshot_parity.py::test_full_corpus_json_snapshots_match_python_and_javascript_resolution",
    f"{TESTS}/test_unified_taxonomy_covers_corpus.py::test_reference_backfills_require_request_bound_version_receipts",
    f"{TESTS}/test_model.py::test_shared_javascript_matrix_contracts",
    f"{TESTS}/test_structural_response_case.py::test_structural_request_is_bound_in_every_retained_dynamo_column",
)
BROWSER_MODULES = {
    "browser": ("test_browser_smoke.py",),
    "viewer": ("test_browser_viewer.py", "test_browser_harry_comparison.py"),
    "native-browser": ("test_native_publication_browser.py", "test_capture_split_browser.py", "test_browser_download_scheduler.py"),
}
VIEWER_SMOKE_TESTS = (
    "test_schema_popup_opens_and_fits_across_themes_viewports_and_transpose",
    "test_popup_headings_include_compact_references",
)
FIRST_MATRIX_TEST = "test_first_visible_matrix_matches_transpose_url"
BAZEL_FIXTURE_REMAINDER = (
    f"{TESTS}/test_capture_preservation.py::test_preserved_history_matches_committed_baseline",
    f"{TESTS}/test_replay_latest.py::test_latest_v1_replay_matches_committed_yaml",
    f"{TESTS}/test_ci_plan.py::test_git_facts_cli_output_reuses_release_fingerprint",
    f"{TESTS}/test_ci_plan.py::test_fixture_tests_are_owned_by_bazel_or_ci_remainder",
    # These cases inspect the live workspace or invoke its checkout-level CI commands.
    f"{TESTS}/test_capture_sources.py::test_current_source_status_rejects_stale_catalog_and_cleans_view",
    f"{TESTS}/test_capture_verification.py::test_rust_ci_retains_real_receipts_only_after_tests_start",
    f"{TESTS}/test_ci_coverage.py::test_bazel_cache_plan_separates_main_and_pr_namespaces",
    f"{TESTS}/test_ci_coverage.py::test_bazel_cache_workflow_restores_main_before_pr_and_keeps_cache_failures_nonfatal",
    f"{TESTS}/test_ci_coverage.py::test_bazel_ci_fails_when_linux_sandbox_falls_back_to_processwrapper",
    f"{TESTS}/test_ci_coverage.py::test_bazel_ci_requires_linux_sandbox_and_runs_the_isolation_canary",
    f"{TESTS}/test_ci_coverage.py::test_bazel_explicit_tests_match_cargo_test_targets",
    f"{TESTS}/test_ci_coverage.py::test_bazel_multimodal_feature_repositories_use_workspace_cargo_checksums",
    f"{TESTS}/test_ci_coverage.py::test_bazel_pr_run_prunes_old_action_cache_entries_and_keeps_hits",
    f"{TESTS}/test_ci_coverage.py::test_bazel_scheduled_and_dispatched_tests_ignore_test_result_cache",
    # These history assertions depend on Git metadata that Bazel runfiles omit.
    f"{TESTS}/test_expanded_case_display.py::test_expanded_single_family_cases_have_named_sections",
    f"{TESTS}/test_expanded_case_display.py::test_gpt_oss_historical_route_boundary_reaches_the_viewer",
    # This test compiles generated Rust with rustc and rustfmt, which the Bazel fixture
    # target does not declare; there it would skip instead of running.
    f"{TESTS}/test_peer_rust_errors.py::test_streaming_peer_failures_are_preserved_for_both_terminal_schedules",
    # These tests need Node or Selenium, which the Bazel fixture target does not declare.
    f"{TESTS}/test_ci_coverage.py::test_browser_collection_declares_latest_and_history_dependencies",
    f"{TESTS}/test_execution_manifests.py::test_ordinary_verified_import_retains_receipt_without_duplicate_proof",
    f"{TESTS}/test_execution_manifests.py::test_filename_references_read_yaml_edits_without_renaming",
    f"{TESTS}/test_execution_manifests.py::test_proof_only_admits_real_errors_empty_outputs_and_mixed_capabilities",
    f"{TESTS}/test_execution_manifests.py::test_proof_only_keeps_document_overrides",
    f"{TESTS}/test_execution_manifests.py::test_proof_only_readers_reject_corrupt_receipts_and_membership",
    f"{TESTS}/test_execution_manifests.py::test_proof_only_unchanged_checkpoint_preserves_full_records_and_shared_readers",
    f"{TESTS}/test_execution_manifests.py::test_python_and_javascript_read_the_same_compact_yaml",
    f"{TESTS}/test_family_coverage.py::test_marker_lint_checks_registered_families",
    f"{TESTS}/test_family_coverage.py::test_marker_lint_accepts_unified_family_aliases",
    f"{TESTS}/test_family_coverage.py::test_declared_tokens_render_non_orphan",
    f"{TESTS}/test_family_coverage.py::test_kimi_k3_composite_markers_render_as_longest_declared_tokens",
    f"{TESTS}/test_family_coverage.py::test_kimi_k3_opaque_composite_regions_keep_marker_text_as_data",
    f"{TESTS}/test_family_coverage.py::test_undeclared_pipe_token_still_orphans",
    f"{TESTS}/test_colorize_parity.py::test_colorize_markup_parity",
    f"{TESTS}/test_colorize_parity.py::test_colorize_stream_deltas_parity",
    f"{TESTS}/test_colorize_parity.py::test_kimi_k3_linked_renderer_has_no_orphan_composite_markers",
    f"{TESTS}/test_colorize_parity.py::test_output_string_whitespace_is_not_rendered_as_input_grammar_whitespace",
    f"{TESTS}/test_model.py::test_column_popup_groups_variants_before_families",
    f"{TESTS}/test_model.py::test_unavailable_popup_renders_detail_or_code",
    f"{TESTS}/test_model.py::test_text_and_reasoning_output_do_not_red_highlight_marker_shaped_content",
    f"{TESTS}/test_model.py::test_admitted_token_input_shows_exact_ids_pieces_and_protocol",
    f"{TESTS}/test_viewer_data.py::test_browser_data_primitives_and_tar_guards",
    f"{TESTS}/test_viewer_data.py::test_python_codec_decodes_to_lossless_javascript_values",
)


@dataclass(frozen=True)
class Lane:
    name: str
    count: int = 1
    processes: int = 0
    bundler: bool = False
    partition: str = "none"
    distribution: str = "loadfile"
    default_seconds: int = 1
    test_seconds: dict[str, int] = field(default_factory=dict)


def qualification_nodes():
    return QUALIFICATION_NODES


def bazel_owned_fixture_tests(fixture_nodes):
    fixture_nodes = set(fixture_nodes)
    remainder = bazel_fixture_remainder_nodes(fixture_nodes)
    return fixture_nodes - remainder


def bazel_fixture_remainder_nodes(fixture_nodes):
    fixture_nodes = set(fixture_nodes)
    matched = set()
    missing = []
    for selector in BAZEL_FIXTURE_REMAINDER:
        nodes = {node for node in fixture_nodes
                 if node == selector or node.startswith(selector + "[")}
        if not nodes:
            missing.append(selector)
        matched.update(nodes)
    if missing:
        raise ValueError(f"Bazel fixture remainder is absent from fixture inventory: {missing}")
    return matched


def bazel_fixture_deselections():
    return [f"--deselect={node}" for node in BAZEL_FIXTURE_REMAINDER]


def bazel_pytest_arguments(target_arguments, *, shard=None):
    arguments = [*pytest_arguments("fixtures"), *bazel_fixture_deselections(), *target_arguments,
                 "-p", "no:cacheprovider"]
    if shard is not None:
        index, count = shard
        if type(index) is not int or type(count) is not int or count < 1 or not 0 <= index < count:
            raise ValueError(f"invalid Bazel fixture shard coordinates: {index}/{count}")
        if count > 1:
            arguments.append(f"--conformance-group={index}/{count}")
    return arguments


def verify_bazel_fixture_coverage(fixture_nodes, target_specs, selections, expected_targets):
    fixture_node_list = list(fixture_nodes)
    if len(fixture_node_list) != len(set(fixture_node_list)):
        raise ValueError("Bazel fixture inventory contains duplicate test selections")
    fixture_nodes = set(fixture_node_list)
    expected = bazel_owned_fixture_tests(fixture_nodes)
    specs = {row["target"]: row for row in target_specs}
    if len(specs) != len(target_specs) or set(specs) != set(expected_targets):
        raise ValueError(f"declared Bazel fixture targets differ: expected={sorted(expected_targets)}, actual={sorted(specs)}")
    selected = set()
    coordinates = set()
    for row in selections:
        target = row["target"]
        index, count = row["index"], row["count"]
        if (target not in specs or count != specs[target]["shards"] or type(count) is not int
                or type(index) is not int or count < 1 or not 0 <= index < count):
            raise ValueError(f"invalid Bazel fixture shard receipt: {row}")
        if row.get("arguments") != specs[target].get("arguments", []):
            raise ValueError(f"Bazel fixture arguments differ from their declaration: {target}")
        coordinate = (target, index)
        if coordinate in coordinates:
            raise ValueError(f"duplicate Bazel fixture shard receipt: {coordinate}")
        coordinates.add(coordinate)
        selected_nodes = row["selected"]
        nodes = set(selected_nodes)
        if len(nodes) != len(selected_nodes):
            raise ValueError(f"Bazel fixture shard contains duplicate test selections: {target}/{index}")
        if selected & nodes:
            raise ValueError(f"Bazel fixture tests are assigned more than once: {sorted(selected & nodes)}")
        selected.update(nodes)
    required_coordinates = {(target, index) for target, spec in specs.items()
                            for index in range(spec["shards"])}
    if coordinates != required_coordinates:
        raise ValueError(f"Bazel fixture shards differ: missing={sorted(required_coordinates - coordinates)}, extra={sorted(coordinates - required_coordinates)}")
    if selected != expected:
        raise ValueError(f"Bazel fixture selection differs: missing={sorted(expected - selected)}, extra={sorted(selected - expected)}")
    return {"fixture_tests": len(fixture_nodes), "bazel_tests": len(expected), "targets": len(specs),
            "shards": len(coordinates)}


def plan(lanes=None):
    lanes = LANES if lanes is None else tuple(lanes)
    if not lanes or len({lane.name for lane in lanes}) != len(lanes):
        raise ValueError("CI plan requires unique, nonempty lane names")
    if any(not isinstance(lane.name, str) or re.fullmatch(r"[a-z][a-z0-9-]*", lane.name) is None
           or type(lane.count) is not int or lane.count < 1
           or type(lane.processes) is not int or lane.processes < 0
           or type(lane.bundler) is not bool
           or lane.partition not in {"none", "tests", "resources"}
           or lane.distribution not in {"loadfile", "loadgroup"}
           or type(lane.default_seconds) is not int or lane.default_seconds < 1
           or not isinstance(lane.test_seconds, dict)
           or any(not isinstance(node, str) or type(seconds) is not int or seconds < 1
                  for node, seconds in lane.test_seconds.items()) for lane in lanes):
        raise ValueError("CI plan requires valid partition, process limits and test durations")
    result = [{"id": f"{lane.name}-{index}", "lane": lane.name, "index": index,
               "count": lane.count, "bundler": lane.bundler}
              for lane in lanes for index in range(lane.count)]
    if len({item["id"] for item in result}) != len(result):
        raise ValueError("CI plan contains duplicate worker identities")
    return result


def load_lanes(path=ROOT / "conformance/utils/ci-lanes.json"):
    # Fixed workloads preserve runner budgets, independently of model/release
    # counts. Scheduling changes must still invalidate execution receipts.
    rows = json.loads(Path(path).read_bytes())
    if not isinstance(rows, list):
        raise ValueError("CI plan requires a list of lanes")
    try:
        lanes = tuple(Lane(**row) for row in rows)
    except TypeError as error:
        raise ValueError("CI plan requires valid Lane fields") from error
    plan(lanes)
    fixtures = tuple(lane for lane in lanes if lane.name == "fixtures")
    if len(fixtures) != 1 or fixtures[0].count != 1 or fixtures[0].partition != "none":
        raise ValueError("CI plan requires one unpartitioned fixtures worker")
    return tuple(lane for lane in lanes if lane.name != "fixtures"), fixtures[0]


LANES, FIXTURES = load_lanes()


def entry(lane, index=0, count=None):
    if type(index) is not int or count is not None and type(count) is not int:
        raise ValueError(f"unknown CI lane or invalid coordinates: {lane} {index}/{count}")
    candidates = plan((*LANES, FIXTURES))
    matches = [item for item in candidates if item["lane"] == lane and item["index"] == index
               and (count is None or item["count"] == count)]
    if len(matches) != 1:
        raise ValueError(f"unknown CI lane or invalid coordinates: {lane} {index}/{count}")
    return matches[0]


def lane_config(name):
    return next(lane for lane in (*LANES, FIXTURES) if lane.name == name)


def test_group(item):
    return f"{item['index']}/{item['count']}" if lane_config(item["lane"]).partition == "tests" else None


def timing_key(node):
    return node.removeprefix(TESTS + "/")


def _test_seconds(node, lane):
    # Initial weights came from CI run 46567442894. Unmeasured or new tests use the lane default.
    return lane.test_seconds.get(timing_key(node), lane.default_seconds)


def duration_order(nodes, lane):
    return sorted(nodes, key=lambda node: -_test_seconds(node, lane))


def select_test_group(nodes, index, count, lane=None):
    nodes = sorted(nodes)
    if lane is None or not lane.test_seconds:
        return nodes[index::count]
    # Longest first, with deterministic ties by test ID and then shard index.
    groups = [[] for _ in range(count)]
    totals = [0] * count
    for node in duration_order(nodes, lane):
        target = min(range(count), key=totals.__getitem__)
        groups[target].append(node)
        totals[target] += _test_seconds(node, lane)
    return groups[index]


def resource_shard(item):
    return {"index": item["index"], "count": item["count"]} if lane_config(item["lane"]).partition == "resources" else {"index": 0, "count": 1}


def pytest_arguments(lane, *, bazel_remainder=False):
    smoke = f"{TESTS}/{BROWSER_MODULES['browser'][0]}"
    if lane == "fixtures" and bazel_remainder:
        return [*BAZEL_FIXTURE_REMAINDER, "-q"]
    if lane in {"fixtures", "core"}:
        return [TESTS, "-q", "--conformance-scope", "fixtures" if lane == "fixtures" else "publication",
                *[f"--ignore={TESTS}/{name}" for modules in BROWSER_MODULES.values() for name in modules],
                *[f"--deselect={node}" for node in QUALIFICATION_NODES],
                *(["--durations=25", "-vv"] if lane_config(lane).processes else [])]
    if lane == "qualification":
        return [*QUALIFICATION_NODES, "-vv", "-rP", "--durations=25"]
    if lane == "native-browser":
        return [*[f"{TESTS}/{name}" for name in BROWSER_MODULES["native-browser"]], "-vv", "--durations=25"]
    if lane == "browser":
        return [smoke, "-k",
                " and ".join(f"not {name}" for name in (FIRST_MATRIX_TEST, *VIEWER_SMOKE_TESTS)),
                "-vv", "--durations=25"]
    if lane == "first-matrix":
        return [smoke, "-k", FIRST_MATRIX_TEST, "-vv", "--durations=25"]
    if lane == "viewer":
        return [*[f"{TESTS}/{name}" for name in BROWSER_MODULES["viewer"]],
                *[f"{smoke}::{name}" for name in VIEWER_SMOKE_TESTS], "-vv", "--durations=25"]
    if lane == "all":
        return [TESTS, "-q"]
    raise ValueError(f"unknown CI lane: {lane}")


def plan_digest():
    lanes = (*LANES, FIXTURES)
    policy = {"lanes": [asdict(lane) for lane in lanes],
              "pytest": {lane.name: pytest_arguments(lane.name) for lane in lanes},
              "bazel_fixture_remainder": pytest_arguments("fixtures", bazel_remainder=True),
              "latest_v1_replay_inputs": REPLAY_INPUTS}
    return hashlib.sha256(json.dumps(policy, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def lane_environment(item, environment):
    environment = dict(environment)
    environment.update({"CONFORMANCE_PLAN_ID": plan_digest(), "CONFORMANCE_PLAN_ENTRY": item["id"],
                        "CONFORMANCE_CI_LANE": item["lane"], "CONFORMANCE_PLAN_INDEX": str(item["index"]),
                        "CONFORMANCE_PLAN_COUNT": str(item["count"]), "CONFORMANCE_PARITY_SHARD": "0",
                        "CONFORMANCE_PARITY_SHARDS": "1"})
    resource = resource_shard(item)
    environment.update({"CONFORMANCE_PARITY_SHARD": str(resource["index"]),
                        "CONFORMANCE_PARITY_SHARDS": str(resource["count"])})
    if environment.get("GITHUB_ACTIONS") == "true":
        environment.update({"CONFORMANCE_INCLUDE_HISTORY": "true", "CONFORMANCE_COVERAGE": "exhaustive"})
    return environment


def setup(*, export_git_facts=False):
    # RUNNER_TEMP is private to the GitHub job; use one environment across its
    # steps so publication, gate, and lane bootstraps cannot drift.
    runtime = Path(os.environ["RUNNER_TEMP"])
    binary = runtime / "conformance-ci-venv" / "bin"
    subprocess.run([sys.executable, "-m", "venv", str(binary.parent)], check=True)
    python = str(binary / "python3")
    subprocess.run([python, "-m", "pip", "install", "--quiet", "-r",
                    str(ROOT / "conformance/utils/ci-requirements.in")], check=True)
    # GitHub command files affect later steps; same-process shell and Node
    # children must resolve the same Python environment immediately.
    os.environ["CONFORMANCE_CI_PYTHON"] = python
    facts_path = None
    if export_git_facts:
        facts_path = runtime / "conformance-git-facts.json"
        facts_path.write_text(json.dumps(dynamo_version.git_facts(ROOT), sort_keys=True) + "\n")
        os.environ[dynamo_version.GIT_FACTS_ENV] = str(facts_path)
    if os.environ.get("PATH", "").split(os.pathsep, 1)[0] != str(binary):
        os.environ["PATH"] = str(binary) + os.pathsep + os.environ.get("PATH", "")
    if os.environ.get("GITHUB_PATH"):
        with Path(os.environ["GITHUB_PATH"]).open("a") as output:
            output.write(str(binary) + "\n")
    if os.environ.get("GITHUB_ENV"):
        with Path(os.environ["GITHUB_ENV"]).open("a") as output:
            output.write(f"CONFORMANCE_CI_PYTHON={python}\n")
            if facts_path:
                output.write(f"{dynamo_version.GIT_FACTS_ENV}={facts_path}\n")
    return python


def baseline(python, environment):
    destination = environment.get("CONFORMANCE_BASELINE_DIR")
    if not destination and environment.get("GITHUB_ACTIONS") == "true":
        destination = str(Path(environment["RUNNER_TEMP"]) / "baseline-selection")
    if not destination:
        return
    baseline_environment = {key: value for key, value in environment.items()
                            if not key.startswith("CONFORMANCE_PLAN_")
                            and key not in {"CONFORMANCE_CI_LANE", "PYTEST_ADDOPTS", "CONFORMANCE_CI_SHARD"}}
    baseline_environment["CONFORMANCE_SELECTION_DIR"] = destination
    path = Path(destination)
    path.mkdir(parents=True, exist_ok=True)
    # Collection is independent of lane membership; omitted selectors must fail
    # accounting rather than shrink both the plan and its expected inventory.
    with (path.parent / "test-inventory.log").open("w") as output:
        subprocess.run([python, "-m", "pytest", TESTS, "--collect-only", "-q"], cwd=ROOT,
                       env=baseline_environment, stdout=output, stderr=subprocess.STDOUT, check=True)
    fixture_directory = path.parent / f"{path.name}-fixture-scope"
    fixture_directory.mkdir(parents=True, exist_ok=True)
    fixture_environment = dict(baseline_environment)
    fixture_environment["CONFORMANCE_SELECTION_DIR"] = str(fixture_directory)
    with (path.parent / "fixture-test-inventory.log").open("w") as output:
        subprocess.run([python, "-m", "pytest", *pytest_arguments("fixtures"), "--collect-only"],
                       cwd=ROOT, env=fixture_environment,
                       stdout=output, stderr=subprocess.STDOUT, check=True)
    fixture_documents = read_selection_documents(fixture_directory)
    bazel_owned = sorted(bazel_owned_fixture_tests(
        node for document in fixture_documents for node in document["selected"]))
    for manifest in path.glob("*.json"):
        document = json.loads(manifest.read_bytes())
        document["bazel_owned"] = bazel_owned
        manifest.write_text(json.dumps(document, sort_keys=True))


def read_selection_documents(directory):
    paths = sorted(directory.glob("*.json"))
    if not paths:
        raise ValueError(f"missing test selection manifests: {directory}")
    return [json.loads(path.read_bytes()) for path in paths]


def _replay_actions(path, actions_token):
    request = Request(f"https://api.github.com/repos/{REPLAY_REPOSITORY}/actions/{path}")
    if actions_token:
        request.add_unredirected_header("Authorization", f"Bearer {actions_token}")
    # One retry absorbs a transient timeout like the one in run 47181242403. An HTTP
    # status, such as a 401 or a rate limit, is a real answer and is not retried.
    for attempt in range(2):
        try:
            with urlopen(request, timeout=5) as response:
                return json.load(response)
        except HTTPError:
            raise
        except (HTTPException, OSError):
            if attempt:
                raise


def _checked_replay_inputs(git, branch, tip, actions_token):
    query = urlencode({"branch": branch, "event": "push", "status": "completed", "per_page": 3})
    for run in _replay_actions(f"workflows/ci.yml/runs?{query}", actions_token)["workflow_runs"]:
        base = run["head_sha"]
        if (run["path"] != REPLAY_WORKFLOW or run["event"] != "push" or run["head_branch"] != branch
                or run["head_repository"]["full_name"] != REPLAY_REPOSITORY or run["status"] != "completed"
                or re.fullmatch(r"[0-9a-f]{40}", base) is None):
            continue
        if git("merge-base", "--is-ancestor", base, tip, check=False).returncode != 0:
            continue
        diff = git("diff", "--quiet", "--no-ext-diff", "--no-textconv", "--no-renames", base, "--",
                   *REPLAY_INPUTS, check=False)
        if diff.returncode == 1:
            continue
        diff.check_returncode()

        # A successful workflow can skip the fixtures job on some mirror pushes.
        run_id, attempt = run["id"], run["run_attempt"]
        if type(run_id) is not int or type(attempt) is not int:
            continue
        jobs = _replay_actions(f"runs/{run_id}/attempts/{attempt}/jobs?per_page=100", actions_token)["jobs"]
        fixtures = [job for job in jobs if job["name"] == "conformance-fixtures"]
        if len(fixtures) == 1:
            job = fixtures[0]
            if (job["head_sha"] == base and job["run_id"] == run_id and job["run_attempt"] == attempt
                    and job["status"] == "completed" and job["conclusion"] == "success"):
                return f"Latest v1 replay inputs unchanged from successful conformance-fixtures run {run_id}, attempt {attempt} ({base})"
    return None


def replay_skip_reason(environment, *, actions_token=None):
    if environment.get("GITHUB_ACTIONS") != "true" or environment.get("GITHUB_REPOSITORY") != REPLAY_REPOSITORY:
        return None
    ref = environment.get("GITHUB_REF", "")
    mirror = re.fullmatch(r"refs/heads/(pull-request/[0-9]+)", ref)
    event = environment.get("GITHUB_EVENT_NAME")
    if not (mirror and event in {"push", "workflow_dispatch"}):
        return None

    def git(*args, check=True):
        return subprocess.run(["git", *args], cwd=ROOT, env=dynamo_version.git_subprocess_env(),
                              capture_output=True, text=True, check=check)

    try:
        head = git("rev-parse", "HEAD").stdout.strip()
        if head != environment.get("GITHUB_SHA"):
            return None
        main = git("rev-parse", "--verify", "refs/remotes/origin/main^{commit}").stdout.strip()
        return (_checked_replay_inputs(git, "main", main, actions_token)
                or _checked_replay_inputs(git, mirror[1], head, actions_token))
    except (HTTPException, OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        print(f"Latest v1 replay will run because prior CI validation could not be checked: {error}", file=sys.stderr)
        return None


def run_lane(lane, index=None, count=None, *, python=None, family=None, junit_xml=None,
             full_fixtures=False):
    if full_fixtures and lane != "fixtures":
        raise ValueError("--full-fixtures requires the fixtures lane")
    actions_token = os.environ.pop("GH_TOKEN", None)
    environment = dict(os.environ)
    environment.pop(REPLAY_SKIP_REASON, None)
    junit_fallback = environment.get("CONFORMANCE_JUNIT_FALLBACK") == "true"
    python = python or environment.get("CONFORMANCE_CI_PYTHON", sys.executable)
    config = None if lane == "all" else lane_config(lane)
    # Local commands historically run the whole lane, with optional user-supplied
    # pytest filtering. Only explicit coordinates opt into the distributed plan.
    local_unplanned = environment.get("GITHUB_ACTIONS") != "true" and index is None and count is None
    ci_remainder = lane == "fixtures" and environment.get("GITHUB_ACTIONS") == "true" and not full_fixtures
    arguments = pytest_arguments(lane, bazel_remainder=True) if ci_remainder else pytest_arguments(lane)
    if family is not None:
        arguments.extend(["--family", family])
    if lane == "all" or local_unplanned:
        environment = {key: value for key, value in environment.items()
                       if not key.startswith("CONFORMANCE_PLAN_") and key != "CONFORMANCE_CI_LANE"}
        resource_index, resource_count = 0, 1
        if lane != "all" and config.partition == "resources":
            # Local resource partitioning predates the hosted worker plan and
            # permits arbitrary budgets, with independent defaults of 0 and 1.
            resource_index = int(environment.get("CONFORMANCE_PARITY_SHARD", "0"))
            resource_count = int(environment.get("CONFORMANCE_PARITY_SHARDS", "1"))
            if not 0 <= resource_index < resource_count:
                raise ValueError("invalid local resource coordinates")
        environment.update({"CONFORMANCE_PARITY_SHARD": str(resource_index),
                            "CONFORMANCE_PARITY_SHARDS": str(resource_count)})
    else:
        if index is None and config.partition == "resources" and "CONFORMANCE_PARITY_SHARD" in environment:
            index = int(environment["CONFORMANCE_PARITY_SHARD"])
        if count is None and config.partition == "resources" and "CONFORMANCE_PARITY_SHARDS" in environment:
            count = int(environment["CONFORMANCE_PARITY_SHARDS"])
        if environment.get("GITHUB_ACTIONS") == "true" and config.count > 1 and (index is None or count is None):
            raise ValueError("multi-worker CI lanes require explicit coordinates")
        index = 0 if index is None else index
        item = entry(lane, index, count)
        environment = lane_environment(item, environment)
        group = test_group(item)
        if group is not None:
            arguments.append(f"--conformance-group={group}")
    if config is not None and config.processes:
        arguments.extend([f"--numprocesses={config.processes}", f"--dist={config.distribution}"])
        if config.partition != "resources":
            arguments.append("--no-loadscope-reorder")
    if lane == "fixtures":
        baseline(python, environment)
        skip_reason = replay_skip_reason(environment, actions_token=actions_token)
        if skip_reason:
            environment[REPLAY_SKIP_REASON] = skip_reason
            # The receipt must distinguish an intentional pytest skip from a pass.
            junit_fallback = True
            arguments.append("-rs")
    if environment.get("GITHUB_ACTIONS") == "true":
        environment.update({"CONFORMANCE_INCLUDE_HISTORY": "true", "CONFORMANCE_COVERAGE": "exhaustive"})
    if lane in {"all", "core"}:
        history = ["--include-history"] if environment.get("CONFORMANCE_INCLUDE_HISTORY") == "true" else []
        subprocess.run([python, str(ROOT / "conformance/utils/src/viewer_catalog.py"), "--check", *history],
                       cwd=ROOT, env=environment, check=True)
    if junit_xml is None and junit_fallback:
        report_root = Path(environment.get("CONFORMANCE_JUNIT_DIR") or environment.get("RUNNER_TEMP") or tempfile.gettempdir())
        report_root.mkdir(parents=True, exist_ok=True)
        report_path = report_root / f"conformance-{lane}-{uuid.uuid4().hex}.xml"
    elif junit_xml is not None:
        report_path = Path(junit_xml).resolve()
        report_path.parent.mkdir(parents=True, exist_ok=True)
    command = [python, "-m", "pytest", *arguments]
    include_junit = junit_xml is not None or junit_fallback
    if include_junit:
        command.extend(["--junitxml", str(report_path)])
    result = subprocess.run(command, cwd=ROOT, env=environment, check=False)
    selection_dir = environment.get("CONFORMANCE_SELECTION_DIR")
    if selection_dir and include_junit and report_path.is_file():
        report = report_path.read_text(encoding="utf-8")
        for receipt_path in Path(selection_dir).glob("*.json"):
            receipt = json.loads(receipt_path.read_bytes())
            if receipt.get("plan", {}).get("entry") == environment.get("CONFORMANCE_PLAN_ENTRY"):
                receipt["junit_xml"] = report
                receipt_path.write_text(json.dumps(receipt, sort_keys=True))
                break
    if result is not None and result.returncode:
        raise subprocess.CalledProcessError(result.returncode, command)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", action="store_true")
    parser.add_argument("--setup", action="store_true")
    parser.add_argument("--run", choices=[*(lane.name for lane in LANES), "fixtures", "all"])
    parser.add_argument("--index", type=int)
    parser.add_argument("--count", type=int)
    parser.add_argument("--family", help="run only parametrized cases labeled for this parser family")
    parser.add_argument("--full-fixtures", action="store_true",
                        help="run the complete fixture suite, including tests covered by Bazel")
    parser.add_argument("--junit-xml", type=Path, help="write the lane report to this exact path")
    parser.add_argument("--git-facts", type=Path, help="write the current checkout Git facts to this exact path")
    parser.add_argument("--export-git-facts", action="store_true", help="export Git facts during setup")
    args = parser.parse_args()
    if args.matrix:
        if args.setup or args.run or args.index is not None or args.count is not None or args.family is not None or args.full_fixtures or args.junit_xml is not None or args.git_facts is not None or args.export_git_facts:
            parser.error("--matrix cannot be combined with execution options")
        print(json.dumps(plan()))
        return
    if args.git_facts is not None:
        if args.setup or args.run or args.index is not None or args.count is not None or args.family is not None or args.full_fixtures or args.junit_xml is not None or args.export_git_facts:
            parser.error("--git-facts cannot be combined with execution options")
        args.git_facts.parent.mkdir(parents=True, exist_ok=True)
        args.git_facts.write_text(json.dumps(dynamo_version.git_facts(ROOT), sort_keys=True) + "\n")
        return
    if args.setup and not args.run and args.junit_xml is not None:
        parser.error("--junit-xml requires --run")
    if args.full_fixtures and args.run != "fixtures":
        parser.error("--full-fixtures requires --run fixtures")
    if not args.setup and not args.run or not args.run and (args.index is not None or args.count is not None or args.family is not None or args.junit_xml is not None):
        parser.error("--setup or --run is required; coordinates require --run")
    if args.export_git_facts and not args.setup:
        parser.error("--export-git-facts requires --setup")
    python = setup(export_git_facts=args.export_git_facts or os.environ.get("CONFORMANCE_EXPORT_GIT_FACTS") == "true") if args.setup else None
    if args.run:
        run_lane(args.run, args.index, args.count, python=python, family=args.family,
                 junit_xml=args.junit_xml, full_fixtures=args.full_fixtures)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
