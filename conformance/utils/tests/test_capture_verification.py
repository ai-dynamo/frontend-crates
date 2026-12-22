# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import yaml

import report_capture_verification
from bazel_test_support import STUB_PYTHON

IGNORED_FILTER = "not (" + "|".join([
    "binary_id(dynamo-parsers-v2::structural_tag_xgrammar)",
    "package(dynamo-multimodal)",
    "binary_id(dynamo-parsers) & test(=tool_calling::parsers::tests::test_ibm_granite_40_tiny_preview_simple)",
    "binary_id(dynamo-parsers) & test(=tool_calling::parsers::tests::test_salesforce_llama_xlam_2_8b_fc_r_simple)",
    "binary_id(dynamo-parsers::jail) & test(=tests::test_jailed_stream_mistral_false_positive_then_tool_calls_marker)",
    "binary(glm47_schema_conformance) & test(=authored_schemas_accept_valid_and_reject_invalid_wires)",
    "binary_id(dynamo-parsers-v2::glm47) & test(=glm47_schema_conformance::authored_schemas_accept_valid_and_reject_invalid_wires)",
    "binary_id(dynamo-parsers) & test(=tool_calling::structural_tag::tests::empty_xml_tool_compiles_and_terminates)",
    "binary_id(dynamo-parsers) & test(=tool_calling::structural_tag::tests::empty_xml_tool_rejects_argument_whitespace_loop)",
    "binary_id(dynamo-parsers) & test(=tool_calling::structural_tag::tests::native_empty_qwen_call_preserves_nonempty_framing)",
    "binary_id(dynamo-parsers::glm47_structural_tag) & test(=glm47_xgrammar_roundtrip)",
    "binary_id(dynamo-parsers) & test(=tool_calling::xml::differential_sweep::sweep_schema_corpus)",
    "binary_id(dynamo-parsers-v2) & test(=tool_calling::v1core::xml::differential_sweep::sweep_schema_corpus)",
    "binary_id(dynamo-renderer) & test(=template::oai::tests::adaptive_system_corpus_audit)",
    "binary_id(dynamo-renderer) & test(=template::oai::tests::dump_gptoss_tool_prompt)",
    "binary_id(conformance-publisher::frozen_aliases) & test(=all_aliases_match_frozen_python)",
    "binary_id(conformance-publisher::frozen_yaml) & test(=all_frozen_yaml_values_match)",
    "binary_id(dynamo-parsers-v2) & test(=unified::harmony::encoding::tests::concurrent_real_loader_initializes_an_empty_cache)",
    "binary_id(dynamo-renderer::qwen4_reference) & test(=formatter_and_tokenizer_match_the_python_reference)",
]) + ")"


def write_expected_receipts(directory, fault=None):
    for suite, blocking in report_capture_verification.SUITES.items():
        families = report_capture_verification.EXPECTED_FAMILIES if suite in report_capture_verification.FAMILY_SUITES else (None,)
        for family in families:
            if fault == "missing" and suite == "recorded-capture":
                continue
            if fault == "partial" and suite == "recorded-capture" and family == "gemma4":
                continue
            if fault == "missing_ergo" and suite == "recorded-capture" and family == "ergo":
                continue
            differences = ["case: expected differs from actual"] if fault == ("recorded" if blocking else "golden") else []
            document = {"schema": 1, "suite": suite, "checked": 1, "blocking": blocking,
                        "differences": differences}
            if family is not None:
                document["family"] = family
            suffix = f".{family}" if family is not None else ""
            (directory / f"{suite}{suffix}.json").write_text(json.dumps(document))


@pytest.mark.parametrize("fault", [None, "golden", "recorded", "missing", "partial", "missing_ergo", "empty", "wrong_severity", "stale"])
def test_executed_receipts_warn_for_golden_and_fail_for_unverified_yaml(tmp_path, fault, monkeypatch):
    monkeypatch.delenv("CONFORMANCE_CANDIDATE_TREE", raising=False)
    monkeypatch.delenv("GITHUB_SHA", raising=False)
    if fault == "stale":
        monkeypatch.setenv("GITHUB_SHA", "new-head")
    write_expected_receipts(tmp_path, fault)
    if fault in {"empty", "wrong_severity"}:
        path = tmp_path / "recorded-capture.beam.json"
        document = json.loads(path.read_text())
        document["checked"] = 0 if fault == "empty" else 1
        document["blocking"] = False if fault == "wrong_severity" else True
        path.write_text(json.dumps(document))
    script = Path(report_capture_verification.__file__)
    result = subprocess.run([sys.executable, str(script), "--directory", str(tmp_path), "--summary", str(tmp_path / "summary")],
                            capture_output=True, text=True)
    assert (result.returncode == 0) == (fault in {None, "golden"}), result.stderr
    if fault == "golden":
        assert "::warning::" in result.stdout
        assert "::error::" not in result.stdout
    if fault in {"recorded", "missing", "partial", "missing_ergo"}:
        assert "::error::" in result.stdout
    if fault == "missing_ergo":
        assert "Missing executed comparison: recorded-capture.ergo" in result.stdout
    if fault in {None, "golden", "recorded", "missing"}:
        assert "recorded-capture" in (tmp_path / "summary").read_text()


def test_required_rust_job_runs_full_checks_on_schedule_and_manual_dispatch():
    root = Path(__file__).resolve().parents[3]
    workflow = yaml.safe_load((root / ".github/workflows/ci.yml").read_text())
    steps = workflow["jobs"]["rust"]["steps"]
    execute = next(step for step in steps if step.get("id") == "rust")
    assert execute["run"] == 'tools/rust.sh "$RUST_MODE"'
    assert execute["env"]["RUST_MODE"].endswith("|| needs.prepare.outputs.rust_mode }}")
    triggers = workflow.get("on", workflow.get(True))
    assert triggers["schedule"] == [{"cron": "17 6 * * *"}]
    assert "workflow_dispatch" in triggers
    upload = next(step for step in steps if step.get("name") == "Retain executed capture comparisons")
    assert upload["if"] == "${{ needs.prepare.outputs.rust != 'false' && !cancelled() && steps.rust.outputs.capture_report_directory != '' }}"
    assert upload["with"]["path"] == "${{ steps.rust.outputs.capture_report_directory }}/*.json"
    assert upload["with"]["if-no-files-found"] == "error"
    # These job IDs own executed receipts and grammar compatibility; changes to
    # their scripts must run both checks without path-based admission.
    assert workflow["jobs"]["rust"]["needs"] == "prepare"
    assert "if" not in workflow["jobs"]["rust"]
    assert steps[0]["name"] == "Report unchanged Cargo inputs"
    for name in ("structural-tag-compat", "bazel-rust"):
        assert "if" not in workflow["jobs"][name]
    assert not (root / ".github/workflows/capture-approval.yml").exists()


def test_rust_ci_full_mode_runs_the_pre_bazel_cargo_set_and_publishes_receipts(tmp_path):
    root = Path(__file__).resolve().parents[3]
    commands = tmp_path / "commands"
    commands.mkdir()
    python3 = commands / "python3"
    python3.write_text(f"#!{STUB_PYTHON}\n" + textwrap.dedent("""\
        import json
        import os
        import sys
        from pathlib import Path

        args = sys.argv[1:]
        if args[0].endswith("unified_history.py") and "--materialize" in args:
            with open(os.environ["RUST_CI_FIXTURE_TRACE"], "a") as trace:
                trace.write(json.dumps(args) + "\\n")
            output = Path(args[args.index("--output") + 1])
            output.mkdir(parents=True, exist_ok=True)
            (output / "prepared").touch()
            sys.exit(0)
        os.execv(sys.executable, [sys.executable, *args])
    """))
    python3.chmod(0o755)
    cargo = commands / "cargo"
    cargo.write_text(f"#!{STUB_PYTHON}\n" + textwrap.dedent("""\
        import json
        import os
        import sys
        from pathlib import Path

        args = sys.argv[1:]
        with open(os.environ["RUST_CI_TRACE"], "a") as trace:
            trace.write(json.dumps(args) + "\\n")
        if args[:1] == ["metadata"]:
            print(json.dumps({"workspace_root": "/", "packages": []}))
        if args == ["nextest", "run", "--workspace", "--all-targets", "--locked"]:
            fixtures = Path(os.environ["CONFORMANCE_FIXTURES_ROOT"], "unified")
            assert (fixtures / "prepared").is_file()
            directory = Path(os.environ["CONFORMANCE_CAPTURE_REPORT_DIR"])
            for row in json.loads(os.environ["RUST_CI_RECEIPTS"]):
                (directory / row["name"]).write_text(json.dumps(row["document"]))
    """))
    cargo.chmod(0o755)
    receipts = []
    for suite, blocking in report_capture_verification.SUITES.items():
        families = report_capture_verification.EXPECTED_FAMILIES if suite in report_capture_verification.FAMILY_SUITES else (None,)
        for family in families:
            document = {"schema": 1, "suite": suite, "checked": 1, "blocking": blocking, "differences": []}
            if family is not None:
                document["family"] = family
            suffix = f".{family}" if family is not None else ""
            receipts.append({"name": f"{suite}{suffix}.json", "document": document})
    environment = {
        **{key: value for key, value in os.environ.items()
           if key not in {"GITHUB_SHA", "CONFORMANCE_CANDIDATE_TREE"}},
        "PATH": f"{commands}{os.pathsep}{os.defpath}",
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_OUTPUT": str(tmp_path / "outputs"),
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
        "RUST_CI_TRACE": str(tmp_path / "trace"),
        "RUST_CI_FIXTURE_TRACE": str(tmp_path / "fixture-trace"),
        "RUST_CI_RECEIPTS": json.dumps(receipts),
        "CONFORMANCE_GRAMMAR_PYTHON": sys.executable,
    }
    result = subprocess.run([str(root / "tools/rust.sh"), "full"], cwd=root, env=environment,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    fixture_calls = [json.loads(line) for line in (tmp_path / "fixture-trace").read_text().splitlines()]
    assert len(fixture_calls) == 1
    fixture_args = fixture_calls[0]
    assert fixture_args[:4] == ["conformance/utils/src/unified_history.py", "--materialize", "--store",
                                "conformance/fixtures-unified-v2"]
    assert fixture_args[4] == "--output"
    fixture_output = Path(fixture_args[5])
    assert fixture_output.name == "unified" and fixture_output.parent.name == "unified-fixtures"
    assert fixture_output.parent.parent.parent == tmp_path
    assert fixture_args[6:] == ["--capture", "latest:dynamo_v2", "--capture", "latest:vllm_rust"]
    assert [json.loads(line) for line in (tmp_path / "trace").read_text().splitlines()] == [
        ["machete"],
        ["deny", "--all-features", "check", "bans", "licenses"],
        ["fmt", "--all", "--", "--check"],
        ["metadata", "--no-deps", "--format-version", "1", "--locked"],
        ["test", "-p", "dynamo-tokenizers", "--all-targets", "--no-default-features", "--locked"],
        ["tree", "--locked", "-p", "dynamo-tokenizers", "--no-default-features", "-e", "normal", "--target", "all",
         "--prefix", "none", "--format", "{p}"],
        ["test", "-p", "dynamo-tokenizers", "--all-targets", "--no-default-features", "--features", "hf", "--locked"],
        ["test", "--locked", "-p", "dynamo-parsers-v2", "--test", "structural_tag_xgrammar", "--", "--ignored", "--nocapture"],
        ["test", "--workspace", "--all-targets", "--locked", "--no-run"],
        ["nextest", "run", "--workspace", "--all-targets", "--locked"],
        ["test", "--workspace", "--locked", "--test", "unified_parity", "structural_response_case_checks_the_schema_before_parsing"],
        ["test", "--locked", "-p", "dynamo-parsers-v2", "--features", "test-utils", "--test", "gemma4_native_recovery"],
        ["test", "-p", "dynamo-protocols", "--features", "protocol-schema", "--locked"],
        ["test", "--locked", "-p", "dynamo-parsers-v2", "--features", "arbitrary-precision",
         "--lib", "--test", "harmony_continuation_allocations"],
        ["nextest", "run", "--workspace", "--all-targets", "--locked", "--run-ignored", "only", "--no-tests=warn", "-E", IGNORED_FILTER],
        ["test", "-p", "dynamo-multimodal", "--all-targets", "--all-features", "--locked"],
        ["nextest", "run", "-p", "dynamo-multimodal", "--lib", "--features", "fetch", "--locked", "fetch::"],
        ["nextest", "run", "-p", "dynamo-multimodal", "--lib", "--features", "fetch-native-tls", "--locked", "fetch::"],
        ["tree", "--locked", "-p", "dynamo-multimodal", "--features", "fetch-native-tls", "-e", "normal", "--target", "all",
         "--prefix", "none", "--format", "{p}"],
        ["nextest", "run", "-p", "dynamo-multimodal", "--all-targets", "--all-features", "--locked", "--run-ignored", "only", "--no-tests=warn", "-E", "not test(/^video_decode::/)"],
        ["test", "-p", "dynamo-parsers-v2", "--no-default-features", "--all-targets", "--locked"],
        ["test", "-p", "dynamo-parsers-v2", "--no-default-features", "--doc", "--locked"],
        ["tree", "--locked", "-p", "dynamo-parsers-v2", "--no-default-features", "-e", "normal", "--target", "all",
         "--prefix", "none", "--format", "{p}"],
        ["test", "--workspace", "--doc", "--locked"],
        ["clippy", "--workspace", "--all-targets", "--all-features", "--locked", "--", "-D", "warnings"],
        ["publish", "--workspace", "--dry-run", "--locked"],
    ]
    assert "Capture verification" in (tmp_path / "summary").read_text()


def test_receipt_inventory_matches_native_unified_family_manifest():
    root = Path(__file__).resolve().parents[3]
    manifest = yaml.safe_load((root / "conformance/utils/src/parser_families.yaml").read_text())
    expected = {family for family, row in manifest["unified"].items() if row["native"]}
    assert expected == set(report_capture_verification.EXPECTED_FAMILIES)


def test_family_capture_receipts_all_reach_ci_summary(tmp_path, monkeypatch):
    monkeypatch.delenv("CONFORMANCE_CANDIDATE_TREE", raising=False)
    monkeypatch.delenv("GITHUB_SHA", raising=False)
    for suite, blocking in report_capture_verification.SUITES.items():
        families = report_capture_verification.EXPECTED_FAMILIES if suite in report_capture_verification.FAMILY_SUITES else (None,)
        for family in families:
            document = {"schema": 1, "suite": suite, "checked": 3, "blocking": blocking, "differences": []}
            if family is not None:
                document["family"] = family
            suffix = f".{family}" if family is not None else ""
            (tmp_path / f"{suite}{suffix}.json").write_text(json.dumps(document))
    summary = tmp_path / "summary"
    result = subprocess.run([sys.executable, str(report_capture_verification.__file__), "--directory", str(tmp_path),
                             "--summary", str(summary)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    text = summary.read_text()
    assert "unified-golden / deepseek_v4" in text
    assert "unified-golden / ergo" in text
    assert "unified-golden / gemma4" in text
    assert "recorded-capture / deepseek_v4" in text
    assert "recorded-capture / ergo" in text
    assert "recorded-capture / gemma4" in text


def test_family_receipts_require_complete_and_unmixed_inventory(tmp_path, monkeypatch):
    monkeypatch.delenv("CONFORMANCE_CANDIDATE_TREE", raising=False)
    monkeypatch.delenv("GITHUB_SHA", raising=False)
    for suite, blocking in report_capture_verification.SUITES.items():
        if suite == "render-golden":
            document = {"schema": 1, "suite": suite, "checked": 1, "blocking": blocking, "differences": []}
            (tmp_path / f"{suite}.json").write_text(json.dumps(document))
            continue
        for family in ("deepseek_v4", "gemma4"):
            document = {"schema": 1, "suite": suite, "family": family, "checked": 1,
                        "blocking": blocking, "differences": []}
            (tmp_path / f"{suite}.{family}.json").write_text(json.dumps(document))
    result = subprocess.run([sys.executable, str(report_capture_verification.__file__), "--directory", str(tmp_path)],
                            capture_output=True, text=True)
    assert result.returncode != 0
    assert "Missing executed comparison" in result.stdout


def test_family_receipt_path_and_shape_must_match(tmp_path, monkeypatch):
    monkeypatch.delenv("CONFORMANCE_CANDIDATE_TREE", raising=False)
    monkeypatch.delenv("GITHUB_SHA", raising=False)
    for suite, blocking in report_capture_verification.SUITES.items():
        if suite == "render-golden":
            document = {"schema": 1, "suite": suite, "checked": 1, "blocking": blocking, "differences": []}
            (tmp_path / f"{suite}.json").write_text(json.dumps(document))
            continue
        document = {"schema": 1, "suite": suite, "family": "deepseek_v4", "checked": 1,
                    "blocking": blocking, "differences": []}
        (tmp_path / f"{suite}.gemma4.json").write_text(json.dumps(document))
        (tmp_path / f"{suite}.json").write_text(json.dumps(document))
    result = subprocess.run([sys.executable, str(report_capture_verification.__file__), "--directory", str(tmp_path)],
                            capture_output=True, text=True)
    assert result.returncode != 0
    assert "Unexpected executed comparison" in result.stdout
    assert "Comparison receipt family does not match path" in result.stdout


@pytest.mark.parametrize("fault,code,started", [
    ("success", 0, True), ("before-tests", 23, False), ("oracle-setup", 23, False), ("during-tests", 23, True),
    ("after-tests", 23, True), ("during-tests-missing", 23, True),
    ("missing", 1, True), ("test-build", 101, False),
    ("managed-grammar", 0, True), ("grammar-setup", 23, False), ("grammar-deps", 23, False),
    ("actions", 0, True), ("multimodal-actions-sudo", 100, False), ("local-sudo", 0, True), ("false-actions", 0, True),
    ("multimodal", 0, False), ("multimodal-tests-fail", 24, False), ("multimodal-features-fail", 25, False),
    ("parser-minimal-image", 1, True),
])
def test_rust_ci_retains_real_receipts_only_after_tests_start(tmp_path, fault, code, started):
    root = Path(__file__).resolve().parents[3]
    commands = tmp_path / "commands"
    commands.mkdir()
    stub = f"#!{STUB_PYTHON}\n" + textwrap.dedent(f"""\
        import json
        import os
        import sys
        from pathlib import Path

        tool = Path(sys.argv[0]).name
        args = sys.argv[1:]
        fault = os.environ["RUST_CI_FAULT"]
        with open(os.environ["RUST_CI_TRACE"], "a") as trace:
            trace.write(json.dumps({{"tool": tool, "args": args, "optimized": os.environ.get("PYTHONOPTIMIZE"),
                                    "golden_root": os.environ.get("CONFORMANCE_GOLDEN_ROOT"),
                                    "fixture_root": os.environ.get("CONFORMANCE_FIXTURES_ROOT")}}) + "\\n")
        if tool == "python3":
            if args[:2] == ["-m", "venv"]:
                if fault == "grammar-setup":
                    sys.exit(23)
                scripts = Path(args[2]) / "bin"
                scripts.mkdir(parents=True, exist_ok=True)
                pip = scripts / "pip"
                pip.write_text(Path(__file__).read_text())
                pip.chmod(0o755)
                sys.exit(0)
            if args[0].endswith("gen_unified_golden.py"):
                if fault == "oracle-setup":
                    sys.exit(23)
                output = Path(args[args.index("--output") + 1])
                output.mkdir(parents=True, exist_ok=True)
                (output / "prepared").touch()
                sys.exit(0)
            if args[0].endswith("unified_history.py") and "--materialize" in args:
                output = Path(args[args.index("--output") + 1])
                output.mkdir(parents=True, exist_ok=True)
                (output / "prepared").touch()
                sys.exit(0)
            os.execv(sys.executable, [sys.executable, *args])
        if tool == "pip" and fault == "grammar-deps":
            sys.exit(23)
        if tool == "sudo" and fault in {{"multimodal-actions-sudo", "local-sudo", "false-actions"}}:
            sys.exit(100)
        if tool == "cargo":
            if args[:1] == ["metadata"]:
                print(json.dumps({{"workspace_root": "/", "packages": []}}))
            if fault == "parser-minimal-image" and args[:1] == ["tree"] and "dynamo-parsers-v2" in args:
                print("image v0.25.8")
            if fault == "test-build" and "--no-run" in args:
                sys.exit(101)
            if args[:2] == ["nextest", "run"] and "--test" in args and "unified_parity" in args:
                assert Path(os.environ["CONFORMANCE_GOLDEN_ROOT"], "prepared").is_file()
                fixtures = Path(os.environ["CONFORMANCE_FIXTURES_ROOT"], "unified")
                assert (fixtures / "prepared").is_file()
                directory = Path(os.environ["CONFORMANCE_CAPTURE_REPORT_DIR"])
                for suite, blocking in {report_capture_verification.SUITES!r}.items():
                    families = ({report_capture_verification.EXPECTED_FAMILIES!r}
                                if suite in {report_capture_verification.FAMILY_SUITES!r} else (None,))
                    for family in families:
                        if (fault in {{"missing", "during-tests-missing"}} and blocking
                                and family == families[0]):
                            continue
                        receipt = {{
                            "schema": 1, "suite": suite, "checked": 1, "blocking": blocking, "differences": [],
                        }}
                        if family is not None:
                            receipt["family"] = family
                        suffix = f".{{family}}" if family is not None else ""
                        (directory / f"{{suite}}{{suffix}}.json").write_text(json.dumps(receipt))
            if fault == "multimodal-tests-fail" and "package(dynamo-multimodal)" in args and "--no-run" not in args:
                sys.exit(24)
            if fault == "multimodal-features-fail" and args[:2] == ["test", "-p"] and "--all-features" in args:
                sys.exit(25)
            if ((fault == "before-tests" and args[0] == "fmt")
                    or (fault in {{"during-tests", "during-tests-missing"}} and args[0] == "nextest")
                    or (fault == "after-tests" and args[0] == "clippy")):
                sys.exit(23)
        """)
    for name in ("cargo", "sudo", "python3"):
        path = commands / name
        path.write_text(stub)
        path.chmod(0o755)
    environment = {
        "PATH": f"{commands}{os.pathsep}{os.defpath}", "RUNNER_TEMP": str(tmp_path),
        "GITHUB_OUTPUT": str(tmp_path / "outputs"), "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
        "RUST_CI_FAULT": fault, "RUST_CI_TRACE": str(tmp_path / "trace"),
    }
    if fault not in {"managed-grammar", "grammar-setup", "grammar-deps"}:
        environment["CONFORMANCE_GRAMMAR_PYTHON"] = sys.executable
    if fault in {"actions", "multimodal-actions-sudo"}:
        environment["GITHUB_ACTIONS"] = "true"
    elif fault == "false-actions":
        environment["GITHUB_ACTIONS"] = "false"
    command = [str(root / "tools/rust.sh")]
    if fault == "before-tests":
        command.append("full")
    elif fault.startswith("multimodal"):
        command.append("multimodal")
    for _ in range(2 if fault == "managed-grammar" else 1):
        result = subprocess.run(command, capture_output=True, text=True, env=environment)
        assert result.returncode == code, result.stdout + result.stderr
    summary = (tmp_path / "summary").read_text()
    assert ("Capture verification" in summary) == started
    outputs = tmp_path / "outputs"
    assert outputs.exists() == started
    trace = list(map(json.loads, (tmp_path / "trace").read_text().splitlines()))
    fixture_indexes = [index for index, item in enumerate(trace)
                       if item["tool"] == "python3" and item["args"]
                       and item["args"][0].endswith("unified_history.py")
                       and "--materialize" in item["args"]]
    nextest_indexes = [index for index, item in enumerate(trace)
                       if item["tool"] == "cargo" and item["args"][:2] == ["nextest", "run"]
                       and "unified_parity" in item["args"]]
    early_exit = fault in {"before-tests", "oracle-setup", "grammar-setup", "grammar-deps"}
    expected_fixture_runs = 2 if fault == "managed-grammar" else 0 if early_exit or fault.startswith("multimodal") else 1
    assert len(fixture_indexes) == expected_fixture_runs
    assert len(nextest_indexes) == (0 if early_exit or fault.startswith("multimodal") or fault == "test-build" else expected_fixture_runs)
    assert all(fixture_index < nextest_index
               for fixture_index, nextest_index in zip(fixture_indexes, nextest_indexes))
    for index in nextest_indexes:
        fixtures = Path(trace[index]["fixture_root"], "unified")
        assert (fixtures / "prepared").is_file()
    if fault == "managed-grammar":
        virtualenvs = [Path(item["args"][2]) for item in trace if item["args"][:2] == ["-m", "venv"]]
        assert len(virtualenvs) == len(set(virtualenvs)) == 2
        assert all(path.parent.parent == tmp_path for path in virtualenvs)
    if started:
        directory = Path(outputs.read_text().splitlines()[-1].removeprefix("capture_report_directory="))
        assert directory.is_dir()
        assert directory.parent.parent == tmp_path
    else:
        assert "Missing executed comparison" not in result.stdout
    if fault in {"missing", "during-tests-missing"}:
        assert "::error::" in result.stdout
    if fault == "parser-minimal-image":
        assert "image v0.25.8" in result.stdout.splitlines()
        assert any(line.startswith("| Parser minimal dependency graph |") and line.endswith("| 1 |")
                   for line in summary.splitlines())
        last_cargo = next(item["args"] for item in reversed(trace) if item["tool"] == "cargo")
        assert last_cargo[:1] == ["tree"] and "dynamo-parsers-v2" in last_cargo
    sudo = [item["args"] for item in trace if item["tool"] == "sudo"]
    expected_sudo = [["apt-get", "update"], ["apt-get", "install", "-y", "--no-install-recommends", "libvpx9"]]
    assert sudo == (expected_sudo[:1] if fault == "multimodal-actions-sudo" else [])
    if fault == "success":
        cargo = [item for item in trace if item["tool"] == "cargo"]
        cargo_tests = ["-p", "dynamo-conformance-fixtures-v2",
                       "--test", "unified_render", "--test", "capture_cross_version", "--test", "unified_parity"]
        assert [item["args"] for item in cargo] == [
            ["deny", "--all-features", "check", "bans", "licenses"],
            ["metadata", "--no-deps", "--format-version", "1", "--locked"],
            ["test", "-p", "dynamo-tokenizers", "--all-targets", "--no-default-features", "--locked"],
            ["tree", "--locked", "-p", "dynamo-tokenizers", "--no-default-features", "-e", "normal", "--target", "all",
             "--prefix", "none", "--format", "{p}"],
            ["test", "-p", "dynamo-tokenizers", "--all-targets", "--no-default-features", "--features", "hf", "--locked"],
            ["test", "--locked", *cargo_tests, "--no-run"],
            ["nextest", "run", "--locked", *cargo_tests,
             "-E", "not binary(unified_parity) or test(/^unified_parser_matches_the_golden_oracle::/)"],
            ["clippy", "--all-targets", "--all-features", "--locked", "-p", "dynamo-parsers-v2-py",
             "-p", "dynamo-parsers-v2", "--", "-D", "warnings"],
            ["clippy", "--benches", "--all-features", "--locked", "-p", "dynamo-tokenizers", "--", "-D", "warnings"],
            ["check", "--locked", "-p", "dynamo-multimodal", "--all-targets", "--all-features"],
            ["tree", "--locked", "-p", "dynamo-multimodal", "--features", "fetch-native-tls", "-e", "normal", "--target", "all",
             "--prefix", "none", "--format", "{p}"],
            ["test", "-p", "dynamo-parsers-v2", "--no-default-features", "--all-targets", "--locked"],
            ["test", "-p", "dynamo-parsers-v2", "--no-default-features", "--doc", "--locked"],
            ["tree", "--locked", "-p", "dynamo-parsers-v2", "--no-default-features", "-e", "normal", "--target", "all",
             "--prefix", "none", "--format", "{p}"],
            ["publish", "--workspace", "--dry-run", "--locked"],
        ]
        assert len({item["golden_root"] for item in cargo[2:]}) == 1
    if fault.startswith("multimodal"):
        args = [item["args"] for item in trace if item["tool"] == "cargo"]
        tests = ["nextest", "run", "--workspace", "--all-targets", "--locked", "-E", "package(dynamo-multimodal)"]
        assert args[:3] == [["machete", "multimodal"], ["fmt", "-p", "dynamo-multimodal", "--", "--check"],
                            [*tests, "--no-run"]]
        # The default-feature suite races the doctest/all-feature lane, but
        # must run exactly once and be joined even when the other lane fails.
        assert args.count(tests) == 1
        args.remove(tests)
        multimodal_args = [
            ["test", "--workspace", "--doc", "--locked"],
            ["test", "-p", "dynamo-multimodal", "--all-targets", "--all-features", "--locked"],
            ["nextest", "run", "-p", "dynamo-multimodal", "--lib", "--features", "fetch", "--locked", "fetch::"],
            ["nextest", "run", "-p", "dynamo-multimodal", "--lib", "--features", "fetch-native-tls", "--locked", "fetch::"],
            ["tree", "--locked", "-p", "dynamo-multimodal", "--features", "fetch-native-tls", "-e", "normal", "--target", "all",
             "--prefix", "none", "--format", "{p}"],
            ["nextest", "run", "-p", "dynamo-multimodal", "--all-targets", "--all-features", "--locked", "--run-ignored", "only",
             "--no-tests=warn", "-E", "not test(/^video_decode::/)"],
            ["clippy", "--workspace", "--all-targets", "--all-features", "--locked", "--", "-D", "warnings"],
            ["publish", "-p", "dynamo-multimodal", "--dry-run", "--locked"],
        ]
        if fault == "multimodal-actions-sudo":
            assert args[3:] == multimodal_args[:1]
        elif fault == "multimodal-features-fail":
            assert args[3:] == multimodal_args[:2]
        elif fault == "multimodal-tests-fail":
            assert args[3:] == multimodal_args[:-2]
        else:
            assert args[3:] == multimodal_args
