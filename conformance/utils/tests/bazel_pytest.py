# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the existing conformance pytest selection from Bazel runfiles."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

def _run_from_materialized_runfiles() -> int | None:
    if os.environ.get("CONFORMANCE_MATERIALIZED_RUNFILES"):
        return None
    workspace = os.environ["TEST_WORKSPACE"]
    runfiles = Path(os.environ["TEST_SRCDIR"]) / workspace
    if not runfiles.is_dir():
        raise RuntimeError(f"Bazel runfiles workspace is missing: {runfiles}")
    with tempfile.TemporaryDirectory(prefix="conformance-runfiles-", dir=os.environ["TEST_TMPDIR"]) as temporary:
        root = Path(temporary) / workspace
        shutil.copytree(runfiles, root, symlinks=False)
        environment = os.environ.copy()
        environment["CONFORMANCE_MATERIALIZED_RUNFILES"] = "1"
        runtime_paths = [path for path in sys.path if path]
        inherited_paths = environment.get("PYTHONPATH")
        if inherited_paths:
            runtime_paths.extend(inherited_paths.split(os.pathsep))
        environment["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(runtime_paths))
        command = [sys.executable, str(root / "conformance/utils/tests/bazel_pytest.py"), *sys.argv[1:]]
        return subprocess.run(command, cwd=root, env=environment, check=False).returncode

_RUNFILES_STATUS = _run_from_materialized_runfiles()
if _RUNFILES_STATUS is not None:
    raise SystemExit(_RUNFILES_STATUS)

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "conformance/utils/src"))

# Subprocesses launched by the existing tests must see the same declared
# runfiles packages and source modules as this pytest process.
runtime_paths = [path for path in sys.path if path]
inherited_paths = os.environ.get("PYTHONPATH")
if inherited_paths:
    runtime_paths.extend(inherited_paths.split(os.pathsep))
os.environ["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(runtime_paths))

import ci_plan
import pytest


class _SelectionReceipt:
    def __init__(self, target, arguments, index, count):
        self.target = target
        self.arguments = arguments
        self.index = index
        self.count = count

    def pytest_collection_finish(self, session):
        output = os.environ.get("TEST_UNDECLARED_OUTPUTS_DIR")
        if output is None:
            raise RuntimeError("Bazel did not provide TEST_UNDECLARED_OUTPUTS_DIR")
        directory = Path(output)
        directory.mkdir(parents=True, exist_ok=True)
        receipt = {
            "target": self.target,
            "arguments": self.arguments,
            "index": self.index,
            "count": self.count,
            "selected": [item.nodeid for item in session.items],
        }
        (directory / "conformance-selection.json").write_text(json.dumps(receipt, sort_keys=True))


def _target_name(arguments):
    families = [argument.removeprefix("--family=") for argument in arguments
                if argument.startswith("--family=")]
    cross_family = "--cross-family-only" in arguments
    if len(families) + int(cross_family) != 1:
        raise ValueError(f"Bazel fixture target needs one family selector: {arguments}")
    return "fixture_" + families[0] if families else "fixture_cross_family"


def _shard_coordinates():
    total = int(os.environ.get("TEST_TOTAL_SHARDS", "0"))
    if total in {0, 1}:
        return 0, 1
    if total < 1:
        raise ValueError(f"invalid Bazel shard count: {total}")
    index = int(os.environ["TEST_SHARD_INDEX"])
    if not 0 <= index < total:
        raise ValueError(f"invalid Bazel fixture shard coordinates: {index}/{total}")
    return index, total


def main() -> int:
    target_arguments = sys.argv[1:]
    if target_arguments == ["--emit-fixture-inventory"]:
        arguments = [*ci_plan.pytest_arguments("fixtures"), "--include-history", "--collect-only",
                     "-p", "no:cacheprovider"]
        receipt = _SelectionReceipt("bazel_fixture_inventory", target_arguments, 0, 1)
    else:
        index, total_shards = _shard_coordinates()
        arguments = ci_plan.bazel_pytest_arguments(target_arguments, shard=(index, total_shards))
        receipt = _SelectionReceipt(_target_name(target_arguments), target_arguments, index, total_shards)
    if receipt.count > 1:
        Path(os.environ["TEST_SHARD_STATUS_FILE"]).write_text("")
        os.environ["CONFORMANCE_CI_LANE"] = "fixtures"
    return int(pytest.main(arguments, plugins=[receipt]))


if __name__ == "__main__":
    raise SystemExit(main())
