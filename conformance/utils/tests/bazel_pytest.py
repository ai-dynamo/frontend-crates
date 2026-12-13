# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the existing conformance pytest selection from Bazel runfiles."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile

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
        return subprocess.run(command, env=environment, check=False).returncode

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


def main() -> int:
    arguments = ci_plan.pytest_arguments("fixtures")
    arguments.extend(["-p", "no:cacheprovider"])
    arguments.extend(sys.argv[1:])
    total_shards = int(os.environ.get("TEST_TOTAL_SHARDS", "0"))
    if total_shards > 1:
        index = int(os.environ["TEST_SHARD_INDEX"])
        if not 0 <= index < total_shards:
            raise ValueError(f"invalid Bazel shard coordinates: {index}/{total_shards}")
        Path(os.environ["TEST_SHARD_STATUS_FILE"]).write_text("")
        os.environ["CONFORMANCE_CI_LANE"] = "fixtures"
        arguments.append(f"--conformance-group={index}/{total_shards}")
    return int(pytest.main(arguments))


if __name__ == "__main__":
    raise SystemExit(main())
