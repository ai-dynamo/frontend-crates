# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
REJECT = "::error file=a/Cargo.toml::a has a dev-dependency on b {}. Remove its version and keep its path. See RELEASING.md.\n"


@pytest.mark.parametrize("dependency,code,stdout", [
    ('{ path = "../b", version = "*" }', 1, REJECT.format("*")),
    ('{ path = "../b", version = "0.1.0" }', 1, REJECT.format("^0.1.0")),
    ('{ path = "../b" }', 0, ""),
])
def test_dev_dependency_on_a_workspace_crate_must_have_only_a_path(tmp_path, dependency, code, stdout):
    (tmp_path / "Cargo.toml").write_text('[workspace]\nresolver = "3"\nmembers = ["a", "b"]\n')
    for name, extra in (("a", f"[dev-dependencies]\nb = {dependency}\n"), ("b", "")):
        (tmp_path / name / "src").mkdir(parents=True)
        (tmp_path / name / "src/lib.rs").write_text("")
        (tmp_path / name / "Cargo.toml").write_text(f'[package]\nname = "{name}"\nversion = "0.1.0"\nedition = "2024"\n{extra}')
    result = subprocess.run([sys.executable, ROOT / "tools/check_dev_dependencies.py"], cwd=tmp_path,
                            capture_output=True, text=True)
    assert (result.returncode, result.stdout) == (code, stdout), result.stderr
