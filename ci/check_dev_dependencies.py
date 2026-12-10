#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# cargo publish needs a versioned dev-dependency on crates.io first, but release-plz
# does not order by dev-dependencies. Fail on such a dev-dependency between crates.
import json
import pathlib
import subprocess
import sys
import tomllib

meta = json.loads(
    subprocess.run(
        ["cargo", "metadata", "--no-deps", "--format-version", "1", "--locked"],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    ).stdout
)
root = pathlib.Path(meta["workspace_root"])
members = {
    str(pathlib.Path(package["manifest_path"]).parent) for package in meta["packages"]
}


def declares_version(package, key):
    manifest = tomllib.loads(pathlib.Path(package["manifest_path"]).read_text())
    for table in [manifest, *manifest.get("target", {}).values()]:
        # Editions before 2024 also accept dev_dependencies, but Cargo
        # ignores it when the same table has dev-dependencies.
        deps = table.get("dev-dependencies", table.get("dev_dependencies", {}))
        entry = deps.get(key, {})
        if isinstance(entry, dict) and entry.get("workspace"):
            root_manifest = tomllib.loads((root / "Cargo.toml").read_text())
            entry = root_manifest["workspace"]["dependencies"][key]
        if isinstance(entry, str) or "version" in entry:
            return True
    return False


failed = False
for package in meta["packages"]:
    if package["publish"] == []:
        continue
    for dep in package["dependencies"]:
        if dep["kind"] != "dev" or dep.get("path") not in members:
            continue
        # cargo metadata reports both a path-only dependency and version "*" as req "*".
        key = dep.get("rename") or dep["name"]
        if dep["req"] != "*" or declares_version(package, key):
            manifest = pathlib.Path(package["manifest_path"]).relative_to(root)
            print(
                f"::error file={manifest}::{package['name']} has a dev-dependency on "
                f"{dep['name']} {dep['req']}. Remove its version and keep its path. "
                "See RELEASING.md."
            )
            failed = True
sys.exit(1 if failed else 0)
