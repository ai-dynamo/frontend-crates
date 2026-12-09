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
failed = False
for package in meta["packages"]:
    if package["publish"] == []:
        continue
    for dep in package["dependencies"]:
        # cargo metadata reports a dependency with only a path as req "*".
        if dep["kind"] == "dev" and dep.get("path") in members and dep["req"] != "*":
            manifest = pathlib.Path(package["manifest_path"]).relative_to(root)
            print(
                f"::error file={manifest}::{package['name']} has a dev-dependency on "
                f"{dep['name']} {dep['req']}. Remove its version and keep its path. "
                "See RELEASING.md."
            )
            failed = True
sys.exit(1 if failed else 0)
