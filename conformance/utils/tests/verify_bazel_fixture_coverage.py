# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify Bazel's declared conformance fixture targets and collected selections."""
import argparse
import ast
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import ci_plan


def fixture_target_specs(build_output):
    tree = ast.parse(build_output)
    specs = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.func.id != "py_test":
            continue
        attributes = {keyword.arg: ast.literal_eval(keyword.value) for keyword in node.keywords
                      if keyword.arg in {"name", "args", "shard_count"}}
        name = attributes.get("name")
        if not isinstance(name, str) or not name.startswith("fixture_"):
            continue
        specs.append({"target": name, "shards": attributes.get("shard_count", 1),
                      "arguments": attributes.get("args", [])})
    return specs


def expected_fixture_targets():
    family_root = ci_plan.ROOT / "conformance/fixtures-unified-v2/families"
    families = sorted(path.parent.name for path in family_root.glob("*/inputs_and_golden.yaml"))
    if not families:
        raise ValueError(f"no Bazel conformance fixture families found under {family_root}")
    return {"fixture_cross_family", *("fixture_" + family for family in families)}


def selection_receipts(testlogs):
    paths = sorted((testlogs / "conformance").rglob("conformance-selection.json"))
    if not paths:
        raise ValueError(f"Bazel fixture selection receipts are missing under {testlogs}")
    return [json.loads(path.read_bytes()) for path in paths]


def verify(testlogs, build_output):
    specs = fixture_target_specs(build_output)
    expected_targets = expected_fixture_targets()
    actual_targets = {row["target"] for row in specs}
    if len(actual_targets) != len(specs) or actual_targets != expected_targets:
        raise ValueError(f"Bazel fixture declarations differ: missing={sorted(expected_targets - actual_targets)}, "
                         f"extra={sorted(actual_targets - expected_targets)}")

    receipts = selection_receipts(testlogs)
    inventories = [row for row in receipts if row["target"] == "bazel_fixture_inventory"]
    if len(inventories) != 1:
        raise ValueError(f"expected one Bazel fixture inventory receipt, found {len(inventories)}")
    fixture_nodes = inventories[0]["selected"]
    owned_nodes = ci_plan.bazel_owned_fixture_tests(fixture_nodes)
    fixture_receipts = [row for row in receipts if row["target"] != "bazel_fixture_inventory"]
    result = ci_plan.verify_bazel_fixture_coverage(
        fixture_nodes,
        specs,
        fixture_receipts,
        expected_targets,
    )
    if result["bazel_tests"] != len(owned_nodes):
        raise ValueError("Bazel fixture coverage count disagrees with inventory ownership")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bazel", default="bazel")
    parser.add_argument("--output-base")
    parser.add_argument("--testlogs", type=Path, required=True)
    args = parser.parse_args()
    bazel_arguments = [args.bazel, "--nohome_rc", "--nosystem_rc"]
    if args.output_base:
        bazel_arguments.append(f"--output_base={args.output_base}")
    query = subprocess.run(
        [*bazel_arguments, "query",
         'filter("^//conformance:fixture_", kind("py_test rule", //conformance:all))',
         "--output=build"],
        cwd=ci_plan.ROOT, text=True, capture_output=True, check=True,
    )
    print(json.dumps(verify(args.testlogs, query.stdout), sort_keys=True))


if __name__ == "__main__":
    main()
