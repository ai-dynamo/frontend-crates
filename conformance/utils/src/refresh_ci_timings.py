# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Print replacement test_seconds for one lane from pytest JUnit and selection receipts.

Run ci_plan.py --run <lane> --index <index> --count <count> for every shard.
Set CONFORMANCE_INCLUDE_HISTORY=true, CONFORMANCE_COVERAGE=exhaustive,
CONFORMANCE_SELECTION_DIR=<selections> and
PYTEST_ADDOPTS="--junitxml=<reports>/<entry>.xml -o junit_duration_report=call".
"""
import argparse
import json
import math
from pathlib import Path
from xml.etree import ElementTree

from _pytest.junitxml import mangle_test_address

import ci_plan
from verify_ci_selection import read_assignments


def report_seconds(path, nodes):
    addresses = {}
    for node in nodes:
        *parents, name = mangle_test_address(node)
        addresses[".".join(parents), name] = ci_plan.timing_key(node)
    if len(addresses) != len(nodes):
        raise ValueError(f"{path}: selected IDs collide in JUnit")
    seconds = {}
    for case in ElementTree.parse(path).iter("testcase"):
        address = (case.attrib.get("classname", ""), case.attrib["name"])
        key = addresses.pop(address, None)
        if key is None or case.find("failure") is not None or case.find("error") is not None:
            raise ValueError(f"{path}: unexpected, repeated or failed test {address}")
        if case.find("skipped") is None:
            duration = float(case.attrib["time"])
            if not math.isfinite(duration) or duration < 0:
                raise ValueError(f"{path}: invalid duration for {address}")
            seconds[key] = max(1, round(duration))
    if addresses:
        raise ValueError(f"{path}: missing selected tests {sorted(addresses.values())}")
    return seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("lane", choices=[lane.name for lane in (*ci_plan.LANES, ci_plan.FIXTURES) if lane.test_seconds])
    parser.add_argument("selections", type=Path)
    parser.add_argument("reports", type=Path)
    args = parser.parse_args()
    receipts = [receipt for receipt in read_assignments(args.selections) if receipt["plan"]["lane"] == args.lane]
    lane = ci_plan.lane_config(args.lane)
    entries = {ci_plan.entry(args.lane, index)["id"] for index in range(lane.count)}
    if len(receipts) != len(entries) or {receipt["plan"]["entry"] for receipt in receipts} != entries:
        parser.error("expected one selection receipt per lane entry")
    if len({(receipt["plan"]["id"], receipt["revision"]) for receipt in receipts}) != 1:
        parser.error("lane receipts must come from the same plan and revision")
    if any(receipt["include_history"] is not True or receipt["coverage"] != "exhaustive" for receipt in receipts):
        parser.error("lane receipts must use exhaustive history")
    selected = [node for receipt in receipts for node in receipt["selected"]]
    eligible = set(selected)
    if len(selected) != len(eligible) or any(set(receipt["eligible"]) != eligible for receipt in receipts):
        parser.error("lane receipts must agree on eligible tests and select each exactly once")
    seconds = {}
    for receipt in receipts:
        path = args.reports / (receipt["plan"]["entry"] + ".xml")
        seconds.update(report_seconds(path, receipt["selected"]))
    print(json.dumps(seconds, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
