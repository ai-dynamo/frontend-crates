#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Publish executed conformance comparisons independently of test-runner output."""

import argparse
import json
import os
from pathlib import Path


SUITES = {"unified-golden": False, "render-golden": False, "recorded-capture": True}
FAMILY_SUITES = {"unified-golden", "recorded-capture"}
EXPECTED_FAMILIES = (
    "beam", "deepseek_v4", "deepseek_v41", "ergo", "gemma4", "glm47", "gpt_oss", "hermes", "kimi_k2",
    "kimi_k3", "minimax_m3", "mistral_4", "muse_glimmer", "muse_spark", "nemotron_shortcut", "nemotron_v3",
    "qwen3", "qwen3_coder", "solar_open2",
)


def annotation(value):
    return value.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def report(directory, summary):
    rows = []
    failures = []
    for suite, blocking in SUITES.items():
        expected = ({f"{suite}.{family}.json": family for family in EXPECTED_FAMILIES}
                    if suite in FAMILY_SUITES else {f"{suite}.json": None})
        discovered = {path.name: path for path in directory.glob(f"{suite}*.json") if path.is_file()}
        for name in sorted(expected.keys() - discovered.keys()):
            failures.append(f"Missing executed comparison: {name.removesuffix('.json')}")
        for name in sorted(discovered.keys() - expected.keys()):
            failures.append(f"Unexpected executed comparison: {name}")
        paths = [discovered[name] for name in sorted(expected.keys() & discovered.keys())]
        for path in paths:
            document = json.loads(path.read_bytes())
            family = expected[path.name]
            if document.get("family") != family:
                failures.append(f"Comparison receipt family does not match path: {path.name}")
                continue
            label = f"{suite} / {family}" if family else suite
            if (document["schema"] != 1 or document["suite"] != suite or document["blocking"] is not blocking
                    or type(document["checked"]) is not int or document["checked"] <= 0
                    or not isinstance(document["differences"], list)
                    or any(not isinstance(item, str) for item in document["differences"])):
                raise ValueError(f"Invalid comparison receipt: {path.name}")
            for variable, key in (("GITHUB_SHA", "revision"), ("CONFORMANCE_CANDIDATE_TREE", "candidate_tree")):
                if os.environ.get(variable) and document.get(key) != os.environ[variable]:
                    raise ValueError(f"Stale comparison receipt: {path.name}")
            differences = document["differences"]
            rows.append(f"| {label} | {document['checked']} | {len(differences)} | {'error' if blocking else 'warning'} |")
            if differences:
                message = f"{label}: {len(differences)} differences across {document['checked']} comparisons; see capture-verification artifact"
                print(f"::{'error' if blocking else 'warning'}::{annotation(message)}")
                if blocking:
                    failures.append(message)
    if summary:
        with summary.open("a") as handle:
            handle.write("\nCapture verification\n\n| Comparison | Cases/executions checked | Differences | Severity |\n|---|---:|---:|---|\n")
            handle.write("\n".join(rows) + "\n")
            for failure in failures:
                handle.write(f"\n{failure}\n")
    for failure in failures:
        print(f"::error::{annotation(failure)}")
    return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    return report(args.directory, args.summary)


if __name__ == "__main__":
    raise SystemExit(main())
