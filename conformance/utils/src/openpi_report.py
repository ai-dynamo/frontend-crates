#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate a standalone HTML report from a fresh OpenPI reference replay."""

import argparse
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

VIEWER = ROOT / "conformance/viewer"


def render_report(header, cases, revision, *, passed):
    data = json.dumps(
        {"header": header, "cases": cases, "revision": revision, "passed": passed}
    ).replace("<", "\\u003c")
    page = (VIEWER / "openpi.html.in").read_text(encoding="utf-8")
    assets = {
        "__CONFORMANCE_CSS__": ROOT / "conformance/utils/src/assets/conformance.css",
        "__VIEWER_CSS__": VIEWER / "viewer.css",
        "__OPENPI_CSS__": VIEWER / "openpi.css",
        "__THEME_JS__": VIEWER / "theme.js",
        "__OPENPI_JS__": VIEWER / "openpi.js",
    }
    for marker, asset in assets.items():
        source = asset.read_text(encoding="utf-8")
        if asset.suffix == ".css" and re.search(
            r"@import|url\s*\(|</style", source, re.I
        ):
            raise ValueError(
                f"Standalone stylesheet has an external dependency: {asset}"
            )
        if asset.suffix == ".js":
            source = re.sub(
                r"</script", lambda match: r"<\/" + match[0][2:], source, flags=re.I
            )
        page = page.replace(marker, source)
    return page.replace("__OPENPI_DATA__", data)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "conformance/CONFORMANCE_OpenPI.html"
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="openpi-report-") as scratch:
        replay = Path(scratch) / "cases.jsonl"
        result = subprocess.run(
            [
                "cargo",
                "test",
                "--locked",
                "-p",
                "dynamo-conformance-fixtures-v2",
                "--test",
                "openpi_reference",
                "--",
                "--nocapture",
            ],
            cwd=ROOT,
            env={**os.environ, "OPENPI_REPORT_JSONL": str(replay)},
            check=False,
        )
        if not replay.is_file():
            return result.returncode or 1
        with replay.open(encoding="utf-8") as lines:
            header = json.loads(next(lines))
            cases = [json.loads(line) for line in lines]
        if len(cases) != header["cases"]:
            print("OpenPI replay did not produce a complete report.", flush=True)
            return result.returncode or 1
        revision = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
        if subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT
        ):
            revision += " (local changes)"
        args.output.write_text(
            render_report(header, cases, revision, passed=result.returncode == 0),
            encoding="utf-8",
        )
        print(f"OpenPI report written to {args.output}")
        return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
