# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json
import re

import pytest

import openpi_report


def test_render_report_embeds_replay_rows():
    header = {"producer": {"version": "0.34.0"}, "cases": 3}
    rows = [
        {"id": "match", "status": "match"},
        {"id": "known", "status": "known"},
        {"id": "unexpected</script>", "status": "unexpected"},
    ]
    html = openpi_report.render_report(header, rows, "revision", passed=False)
    embedded = re.search(
        r'<script type="application/json" id="report">(.*?)</script>', html
    )[1]
    assert json.loads(embedded) == {
        "header": header,
        "cases": rows,
        "revision": "revision",
        "passed": False,
    }
    assert "</script>" not in embedded


@pytest.mark.parametrize("content", ["@Import 'remote';", "url (external)", "</STYLE>"])
def test_render_rejects_non_standalone_stylesheets(monkeypatch, content):
    read_text = openpi_report.Path.read_text

    def read(path, *args, **kwargs):
        return (
            content if path.name == "openpi.css" else read_text(path, *args, **kwargs)
        )

    monkeypatch.setattr(openpi_report.Path, "read_text", read)
    with pytest.raises(ValueError, match="external dependency"):
        openpi_report.render_report({}, [], "revision", passed=True)


def test_render_escapes_inline_script_closer(monkeypatch):
    read_text = openpi_report.Path.read_text

    def read(path, *args, **kwargs):
        return (
            'console.log("</ScRiPt>")'
            if path.name == "openpi.js"
            else read_text(path, *args, **kwargs)
        )

    monkeypatch.setattr(openpi_report.Path, "read_text", read)
    html = openpi_report.render_report({}, [], "revision", passed=True)
    assert r'console.log("<\/ScRiPt>")' in html
