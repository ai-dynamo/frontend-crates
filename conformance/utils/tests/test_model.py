# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The production JavaScript engine owns matrix assertions; no generated HTML fixture."""
import json
import re
import subprocess
from html import unescape
from pathlib import Path

import pytest
import ci_coverage
from verify_publication_transport import materialize_embedded, runtime_catalog

ROOT = Path(__file__).resolve().parents[3]


def _run_view_javascript(script, input_value=None):
    bootstrap = r"""
const fs = require('fs');
const vm = require('vm');
const context = {window: {}, document: {cookie: '', documentElement: {setAttribute() {}},
  querySelectorAll() {return [];}, addEventListener() {}, getElementById() {return null;}}};
vm.createContext(context);
const source = fs.readFileSync(process.argv[1], 'utf8');
"""
    return subprocess.run(
        ["node", "-e", bootstrap + script, str(ROOT / "conformance/utils/src/assets/conformance_view.js")],
        input=json.dumps(input_value), text=True, capture_output=True, check=True,
    ).stdout


def test_column_popup_groups_variants_before_families():
    script = r"""
vm.runInContext(source.replace('function buildGrammarHtml(m) {',
  'window.renderGrammar = buildGrammarHtml; function buildGrammarHtml(m) {'), context);
const leaf = (family, sub, text) => ({sub, case_id: 'UNIFIED.' + sub,
  tooltip: {head: sub + ' — UNIFIED.' + sub + ' — ' + family,
    description: text === null ? 'Not applicable to ' + family : 'Description ' + sub,
    input: text === null ? {kind: null} : {kind: 'text', text},
    candidates: [{key: 'golden', block: {events: []}}]}});
const row = (family, leaves) => ({family, cells: {standard: {case_id: 'UNIFIED.standard',
  variants: leaves, tooltip: {variants: leaves.map(leaf => leaf.tooltip)}}}});
const tab = {rows: [row('missing', [leaf('missing', 'recovery', null), leaf('missing', 'standard', null)]),
  row('alpha', [leaf('alpha', 'recovery', 'a-r'), leaf('alpha', 'standard', 'a-s')]),
  row('beta', [leaf('beta', 'standard', 'b-s'), leaf('beta', 'recovery', null)])]};
const model = context.window.__conformanceCaseTooltip(tab, {sub: 'standard'});
console.log(JSON.stringify({rows: model.grammar.map(row => [row.variantKey, row.label, row.text]),
  html: context.window.renderGrammar(model)}));
"""
    rendered = json.loads(_run_view_javascript(script))
    assert rendered["rows"] == [
        ["standard", "missing", None], ["standard", "alpha", "a-s"], ["standard", "beta", "b-s"],
        ["recovery", "missing", None], ["recovery", "alpha", "a-r"], ["recovery", "beta", None],
    ]
    assert rendered["html"].count('class="gr-variant-heading"') == 2
    assert rendered["html"].count('scope="rowgroup"') == 2
    assert 'data-variant="recovery"' in rendered["html"]
    assert rendered["html"].count('Description standard') == 1
    assert rendered["html"].count('Description recovery') == 1
    for section in rendered["html"].split('class="gr-variant-heading"')[1:]:
        assert 'Not applicable' not in section.split('</th>', 1)[0]
    assert rendered["html"].count('Not applicable to missing') == 2


def test_shared_javascript_matrix_contracts(request, source_catalog, tmp_path):
    include_history = request.config.getoption("--include-history")
    published_viewer = request.getfixturevalue("historical_published_viewer" if include_history else "published_viewer")
    catalog = tmp_path / "runtime-catalog.json"
    runtime = runtime_catalog(published_viewer)
    assert runtime["capture_generation"]["mode"] == ("history" if include_history else "latest")
    catalog.write_text(json.dumps(runtime))
    transport = (published_viewer if (published_viewer / "conformance/viewer-resolved-catalog.json.gz").is_file()
                 else materialize_embedded(published_viewer, tmp_path / "transport"))
    # Candidate controls also include versions without retained measurements.
    # Partition those controls, rather than dropping them through bundle selection.
    rows = [{**row, "path": row["id"]} for row in runtime["sources"]["candidates"]
            if row["mode"] == "unified"]
    selection = tmp_path / "model-selection.json"
    selected = ci_coverage.select_resources(rows)
    selection.write_text(json.dumps(selected))
    selection_args = [str(selection)] if len(selected) < len(rows) else []
    result = subprocess.run(["node", str(ROOT / "conformance/viewer/qualification.js"), "models",
                             str(catalog), str(transport), *selection_args],
                            cwd=ROOT, capture_output=True, text=True, timeout=60 * 60)
    assert result.returncode == 0, result.stderr
    assert "Shared matrix structural contracts passed:" in result.stdout
    print(result.stdout)


@pytest.mark.parametrize(("unavailable", "reason"), [
    ({"code": "missing_result"}, "missing_result"),
    ({"code": "missing_result", "detail": ""}, "missing_result"),
    ({"code": "missing_result", "detail": "No retained capture."}, "No retained capture."),
    ("legacy explanation", "legacy explanation"),
    ({"code": "<missing>&", "detail": ""}, "&lt;missing&gt;&amp;"),
    ({"code": "missing", "detail": "<script>&\\\"'"}, "&lt;script&gt;&amp;\\&quot;&#39;"),
    ({"code": "missing_capture", "detail": "Output not yet captured"}, "Output not yet captured"),
])
def test_unavailable_popup_renders_detail_or_code(unavailable, reason):
    script = r"""
const marker = '// --- Output block rendering (mirrors _format_output_block_html) ------------';
vm.runInContext(source.replace(marker, 'window.audit = {outputBlock};\n' + marker), context);
const unavailable = JSON.parse(fs.readFileSync(0, 'utf8'));
process.stdout.write(context.window.audit.outputBlock({unavailable}, 'gemma4', {}, []));
"""
    rendered = _run_view_javascript(script, unavailable)
    prefix = "" if isinstance(unavailable, dict) and unavailable.get("code") == "missing_capture" else "unavailable: "
    assert rendered == f'<span class="expl">{prefix}{reason}</span>'


@pytest.mark.parametrize("load_colorizer", [False, True])
def test_text_and_reasoning_output_do_not_red_highlight_marker_shaped_content(load_colorizer):
    block = {"events": [
        {"kind": "text", "text": 'quoted <|start|>assistant<|message|> text'},
        {"kind": "reasoning", "text": 'literal <|channel|>analysis value'},
    ]}
    script = r"""
const marker = '// --- Output block rendering (mirrors _format_output_block_html) ------------';
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
if (input.load_colorizer) {
  context.self = context.window;
  vm.runInContext(fs.readFileSync(process.argv[1].replace('conformance_view.js', 'colorize.js'), 'utf8'), context);
}
vm.runInContext(source.replace(marker, 'window.audit = {outputBlock};\n' + marker), context);
const colorizer = context.window.__markupColorize;
const colors = colorizer ? colorizer.newLinkCtx() : null;
if (colorizer) {
  context.window.audit.outputBlock(input.block, 'gpt_oss', colors, []);
  colorizer.sealLinkCtx(colors);
}
process.stdout.write(context.window.audit.outputBlock(input.block, 'gpt_oss', colors, []));
"""
    rendered = _run_view_javascript(script, {"block": block, "load_colorizer": load_colorizer})
    assert "tt-orphan" not in rendered and "tt-mbg-orphan" not in rendered
    plain = unescape(re.sub(r"<[^>]*>", "", rendered))
    for event in block["events"]:
        assert event["text"] in plain

@pytest.mark.parametrize("load_colorizer", [False, True])
@pytest.mark.parametrize("admitted", ["", '<tag>&🙂'])
def test_admitted_token_input_shows_exact_ids_pieces_and_protocol(load_colorizer, admitted):
    script = r"""
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
if (input.load_colorizer) {
  context.self = context.window;
  vm.runInContext(fs.readFileSync(process.argv[1].replace('conformance_view.js', 'colorize.js'), 'utf8'), context);
}
const marker = 'function buildGrammarHtml(m) {';
vm.runInContext(source.replace(marker,
  'window.audit = {buildGrammarHtml, buildChartHtml, buildConfigHtml};' + marker), context);
context.window.__formatConformanceValue = value => JSON.stringify(value, (key, item) => typeof item === 'bigint' ? String(item) : item, 2);
const protocol = {interaction_open:0n,interaction_close:1n,reasoning_open:2n,reasoning_close:3n,tool_call_open:4n,tool_call_close:5n,eos:6n};
const chunks = [
  {delta_text:'',token_ids:[0n,20n],admitted_pieces:[null,'']},
  {delta_text:input.admitted,token_ids:[6n],admitted_pieces:[input.admitted]},
  {delta_text:'',token_ids:[4294967295n],admitted_pieces:[null]},
];
const tip = {init:{model_context:{kind:'ergo',input_mode:'admitted_pieces',protocol,parse_tool_calls:true}},
  input:{kind:'chunks',family:'ergo',text:input.admitted,chunks},
  candidates:[{key:'golden',block:{events:[]}}]};
const cell = {kind:'cell',sub:'ergo-test',case_id:'UNIFIED.ergo-test',family:'ergo',tooltip:tip};
const tab = {rows:[{family:'ergo',cells:{'ergo-test':cell}}]};
const model = context.window.__conformanceCaseTooltip(tab,{sub:'ergo-test'});
const colorizer = context.window.__markupColorize;
const colors = colorizer ? colorizer.newLinkCtx() : null;
if (colorizer) {
  colorizer.colorizeLinked(input.admitted,'ergo',{},colors);
  colorizer.sealLinkCtx(colors);
}
console.log(JSON.stringify({chart:context.window.audit.buildChartHtml(tip,colors),
  grammar:context.window.audit.buildGrammarHtml(model),
  config:context.window.audit.buildConfigHtml(tip.init)}));
"""
    output = json.loads(_run_view_javascript(script, {"load_colorizer": load_colorizer, "admitted": admitted}))
    for key in ["chart", "grammar"]:
        rendered = output[key]
        plain = unescape(re.sub(r"<[^>]*>", "", rendered))
        assert plain.count("token_ids=[") == 3
        assert 'token_ids=[0, 20]' in plain
        assert 'token_ids=[4294967295]' in plain
        assert 'admitted_pieces=[null, ""]' in plain
        assert admitted in plain
        assert "empty input" not in plain
        assert '<tag>' not in rendered  # admitted text is escaped, never inserted as HTML
    assert output["grammar"].count('title="chunk boundary"') == 2
    assert 'class="gr-na"' not in output["grammar"]
    config = unescape(re.sub(r"<[^>]*>", "", output["config"]))
    assert 'model_context=' in config
    assert 'admitted_pieces' in config and 'interaction_open' in config and 'parse_tool_calls' in config
