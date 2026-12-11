# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real Chromium qualification for standalone latest and bundled-history reports."""
import gzip
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import threading
from urllib.parse import urlencode, urlsplit

import pytest
from selenium.common.exceptions import ElementClickInterceptedException
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support.ui import Select, WebDriverWait

from browser_helpers import raw_view_download, settle
from verify_publication_transport import runtime_catalog
from fixture_test_support import (assert_viewer_data_matches_history, capture_releases,
                                  historical_source_bytes, history_request_contract,
                                  identity_for_key)
from test_browser_viewer import _driver, _ready, _server, _choose_engine
from test_browser_smoke import _RECORD_FIRST_VISIBLE_MATRIX_JS
import unified_history
from normalized_yaml import NATIVE_LATEST_LABEL
from fixture_test_support import latest_capture_version


@pytest.mark.parametrize("protocol", ["file", "http"])
def test_latest_html_alone_compares_and_downloads_without_external_data(published_viewer, tmp_path, protocol):
    report = tmp_path / "CONFORMANCE_v2.html"
    assert sorted(path.relative_to(published_viewer).as_posix() for path in published_viewer.rglob("*") if path.is_file()) == ["index.html"]
    shutil.copyfile(published_viewer / "index.html", report)
    assert list(tmp_path.iterdir()) == [report]
    catalog = runtime_catalog(published_viewer)
    assert catalog["capture_generation"]["mode"] == "latest"
    versions = capture_releases(published_viewer)
    payload = json.loads(re.search(r'id="conformance-embedded">(.*?)</script>', report.read_text(), re.S).group(1))
    assert payload['captures'] == sorted([implementation, version]
                                         for implementation, releases in versions.items() for version in releases)
    server = None
    driver = _driver()
    try:
        driver.execute_cdp_cmd("Page.addScriptToEvaluateOnNewDocument", {"source": """
            window.__externalRequests = [];
            const original = window.fetch;
            window.fetch = (...args) => { if (!String(args[0]).startsWith('blob:')) window.__externalRequests.push(String(args[0])); return original(...args); };
        """})
        if protocol == "file":
            driver.execute_cdp_cmd("Network.enable", {})
            driver.execute_cdp_cmd("Network.emulateNetworkConditions", {"offline": True, "latency": 0, "downloadThroughput": -1, "uploadThroughput": -1})
            url = report.as_uri()
        else:
            server, requests = _server(prefix='/frontend-crates', root=tmp_path)
            url = f"http://127.0.0.1:{server.server_port}/frontend-crates/CONFORMANCE_v2.html"
        driver.get(url)
        _ready(driver, "tab-unified")
        expected_external = [] if protocol == 'file' else [driver.execute_script(
            "return new URL('conformance/viewer-publication.json', document.baseURI).href")]
        descriptors = driver.execute_script("return window.__CONFORMANCE_PAGE.tabs.find(t=>t.id==='tab-unified').candidates.filter(c=>c.identity && c.key!=='golden')")
        assert len(descriptors) == len(versions)
        visible_captures = set()
        for engine in ("vllm", "sglang", "dynamo"):
            _choose_engine(driver, 0, engine)
            _ready(driver, "tab-unified")
            available = driver.execute_script("return [...document.querySelectorAll('[data-slot-capture=\"0\"] option')].filter(o=>!o.disabled).map(o=>o.value)")
            visible_captures.update(available)
            for descriptor in (item for item in descriptors if item['key'] in available):
                implementation, version = descriptor['identity'].split('@')
                if implementation == "dynamo_v2":
                    assert version == versions[implementation][-1] == NATIVE_LATEST_LABEL
                    assert descriptor['release_choice'] == 'Latest'
                    assert descriptor['version'] is None
                elif implementation in {"dynamo_v1", "dynamo_v1_jail"}:
                    assert version == descriptor['release_choice'] == 'Latest'
                    assert descriptor['version'] == versions[implementation][-1]
                else:
                    assert version == versions[implementation][-1]
                Select(driver.find_element('css selector', "[data-slot-capture='0']")).select_by_value(descriptor['key'])
                _ready(driver, 'tab-unified')
                assert driver.execute_script("return document.getElementById('tab-unified')._comparisonSelection.keys") == [descriptor['key']]
        policy = catalog["metadata"]["selection_policy"]["unified"]
        candidates = [row for row in catalog["sources"]["candidates"] if row["mode"] == "unified"]
        for candidate in candidates:
            newest = latest_capture_version(row["version"] for row in candidates
                                            if row["implementation"] == candidate["implementation"])
            identity = f"{candidate['implementation']}@{candidate['version']}"
            if candidate["implementation"] == policy["reference"]:
                key = "dynamo" if candidate["version"] == newest else f"dynamo@{candidate['version']}"
            else:
                key = policy["historical_control_aliases"].get(identity, identity)
            if candidate["implementation"] in {"dynamo_v1", "dynamo_v1_jail"}:
                assert f"{candidate['implementation']}@Latest" in visible_captures
                assert key not in visible_captures
            else:
                assert (key in visible_captures) == (candidate["version"] == newest), key
        cell = driver.find_element("css selector", "#tab-unified .matrix-cell[data-ttip-id]")
        cell.click()
        popup = WebDriverWait(driver, 15).until(lambda page: next((item for item in page.find_elements("css selector", ".ttip-pinned") if item.is_displayed()), None))
        assert "Golden output" in popup.text
        popup.find_element("css selector", ".ttip-close").click()
        assert driver.execute_script("return window.__externalRequests") == expected_external
        source = next(row for row in catalog["capture_generation"]["current"] if row["surface"] == "unified")
        driver.get(url + "?" + urlencode({"raw": source["source"]}))
        WebDriverWait(driver, 30).until(lambda page: page.find_elements("css selector", "#viewer > a[download]"))
        result = raw_view_download(driver)
        assert result["hash"] == source["sha256"]
        assert result["renderedHash"] == source["sha256"]
        assert driver.execute_script("return window.__externalRequests") == expected_external
        driver.get(url + '?' + urlencode({'startup': 'external', 'raw': 'missing.yaml',
                                           'slots_tab-unified': 'dynamo_v2@0.6.1,none,none'}))
        WebDriverWait(driver, 15).until(lambda page: page.find_elements('css selector', '#viewer .error'))
        assert 'missing.yaml' in driver.find_element('css selector', '#viewer .error').text
        assert driver.execute_script('return window.__externalRequests') == expected_external
        driver.get(url + '?' + urlencode({'startup': 'external', 'slots_tab-unified': 'dynamo_v2@0.6.1,none,none'}))
        _ready(driver, 'tab-unified')
        assert driver.execute_script("return document.getElementById('tab-unified')._comparisonSelection.keys") == ['dynamo']
        assert driver.execute_script("return document.getElementById('viewer').dataset.historyAvailable") == 'false'
        assert not driver.find_elements('css selector', "option[value='dynamo@0.6.1']")
        assert driver.execute_script("return document.querySelectorAll('script[src],link[rel=stylesheet]').length") == 0
        assert driver.execute_script("return [...document.querySelectorAll('#tab-unified .matrix-cell')].every(cell=>!cell.dataset.fixture)")
        assert not driver.execute_script('return window.__conformanceError || null')
        assert driver.execute_script('return window.__externalRequests') == expected_external
        if server:
            assert requests.count(urlsplit(expected_external[0]).path) == 4
            assert not any("/viewer-data/" in path or path.endswith((".js", ".css")) for path in requests)
    finally:
        driver.quit()
        if server:
            server.shutdown()
            server.server_close()


def test_full_history_selection_urls_and_original_downloads(history_source, historical_published_viewer):
    site = historical_published_viewer
    catalog = json.loads(gzip.decompress((site / "conformance/viewer-resolved-catalog.json.gz").read_bytes()))
    assert catalog["capture_generation"]["mode"] == "history"
    server, requests = _server(root=site)
    driver = _driver()
    url = f"http://127.0.0.1:{server.server_port}/conformance/CONFORMANCE_v2.html"
    try:
        driver.get(url)
        _ready(driver, "tab-unified")
        WebDriverWait(driver, 30).until(lambda page: page.find_element("css selector", "#viewer").get_attribute("data-history-available") != "checking")
        assert driver.find_element("css selector", "#viewer").get_attribute("data-history-available") == "true"
        identity = identity_for_key(catalog, "dynamo")
        assert_viewer_data_matches_history(site, requests, [identity])
        select = driver.find_element("css selector", "[data-slot-capture='0']")
        options = [option.get_attribute("value") for option in select.find_elements("tag name", "option")
                   if option.is_enabled()]
        historical_v2 = next(value for value in options if value.startswith("dynamo@"))
        historical_batch = [value for value in options if value.startswith("dynamo_v1@")]
        assert historical_batch
        # The selector retains two recent v2 releases per minor line, plus
        # historical batch majors. Exercise both retained capture variants.
        historical = [historical_batch[-1], historical_v2]
        assert historical[0] != historical[1]
        Select(select).select_by_value(historical[0])
        _ready(driver, "tab-unified")
        assert_viewer_data_matches_history(site, requests, [identity, historical[0]])
        _choose_engine(driver, 1, "dynamo")
        _ready(driver, "tab-unified")
        intermediate = driver.execute_script("return document.getElementById('tab-unified')._comparisonSelection.keys")
        loaded = [identity, *(identity_for_key(catalog, key) for key in intermediate)]
        assert_viewer_data_matches_history(site, requests, loaded)
        Select(driver.find_element("css selector", "[data-slot-capture='1']")).select_by_value(historical[1])
        _ready(driver, "tab-unified")
        assert_viewer_data_matches_history(site, requests, [*loaded, *historical])
        assert driver.execute_script("return document.getElementById('tab-unified')._comparisonSelection.keys") == historical
        assert driver.execute_script("return [...document.querySelectorAll('#tab-unified .matrix-segments')].some(box => box.children.length === 2)")
        selection_url = driver.current_url
        driver.get(selection_url)
        _ready(driver, "tab-unified")
        assert driver.execute_script("return document.getElementById('tab-unified')._comparisonSelection.keys") == historical
        assert driver.execute_script("return [...document.querySelectorAll('#tab-unified .matrix-segments')].some(box => box.children.length === 2)")
        current = next(row for row in catalog["capture_generation"]["current"]
                       if row["surface"] == "unified" and row["family"] == "qwen3" and row["implementation"] == "dynamo_v2")
        older = min((row for row in catalog["sources"]["original_unified"]
                     if row["family"] == "qwen3" and row["implementation"] == "dynamo_v2"
                     and row["kind"] == "history"),
                    key=lambda row: unified_history._capture_release_sort_key(row["version"]))
        assert current["version"] == NATIVE_LATEST_LABEL
        assert older["version"] != current["version"]
        checkout = Path(__file__).resolve().parents[3]
        original = historical_source_bytes(history_source, older["path"])
        current_original = (checkout / current["yaml_path"]).read_bytes()
        assert hashlib.sha256(current_original).hexdigest() == current["sha256"]
        lineage = next(row for row in catalog['sources']['original_unified']
                       if row['family'] == 'nemotron_v3' and row['implementation'] == 'vllm_rust'
                       and row['version'] == '0.26.0')
        lineage_original = historical_source_bytes(history_source, lineage['path'])
        for path, expected, size in ((older["path"], hashlib.sha256(original).hexdigest(), len(original)),
                                     (lineage['path'], hashlib.sha256(lineage_original).hexdigest(), len(lineage_original)),
                                     (current["source"], hashlib.sha256(current_original).hexdigest(), len(current_original))):
            before = len(requests)
            driver.get(url + "?" + urlencode({"raw": path}))
            WebDriverWait(driver, 45).until(lambda page: page.find_elements("css selector", "#viewer > a[download]"))
            if path == current["source"]:
                assert not any('/viewer-data/' in request for request in requests[before:]), 'current originals must use embedded resources after history discovery'
            download = raw_view_download(driver)
            assert download["hash"] == expected
            assert download["size"] == size
            if path.endswith(".yaml"):
                assert download["renderedHash"] == expected
    finally:
        driver.quit()
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("missing", [False, True])
def test_history_json_loading_dims_page_until_success_or_failure(historical_published_viewer, missing):
    gate = (threading.Event(), threading.Event())
    target = "/conformance/viewer-resolved-catalog.json.gz"
    fault = {"path": target, "kind": "missing", "used": False} if missing else None
    server, _requests = _server(root=historical_published_viewer, gate=gate, gate_path=target, fault=fault)
    driver = _driver()
    try:
        driver.get(f"http://127.0.0.1:{server.server_port}/?tab=tab-unified")
        settle(driver, "tab-unified")
        assert gate[0].wait(15)
        dialog = driver.find_element("css selector", "dialog.conformance-loading")
        assert dialog.is_displayed()
        assert dialog.text == "Loading historic results..."
        geometry = driver.execute_script("""
            const dialog = arguments[0], box = dialog.getBoundingClientRect();
            return {modal: dialog.matches(':modal'), shade: getComputedStyle(dialog, '::backdrop').backgroundColor,
                centered: Math.abs(box.x + box.width / 2 - document.documentElement.clientWidth / 2) < 2
                    && Math.abs(box.y + box.height / 2 - document.documentElement.clientHeight / 2) < 2,
                cells: document.querySelectorAll('#tab-unified .matrix-cell').length};
        """, dialog)
        assert geometry["modal"] and geometry["centered"]
        assert geometry["shade"] == "rgba(80, 80, 80, 0.5)"
        assert geometry["cells"] > 0
        driver.switch_to.active_element.send_keys(Keys.ESCAPE)
        assert dialog.is_displayed(), "Escape must not dismiss an active load"
        with pytest.raises(ElementClickInterceptedException):
            driver.find_element("css selector", "[data-reset]").click()
        assert dialog.is_displayed()
        driver.set_window_size(360, 640)
        assert driver.execute_script("""
            const box = arguments[0].getBoundingClientRect();
            return box.left >= 0 && box.right <= document.documentElement.clientWidth;
        """, dialog)
        gate[1].set()
        _ready(driver, "tab-unified")
        assert not dialog.is_displayed()
        assert driver.find_element("id", "viewer").get_attribute("data-history-available") == str(not missing).lower()
        cells = len(driver.find_elements("css selector", "#tab-unified .matrix-cell"))
        expected_cells = driver.execute_script("""
            const view = window.__conformanceComparison.view;
            return view.rows.length * view.columns.length;
        """)
        assert cells == expected_cells
        catalog = runtime_catalog(historical_published_viewer)
        families, _allowed, _indexes = history_request_contract(
            historical_published_viewer, [identity_for_key(catalog, "dynamo")])
        if not missing and families:
            assert cells > geometry["cells"], "history discovery should add retained families outside the bootstrap catalog"
        else:
            assert cells == geometry["cells"]
    finally:
        gate[1].set()
        driver.quit()
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("feature_probe", ["unsupported", "missing"])
def test_loading_works_when_native_open_selector_is_unavailable(published_viewer, feature_probe):
    driver = _driver()
    try:
        driver.execute_cdp_cmd("Page.addScriptToEvaluateOnNewDocument", {"source": """
            window.unsupportedSelectorQueries = 0;
            window.selectOpenProbes = 0;
            const query = document.querySelectorAll.bind(document);
            document.querySelectorAll = selector => {
                if (selector.includes('select:open')) {
                    window.unsupportedSelectorQueries++;
                    throw new DOMException('Unsupported select:open selector', 'SyntaxError');
                }
                return query(selector);
            };
            const supports = CSS.supports.bind(CSS);
            CSS.supports = FEATURE_PROBE === 'missing' ? undefined : (...args) => {
                if (args[0] === 'selector(select:open)') { window.selectOpenProbes++; return false; }
                return supports(...args);
            };
        """.replace("FEATURE_PROBE", json.dumps(feature_probe))})
        driver.get((published_viewer / "index.html").as_uri())
        WebDriverWait(driver, 15).until(lambda page: page.execute_script(
            "return Boolean(window.__conformanceModel) || window.unsupportedSelectorQueries > 0"))
        assert driver.execute_script("return window.unsupportedSelectorQueries") == 0
        _ready(driver, "tab-unified")
        assert driver.execute_script("return window.selectOpenProbes") == (1 if feature_probe == "unsupported" else 0)
        driver.execute_script("""
            const loader = window.__conformanceLoader;
            const build = loader.build;
            loader.build = async (...args) => {
                const model = await build(...args);
                await new Promise(resolve => { window.finishLegacyLoad = resolve; });
                return model;
            };
        """)
        capture = _choose_engine(driver, 1, 'vllm')
        dialog = driver.find_element("css selector", "dialog.conformance-loading")
        assert not dialog.is_displayed()
        capture.send_keys(Keys.ESCAPE)
        capture.send_keys(Keys.TAB)
        WebDriverWait(driver, 15).until(lambda page: dialog.is_displayed())
        WebDriverWait(driver, 15).until(lambda page: page.execute_script("return typeof window.finishLegacyLoad === 'function'"))
        driver.execute_script("window.finishLegacyLoad()")
        _ready(driver, "tab-unified")
        assert not dialog.is_displayed()
        assert driver.execute_script("return window.unsupportedSelectorQueries") == 0
    finally:
        driver.quit()


def test_loading_yields_to_parser_picker_and_native_capture_selection(published_viewer):
    driver = _driver()
    try:
        driver.get((published_viewer / "index.html").as_uri())
        _ready(driver, "tab-unified")
        driver.execute_script("""
            const loader = window.__conformanceLoader;
            const build = loader.build;
            loader.build = async (...args) => {
                const model = await build(...args);
                await new Promise(resolve => { window.finishPickerLoad = resolve; });
                return model;
            };
        """)
        driver.find_element("css selector", "[data-slot-open='1']").click()
        assert not driver.find_element("css selector", "dialog.conformance-loading").is_displayed()
        driver.find_element("css selector", "[data-picker-engine-choice='vllm']").click()
        capture = driver.find_element("css selector", "[data-slot-capture='1']")
        WebDriverWait(driver, 15).until(lambda page: page.execute_script("return arguments[0].matches(':open')", capture))
        dialog = driver.find_element("css selector", "dialog.conformance-loading")
        assert not dialog.is_displayed(), "native capture choices must be the only popup"
        capture.send_keys(Keys.ESCAPE)
        WebDriverWait(driver, 15).until(lambda page: dialog.is_displayed())
        assert driver.execute_script("return document.querySelectorAll('dialog[open]').length") == 1

        # A picker opened during a pending load must take ownership of the popup.
        driver.execute_script("document.querySelector('[data-slot-open=\"1\"]').click()")
        WebDriverWait(driver, 15).until(lambda page: not dialog.is_displayed())
        assert driver.find_element("css selector", ".comparison-picker[open]").is_displayed()
        driver.switch_to.active_element.send_keys(Keys.ESCAPE)
        WebDriverWait(driver, 15).until(lambda page: dialog.is_displayed())
        WebDriverWait(driver, 15).until(lambda page: page.execute_script("return typeof window.finishPickerLoad === 'function'"))
        driver.execute_script("window.finishPickerLoad()")
        _ready(driver, "tab-unified")
        assert not dialog.is_displayed()
    finally:
        driver.quit()


def test_history_discovery_preserves_completed_table_selection_and_popup(historical_published_viewer):
    gate = (threading.Event(), threading.Event())
    server, _requests = _server(root=historical_published_viewer, gate=gate,
                               gate_path="/conformance/viewer-resolved-catalog.json.gz")
    driver = _driver()
    try:
        driver.execute_cdp_cmd("Page.addScriptToEvaluateOnNewDocument", {"source": _RECORD_FIRST_VISIBLE_MATRIX_JS})
        driver.get(f"http://127.0.0.1:{server.server_port}/?tab=tab-unified")
        settle(driver, "tab-unified")
        assert gate[0].wait(15)
        WebDriverWait(driver, 15).until(lambda page: page.execute_script("return window.__firstVisibleMatrix !== null"))
        cell = driver.find_element("css selector", "#tab-unified .matrix-cell[data-ttip-id]")
        # Programmatic popup state must survive discovery even while pointer input is blocked.
        driver.execute_script("arguments[0].click()", cell)
        WebDriverWait(driver, 15).until(lambda page: any(item.is_displayed() for item in page.find_elements("css selector", ".ttip-pinned")))
        before = driver.execute_script("""
            window.historyTransitionFrames = [];
            window.observeHistoryTransition = true;
            function observe() {
                const panel = document.getElementById('tab-unified');
                window.historyTransitionFrames.push({cells: panel.querySelectorAll('.matrix-cell').length,
                    popup: [...document.querySelectorAll('.ttip-pinned')].some(node => node.getBoundingClientRect().width > 0)});
                if (window.observeHistoryTransition) requestAnimationFrame(observe);
            }
            requestAnimationFrame(observe);
            return {cells: document.querySelectorAll('#tab-unified .matrix-cell').length,
                    selection: document.getElementById('tab-unified')._comparisonSelection.keys,
                    popup: document.querySelector('.ttip-pinned').textContent,
                    initial: window.__firstVisibleMatrix, loading: window.__loadingMatrixInsertions};
        """)
        gate[1].set()
        WebDriverWait(driver, 30).until(lambda page: page.execute_script("return document.getElementById('viewer').dataset.historyAvailable === 'true' && document.getElementById('tab-unified').dataset.loadState === 'ready'"))
        after = driver.execute_async_script("""
            const done = arguments[arguments.length - 1];
            requestAnimationFrame(() => requestAnimationFrame(() => {
                window.observeHistoryTransition = false;
                done({cells: document.querySelectorAll('#tab-unified .matrix-cell').length,
                    selection: document.getElementById('tab-unified')._comparisonSelection.keys,
                    popup: document.querySelector('.ttip-pinned').textContent,
                    initial: window.__firstVisibleMatrix, loading: window.__loadingMatrixInsertions});
            }));
        """)
        assert after["selection"] == before["selection"]
        assert after["popup"] == before["popup"]
        assert after["initial"] == before["initial"]
        assert after["loading"] == before["loading"]
        expected_cells = driver.execute_script("""
            const view = window.__conformanceComparison.view;
            return view.rows.length * view.columns.length;
        """)
        assert after["cells"] == expected_cells
        catalog = runtime_catalog(historical_published_viewer)
        identity = identity_for_key(catalog, "dynamo")
        nonembedded_families, _allowed, _indexes = history_request_contract(
            historical_published_viewer, [identity])
        if nonembedded_families:
            assert after["cells"] > before["cells"]
        else:
            assert after["cells"] == before["cells"]
        frames = driver.execute_script("return window.historyTransitionFrames")
        assert frames and all(frame["cells"] in {before["cells"], after["cells"]} and frame["popup"] for frame in frames)
    finally:
        gate[1].set()
        driver.quit()
        server.shutdown()
        server.server_close()
