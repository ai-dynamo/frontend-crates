# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explode the monolithic unified capture feeds into the per-case / per-family /
per-version fixture layout that every other conformance tab uses, so unified
fixtures package as versioned LFS shards exactly like toolcalling/reasoning.

Source (loose build tree, conformance/unified/):
  unified_results.yaml   Rust harness feed: per case input + golden + dynamo + chunks
  vllm_capture.yaml       vLLM Python assembled + per-chunk
  vllm_rust_capture.yaml   vLLM Rust
  sglang_capture.yaml      SGLang

Output (conformance/unified/, one YAML per case per family per version-dir):
  inputs/<family>/UNIFIED.<scenario>.yaml         {description, policy, chunks:[{delta_text}]}
  golden/<family>/UNIFIED.<scenario>.yaml         {captured_with:{golden}, assembled}
  dynamo_v2-<ver>/<family>/UNIFIED.<scenario>.yaml {captured_with, capture_origin, assembled, chunks:[{expected}]}
  vllm_python-<ver>/<family>/...
  vllm_rust-<ver>/<family>/...
  sglang_python-<ver>/<family>/...

Materialized captures retain family, mode, captured_with, and cases fields.
Run:  python3 conformance/utils/src/explode_unified_fixtures.py
"""
import argparse
import copy
import re
import shutil
import sys
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

import yaml
import yaml_fast

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dynamo_version import compact_capture_origin, validate_capture_provenance  # noqa: E402
from gen_unified_golden import build_cases  # noqa: E402
from capture_stimulus import V1_SPLIT_SCENARIOS, _without_synthetic_finish_step, capture_input  # noqa: E402
from unified_taxonomy import numbered_id  # noqa: E402
import unified_history  # noqa: E402
import capture_sources
from dynamo_version import source_fingerprint
import normalized_yaml
from publish_current_capture import atomic_write, capture_lock
from unified_tools import unified_tools

CONF = Path(__file__).resolve().parents[2]   # <repo>/conformance
REPO = Path(__file__).resolve().parents[3]   # <repo>
BUILD = CONF / "unified"
MODE = "unified"


class RustCaptureLoader(getattr(yaml, "CSafeLoader", yaml.SafeLoader)):
    """serde_yaml emits YAML 1.2; words like on/off remain string deltas."""
    yaml_implicit_resolvers = {
        key: [(tag, pattern) for tag, pattern in resolvers if tag != "tag:yaml.org,2002:bool"]
        for key, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
    }


RustCaptureLoader.add_implicit_resolver(
    "tag:yaml.org,2002:bool", re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"), list("tTfF"),
)


def _load_rust_capture(text):
    return yaml.load(text, Loader=RustCaptureLoader)


def _dump(doc, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, width=4096)
    )


def _case_key(case_id):
    # Internal scenario keys stay stable while the taxonomy owns published labels.
    fam = case_id.rsplit(".", 1)[1]
    scenario = case_id[len("UNIFIED."):].rsplit(".", 1)[0]
    return numbered_id(scenario), fam, scenario


def _normalize_peer_value(
    result, expected_chunk_count=None, *, require_assembled=False
):
    assembled = result.get("assembled")
    chunks = result.get("chunks")
    if not isinstance(assembled, list):
        if require_assembled:
            raise ValueError("raw peer result assembled must be a list")
        assembled = []
    if not isinstance(chunks, list):
        raise ValueError("raw peer result chunks must be a list")
    if expected_chunk_count is not None and len(chunks) != expected_chunk_count:
        raise ValueError(
            "raw peer result chunk count differs from authored request: "
            f"expected={expected_chunk_count} actual={len(chunks)}"
        )
    for index, events in enumerate(chunks):
        if not isinstance(events, list):
            raise ValueError(f"raw peer result chunk {index} must be a list")
        for event in events:
            if not isinstance(event, dict):
                raise ValueError(f"raw peer result chunk {index} contains a non-mapping event")
            if "expected" in event:
                raise ValueError(
                    "raw peer result contains canonical expected wrapper; "
                    "double-wrapping is not allowed"
                )
    return {
        "assembled": assembled,
        "chunks": [{"expected": events} for events in chunks],
    }


def _peer_cell(result, expected_chunk_count=None, *, require_assembled=False):
    """Keep parser failures separate from partial streaming evidence."""
    if result.get("unavailable"):
        record = {"unavailable": result["unavailable"]}
    elif result.get("error"):
        record = {"error": result["error"]}
    else:
        record = _normalize_peer_value(
            result,
            expected_chunk_count,
            require_assembled=require_assembled,
        )
    if "partial_chunks" in result:
        if not result.get("error"):
            raise ValueError("partial chunk evidence requires a parser error")
        record["partial_chunks"] = _normalize_peer_value({"chunks": result["partial_chunks"]})["chunks"]
    if "error_traceback" in result:
        if not result.get("error") or not isinstance(result["error_traceback"], str):
            raise ValueError("error traceback evidence requires a parser error and string traceback")
        record["error_traceback"] = result["error_traceback"]
    record.update({key: result[key] for key in ("capture_input", "capture_stimulus", "capture_observation") if key in result})
    return record


def _history_peer_cell(store, implementation, capture_id, family, scenario, request):
    """Reuse an immutable peer observation omitted from the scratch capture feed."""
    history = store.histories.get((family, implementation))
    if history is None or capture_id not in history.captures:
        return None
    matching = [
        case_id
        for case_id, case in history.family.cases.items()
        if case["scenario"] == scenario
    ]
    if len(matching) != 1:
        return None
    case_id = matching[0]
    change = history.resolve(capture_id).get(case_id)
    if change is None:
        return None
    stimulus = change["stimulus"]
    if "ref" in stimulus:
        captured_request = history.family.cases[case_id]["request"]
    elif "inline" in stimulus:
        captured_request = stimulus["inline"]
    else:
        return None
    if captured_request != request:
        return None
    record, document = unified_history.materialized_record(
        history.family.cases[case_id], change
    )
    record.update(document.get("record_metadata", {}))
    return record


def _clear_generated_dirs():
    """Remove every generated view before materializing canonical YAML captures."""
    for sub in ("inputs", "golden"):
        shutil.rmtree(BUILD / sub, ignore_errors=True)
    for d in BUILD.glob("*-*"):
        if d.is_dir():
            shutil.rmtree(d, ignore_errors=True)


def _canonical_dynamo_capture_version(provenance):
    """Use the semantic crate version as the only Dynamo capture filename."""
    return provenance["crate_version"]


def _request_stimulus(record, *, keep_finish_chunk):
    """Keep authored model chunks separate from the parser's finish() step."""
    request = capture_input(record)
    return request if keep_finish_chunk else _without_synthetic_finish_step(request)


@lru_cache(maxsize=None)
def _historical_finish_chunks(family):
    path = CONF / f"fixtures-unified-v2/families/{family}/inputs_and_golden.yaml"
    historical = unified_history.load_yaml(path)
    finish_chunks = {}
    for case in historical["cases"].values():
        request = case.get("request") or {}
        chunks = request.get("chunks") or []
        finish_chunks[case["scenario"]] = bool(
            chunks and chunks[-1].get("delta_text") == "‹finish›"
        )
    return finish_chunks


def _historical_finish_chunk(family, scenario):
    return _historical_finish_chunks(family).get(scenario, True)


def _split_only_cases(family, document):
    """Build authored input/GOLDEN rows without reading parser output."""
    if document.get("family") != family or not isinstance(document.get("cases"), dict):
        raise ValueError(f"{family}: expected a family-scoped golden spec")
    rows = {}
    for case_id, case in document["cases"].items():
        key, actual_family, scenario = _case_key(case_id)
        if actual_family != family:
            raise ValueError(f"{case_id}: golden case belongs to {actual_family}, not {family}")
        if not all(field in case for field in ("input", "init", "finish_reason", "golden")):
            raise ValueError(f"{case_id}: golden case is missing authored request fields")
        raw_input = case["input"]
        if not isinstance(raw_input, str):
            raise ValueError(f"{case_id}: input must be text")
        request = {
            "input": raw_input,
            "init": case["init"],
            "finish_reason": case["finish_reason"],
            # The request schema stores an empty offered-tool set as [], matching
            # the legacy batch API's required slice without inventing a schema.
            "tools": case["tools"] if "tools" in case else unified_tools(),
            "chunks": [copy.deepcopy(chunk) if isinstance(chunk, dict) else {"delta_text": chunk}
                       for chunk in case.get("input_chunks", [raw_input])],
        }
        if case.get("finish_step"):
            request["chunks"].append({"delta_text": "‹finish›"})
        rows[key] = {
            "scenario": scenario,
            "description": case.get("description", ""),
            "policy": case.get("policy") or [],
            "request": request,
            "golden": {"assembled": case["golden"]},
        }
    return rows


def _input_case(case, request):
    return {
        "scenario": case["scenario"],
        "description": case.get("description", ""),
        "policy": case.get("policy") or [],
        **{key: request[key] for key in ("init", "finish_reason", "input", "tools", "chunks")},
    }


def write_split_only_family(family):
    """Materialize only authored inputs and GOLDEN for a non-native family."""
    registry = yaml.safe_load((CONF / "utils/src/parser_families.yaml").read_text())["unified"]
    entry = registry.get(family)
    if entry is None or entry.get("native") is not False:
        raise ValueError(f"{family}: split-only generation requires native: false")
    spec_path = BUILD / "golden_spec" / entry["golden_spec"]
    document = yaml.safe_load(spec_path.read_text())
    rows = _split_only_cases(family, document)
    input_header = {"family": family, "mode": MODE, "model_label": family}
    golden_header = {"family": family, "mode": MODE}
    for key, row in rows.items():
        _dump({**input_header, "cases": {key: _input_case(row, row["request"])}}, BUILD / "inputs" / family / f"{key}.yaml")
        _dump({**golden_header, "cases": {key: row["golden"]}}, BUILD / "golden" / family / f"{key}.yaml")
    print(f"wrote {len(rows)} input and GOLDEN cases for split-only family {family}")



def _has_authored_family(family, authored_families, registry):
    if family in authored_families:
        return True
    entry = registry[family]
    registry_key = entry.get("registry", family)
    if family == registry_key and entry.get("scenario_profile") == "native" and any(
        registry[name].get("registry", name) == registry_key for name in authored_families
    ):
        return False
    if entry.get("native"):
        raise ValueError(f"{family}: native family needs an independently authored canonical input file")
    return False


def append_authored_inputs():
    registry = yaml.safe_load((CONF / "utils/src/parser_families.yaml").read_text())["unified"]
    def append(store):
        for family, entry in registry.items():
            document = yaml.safe_load((BUILD / "golden_spec" / entry["golden_spec"]).read_text())
            rows = _split_only_cases(family, document)
            if not _has_authored_family(family, store.families, registry):
                continue
            fam = store.families[family]
            existing_scenarios = {case["scenario"] for case in fam.cases.values()}
            existing_display_ids = {case["display_id"] for case in fam.cases.values()}
            for display_id, row in rows.items():
                scenario = row["scenario"]
                if scenario in existing_scenarios or display_id in existing_display_ids:
                    continue
                fam.cases[scenario] = {
                    "lifecycle": "active", "scenario": scenario,
                    "description": row["description"], "policy": row["policy"],
                    "display_id": display_id, "historical_ids": [],
                    "request": row["request"], "golden": row["golden"],
                }
                existing_scenarios.add(scenario)
                existing_display_ids.add(display_id)
    owner = unified_history.mutate_authored_store if capture_sources.is_current(REPO) else unified_history._mutate_store
    return owner(CONF / "fixtures-unified-v2", append)


def native_latest_observations(feed):
    if feed.get("capture_provenance", {}).get("source_sha256") != source_fingerprint(REPO):
        raise ValueError("native latest capture feed differs from current parser source")
    observations = {}
    for row in feed["cases"]:
        _key, family, scenario = _case_key(row["id"])
        if row["family"] != family or row["parser_path"] != "unified":
            raise ValueError(f"native capture family or route differs from its case: {row['id']}")
        cases = observations.setdefault(family, {})
        if scenario in cases:
            raise ValueError(f"duplicate native latest case: {row['id']}")
        request = _request_stimulus(row, keep_finish_chunk=_historical_finish_chunk(family, scenario))
        if row.get("dynamo_error"):
            error = row["dynamo_error"]
            outcome = {"error": error if isinstance(error, dict)
                       else {"code": "native_parser_error", "detail": error}}
        elif row.get("dynamo_unavailable"):
            outcome = {"unavailable": row["dynamo_unavailable"]}
        else:
            outcome = {"value": {"assembled": row["dynamo"],
                                 "chunks": [{"expected": chunk["dynamo"]} for chunk in row["chunks"]]}}
        cases[scenario] = request, outcome
    return observations


def write_native_latest(feed, version):
    root = CONF / "fixtures-unified-v2"
    targets = {path.parent.name: path for path in (root / "families").glob(f"*/{normalized_yaml.NATIVE_LATEST}")}
    observations = native_latest_observations(feed)
    first_families = observations.keys() - targets.keys()
    if not observations or (observations.keys() & targets.keys() and not targets.keys() <= observations.keys()):
        raise ValueError("native Latest feed differs from the canonical family set")
    registry_path = REPO / "conformance/utils/src/parser_families.yaml"
    registry_bytes = None
    if first_families:
        registry_bytes = registry_path.read_bytes()
        registry = yaml.safe_load(registry_bytes).get("unified", {})
        if any(registry.get(family, {}).get("native") is not True for family in first_families):
            raise ValueError("first latest capture requires a declared native family")
        for family in first_families:
            targets[family] = root / "families" / family / normalized_yaml.NATIVE_LATEST
    selected = {family: targets[family] for family in observations}
    payloads = {}
    authored = {}
    for family_name, target in sorted(selected.items()):
        if family_name in first_families and (target.exists() or target.is_symlink()):
            raise ValueError("first latest capture target already exists")
        path = target.with_name(unified_history.FAMILY_DOCUMENT_NAME)
        authored[path] = path.read_bytes()
        storage = unified_history._parse_yaml_raw(path, authored[path])
        family = unified_history._validate_family(path, normalized_yaml.expand_family(storage))
        measured = observations[family_name]
        records = {}
        for case_id, case in family.cases.items():
            if case["lifecycle"] != "active" or case["scenario"] in V1_SPLIT_SCENARIOS:
                continue
            captured = measured.pop(case["scenario"], None)
            if captured is None:
                raise ValueError(f"native Latest is missing {family_name}/{case_id}")
            request, observation = captured
            if not unified_history.typed_equal(request, case["request"]):
                raise ValueError(f"native Latest request differs from authored case {family_name}/{case_id}")
            if "value" in observation:
                output = observation["value"]
                schedule = _without_synthetic_finish_step(case["request"])
                if len(output["chunks"]) != len(schedule["chunks"]) + 1:
                    raise ValueError(f"native Latest has incomplete chunks for {family_name}/{case_id}")
            records[case_id] = {"member": f"{capture_sources.STORE}/families/{family_name}/dynamo_v2-{version}.yaml",
                "value": {"case_key": case["display_id"],
                          "document": {"mode": MODE, "captured_with": {"dynamo_v2": version},
                                       "record_metadata": {"parser_path": "unified"}},
                          "stimulus": {"inline": request, "semantic_sha256": normalized_yaml.request_digest(request)},
                          "observation": observation}}
        if measured:
            raise ValueError(f"native Latest contains unknown scenarios: {family_name}/{sorted(measured)}")
        snapshot = {"schema_version": 2, "provenance": {"status": "legacy", "captured_with": {"dynamo_v2": version}},
                    "document": {"mode": MODE}, "records": records}
        unified_history._validate_complete_snapshot(target, snapshot, family, "dynamo_v2", version)
        native = normalized_yaml.encode_snapshot(snapshot, storage)
        for field in ("provenance", "origins", "producers"):
            del native[field]
        for record in [native["record_defaults"], *native["records"].values()]:
            for field in ("member", "producer"):
                record.pop(field, None)
        data = unified_history.dump_yaml(native).encode()
        if family_name in first_families or target.read_bytes() != data:
            payloads[target] = data
    with ExitStack() as locks:
        for family in sorted(selected):
            locks.enter_context(capture_lock(REPO, family, "dynamo_v2", "unified"))
        locks.enter_context(unified_history._store_mutation_lock(root))
        for path, data in authored.items():
            if path.read_bytes() != data:
                raise ValueError(f"authored cases changed during native Latest capture: {path}")
        if registry_bytes is not None and registry_path.read_bytes() != registry_bytes:
            raise ValueError("native family declarations changed during native Latest capture")
        for family in first_families:
            target = targets[family]
            if target.exists() or target.is_symlink():
                raise ValueError("first latest capture target already exists")
        for target, data in payloads.items():
            atomic_write(target, data)
    return len(payloads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-only-family", help="materialize authored input and GOLDEN only for a native: false family")
    parser.add_argument("--authored-inputs", action="store_true", help="append independently authored inputs and GOLDEN; preserve existing cases")
    parser.add_argument("--native-latest", action="store_true", help="replace Dynamo v2 Latest from the Rust capture feed")
    args = parser.parse_args()
    if args.authored_inputs:
        print(f"updated {len(append_authored_inputs())} authored input documents")
        return
    if args.split_only_family:
        write_split_only_family(args.split_only_family)
        return
    feed = _load_rust_capture((BUILD / "unified_results.yaml").read_text())
    if args.native_latest:
        if feed["schema"] not in {"unified-native-latest/v1", "unified-results/v1"}:
            raise ValueError("invalid native Latest capture feed schema")
        print(f"updated {write_native_latest(feed, feed['capture_provenance']['crate_version'])} native Latest capture documents")
        return
    provenance = validate_capture_provenance(REPO, feed.get("capture_provenance"))
    caps = {}
    for impl, fname in (
        ("vllm_python", "vllm_capture.yaml"),
        ("vllm_rust", "vllm_rust_capture.yaml"),
        ("sglang_python", "sglang_capture.yaml"),
    ):
        fp = BUILD / fname
        caps[impl] = yaml.safe_load(fp.read_text()) if fp.exists() else {"results": {}}

    ver = {
        "vllm_python": caps["vllm_python"].get("vllm_version") or "0.25.x",
        "vllm_rust": caps["vllm_rust"].get("vllm_rust_version") or "0.25.x",
        "sglang_python": caps["sglang_python"].get("sglang_version") or "0.5.x",
        "dynamo_v2": _canonical_dynamo_capture_version(provenance),
    }

    # A version dir is written once; accumulate cases into per-(dir, family) docs.
    docs = {}  # (dirname, family) -> {family, mode, [model_label|captured_with], cases:{}}
    active_cases = {}
    golden_cases = {}

    def slot(dirname, family, captured_with=None, model_label=None):
        k = (dirname, family)
        if k not in docs:
            d = {"family": family, "mode": MODE}
            if model_label is not None:
                d["model_label"] = model_label
            if captured_with is not None:
                d["captured_with"] = captured_with
                if "dynamo_v2" in captured_with:
                    d["capture_origin"] = compact_capture_origin(provenance)
            d["cases"] = {}
            docs[k] = d
        return docs[k]["cases"]

    registry = yaml.safe_load((CONF / "utils/src/parser_families.yaml").read_text())["unified"]
    authored_families = {path.parent.name for path in (CONF / "fixtures-unified-v2/families").glob("*/inputs_and_golden.yaml")}
    for c in feed["cases"]:
        cid = c["id"]
        key, fam, scenario = _case_key(cid)
        if not _has_authored_family(fam, authored_families, registry):
            continue
        if fam not in golden_cases:
            golden_cases[fam] = build_cases(fam)
        chunks = c.get("chunks") or []
        request = _request_stimulus(
            c, keep_finish_chunk=_historical_finish_chunk(fam, scenario)
        )
        active_cases[(fam, scenario)] = (key, request)

        slot("inputs", fam, model_label=fam)[key] = _input_case(
            {**c, "scenario": scenario},
            request,
        )

        # golden/<family>/<key>.yaml — the authored oracle (assembled events)
        slot("golden", fam)[key] = {
            "assembled": golden_cases[fam][cid]["golden"],
        }

        # dynamo_v2-<ver>/<family>/<key>.yaml — LIVE dynamo (assembled + per-chunk)
        ddir = f"dynamo_v2-{ver['dynamo_v2']}"
        slot(ddir, fam, captured_with={"dynamo_v2": provenance["crate_version"]})[key] = {
            "capture_input": request,
            "assembled": c.get("dynamo") or [],
            "chunks": [{"expected": ch.get("dynamo") or []} for ch in chunks],
        }

        if c.get("dynamo_error"):
            slot(ddir, fam)[key] = {"capture_input": request, "error": c["dynamo_error"]}

        if "parser_path" in c:
            if c["parser_path"] not in {"unified", "split"}:
                raise ValueError("invalid Dynamo capture parser path")
            slot(ddir, fam)[key]["parser_path"] = c["parser_path"]

        # peer engine overlays
        for impl in ("vllm_python", "vllm_rust", "sglang_python"):
            res = (caps[impl].get("results") or {}).get(cid)
            if res is None:
                continue
            vdir = f"{impl}-{ver[impl]}"
            entry = slot(vdir, fam, captured_with={impl: ver[impl]})
            entry[key] = _peer_cell(
                res,
                expected_chunk_count=len(chunks),
                require_assembled=impl in {"vllm_python", "vllm_rust"},
            )

    # The scratch peer feeds are ignored build products and can predate a restored
    # case. Preserve the exact checked-in observation when its scenario and request
    # still match; a changed request deliberately falls through to package validation.
    store = unified_history.load_store(CONF / "fixtures-unified-v2")
    for (fam, scenario), (key, request) in active_cases.items():
        for impl in ("vllm_python", "vllm_rust", "sglang_python"):
            capture_id = f"{impl}-{ver[impl]}"
            existing = docs.get((capture_id, fam), {}).get("cases", {})
            if key in existing:
                continue
            record = _history_peer_cell(
                store, impl, capture_id, fam, scenario, request
            )
            if record is not None:
                slot(capture_id, fam, captured_with={impl: ver[impl]})[key] = record

    # Rebuild generated views from canonical captures.
    _clear_generated_dirs()

    n = 0
    for (dirname, family), doc in docs.items():
        for key in list(doc["cases"]):
            one = dict(doc)
            one["cases"] = {key: doc["cases"][key]}
            _dump(one, BUILD / dirname / family / f"{key}.yaml")
            n += 1
    print(f"wrote {n} case files across {len({d for d, _ in docs})} version dirs")


if __name__ == "__main__":
    main()
