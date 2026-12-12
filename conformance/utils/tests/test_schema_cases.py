# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent schema and applicability checks for the shared regression matrix."""

import json
import sys
from decimal import Decimal
from pathlib import Path

import pytest

from conformance.utils.tests.schema_oracle import matches_schema

SRC = Path(__file__).resolve().parents[1] / "src"
# Cases that pin v2-only typing; the v1 parsers do not share them.
V2_CASES_PATH = Path(__file__).resolve().parents[3] / "parsers/v2/tests/glm47/glm47_v2_schema_cases.json"
V2_CASES = json.loads(V2_CASES_PATH.read_text())
sys.path.insert(0, str(SRC))

import gen_unified_golden as unified
import unified_taxonomy
from unified_taxonomy import numbered_id
from schema_cases import CONFORMANCE_CASES, SCHEMA_CASES, SCHEMA_GROUPS, XML_COMPATIBILITY_CASES, XML_COMPATIBILITY_FAMILIES, native_call_wire, schema_case_label, schema_tools

pytestmark = []


def test_ergo_schema_wire_is_admitted_json_with_separate_control_identity():
    arguments = {"city": "Paris", "literal": "<ctrl3>"}
    wire = native_call_wire("ergo", "schema_probe", arguments, {}, unified.r_tool_arguments)
    assert json.loads(wire) == {"name": "schema_probe", "arguments": arguments}
    assert unified.r_tool_arguments("ergo", "schema_probe", arguments, 0) == wire
    # Framing is supplied by the typed chunks, never synthesized from wire text.
    schema_case = next(case for key, case in unified.build_cases("ergo").items()
                       if key.startswith("UNIFIED.schema_"))
    ids = schema_case["input_chunks"][0]["token_ids"]
    assert ids[0] == 10 and 11 in ids


@pytest.mark.parametrize("with_text", [False, True])
def test_ergo_tool_framing_inside_reasoning_stays_in_its_native_channel(with_text):
    suffix = "_with_text" if with_text else ""
    case = unified.build_cases("ergo")[f"UNIFIED.tool_in_reason{suffix}.ergo"]
    events = case["golden"]
    if with_text:
        assert events[0] == {"kind": "text", "text": "before"}
        assert events[-1] == {"kind": "text", "text": "after"}
        events = events[1:-1]
    assert len(events) == 1 and events[0]["kind"] == "reasoning"
    assert json.loads(events[0]["text"]) == {
        "name": "get_weather", "arguments": {"city": "Paris"}
    }
    # Actual framing IDs occur inside reasoning; a printable marker lookalike
    # would test literal text instead of the native channel rule.
    ids = case["input_chunks"][0]["token_ids"]
    assert ids.index(8) < ids.index(10) < ids.index(11) < ids.index(9)


@pytest.mark.parametrize("quotes", ["single", "double"])
def test_custom_quote_display_is_family_specific_and_preserves_aliases(quotes):
    custom = f"xml_custom_type_{quotes}_quoted_object"
    string = f"xml_string_type_{quotes}_quoted_object"
    assert unified_taxonomy.display_tax(custom)[0] == "qwen3"
    assert unified_taxonomy.display_section(custom)[0] == "unified_gqwen3"
    assert unified_taxonomy.numbered_id(custom) == f"UNIFIED.7-tool-argument-declared-types-{custom}"
    for family in ("qwen3", "nemotron_v3", "nemotron_shortcut"):
        assert unified_taxonomy.scenario_for_label(f"UNIFIED.7-{custom}", family=family) == custom
    assert unified_taxonomy.numbered_id(string) == f"UNIFIED.7-tool-argument-declared-types-{string}"
    assert unified_taxonomy.display_tax(string)[0] == 7
    assert unified.scenario_families(custom) == {"minimax_m2", "nemotron_nano", "nemotron_shortcut", "nemotron_v3", "qwen3", "qwen3_coder"}
    assert unified.scenario_families(string) == set(unified._MANIFEST)


@pytest.mark.parametrize("scenario", ["arg_json_null_ref", "arg_string_null_ref"])
def test_reference_null_controls_cover_every_schema_aware_request(scenario):
    assert unified.scenario_families(scenario) == set(unified._MANIFEST) - {"gpt_oss"}



def _json_first(case: dict) -> object:
    """The JSON-first reading of a case's native text, derived by the validator."""
    parameters = {"type": "object", "properties": {"value": case["schema"]}}
    if case.get("defs"):
        parameters["$defs"] = case["defs"]
    try:
        decoded = json.loads(case["raw"].strip(), parse_float=Decimal)
    except json.JSONDecodeError:
        return case["value"]
    # Parsers count an integral float spelling such as 1.0 as a number, which
    # this validator would also accept as an integer, so only these spellings count.
    typed = isinstance(decoded, (bool, int, list, dict)) or (
        isinstance(decoded, Decimal) and decoded != decoded.to_integral_value()
    )
    if typed and matches_schema({"value": decoded}, parameters):
        return float(decoded) if isinstance(decoded, Decimal) else decoded
    return case["value"]


@pytest.mark.parametrize("case", SCHEMA_CASES, ids=lambda case: case["name"])
def test_text_and_v1_values_record_only_real_differences(case):
    for key in ("text_value", "v1_value"):
        if key in case:
            assert case[key] != case["value"] or type(case[key]) is not type(case["value"]), key
    # Rust-only controls such as unresolved references are outside the validator.
    if case.get("conformance", True):
        assert case.get("text_value", case["value"]) == _json_first(case)


def _independent_value(case: dict) -> object:
    """The value the JSON-first policy gives a case's native text, derived only
    from the schema: the JSON reading when the schema admits it, else the text."""
    parameters = {"type": "object", "properties": {"value": case["schema"]}}
    if case.get("defs"):
        parameters["$defs"] = case["defs"]
    raw = case["raw"]
    expected = _json_first({**case, "value": raw})
    assert matches_schema({"value": expected}, parameters), case["name"]
    return expected


@pytest.mark.parametrize("case", V2_CASES, ids=lambda case: case["name"])
def test_v2_cases_follow_the_json_first_policy(case):
    assert case.get("conformance", True), case["name"]
    expected = _independent_value(case)
    assert type(case["value"]) is type(expected) and case["value"] == expected


def test_v2_case_check_rejects_a_wrong_reading():
    case = next(case for case in V2_CASES if case["name"] == "overlapping_oneOf_union")
    # The integer reading matches both oneOf branches, so only the text is valid.
    assert _independent_value(case) == "42"
    assert _independent_value({**case, "value": 42}) != 42
