# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ast
import copy
import json
from decimal import Decimal
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

import pytest
from conformance.utils.tests.schema_oracle import matches_schema

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import gen_unified_golden as G
from impls import VLLM_TOKENIZER_MARKERS, vllm_tokenizer_markers
from vllm_capture_tokenizer import capture_tokenizer
from unified_tools import openai_tools, unified_tools
from schema_cases import XML_COMPATIBILITY_CASES, schema_tools


def _assert_value(value, schema):
    assert matches_schema(value, schema), (value, schema)


@pytest.mark.parametrize("kind, valid, invalid", [
    ("integer", [0, -2, 3, 2.0], [True, False, 1.5, "2", [], {}]),
    ("number", [0, -2, 1.5], [True, False, "2", [], {}]),
    ("string", ["", "text"], [0, 1.5, True, [], {}]),
    ("boolean", [True, False], [0, 1, "true", [], {}]),
    ("object", [{}, {"x": 2}], [0, "", True, []]),
    ("array", [[], [2, None]], [0, "", True, {}]),
])
@pytest.mark.parametrize("nullable", [False, True])
def test_schema_guard_valid_and_invalid_values(kind, valid, invalid, nullable):
    schema = {"type": [kind, "null"] if nullable else kind}
    if kind == "object":
        schema["properties"] = {"x": {"type": "integer"}}
    elif kind == "array":
        schema["items"] = {"type": ["integer", "null"]}
    for value in valid + ([None] if nullable else []):
        _assert_value(value, schema)
    for value in invalid + ([] if nullable else [None]):
        with pytest.raises(AssertionError):
            _assert_value(value, schema)


def test_schema_guard_null_type():
    _assert_value(None, {"type": "null"})
    for value in (False, 0, "", [], {}):
        with pytest.raises(AssertionError):
            _assert_value(value, {"type": "null"})


@pytest.mark.parametrize("value, schema", [
    ({"x": True}, {"type": ["null", "object"], "properties": {"x": {"type": "integer"}}}),
    ([1.5], {"type": ["null", "array"], "items": {"type": "integer"}}),
    (None, {"type": ["null", "unsupported"]}),
    (-1, {"type": ["null", "integer"], "minimum": 0}),
])
def test_schema_guard_rejects_nested_values_and_unsupported_constraints(value, schema):
    with pytest.raises(AssertionError):
        _assert_value(value, schema)


def test_schema_guard_numeric_bounds_constrain_numbers_only():
    _assert_value(None, {"type": ["null", "integer"], "minimum": 0})


@pytest.mark.parametrize("schema, valid, invalid", [
    ({"anyOf": [{"type": "string"}, {"type": "null"}]}, ["text", None], [1, False, []]),
    ({"oneOf": [{"type": "integer"}, {"type": "null"}]}, [2, 2.0, None], [1.5, True, "2"]),
    ({"oneOf": [{"type": "number"}, {"type": "integer"}]}, [1.5], [2, 2.0, None]),
    ({"const": None}, [None], ["null", 0, False]),
    ({"enum": [None, "text"]}, [None, "text"], ["other", 0, False]),
    ({"type": "integer", "nullable": True}, [2, None], [1.5, True, "2"]),
    ({"type": "string", "nullable": False}, ["text"], [None, 2]),
    ({"type": ["string", "null"], "minLength": 2}, ["ok", None], ["", "x", 2]),
])
def test_schema_guard_corpus_keywords(schema, valid, invalid):
    # Exercise the same nested argument path as authored tool calls.
    tool_schema = {"type": "object", "properties": {"value": schema}}
    for value in valid:
        _assert_value({"value": value}, tool_schema)
    for value in invalid:
        with pytest.raises(AssertionError):
            _assert_value({"value": value}, tool_schema)


def _assert_golden_schemas(cases, tools):
    for case_id, case in cases.items():
        scenario = case_id.removeprefix("UNIFIED.").rsplit(".", 1)[0]
        custom_probe = next((probe for probe in XML_COMPATIBILITY_CASES
                             if probe["schema"]["type"] == "custom" and probe["name"] == scenario), None)
        if custom_probe is not None:
            # These exact native compatibility requests deliberately use an invalid
            # JSON Schema type. Preserve the strict schema oracle for every other case.
            assert case_id.rsplit(".", 1)[1] in {"minimax_m2", "nemotron_nano", "nemotron_v3", "qwen3", "qwen3_coder"}
            assert case["tools"] == schema_tools(custom_probe)
            assert case["golden"] == [{"kind": "tool_call", "name": "schema_probe",
                                       "arguments": {"value": {"a": 1}}}]
            continue
        offered_tools = case.get("tools", tools)
        schemas = {tool["name"]: tool["parameters"] for tool in offered_tools}
        assert len(schemas) == len(offered_tools)
        for event in case["golden"]:
            if event["kind"] == "tool_call":
                if not offered_tools:
                    # Native lexical probes deliberately exercise unoffered calls.
                    assert case_id.rsplit(".", 1)[1] in {"gpt_oss", "harmony", "harmony_text"} or (
                        scenario in {
                            "gpt_oss_multiple_unknown_and_empty_tools",
                            "gpt_oss_control_marker_inside_argument_string",
                            "gpt_oss_invalid_tool_body_then_empty_call",
                            "gpt_oss_invalid_tool_body_then_valid_call",
                            "gpt_oss_truncated_tool_resynchronizes_at_next_message",
                            "gpt_oss_interrupted_reasoning_then_response",
                        }
                        and case["init"]["tool_output_mode"] == "Native"
                    )
                    continue
                if case_id in {
                    "UNIFIED.kimi_native_trailing_syntax_whitespace.kimi_k2",
                    "UNIFIED.kimi_native_incompatible_string_recovery.kimi_k2",
                }:
                    # Malformed recovery is a completed raw call, projected to {}
                    # by assembly; it does not satisfy a successful call's schema.
                    assert event == {"kind": "tool_call", "name": "write_file", "arguments": {}}
                    continue
                if case_id.startswith("UNIFIED.malformed_json_then_two_valid_calls.") and event["name"] == "bad":
                    family = G.unified_grammar_family(case_id.rsplit(".", 1)[1])
                    assert family in {"kimi_k2", "mistral_4", "qwen3", "glm47", "deepseek_v4", "muse_glimmer", "muse_spark", "gpt_oss", "beam", "minimax_m3", "hermes", "deepseek_v3_2", "minimax_m2", "nemotron_nano", "qwen3_coder", "ergo", "solar_open2"}
                    assert event["arguments"] == ({} if family in {"kimi_k2", "mistral_4"} else {"value": '{"x":"unfinished'})
                    continue
                if case_id.startswith("UNIFIED.mistral_name_before_marker.") and event["name"] == "":
                    # The malformed generation surfaces as a nameless call no schema offers.
                    continue
                if case_id.startswith(("UNIFIED.solar_open2_unknown_tool_untyped_values.",
                                       "UNIFIED.solar_open2_unknown_tool_null_value.",
                                       "UNIFIED.intellect4_unknown_tool_values_decoded.")):
                    # The request deliberately does not offer the called tool.
                    assert event["name"] == "lookup_stock"
                    continue
                if case_id.startswith("UNIFIED.mistral_non_object_arguments."):
                    # Non-object arguments pass through; no object schema can accept them.
                    continue
                arguments = event["arguments"]
                if isinstance(arguments, str):
                    arguments = json.loads(arguments, parse_float=Decimal)
                _assert_value(arguments, schemas[event["name"]])


@pytest.mark.parametrize("mutation", ["malformed_arguments", "successor_schema"])
@pytest.mark.parametrize("family", ["hermes", "ergo"])
def test_malformed_recovery_exclusion_preserves_exact_calls(mutation, family):
    case_id = f"UNIFIED.malformed_json_then_two_valid_calls.{family}"
    case = copy.deepcopy(G.build_cases(family)[case_id])
    _assert_golden_schemas({case_id: case}, unified_tools())
    if mutation == "malformed_arguments":
        case["golden"][0]["arguments"]["value"] = "changed"
    else:
        case["golden"][1]["arguments"]["value"] = 42
    with pytest.raises(AssertionError):
        _assert_golden_schemas({case_id: case}, unified_tools())


@pytest.mark.parametrize("family", ["qwen3", "gpt_oss"])
def test_schema_free_text_does_not_imply_a_schema_free_tool_call(family):
    case = {"tools": [], "golden": [
        {"kind": "reasoning", "text": "analysis"},
        {"kind": "text", "text": "response"},
    ]}
    cases = {f"UNIFIED.no_tools.{family}": case}
    _assert_golden_schemas(cases, unified_tools())
    case["golden"].append({"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}})
    if family == "gpt_oss":
        _assert_golden_schemas(cases, unified_tools())
    else:
        with pytest.raises(AssertionError):
            _assert_golden_schemas(cases, unified_tools())


def test_schema_free_lexical_exception_requires_its_scenario_and_native_mode():
    case_id = "UNIFIED.gpt_oss_multiple_unknown_and_empty_tools.qwen3"
    case = copy.deepcopy(G.build_cases("qwen3")[case_id])
    _assert_golden_schemas({case_id: case}, unified_tools())
    with pytest.raises(AssertionError):
        _assert_golden_schemas({"UNIFIED.tool_only.qwen3": case}, unified_tools())
    case["init"]["tool_output_mode"] = "GuidedJson"
    with pytest.raises(AssertionError):
        _assert_golden_schemas({case_id: case}, unified_tools())


@pytest.mark.parametrize("mutation", ["arguments", "schema", "family"])
def test_custom_compatibility_exclusion_rejects_changed_contracts(mutation):
    case_id = "UNIFIED.xml_custom_type_single_quoted_object.qwen3"
    case = copy.deepcopy(G.build_cases("qwen3")[case_id])
    _assert_golden_schemas({case_id: case}, unified_tools())
    with pytest.raises(AssertionError):
        _assert_value(case["golden"][0]["arguments"], case["tools"][0]["parameters"])
    if mutation == "arguments":
        case["golden"][0]["arguments"]["value"] = "{'a':1}"
    elif mutation == "schema":
        case["tools"][0]["parameters"]["properties"]["value"] = {"type": "object"}
    else:
        case_id = case_id.removesuffix("qwen3") + "glm47"
    with pytest.raises(AssertionError):
        _assert_golden_schemas({case_id: case}, unified_tools())


@pytest.mark.parametrize("family", G.FAMILIES)
def test_all_authored_successful_calls_match_offered_schemas(family):
    _assert_golden_schemas(G.build_cases(family), unified_tools())


# `sum_values` is offered only by the guided cases.
@pytest.mark.parametrize("family", sorted(f for f in G.UNIFIED_FAMILIES if G._MANIFEST[f].get("guided_tool_output", True)))
def test_schema_guard_rejects_old_array_as_string_declaration(family):
    tools = unified_tools()
    next(tool for tool in tools if tool["name"] == "sum_values")["parameters"]["properties"]["values"] = {"type": "string"}
    cases = G.build_cases(family)
    for case in cases.values():
        if not case.get("tools") and any(
            event["kind"] == "tool_call" and event["name"] == "sum_values"
            for event in case["golden"]
        ):
            case["tools"] = copy.deepcopy(tools)
        for tool in case.get("tools", []):
            if tool["name"] == "sum_values":
                tool["parameters"]["properties"]["values"] = {"type": "string"}
    with pytest.raises(AssertionError):
        _assert_golden_schemas(cases, tools)


def test_schema_guard_rejects_old_numeric_string_successor():
    cases = copy.deepcopy(G.build_cases("kimi_k3"))
    cases["UNIFIED.kimi_k3_malformed_call_then_valid.kimi_k3"]["golden"][0]["arguments"]["y"] = 2
    with pytest.raises(AssertionError):
        _assert_golden_schemas(cases, unified_tools())


def test_string_arguments_and_open_additional_properties_are_preserved():
    schemas = {tool["name"]: tool["parameters"] for tool in unified_tools()}
    assert set(schemas) == {"get_weather", "f", "g", "run", "log", "sum_values", "functions."}
    for name, key in (("get_weather", "city"), ("f", "x"), ("g", "y"), ("run", "cmd"), ("log", "note")):
        assert schemas[name] == {"type": "object", "properties": {key: {"type": "string"}}}
    assert schemas["sum_values"]["properties"]["values"] == {"type": "array", "items": {"type": "number"}}
    assert schemas["functions."] == {"type": "object", "properties": {}}
    _assert_value({"cmd": "echo ok", "count": 2, "force": True}, schemas["run"])
    _assert_value({}, schemas["get_weather"])


def test_schema_oracle_enforces_required_properties():
    schema = {
        "type": "object",
        "properties": {"count": {"type": "integer"}},
        "required": ["count"],
    }
    _assert_value({"count": 42}, schema)
    with pytest.raises(AssertionError):
        _assert_value({}, schema)


@pytest.mark.parametrize("script", ["capture_vllm_unified.py", "capture_sglang_unified.py"])
def test_peer_request_schema_projection_matches_shared_definition(script):
    tree = ast.parse((SRC / script).read_text())
    assignments = [node for node in tree.body if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id in {"TOOLS", "TOOL_SCHEMAS"} for target in node.targets)]
    namespace = {
        "unified_tools": unified_tools,
        "openai_tools": openai_tools,
        "Tool": SimpleNamespace,
        "Function": SimpleNamespace,
    }
    exec(compile(ast.Module(body=assignments, type_ignores=[]), script, "exec"), namespace)
    if script == "capture_sglang_unified.py":
        assert namespace["TOOL_SCHEMAS"] == unified_tools()
        return
    projected = namespace["TOOLS"]
    actual = [tool["function"] for tool in projected]
    assert all(tool["type"] == "function" for tool in projected)
    assert actual == unified_tools()


def test_rust_harnesses_consume_the_shared_and_case_schema_owners():
    tests = SRC.parents[1] / "tests"
    common = (tests / "common/mod.rs").read_text()
    assert 'include_str!("../../utils/src/unified_tools.json")' in common
    assert 'serde_json::from_value(unified_tool_schemas())' in common
    assert "schemas.cloned().unwrap_or_else(unified_tool_schemas)" in common
    for name in ("unified_render.rs", "unified_parity.rs", "capture_cross_version.rs"):
        source = (tests / name).read_text()
        assert "unified_tools as tools" in source or "unified_tools_for_schemas" in source
        assert "fn tools()" not in source
    render = (tests / "unified_render.rs").read_text()
    parity = (tests / "unified_parity.rs").read_text()
    cross_version = (tests / "capture_cross_version.rs").read_text()
    assert "unified_tools_for_schemas(case.tools.as_ref())" in render
    assert "unified_tools_for_schemas(case.tools.as_ref())" in parity
    assert "unified_tool_schemas_for_case(case.tools.as_ref())" in render
    assert "unified_tool_schemas_for_case(tool_schema_json.as_ref())" in cross_version
    peer = (SRC / "capture_vllm_rust_unified.py").read_text()
    assert "tools: Vec<Tool>" in peer
    assert "make_parser(&case.family, &case.tools)" in peer
    assert "supports_tools=True" in peer
    assert "schema_bytes = SCHEMA_PATH.read_bytes()" in peer


@pytest.mark.parametrize("tools", [[], None, unified_tools()])
def test_vllm_native_request_without_tools_disables_tool_choice(tools):
    tree = ast.parse((SRC / "capture_vllm_unified.py").read_text())
    request = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_request")
    namespace = {"openai_tools": openai_tools, "ChatCompletionRequest": SimpleNamespace}
    exec(compile(ast.Module(body=[request], type_ignores=[]), "capture_vllm_unified.py", "exec"), namespace)
    actual = namespace["_request"]({"tools": tools})
    projected = openai_tools(tools)
    assert actual.tools == (projected or None)
    assert actual.tool_choice == ("auto" if projected else "none")


@pytest.mark.parametrize("family", sorted(VLLM_TOKENIZER_MARKERS))
@pytest.mark.parametrize("state", [None, "Reasoning", "Response"])
def test_vllm_request_preserves_family_reasoning_initialization(family, state):
    # Existing corpus states need adapter kwargs that initialize the published parser.
    tree = ast.parse((SRC / "capture_vllm_unified.py").read_text())
    request = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_request")
    namespace = {"openai_tools": openai_tools, "ChatCompletionRequest": SimpleNamespace}
    exec(compile(ast.Module(body=[request], type_ignores=[]), "capture_vllm_unified.py", "exec"), namespace)
    actual = namespace["_request"]({"family": family, "init": {"starting_state": state}, "tools": []})
    expected = {"thinking": state != "Response", "enable_thinking": state != "Response"}
    if family == "minimax_m3":
        expected["thinking_mode"] = "enabled" if state == "Reasoning" else "adaptive"
    assert actual.chat_template_kwargs == expected


@pytest.mark.parametrize("family, marker", [
    ("minimax_m3", "<mm:think>"), ("qwen3", "<think>"),
    ("kimi_k3", "<|open|>think<|sep|>"), ("gemma4", "<|channel>"),
    ("beam", None),
])
def test_vllm_prefilled_reasoning_uses_family_marker(family, marker):
    # Existing corpus rows exercise this state; this pins the adapter's prompt-token projection.
    tree = ast.parse((SRC / "capture_vllm_unified.py").read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name == "_prompt_token_ids"]
    namespace = {"vllm_tokenizer_markers": vllm_tokenizer_markers, "capture_tokenizer": capture_tokenizer}
    exec(compile(ast.Module(body=functions, type_ignores=[]), "capture_vllm_unified.py", "exec"), namespace)
    tokenizer = capture_tokenizer(family)
    if family == "beam":
        fields = tokenizer.response_template["fields"]
        marker = "<|start|>assistant" + fields["thinking"]["open"]
    tokens = namespace["_prompt_token_ids"]({"init": {"starting_state": "Reasoning"}}, family)
    assert tokens == tokenizer.encode(marker, add_special_tokens=False)
    assert tokens
    for state in (None, "Response"):
        expected = None
        if family == "beam":
            prefix = "<|start|>assistant" + (fields["content"]["open"] if state == "Response" else "")
            expected = tokenizer.encode(prefix)
        assert namespace["_prompt_token_ids"]({"init": {"starting_state": state}}, family) == expected


def test_vllm_request_rejection_is_recorded_without_aborting_later_cases():
    tree = ast.parse((SRC / "capture_vllm_unified.py").read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in {"_request", "_capture_cases"}]

    def validate_request(**kwargs):
        assert kwargs["tools"] is None
        assert kwargs["tool_choice"] == "required"
        raise ValueError("tool_choice requires tools")

    namespace = {"openai_tools": openai_tools, "ChatCompletionRequest": validate_request,
                 "FAMILY_PARSERS": {"qwen3": ("qwen3", "qwen3")},
                 "_PARSER_FACTORY": lambda **kwargs: SimpleNamespace(parse=True),
                 "parser_error_detail": lambda error: str(error), "traceback": traceback}
    exec(compile(ast.Module(body=functions, type_ignores=[]), "capture_vllm_unified.py", "exec"), namespace)
    cases = [{"id": str(index), "family": "qwen3", "tools": [], "init": {"tool_output_mode": "GuidedJson"}}
             for index in range(2)]
    results = namespace["_capture_cases"](cases)
    assert set(results) == {"0", "1"}
    for result in results.values():
        assert result["error"] == "tool_choice requires tools"
        assert result["partial_chunks"] == []
        assert result["capture_observation"]["error"]["code"] == "vllm_parser_error"


def test_recovery_successor_respects_string_schema():
    case = G.build_cases("kimi_k3")["UNIFIED.kimi_k3_malformed_call_then_valid.kimi_k3"]
    assert case["golden"] == [{"kind": "tool_call", "name": "g", "arguments": {"y": "2"}}]
    assert G.k3_argument("y", "string", "2") in case["input"]
    assert G.k3_open("call", [("tool", "bad"), ("index", "1")]) + "not-an-argument" in case["input"]


def test_required_schema_rejects_missing_value():
    schema = {"type": "object", "properties": {"value": {"type": "string"}}, "required": ["value"]}
    assert matches_schema({"value": "é"}, schema)
    assert not matches_schema({}, schema)
    assert not matches_schema({"value": None}, schema)
