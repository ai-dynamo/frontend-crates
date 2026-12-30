# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Render the unified golden corpus for ALL families from ONE scenario spec.

The GOLDEN event list is the authored oracle (best-effort error recovery, see
UNIFIED_CASES.md). Scenario meaning is shared; family-specific marker values and
recovery or argument-ownership rules have explicit per-family oracles. Native inputs use
each family's grammar, while request modes and payloads keep the same contract.

The family registry supplies the golden-spec paths under the gitignored
conformance/unified/golden_spec/ tree. Explicit scenario scopes and the redundant
DeepSeek V4.1 prefill rows determine applicability. This spec is the harness INPUT (unified_render.rs reads it to
compute the live Dynamo column; unified_schema_roundtrip.rs validates it); it is
NOT committed. The committed canonical family YAML is DERIVED from it via
render -> explode -> package, exactly like every other conformance fixture shard.

Run:  python3 conformance/utils/src/gen_unified_golden.py
"""
import argparse
from collections.abc import Iterator
from functools import cache
import json
from copy import deepcopy
from functools import lru_cache
import os
import re
from pathlib import Path

import normalized_yaml
import yaml

import markers
from impls import unified_grammar_family
from schema_cases import (
    CONFORMANCE_CASES, XML_COMPATIBILITY_CASES, schema_arguments, schema_description, schema_tools,
    unified_schema_cases,
)
from unified_taxonomy import GPT_OSS_PR424_REQUEST_VARIANTS, RETIRED_SCENARIOS, numbered_id
from numeric_cases import (
    NUMERIC_DESCRIPTIONS,
    NUMERIC_VARIANTS,
    OVERFLOW_SIBLING_VARIANTS,
    SCHEMA_DIRECTED_FAMILIES,
    NumericLiteral,
    json_with_numeric_literals,
    applicable,
    arguments_json,
    numeric_description,
    unified_numeric_expected,
    numeric_schema,
)
from impls import VLLM_UNIFIED_PIPELINES
from schema_cases import native_call_wire
from null_cases import MIXED_CASE_FAMILIES, NULL_VARIANTS, MIXED_LABELS_SCHEMA, MIXED_LABELS_ARGS, null_description
from unified_taxonomy import V1_SPLIT_SCENARIOS
from unified_tools import unified_tools

# Families and their golden-spec filenames come from the ONE declaration in
# parser_families.yaml (`unified:`), so adding a family to this generator is adding a
# row there rather than editing three lists that had to agree.
_REGISTRY = yaml.safe_load(markers.parser_families_path().read_text())
_MANIFEST = _REGISTRY["unified"]
# Printable-wire builders cannot encode token-native CONTROL identity.
_TEXT_MANIFEST = {f: row for f, row in _MANIFEST.items()
                  if row.get("input_mode") != "admitted_pieces"}
NATIVE_SCENARIO_PARENTS = {
    "qwen25": "hermes",
    "qwen3_coder": "qwen3",
    "nemotron_nano": "qwen3",
    "deepseek_v3_2": "deepseek_v4",
    "harmony": "gpt_oss",
    "harmony_text": "gpt_oss",
    "minimax_m2": "qwen3",
}
FAMILIES = sorted(f for f, row in _MANIFEST.items() if row.get("scenario_profile") != "native")
TEMPLATE_FAMILIES = sorted(
    f for f, row in _MANIFEST.items()
    if not row.get("grammar") and (f in FAMILIES or row.get("shared_scenarios"))
)
NATIVE_INPUT_FAMILIES = sorted(set(FAMILIES) | set(TEMPLATE_FAMILIES))
SHARED_FAMILIES = [f for f in FAMILIES if f != "deepseek_v41"]
FAM_FILE = {f: r["golden_spec"] for f, r in _MANIFEST.items()}
UNIFIED_FAMILIES = {f for f, r in _MANIFEST.items() if r.get("native")}
DOTTED_NAME_SCENARIOS = frozenset({
    "dotted_name_minimal",
    "dotted_name_mixed_punctuation",
    "dotted_name_multiple_segments",
    "dotted_name_shared_prefix",
})
DOTTED_NAME_FAMILIES = frozenset(_MANIFEST) - {"pythonic"}
# The Pythonic public call grammar requires a simple identifier, not attributes.
DOTTED_NAME_EXCLUSIONS = {("pythonic", name) for name in DOTTED_NAME_SCENARIOS}
JSON_BODY_FAMILIES = frozenset({
    "deepseek_v3", "deepseek_v3_1", "deepseek_v3_2", "deepseek_v4", "deepseek_v41",
    "gpt_oss", "harmony", "harmony_text", "hermes", "inkling", "jamba",
    "kimi_k2", "kimi_k3", "llama3_json", "mistral", "mistral_4",
    "nemotron_deci", "phi4", "qwen25",
})
_REGISTRY_UNIFIED_FAMILIES = {row.get("registry", family) for family, row in _MANIFEST.items()}
MUSE_FAMILIES = {"muse_glimmer", "muse_spark"}
# Use the parser registry for split comparisons against Unified requests. Muse
# families were introduced in v2 and have no v1 split implementation.
V1_SPLIT_FAMILIES = frozenset(
    set(yaml.safe_load(markers.parser_families_path().read_text())["families"])
    - MUSE_FAMILIES
) | {"gpt_oss"}
# Families in the shared scenario profile whose parser accepts guided output.
# The family-native profile declares its guided scenarios separately.
# Every family with a native unified parser does today. The gate is kept rather than
# deleted because "can this family honour a guided request mode" is a real per-family
# fact a new family can answer no to; what it must NOT be read as is "does this family
# have a reasoning marker pair", which is how muse_glimmer sat opted out while having a
# perfectly good reasoning channel routed by recipient. Prefilled channels are a
# separate axis and are supported everywhere, so they are not gated.
GUIDED_FAMILIES = {f for f in NATIVE_INPUT_FAMILIES if _MANIFEST[f].get("guided_tool_output", _MANIFEST[f].get("native", False))}

GRAMMAR_NOTE = {
    "hermes": "JSON call objects `{name, arguments}` inside `<tool_call>...</tool_call>`; optional `<think>` reasoning. Spec: https://huggingface.co/NousResearch/Hermes-3-Llama-3.1-8B/blob/main/tokenizer_config.json (tool_use template).",
    "beam": "Beam channel grammar (NOT Harmony): reasoning `<|start|>assistant<|channel|>analysis<|message|>...<|end|>`, visible `<|start|>assistant<|channel|>final<|message|>...<|return|>`, tool `<|start|>assistant to=NAME<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name=\"KEY\">\\nVALUE\\n</rfl:parameter><|call|>` (a call dispatches only once `<|call|>`/`<|end|>` arrives; analysis closes only on `<|end|>`; one LF is stripped at each value edge).",
    "minimax_m3": "reasoning `<mm:think>...</mm:think>`; namespace `]<]minimax[>[` before tool_call, invoke, and recursively named parameter tags.",
    "deepseek_v41": "prompt-prefilled reasoning ends at `</think>`; `<｜DSML｜ calls>` contains V4.1 invoke and parameter tags and ends the turn.",
    "deepseek_v4": "reasoning `<think>...</think>`, tool `<｜DSML｜tool_calls><｜DSML｜invoke name=\"NAME\"><｜DSML｜parameter name=\"KEY\" string=\"true\">VALUE</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>`.",
    "gemma4": "reasoning `<|channel>thought\\n...<channel|>`, tool `<|tool_call>call:NAME{key:<|\"|>value<|\"|>}<tool_call|>` (string values wrapped in `<|\"|>`; an embedded `<tool_call|>` inside a `<|\"|>` string is data, not the end marker).",
    "glm47": "reasoning `<think>...</think>`, tool `<tool_call>NAME<arg_key>KEY</arg_key><arg_value>VALUE</arg_value></tool_call>`.",
    "qwen3": "reasoning `<think>...</think>`, tool `<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>`.",
    "kimi_k2": "reasoning `<think>...</think>`, tool section `<|tool_calls_section_begin|><|tool_call_begin|>functions.NAME:IDX<|tool_call_argument_begin|>{...}<|tool_call_end|><|tool_calls_section_end|>`.",
    "kimi_k3": "reasoning `<|open|>think<|sep|>...<|close|>think<|sep|>`, tool `<|open|>tools<|sep|><|open|>call tool=\"NAME\" index=\"IDX\"<|sep|><|open|>argument key=\"KEY\" type=\"string\"<|sep|>VALUE<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|>`.",
    "mistral_4": "reasoning `[THINK]...[/THINK]`, tool `[TOOL_CALLS]NAME[ARGS]{json}` repeated per call with no end marker (v11+; `[TOOL_CALLS]NAME{json}` is also accepted). Text or reasoning after a call's JSON is that call's leftover and is dropped.",
    "muse_glimmer": "recipient-routed messages `<|start|>assistant to=RCPT<|message|>...<|eom|>`: `self` is reasoning, `user` is visible content, any other recipient opens a tool channel whose body is ATEM XML `<atem:function_calls><atem:invoke name=\"NAME\"><atem:parameter name=\"KEY\">VALUE</atem:parameter></atem:invoke></atem:function_calls>`. `<|eom|>` closes a message with more to follow, `<|eot|>` ends the turn. Spec: https://huggingface.co/meta-models/Muse-Glimmer-30B.",
    "gpt_oss": "GPT-OSS 20B and 120B templates allow `analysis`, `commentary`, and `final` channels. Reasoning uses `analysis`; visible output uses `final`; tool calls use `assistant to=functions.NAME<|channel|>commentary json<|message|>...<|call|>`. Specs: https://huggingface.co/openai/gpt-oss-20b/blob/main/chat_template.jinja and https://huggingface.co/openai/gpt-oss-120b/blob/main/chat_template.jinja.",
    "solar_open2": "reasoning `<|think:start|>...<|think:end|>` (the medium/high-effort prompt ends with `<|think:start|>`, so output starts inside reasoning), tool `<|tool_call:start|>NAME\\n<|tool_arg:start|>KEY<|tool_arg:value|>VALUE<|tool_arg:end|>\\n...<|tool_call:end|>`, one envelope per call, parallel calls separated by `\\n`. Values are literal text typed by the tool schema. Markers are ordinary tokens. Spec: https://huggingface.co/nota-ai/Solar-Open2-250B-Nota-NVFP4/blob/3cc673335f4c2f41181e05a98fc2b8324d586a64/chat_template.jinja; supplier vLLM UpstageAI/vllm@00907fc9 `vllm/tool_parsers/solar_open2_tool_parser.py` and `vllm/reasoning/solar_open2_reasoning_parser.py`.",
    "muse_spark": "Muse Glimmer's recipient-routed ATEM grammar plus the reserved `commentary` recipient, which is user-visible intermediate text rather than a tool channel. `self` is reasoning and `user` is final visible content.",
}


# --- grammar renderers: one semantic segment -> that family's raw text --------

def _harmony_channel(fam, channel, text, end):
    # Native GPT-OSS requests include the assistant header; retained Harmony
    # aliases begin at the prompt-prefilled channel boundary.
    prefix = "<|start|>assistant" if fam == "gpt_oss" else ""
    return f"{prefix}<|channel|>{channel}<|message|>{text}{end}"


def r_reason(fam, text):
    grammar = _MANIFEST.get(fam, {}).get("reasoning_grammar")
    if grammar == "none":
        raise ValueError(f"{fam} has no reasoning grammar")
    if grammar == "inkling":
        return f"<|message_model|><|content_thinking|>{text}<|end_message|>"
    if grammar == "mistral":
        return f"[THINK]{text}[/THINK]"
    if grammar == "minimax_m3":
        return f"<mm:think>{text}</mm:think>"
    if grammar == "harmony" or fam == "gpt_oss":
        return _harmony_channel(fam, "analysis", text, "<|end|>")
    if fam == "beam":
        return f"<|start|>assistant<|channel|>analysis<|message|>{text}<|end|>"
    if fam == "kimi_k3":
        return k3_channel("think", text)
    if fam == "gemma4":
        return f"<|channel>thought\n{text}<channel|>"
    if fam in MUSE_FAMILIES:
        return f"<|start|>assistant to=self<|message|>{text}<|eom|>"
    if fam == "mistral_4":
        return f"[THINK]{text}[/THINK]"
    if fam == "solar_open2":
        return f"<|think:start|>{text}<|think:end|>"
    return f"<think>{text}</think>"


def r_text(fam, text):
    """Visible content.

    Muse has no unframed content channel — every message is recipient-routed —
    so visible text renders as a closed `to=user` message. `<|eom|>` and not
    `<|eot|>`: `<|eot|>` ends the TURN, which would make any following segment
    unreachable. The marker-pair grammars leave visible text bare.
    """
    if _MANIFEST.get(fam, {}).get("reasoning_grammar") == "inkling":
        return f"<|message_model|><|content_text|>{text}<|end_message|>"
    if fam == "gpt_oss" or _MANIFEST.get(fam, {}).get("reasoning_grammar") == "harmony":
        return _harmony_channel(fam, "final", text, "<|return|>")
    if fam in MUSE_FAMILIES:
        return f"<|start|>assistant to=user<|message|>{text}<|eom|>"
    if fam == "beam":
        return f"<|start|>assistant<|channel|>final<|message|>{text}<|return|>"
    if fam == "kimi_k3":
        return k3_channel("response", text)
    return text


def _atem_value(val):
    """One ATEM parameter value.

    The Muse decode spec types parameter values with `value_parser: json` and
    `allow_non_json: true`, so a bare `1` types as the NUMBER 1 while every other
    family's grammar types it as the string "1". The shared golden says string, so
    emit the JSON spelling exactly when the bare form would not produce one — the
    common case (`Paris`) does not parse as JSON and stays bare and byte-preserving.

    A value that is ITSELF a JSON string (`"hi"`) parses, and it parses to `hi`, not
    to `"hi"`: bare, the parser reads the quotes as syntax and drops them. So it needs
    the quoted spelling like every other value that parses. Keeping it bare authored a
    golden no correct parser can emit.
    """
    if isinstance(val, NumericLiteral):
        return str(val)
    try:
        json.loads(val)
    except ValueError:
        return val
    return json.dumps(val)


def k3_open(tag, attrs=(), spaced=False):
    gap = " " if spaced else ""
    rendered_attrs = "".join(f' {key}="{value}"' for key, value in attrs)
    return f"<|open|>{gap}{tag}{rendered_attrs}{gap}<|sep|>"


def k3_close(tag, spaced=False):
    gap = " " if spaced else ""
    return f"<|close|>{gap}{tag}{gap}<|sep|>"


def k3_channel(tag, text, spaced=False):
    return f"{k3_open(tag, spaced=spaced)}{text}{k3_close(tag, spaced=spaced)}"


def k3_argument(key, arg_type, value, spaced=False):
    return (
        f"{k3_open('argument', [('key', key), ('type', arg_type)], spaced)}"
        f"{value}{k3_close('argument', spaced)}"
    )


def k3_json(raw, spaced=False):
    return (
        f"{k3_open('json', [('type', 'object')], spaced)}"
        f"{raw}{k3_close('json', spaced)}"
    )


def k3_call(name, index, body, *, close=True, spaced=False):
    rendered = f"{k3_open('call', [('tool', name), ('index', str(index))], spaced)}{body}"
    return rendered + (k3_close("call", spaced) if close else "")


def k3_tools(body, *, close=True, spaced=False):
    rendered = f"{k3_open('tools', spaced=spaced)}{body}"
    return rendered + (k3_close("tools", spaced) if close else "")


def k3_raw_tool(name, raw, index=1, *, close=True, spaced=False):
    return k3_tools(
        k3_call(name, index, k3_json(raw, spaced), close=close, spaced=spaced),
        close=close,
        spaced=spaced,
    )


def _gemma_value(value):
    if isinstance(value, NumericLiteral):
        return str(value)
    if isinstance(value, str):
        return f'<|"|>{value}<|"|>'
    if isinstance(value, dict):
        return "{" + ",".join(f"{key}:{_gemma_value(item)}" for key, item in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ",".join(_gemma_value(item) for item in value) + "]"
    return json.dumps(value, ensure_ascii=False)


def r_tool(fam, name, key, val, idx):
    return r_tool_arguments(fam, name, {key: val}, idx)



def _contains_numeric_literal(value):
    if isinstance(value, NumericLiteral):
        return True
    if isinstance(value, dict):
        return any(_contains_numeric_literal(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_numeric_literal(item) for item in value)
    return False


def r_tool_arguments(fam, name, arguments, idx, raw_arguments=None):
    fam = unified_grammar_family(fam)
    # Raw spellings preserve published stimuli independently of the typed oracle.
    raw = raw_arguments if raw_arguments is not None else {
        key: str(value) if isinstance(value, NumericLiteral)
        else value if isinstance(value, str) else json_with_numeric_literals(value)
        for key, value in arguments.items()
    }
    if fam == "hermes":
        call = json_with_numeric_literals({"name": name, "arguments": arguments})
        return f"<tool_call>{call}</tool_call>"
    if fam == "gpt_oss":
        args = (json_with_numeric_literals(arguments)
                if _contains_numeric_literal(arguments)
                else json.dumps(arguments, ensure_ascii=False))
        return (f"<|start|>assistant<|channel|>commentary to=functions.{name} "
                f"<|constrain|>json<|message|>{args}<|call|>")
    if fam in ("deepseek_v4", "deepseek_v41"):
        gap = " " if fam == "deepseek_v41" else ""
        envelope = "calls" if gap else "tool_calls"
        params = "".join(
            f'<｜DSML｜{gap}parameter name="{key}" string="{str(isinstance(value, str) and not isinstance(value, NumericLiteral)).lower()}">{raw[key]}</｜DSML｜{gap}parameter>'
            for key, value in arguments.items()
        )
        return (f'<｜DSML｜{gap}{envelope}><｜DSML｜{gap}invoke name="{name}">'
                f'{params}</｜DSML｜{gap}invoke></｜DSML｜{gap}{envelope}>')
    if fam == "beam":
        params = "".join(
            f'<rfl:parameter name="{key}">\n{raw[key]}\n</rfl:parameter>' for key in arguments
        )
        return (f"<|start|>assistant to={name}<|channel|>analysis <|constrain|>xml<|message|>"
                f"{params}<|call|>")
    if fam == "gemma4":
        native_values = {key: value for key, value in arguments.items()}
        return f"<|tool_call>call:{name}{_gemma_value(native_values)}<tool_call|>"
    if fam == "minimax_m3":
        params = "".join(f"]<]minimax[>[<{key}>{value}]<]minimax[>[</{key}>" for key, value in raw.items())
        return f']<]minimax[>[<tool_call>]<]minimax[>[<invoke name="{name}">{params}]<]minimax[>[</invoke>]<]minimax[>[</tool_call>'
    if fam == "qwen3":
        params = "\n".join(
            f"<parameter={key}>\n{value}\n</parameter>" for key, value in raw.items()
        )
        return f"<tool_call>\n<function={name}>\n{params}\n</function>\n</tool_call>"
    if fam == "glm47":
        params = "".join(
            f"<arg_key>{key}</arg_key><arg_value>{value}</arg_value>"
            for key, value in raw.items()
        )
        return f"<tool_call>{name}{params}</tool_call>"
    if fam in MUSE_FAMILIES:
        params = "".join(
            f'<atem:parameter name="{key}">{_atem_value(raw[key]) if isinstance(value, str) and not isinstance(value, NumericLiteral) else raw[key]}</atem:parameter>\n'
            for key, value in arguments.items()
        )
        return (f"<|start|>assistant to={name}<|message|><atem:function_calls>\n"
                f'<atem:invoke name="{name}">\n{params}'
                f"</atem:invoke>\n</atem:function_calls><|eom|>")
    if fam == "kimi_k3":
        types = {str: "string", type(None): "null", bool: "boolean", int: "integer",
                 float: "number", dict: "object", list: "array"}
        params = "".join(k3_argument(
            key, "number" if isinstance(value, NumericLiteral) else types[type(value)], raw[key]
        ) for key, value in arguments.items())
        return k3_tools(k3_call(name, idx + 1, params))
    if fam == "mistral_4":
        # mistral-common writes the arguments with `json.dumps(..., ensure_ascii=False)`.
        args = (json_with_numeric_literals(arguments) if _contains_numeric_literal(arguments)
                else json.dumps(arguments, ensure_ascii=False))
        return f"[TOOL_CALLS]{name}[ARGS]{args}"
    if fam == "solar_open2":
        # The chat template writes a string value verbatim and any other value as JSON,
        # each argument followed by a newline.
        params = "".join(
            f"<|tool_arg:start|>{key}<|tool_arg:value|>{value}<|tool_arg:end|>\n"
            for key, value in raw.items()
        )
        return f"<|tool_call:start|>{name}\n{params}<|tool_call:end|>"
    if fam != "kimi_k2":
        return native_call_wire(fam, name, arguments, raw, r_tool_arguments)
    args = (json_with_numeric_literals(arguments) if _contains_numeric_literal(arguments)
            else json.dumps(arguments, ensure_ascii=False))
    return (f"<|tool_calls_section_begin|><|tool_call_begin|>functions.{name}:{idx}"
            f"<|tool_call_argument_begin|>{args}<|tool_call_end|><|tool_calls_section_end|>")

def qwen3_input_as_glm47(input_text):
    """Translate a Qwen-shaped edge fixture into GLM XML."""
    function = re.compile(r"<function=([^>]+)>(.*?)</function>", re.DOTALL)
    parameter = re.compile(r"<parameter=([^>]+)>(.*?)</parameter>", re.DOTALL)

    def convert_function(match):
        name, body = match.groups()
        rendered = parameter.sub(
            lambda parameter_match: (
                f"<arg_key>{parameter_match.group(1).strip()}</arg_key>"
                f"<arg_value>{parameter_match.group(2).strip()}</arg_value>"
            ),
            body,
        )
        return f"{name}{rendered.strip()}"

    converted = function.sub(convert_function, input_text)
    converted = converted.replace("<tool_call>\n", "<tool_call>")
    converted = re.sub(r"<function=([^>]+)>\n?", r"\1", converted)
    converted = re.sub(
        r"<parameter=([^>]+)>\n?", r"<arg_key>\1</arg_key><arg_value>", converted
    )
    converted = converted.replace("\n</parameter>", "</arg_value>")
    converted = converted.replace("\n</function>", "")
    return converted.replace("\n</tool_call>", "</tool_call>")


def kimi_input_as_dsml(input_text):
    """Translate a Kimi-shaped edge fixture into DSML without changing its meaning."""
    text = input_text.replace("<|tool_calls_section_begin|>", "<｜DSML｜tool_calls>")
    text = text.replace("<|tool_calls_section_end|>", "</｜DSML｜tool_calls>")
    opener = "<|tool_call_begin|>functions."
    args_marker = "<|tool_call_argument_begin|>"
    end = "<|tool_call_end|>"
    start = text.find(opener)
    if start < 0:
        return text.replace(end, "</｜DSML｜invoke>")
    args = text.find(args_marker, start)
    if args < 0:
        return text.replace(end, "</｜DSML｜invoke>")
    name_and_index = text[start + len(opener):args]
    name = name_and_index.rsplit(":", 1)[0]
    close = text.rfind(end)
    if close < args:
        # The incomplete source still needs DSML's incomplete invoke spelling.
        return (text[:start] + f'<｜DSML｜invoke name="{name}">' +
                text[args + len(args_marker):].replace(end, "</｜DSML｜invoke>"))
    raw = text[args + len(args_marker):close]
    try:
        arguments = json.loads(raw)
    except json.JSONDecodeError:
        return (text[:start] + f'<｜DSML｜invoke name="{name}">{raw}</｜DSML｜invoke>' +
                text[close + len(end):].replace(end, "</｜DSML｜invoke>"))
    if not isinstance(arguments, dict):
        return (text[:start] + f'<｜DSML｜invoke name="{name}">{raw}</｜DSML｜invoke>' +
                text[close + len(end):].replace(end, "</｜DSML｜invoke>"))
    params = []
    for key, value in arguments.items():
        if isinstance(value, str):
            value_text = value
            if value_text == end:
                value_text = "</｜DSML｜invoke>"
            attr = ' string="true"'
        else:
            value_text, attr = json.dumps(value, ensure_ascii=False), ' string="false"'
        params.append(f'<｜DSML｜parameter name="{key}"{attr}>{value_text}</｜DSML｜parameter>')
    return (text[:start] + f'<｜DSML｜invoke name="{name}">' + ''.join(params) +
            '</｜DSML｜invoke>' + text[close + len(end):].replace(end, "</｜DSML｜invoke>"))


def tool_segment(segment):
    if len(segment) == 3:
        return segment[1], segment[2]
    _, name, key, value = segment
    return name, {key: value}


def render_input(fam, segs):
    """Concatenate rendered segments (grammars are self-delimiting)."""
    out = []
    tool_idx = 0
    index = 0
    while index < len(segs):
        s = segs[index]
        if s[0] == "reason":
            out.append(r_reason(fam, s[1]))
        elif s[0] == "text":
            out.append(r_text(fam, s[1]))
        elif s[0] == "tool":
            if fam == "kimi_k3":
                calls = []
                while index < len(segs) and segs[index][0] == "tool":
                    name, arguments = tool_segment(segs[index])
                    calls.append(r_tool_arguments(fam, name, arguments, tool_idx)
                                 .removeprefix(k3_open("tools")).removesuffix(k3_close("tools")))
                    tool_idx += 1
                    index += 1
                out.append(k3_tools("".join(calls)))
                continue
            name, arguments = tool_segment(s)
            out.append(r_tool_arguments(fam, name, arguments, tool_idx))
            tool_idx += 1
        index += 1
    return "".join(out)


def golden_of(segs):
    ev = []
    for s in segs:
        if s[0] == "reason":
            ev.append({"kind": "reasoning", "text": s[1]})
        elif s[0] == "text":
            ev.append({"kind": "text", "text": s[1]})
        elif s[0] == "tool":
            name, arguments = tool_segment(s)
            ev.append({"kind": "tool_call", "name": name, "arguments": arguments})
    return ev


# --- verdict shorthands -------------------------------------------------------

M = {"verdict": "match"}


def D(cls, note):
    return {"verdict": "diverge", "class": cls, "note": note}


# --- per-family input helpers for EDGE scenarios ------------------------------

class OnlyFamilies(dict):
    """A per-family map that DECLARES its scenario applies to a subset of families.

    Absence from a PLAIN dict must stay a hard failure: an accidentally omitted family
    is missing coverage, and letting it read as "not applicable" hides exactly what this
    corpus exists to measure. So the narrow scope is a statement the scenario makes
    about itself, carried by its own type, rather than something inferred from a gap.

    Use for grammar-specific scenarios or explicitly scoped regression reproductions,
    and state the scope at the authoring site and in UNIFIED_CASES.md. An undeclared
    omission is a coverage gap, not a scope.
    Disable grammar inheritance when a request needs a separately registered capability.
    """

    def __init__(self, mapping, *, inherit_grammar=True):
        super().__init__(mapping)
        self.inherit_grammar = inherit_grammar
        if not self:
            raise ValueError("OnlyFamilies() with no families declares nothing")
        unknown = sorted(set(self) - set(_MANIFEST))
        if unknown:
            raise ValueError(f"OnlyFamilies() names families that do not exist: {unknown}")


# Families whose calls have no end marker. Only another call can follow a call: text
# or reasoning after its JSON is that call's leftover and is dropped.
CLOSERLESS_CALL_FAMILIES = {"mistral_4"}
_CLOSERLESS_NOTE = (
    "Mistral calls have no end marker, so text or reasoning after a call is that call's "
    "leftover argument text and is dropped; `mistral-text_after_call_dropped` and "
    "`mistral-reasoning_after_call_dropped` pin that."
)
_MISTRAL_THOUGHT_NOTE = (
    "A Mistral call inside a thought ends the thought for good, because nothing after a "
    "call can return to reasoning; `mistral-call_inside_reasoning_ends_thought` pins that."
)
_MISTRAL_QUOTE_NOTE = (
    "Mistral markers are special tokens, so quotation cannot make one literal; "
    "`mistral-quoted_marker_is_structural` pins that."
)
_MISTRAL_QUOTE_WHITESPACE_NOTE = (
    "Mistral markers are special tokens, so quotation cannot change where a thought "
    "ends, and a thought loses its trailing whitespace when it ends; "
    "`mistral-quoted_marker_is_structural` and "
    "`mistral-reasoning_trailing_whitespace_stripped` pin that."
)

# Shared scenarios a family's grammar cannot express, and why. Clean scenarios are
# excluded by `_call_is_followed` instead.
GRAMMAR_EXCLUSIONS = {
    "mistral_4": {
        "tool_no_close": "Mistral calls have no close marker, so a complete body is the `tool_only` case.",
        "tool_in_reason": _MISTRAL_THOUGHT_NOTE,
        "tool_in_reason_with_text": _MISTRAL_THOUGHT_NOTE,
        "reason_markup_in_arg_with_text": _CLOSERLESS_NOTE,
        "native_quoted_control_in_response": _MISTRAL_QUOTE_NOTE,
        "native_quoted_control_in_reasoning": _MISTRAL_QUOTE_NOTE,
        "native_single_quoted_word_control": _MISTRAL_QUOTE_NOTE,
        "native_single_quote_contraction_response": _MISTRAL_QUOTE_NOTE,
        "native_single_quote_contraction_reasoning": _MISTRAL_QUOTE_NOTE,
        "native_quoted_incomplete_header": _MISTRAL_QUOTE_NOTE,
        "native_quoted_control_then_call": _MISTRAL_QUOTE_NOTE,
        "blank_framing_tool_only": _CLOSERLESS_NOTE,
        "blank_framing_between_calls_single_chunk": _CLOSERLESS_NOTE,
        "blank_framing_with_prose": _CLOSERLESS_NOTE,
        "blank_framing_after_reasoning": _CLOSERLESS_NOTE,
        "blank_framing_prose_after_call": _CLOSERLESS_NOTE,
        "quoted_name_backtick_nonpossessive_some": _MISTRAL_QUOTE_NOTE,
        "quoted_name_backtick_nonpossessive_s_name": _MISTRAL_QUOTE_NOTE,
        "quoted_name_double_quote_nonpossessive_some": _MISTRAL_QUOTE_NOTE,
        "quoted_name_double_quote_nonpossessive_s_name": _MISTRAL_QUOTE_NOTE,
        "quoted_name_backtick_possessive_reasoning": _MISTRAL_QUOTE_WHITESPACE_NOTE,
        "quoted_name_double_quote_possessive_reasoning": _MISTRAL_QUOTE_WHITESPACE_NOTE,
        "quoted_name_backtick_possessive_then_call": _MISTRAL_QUOTE_WHITESPACE_NOTE + " " + _CLOSERLESS_NOTE,
        "quoted_name_double_quote_possessive_then_call": _MISTRAL_QUOTE_WHITESPACE_NOTE + " " + _CLOSERLESS_NOTE,
    },
}


# Solar's invoke header is the tool name right after `<|tool_call:start|>`, as GLM's is
# after `<tool_call>`, so these guided crossings do not exist on its wire either.
_SOLAR_BARE_NAME_NOTE = (
    "Solar has no inner invoke header: the tool name follows `<|tool_call:start|>` directly, so without "
    "that opener the name is plain thought text, not native markup (GLM is excluded likewise)."
)
GRAMMAR_EXCLUSIONS["solar_open2"] = {
    "guided_json_native_parameter_body_inside_reasoning": _SOLAR_BARE_NAME_NOTE,
    "guided_json_reasoning_markers_inside_native_parameter": _SOLAR_BARE_NAME_NOTE,
    "guided_json_schema_error_not_a_call_bare_opener": (
        "Solar's `<|tool_call:start|>` is itself the invoke opener, so the bare-header crossing is the bare "
        "JSON input of `guided_json_invalid_call` (GLM is excluded likewise)."
    ),
}


for _family in ("llama3_json", "phi4", "pythonic"):
    GRAMMAR_EXCLUSIONS.setdefault(_family, {}).update({
        scenario: "This grammar has no independent tool close marker; the retained opener/payload scenario owns this request."
        for scenario in (
            "guided_json_tool_close_after_payload", "guided_json_orphan_tool_close_before_payload",
            "guided_json_wrapped_in_tool_markup", "guided_json_schema_error_not_a_call_trailing_close",
            "guided_json_schema_error_nameless_element_trailing_close", "guided_json_gt_in_argument_trailing_close",
        )
    })
GRAMMAR_EXCLUSIONS.setdefault("inkling", {})["guided_json_orphan_tool_close_before_payload"] = (
    "Reasoning and tool channels share the same end_message closer; the orphan reasoning-close case owns these bytes."
)


def _call_is_followed(segs):
    """Whether text or reasoning follows a call in a clean scenario."""
    kinds = [seg[0] for seg in segs]
    return any(kind != "tool" for kind in kinds[kinds.index("tool") + 1:]) if "tool" in kinds else False


def exclusion_note(fam, scenario):
    """Why `fam`'s grammar cannot express `scenario`, or None when it can."""
    note = GRAMMAR_EXCLUSIONS.get(fam, {}).get(scenario)
    if note is not None or fam not in CLOSERLESS_CALL_FAMILIES:
        return note
    segs = next((spec[3] for spec in CLEAN if spec[0] == scenario), None)
    return _CLOSERLESS_NOTE if segs is not None and _call_is_followed(segs) else None


def every_family(input_text, vllm, dynamo, *rest):
    """One input for EVERY family.

    Guided decoding is a BACKEND feature: it constrains the model to bare JSON,
    so the family's own grammar never appears in the payload and there is nothing
    to render per family. Writing these per family is how gemma4 and kimi_k2 ended
    up carrying NATIVE markup under an `init.tool_output_mode=GuidedJson` label —
    a case that renders green while testing nothing, because the parser was handed
    the one input shape the mode it declares never produces.
    """
    # The `dynamo` verdict is applied ONLY to families that actually have a native
    # unified parser. A family still on the v1-reasoning + v2-tool split ignores
    # `init` entirely, so it cannot honour a guided request mode — it emits the
    # payload as text. Recording `match` for it would be a false claim in the spec:
    # nothing asserts this field (the Dynamo column is computed live), so it would
    # never fail, it would just quietly mislead anyone reading the corpus.
    split = D(
        "UNSUPPORTED",
        "no native unified parser in this build, so the split path ignores `init` "
        "and cannot honour a guided request mode",
    )
    return {
        fam: (input_text, vllm, dynamo if fam in UNIFIED_FAMILIES else split, *rest)
        for fam in TEMPLATE_FAMILIES
    }



class FamilyInputs(dict):
    def __init__(self, render):
        self.render = render
        super().__init__((family, render(family)) for family in TEMPLATE_FAMILIES)


def by_family(render, vllm, dynamo, *rest):
    """`render(fam) -> input` for the scenarios where only the reasoning envelope
    around an otherwise identical payload is grammar-specific."""
    return FamilyInputs(lambda fam: (render(fam), vllm, dynamo, *rest))


# A family whose tool block opener spans more than its first control token, mapped to
# the marker the opener runs THROUGH. Absent means the first token is the whole opener.
_TOOL_OPEN_THROUGH = {fam: "<atem:function_calls>" for fam in MUSE_FAMILIES} | {"beam": "<|message|>"}

# A family whose OUTER message terminator is shared across channels, mapped to the
# token that closes its tool STRUCTURE specifically. Absent means the two are the
# same and `control_tokens`' closer already distinguishes them.
#
# Muse ends every message with `<|eom|>`, whatever channel it was routed to, so the
# last token of a rendered CALL is the same token that ends a THOUGHT. That made
# `guided_json_orphan_tool_close_before_payload` render bytes identical to
# `guided_json_orphan_reason_close_before_payload` — two scenario names for one
# input, which the corpus rejects and which would drift apart on the next edit.
#
# Used ONLY by that scenario, not by `control_tokens`. Outside a tool channel this
# family reads ATEM as ordinary text (its safety rule against prose that quotes a
# call), so a bare `</atem:function_calls>` is NOT "tool markup that emits nothing"
# natively, and `tool_markup_only_emits_nothing` must keep rendering `<|eom|>`.
# Under GUIDED decoding the payload is bare JSON by construction, so native markup
# around it is stray no matter which marker it is — which is what this scenario asks.
_STRAY_TOOL_CLOSE = {fam: "</atem:function_calls>" for fam in MUSE_FAMILIES}


def stray_tool_close(fam):
    """The token a guided case means by 'an orphan TOOL closer'."""
    return _STRAY_TOOL_CLOSE.get(fam, control_tokens(fam)[3])


def argument_control_marker(family):
    reason_open, reason_close, tool_open, tool_close = control_tokens(family)
    return next(token for token in (reason_close, tool_close, tool_open) if token)


@cache
def control_tokens(fam):
    """Bare control tokens for `fam`, DERIVED from the renderers the corpus already
    uses (`r_reason` / `r_tool`) rather than a second grammar table — a parallel
    marker map is the kind of divergent copy that goes stale the first time a
    family's grammar moves.

    The tool pair is the OUTER wrapper: the first and last control tokens of a
    rendered call. Splitting on the tool NAME instead returns the inner fragment
    (`call:` for gemma4, `<function=` for qwen3, `functions.` plus the call-begin
    marker for kimi_k2), which is not the envelope these cases mean to place around
    a payload.

    Returns `(reason_open, reason_close, tool_open, tool_close)`.
    """
    if fam in {"harmony", "harmony_text"}:
        return *r_reason(fam, "\0").split("\0"), "<|call|>", "<|call|>"
    if _MANIFEST[fam].get("scenario_profile") == "native":
        reason = (r_reason(fam, "\0").split("\0")
                  if _MANIFEST[fam].get("reasoning_grammar") != "none" else ("", ""))
        call = r_tool(fam, "NAMEX", "KEYX", "VALX", 0)
        declaration = _REGISTRY["markers"].get(fam, {})
        pair = next(((left, right) for left, right in declaration.get("pairs", [])
                     if left in call and right in call), None)
        if pair:
            opener, closer = pair
            # Inkling's tool-kind delimiter follows its routed recipient; the
            # outer opener includes both, just as the ATEM header does.
            return *reason, call[:call.index(opener) + len(opener)], closer
        singletons = declaration.get("singletons", []) + declaration.get("leak", [])
        opener = next((token for token in singletons if call.startswith(token)), "")
        return *reason, opener, ""
    if fam == "minimax_m3":
        return "<mm:think>", "</mm:think>", "]<]minimax[>[<tool_call>", "]<]minimax[>[</tool_call>"
    if fam == "gpt_oss":
        return ("<|start|>assistant<|channel|>analysis<|message|>",
                "<|end|>", "<|call|>", "<|call|>")
    if fam == "kimi_k3":
        return k3_open("think"), k3_close("think"), k3_open("tools"), k3_close("tools")
    if fam == "mistral_4":
        # No call closer exists; the stray `[ARGS]` separator stands in for one.
        return "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]"
    reason_open, reason_close = r_reason(fam, "\x00").split("\x00")
    rendered = r_tool(fam, "NAMEX", "KEYX", "VALX", 0)
    tokens = re.findall(r"<[^<>]*>", rendered)
    # The opener is the FIRST token only for a family whose block starts with one
    # marker. Muse opens a tool block with a routed header AND the block marker
    # (`<|start|>assistant to=NAME<|message|><atem:function_calls>`), so its first
    # token alone is `<|start|>`, which opens nothing. A case built from that token
    # tests prose after stray framing rather than an unterminated envelope, which is
    # a different scenario wearing this one's name.
    through = _TOOL_OPEN_THROUGH.get(fam)
    tool_open = rendered[: rendered.index(through) + len(through)] if through else tokens[0]
    return reason_open, reason_close, tool_open, tokens[-1]


def invoke_header_prefix(fam):
    """Inner invoke header through the tool name, without its terminator."""
    if fam == "hermes":
        return ""
    if fam in {"gpt_oss", "harmony", "harmony_text"}:
        return ""
    if fam == "kimi_k3":
        return '<|open|>call tool="'
    if fam == "glm47":
        return ""
    if fam == "beam":
        # The recipient sits in the routed header, before the channel marker.
        return "<|start|>assistant to="
    rendered = r_tool(fam, "NAMEX", "KEYX", "VALX", 0)
    outer = control_tokens(fam)[2]
    # Search for the name AFTER the opener. A family whose opener already carries the
    # recipient name (muse routes on it) has an earlier `NAMEX` inside the opener
    # itself, and anchoring at zero returns an empty prefix instead of the invoke
    # header. Every other family's first `NAMEX` already follows the opener, so the
    # anchor changes nothing for them.
    return rendered[len(outer):rendered.index("NAMEX", len(outer))].lstrip()


def guided_invoke_prefix(fam):
    if fam == "hermes":
        return "<tool_call>"
    if fam == "deepseek_v41":
        return '<｜DSML｜ invoke name="'
    return invoke_header_prefix(fam)


def guided_named_invoke_prefix(fam):
    fam = unified_grammar_family(fam)
    if fam in {"gpt_oss", "harmony", "harmony_text"}:
        return ""
    if _MANIFEST[fam].get("scenario_profile") == "native":
        wire = r_tool(fam, "get_weather", "city", "Paris", 0)
        return wire[:wire.index("get_weather") + len("get_weather")]
    return {
        # Beam routes on the recipient in the message header, before the channel marker.
        "beam": "<|start|>assistant to=get_weather",
        "minimax_m3": ']<]minimax[>[<invoke name="get_weather"',
        "deepseek_v4": '<｜DSML｜invoke name="get_weather"',
        "deepseek_v41": '<｜DSML｜ invoke name="get_weather"',
        "gemma4": "call:get_weather",
        "glm47": "<tool_call>get_weather",
        "hermes": "<tool_call>",
        "kimi_k2": "<|tool_call_begin|>functions.get_weather:0",
        "kimi_k3": '<|open|>call tool="get_weather"',
        "mistral_4": "[TOOL_CALLS]get_weather",
        "muse_glimmer": '<atem:invoke name="get_weather"',
        "muse_spark": '<atem:invoke name="get_weather"',
        "qwen3": "<function=get_weather",
        "solar_open2": "<|tool_call:start|>get_weather",
    }[fam]


def r_bare_tool(fam, name, key, value, index):
    rendered = r_tool(fam, name, key, value, index)
    if fam == "gpt_oss":
        return rendered
    _, _, opener, closer = control_tokens(fam)
    rendered = rendered.removeprefix(opener.replace("NAMEX", name))
    if fam != "gemma4":
        rendered = rendered.removesuffix(closer)
    if fam in MUSE_FAMILIES:
        rendered = rendered.removesuffix("</atem:function_calls>")
    return rendered.strip()


def native_body_in_guided_reasoning(fam, value):
    return r_reason(fam, "before " + r_bare_tool(fam, "f", "x", value, 0) + " after") + GUIDED_ONE_CALL


def guided_surroundings(render, dynamo_note, fill=None):
    """A guided case whose SURROUNDINGS carry native grammar, so the input has to be
    per family — `every_family` is only right when the bytes are grammar-independent.

    `render(fam) -> input`. vLLM stays `GUIDED_UNSUPPORTED`: the request contract is
    `tool_output_mode=GuidedJson`, and a peer that never emits guided JSON is not an
    equivalent comparison just because the malformed surroundings happen to contain
    markup it could parse natively. Families with no native unified parser record the
    split-path divergence, same rule as `SPLIT`.
    """
    split = D(
        "UNSUPPORTED",
        "no native unified parser in this build, so the split path ignores `init` "
        "and cannot honour a guided request mode",
    )
    return FamilyInputs(lambda fam: (
        render(fam), GUIDED_UNSUPPORTED,
        {"verdict": "match", "note": dynamo_note} if fam in UNIFIED_FAMILIES else split,
        *((fill(fam),) if fill else ()),
    ))


# Guided payloads, written once. `named` is what a NAMED choice emits (that
# tool's arguments alone); the arrays are what a REQUIRED choice emits.
GUIDED_NAMED_ARGS = '{"city": "Paris"}'
GUIDED_ONE_CALL = '[{"name": "get_weather", "arguments": {"city": "Paris"}}]'
GUIDED_TWO_CALLS = ('[{"name": "get_weather", "arguments": {"city": "Paris"}}, '
                     '{"name": "run", "arguments": {"cmd": "git log"}}]')
GUIDED_PARTIAL_CALLS = ('[{"name": "get_weather", "arguments": {"city": "Paris"}}, '
                        '{"arguments": {"city": "Tokyo"}}]')
GUIDED_UNSUPPORTED = D("UNSUPPORTED",
                       "vLLM base case doesn't emit guided JSON; conformance captures native XML only")
# vLLM's Muse Glimmer parsers exist only in unmerged PR #51655, so no released
# engine can be captured for this family and the cell has no measured value. The
# annotation records the published decode spec's intent and is UNVERIFIED until a
# release carries the parser.
V_MUSE = {
    "verdict": "match",
    "note": "vLLM muse_glimmer is unmerged (PR #51655); no released engine can be captured — unverified annotation",
}
V_MUSE_SPARK = {
    "verdict": "match",
    "note": "vLLM Muse Spark capture coverage is pending — unverified annotation",
}

# Registry-derived caveats distinguish an authored fallback from captured evidence.
_VLLM_CAVEATS = {
    "mistral_4": {
        "verdict": "match",
        "note": "No vLLM capture is recorded for Mistral Unified yet (no peer tokenizer markers); unverified annotation",
    },
    "muse_glimmer": V_MUSE,
    "gpt_oss": "No GPT-OSS vLLM Unified capture is configured; Dynamo Unified is captured separately.",
    "muse_spark": V_MUSE_SPARK,
    # Only the supplier's public vLLM fork (UpstageAI/vllm, branch v0.22.0-solar-open2) carries a Solar Open2 parser.
    "solar_open2": D("UNSUPPORTED", "no released vLLM or SGLang Solar Open2 parser; supplier vLLM UpstageAI/vllm@00907fc9 is not captured, so no peer verdict is claimed"),
    # The model builder's reference is the grammar's source of truth, not a peer engine,
    # and no released vLLM or SGLang parser reads this channel grammar.
    "beam": D("UNSUPPORTED", "no released vLLM or SGLang Beam parser; no peer capture exists, so no peer verdict is claimed"),
}
VLLM_UNCAPTURABLE = {
    family: _VLLM_CAVEATS.get(family, {"verdict": "match", "note": f"No vLLM capture path for {family}; unverified annotation."})
    for family in _MANIFEST if family not in VLLM_UNIFIED_PIPELINES
}


# --- CLEAN scenarios: same segments for every family, input is templated ------
# Each: (name, description, policy, segments, vllm, dynamo)
# vllm/dynamo are either a single entry (all families) or {family: entry}.

CLEAN = [
    ("tool_only",
     "Single tool call, no reasoning. Must stay green everywhere (the existing tool suite's world).",
     [], [("tool", "get_weather", "city", "Paris")], M, M),

    ("reason_then_tool",
     "Reasoning fully precedes one tool call (baseline).",
     [], [("reason", "Check weather."), ("tool", "get_weather", "city", "Paris")], M, M),

    ("reason_then_content",
     "Reasoning then visible content, no tool call (baseline). This is also covered in: e2e case-0001-chinese_arithmetic__non-stream-budget_capped.json (+ 42 more: every `reasoning/core`, `reasoning/complex` and `reasoning/history` case, `tool_none_arithmetic__*`, and the SECOND step of both `lifecycle_*` — each with its `-budget_unlimited` pair).",
     [], [("reason", "let me think"), ("text", "The answer is 42.")], M, M),

    ("interstitial_text",
     "Reasoning, then visible text, THEN a tool call. Text between reasoning-end and the call must survive as its own event, in order.",
     [], [("reason", "a"), ("text", "Here you go: "), ("tool", "get_weather", "city", "Paris")], M, M),

    ("reason_after_tool",
     "Reasoning AFTER a tool call, then final text (Example A). The split cannot represent reasoning between the call and the answer.",
     [], [("reason", "Look it up."), ("tool", "get_weather", "city", "Paris"),
          ("reason", "Now answer."), ("text", "It's 18C.")],
     M, D("MERGE", "v1 reasoning runs over the whole stream first -> both think spans merge into one event ahead of the tool_call")),

    ("content_then_reason",
     "Visible content, then reasoning, then more content. The split hoists reasoning to the front and merges the two content spans.",
     [], [("text", "Hello there. "), ("reason", "let me recall"), ("text", "The capital is Paris.")],
     M, D("ORDER", "reasoning hoisted ahead of leading content; the two text spans merge")),

    ("content_then_reason_then_tool",
     "Visible content BEFORE reasoning, then a tool call. The split hoists all reasoning to the front, so content-before-reasoning loses order.",
     [], [("text", "Sure, one sec. "), ("reason", "checking the forecast"),
          ("tool", "get_weather", "city", "Paris")],
     M, D("ORDER", "reasoning hoisted ahead of the leading content")),

    ("reason_interleaved",
     "reason -> tool -> reason -> tool. Two calls, each preceded by its own thought.",
     [], [("reason", "A"), ("tool", "f", "x", "1"), ("reason", "B"), ("tool", "g", "y", "2")],
     M, D("MERGE", "both think spans merge up front, ahead of both calls")),

    ("reason_tool_text_reason_tool",
     "reason -> tool -> text -> reason -> tool. Two reasoning spans separated by a call and text.",
     [], [("reason", "A"), ("tool", "f", "x", "1"), ("text", "working on it"),
          ("reason", "B"), ("tool", "g", "y", "2")],
     M, D("MERGE", "reasoning A and B merge up front; the second reasoning span loses its position")),

    ("trailing_text_after_tool",
     "Arbitrary visible prose AFTER the tool call (the point is it could be ANY content, so it must survive). Policy P1 (best-effort recovery) — trailing model text is preserved, not suppressed.",
     ["P1"], [("tool", "get_weather", "city", "Paris"),
              ("text", "The forecast shows clear skies for the rest of the week.")],
     {"gemma4": M, "qwen3": M, "minimax_m3": M, "muse_glimmer": V_MUSE, "gpt_oss": M,
    "muse_spark": V_MUSE_SPARK,
      "beam": VLLM_UNCAPTURABLE["beam"],
      "kimi_k3": M,
      "solar_open2": M,
      "kimi_k2": D("LOSS", "kimi config stays in a tool state and SUPPRESSES trailing text -> arbitrary content dropped; violates best-effort recovery (preserve visible prose, conformance/README.md:142)")},
     {"gemma4": M, "qwen3": M, "minimax_m3": M,
      "beam": {"verdict": "match", "note": "the call ends at its own `<|call|>`; the following `final` message is ordinary content"},
      "muse_glimmer": {"verdict": "match", "note": "the tool channel closes at its own `<|eom|>`, so the following `to=user` message is ordinary content"},
      "kimi_k3": {"verdict": "match", "note": "K3 response framing preserves visible prose after the tools channel"},
      "solar_open2": {"verdict": "match", "note": "the call ends at its own `<|tool_call:end|>`; the chat template forbids text after a call, but P1 keeps arbitrary trailing prose. Supplier vLLM streaming keeps it; its batch path keeps only text before the first call"},
      "kimi_k2": {"verdict": "match", "note": "P1 resolved by the v2 recovery contract: preserve trailing prose. Verify v2 kimi_k2 at capture time"},
      "gpt_oss": M}),

    # --- Group 2: multiple tool calls (TOOLCALLING.streamv1.2) — tool-only, green everywhere ---
    ("two_calls",
     "Two tool calls back-to-back, no reasoning. Both must surface as ordered events. This is also covered in: TOOLCALLING.streamv1.2.a.",
     [], [("tool", "f", "x", "1"), ("tool", "g", "y", "2")], M, M),
    ("two_calls_same_name",
     "The same tool called twice with different args. Both calls are distinct events. This is also covered in: TOOLCALLING.streamv1.2.d.",
     [], [("tool", "get_weather", "city", "Paris"), ("tool", "get_weather", "city", "Tokyo")], M, M),
    ("tool_call_ids_unique",
     "Two identical invocations must remain distinct calls with unique parser-supplied IDs within the response. K2 preserves distinct protocol IDs; K3 regenerates API IDs even when XTML indices repeat. Absent IDs delegate identity generation to the serving layer.",
     [], [("tool", "get_weather", "city", "Paris"), ("tool", "get_weather", "city", "Paris")], M, M),

    # --- Group 3: no tool call ---
    ("text_only",
     "Plain answer, no reasoning and no tool call. Pure content passthrough. This is also covered in: TOOLCALLING.streamv1.3. No e2e case has this shape: Qwen3.6 always emits a reasoning span, so the plain-content case is corpus-only.",
     [], [("text", "The answer is 42, no tools needed.")], M, M),

    # --- Group 7: argument fidelity (TOOLCALLING.streamv1.7) ---
    ("arg_unicode",
     "Unicode + spaces in a string argument value. Preserved exactly (I7). This is also covered in: TOOLCALLING.streamv1.7.b.",
     [], [("tool", "get_weather", "city", "São Paulo 東京")], M, M),

    # --- Group 8: content / narration position (TOOLCALLING.streamv1.8) ---
    ("text_before_tool",
     "Visible text before a single tool call, no reasoning. This is also covered in: TOOLCALLING.streamv1.8.a.",
     [], [("text", "On it: "), ("tool", "get_weather", "city", "Paris")], M, M),
    ("text_sandwich",
     "Visible text both before and after a tool call. This is also covered in: TOOLCALLING.streamv1.8.c.",
     [], [("text", "Before. "), ("tool", "get_weather", "city", "Paris"), ("text", " After.")], M, M),
    ("text_between_calls",
     "Visible text between two tool calls. This is also covered in: TOOLCALLING.streamv1.8.d.",
     [], [("tool", "f", "x", "1"), ("text", " then "), ("tool", "g", "y", "2")], M, M),
    ("narrated_calls",
     "Multiple tool calls with visible narration between each — tool_call -> text -> tool_call -> text -> tool_call. The agentic pattern: call, narrate, call again. Every call and every inter-call text span must surface as its own ordered event.",
     [], [("tool", "get_weather", "city", "Paris"), ("text", " then I'll run "),
          ("tool", "f", "x", "1"), ("text", " and "), ("tool", "g", "y", "2")], M, M),

    # --- Group 10: reasoning span (reasoning-only; REASONING.batch.2 / REASONING.batch.6) ---
    ("reason_only",
     "A reasoning span with no visible answer and no tool call. This is also covered in: REASONING.batch.2.a.",
     [], [("reason", "just thinking, no answer")], M, M),
    ("two_reason_spans",
     "Two reasoning spans separated by visible text, no tool call. Streaming keeps both spans in order; batch merges them. This is also covered in: REASONING.batch.6.a.",
     [], [("reason", "first thought"), ("text", "interlude "),
          ("reason", "second thought"), ("text", "done")],
     M, D("MERGE", "batch v1 reasoning merges both spans into one leading event")),

    # --- Group 11: reasoning <-> tool interleaving (UNIQUE to unified) ---
    ("reason_tool_reason_tool_reason",
     "reason -> tool -> reason -> tool -> reason. Three reasoning spans around two calls, including reasoning AFTER the last call — the split cannot place any of them.",
     [], [("reason", "A"), ("tool", "f", "x", "1"), ("reason", "B"),
          ("tool", "g", "y", "2"), ("reason", "C")],
     M, D("MERGE", "batch v1 reasoning merges A+B+C into one event ahead of both calls")),
    ("reason_between_calls",
     "Reasoning BETWEEN two tool calls with no surrounding text — the tightest interleave.",
     [], [("tool", "f", "x", "1"), ("reason", "mid"), ("tool", "g", "y", "2")],
     M, D("MERGE", "batch v1 hoists the mid-call reasoning ahead of both calls")),
    ("text_reason_tool_text_reason_tool",
     "Deep well-formed interleave — visible text, reasoning, and tool calls alternating (text -> reason -> tool -> text -> reason -> tool). Every segment must survive in emitted order; the point is that user text, reasoning, and calls all mix in one stream.",
     [], [("text", "Sure. "), ("reason", "check A"), ("tool", "f", "x", "1"),
          ("text", " and "), ("reason", "check B"), ("tool", "g", "y", "2")],
     M, D("MERGE", "batch v1 reasoning hoists both think spans ahead of everything; the interleaved text/call order collapses")),
]


# --- EDGE scenarios: grammar-specific raw input per family --------------------
# Each: (name, description, policy, golden, {family: (input, vllm, dynamo)})

_DS41_MIXED_STRING = ' <think>quoted</think> <｜DSML｜ calls> </｜DSML｜ calls> </｜DSML｜ invoke> &amp; "x"' + "\\" + "\n "

# Keep the original DS4.1 payload stable so its existing capture remains comparable.
_MIXED_CONTROL_STRINGS = {
    "deepseek_v41": _DS41_MIXED_STRING,
    **{
        family: " " + r_reason(family, "quoted") + " " + markers + ' &amp; "x"' + "\\" + "\n "
        for family, markers in {
            "deepseek_v4": "<｜DSML｜tool_calls> </｜DSML｜tool_calls> </｜DSML｜invoke>",
            "gemma4": "<|tool_call> <tool_call|>",
        "gpt_oss": "<|start|> <|channel|> <|constrain|> <|message|> <|end|> <|return|> <|call|>",
            "glm47": "<tool_call> </tool_call>",
            "hermes": "<tool_call> </tool_call>",
            "qwen3": "<tool_call> </tool_call> </function>",
            "kimi_k2": "<|tool_calls_section_begin|> <|tool_calls_section_end|> <|tool_call_end|>",
            "kimi_k3": k3_open("tools") + " " + k3_close("tools") + " " + k3_close("call"),
            "muse_glimmer": "<atem:function_calls> </atem:function_calls> </atem:invoke>",
            "mistral_4": "[TOOL_CALLS] [ARGS] [CALL_ID]",
            # Every Solar marker but the value's own `<|tool_arg:end|>`.
            "solar_open2": "<|tool_call:start|> <|tool_call:end|> <|tool_arg:start|> <|tool_arg:value|>",
            # Every Beam channel terminator, plus a header opener; only the parameter
            # closer is structural inside a value, so all of them stay data.
            "beam": "<|call|> <|end|> <|return|> <|start|>",
            "minimax_m3": "]<]minimax[>[<tool_call> ]<]minimax[>[</tool_call> ]<]minimax[>[</invoke>",
        }.items()
    },
}

_MIXED_CONTROL_STRINGS["muse_spark"] = _MIXED_CONTROL_STRINGS["muse_glimmer"]
# These are literal characters inside a JSON string, not framing. Actual Ergo
# channel/call boundaries are carried only by the admitted-piece token chunks.
_MIXED_CONTROL_STRINGS["ergo"] = ' <ctrl1>quoted<ctrl2> <ctrl3> <ctrl4> <ctrl100> &amp; "x"' + "\\" + "\n "

OPEN_PARAMETER_BOUNDARY_FAMILIES = frozenset({
    "deepseek_v4", "deepseek_v41", "muse_glimmer", "muse_spark",
    "qwen3", "nemotron_v3", "nemotron_shortcut", "kimi_k3", "minimax_m3", "solar_open2",
})
OPEN_PARAMETER_BOUNDARY_SCENARIOS = (
    "invoke_close_inside_open_parameter_then_call",
    "invoke_close_inside_open_parameter_then_empty_call",
)


@cache
def _open_parameter_boundary(family, empty):
    if family in {"deepseek_v4", "deepseek_v41"}:
        gap, calls = (" ", " calls") if family == "deepseek_v41" else ("", "tool_calls")
        first_name, key = ("get_weather", "city") if empty else ("f", "x")
        following = (f'<｜DSML｜{gap}invoke name="f"></｜DSML｜{gap}invoke>' if empty else
                     f'<｜DSML｜{gap}invoke name="get_weather"><｜DSML｜{gap}parameter name="city" string="true">Paris</｜DSML｜{gap}parameter></｜DSML｜{gap}invoke>')
        wire = (f'<｜DSML｜{calls}><｜DSML｜{gap}invoke name="{first_name}">'
                f'<｜DSML｜{gap}parameter name="{key}" string="true">bad</｜DSML｜{gap}invoke>'
                + following + f'</｜DSML｜{calls}>')
        expected = [{"kind": "tool_call", "name": "f", "arguments": {}}] if empty else [
            {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}]
        policy = "Discard the malformed invocation at an invoke closer followed by optional whitespace and another same-dialect invocation opener. This recovery precedence applies inside raw string parameters; isolated invoke closers and outer-block-looking text remain data."
    elif family in MUSE_FAMILIES:
        first_name, key = ("get_weather", "city") if empty else ("f", "x")
        following = ('<atem:invoke name="f"></atem:invoke>' if empty else
                     '<atem:invoke name="get_weather"><atem:parameter name="city">Paris</atem:parameter></atem:invoke>')
        wire = ('<|start|>assistant to=tools<|message|><atem:function_calls>'
                f'<atem:invoke name="{first_name}"><atem:parameter name="{key}">bad</atem:invoke>'
                + following + '</atem:function_calls><|eot|>')
        expected = [] if empty else [{"kind": "tool_call", "name": "f", "arguments": {
            "x": 'bad</atem:invoke><atem:invoke name="get_weather"><atem:parameter name="city">Paris'}}]
        policy = "ATEM parameters own invocation-shaped bytes through their parameter closer; discard the ambiguous invocation at EOF when no closer exists."
        if empty:
            policy += " The turn emits nothing."
    else:
        grammar = "qwen3" if family in {"nemotron_v3", "nemotron_shortcut"} else family
        first = r_tool_arguments(grammar, "get_weather", {"city": "bad"}, 0)
        following = r_tool_arguments(grammar, "f", {}, 1) if empty else r_tool_arguments(grammar, "get_weather", {"city": "Paris"}, 1)
        closer = {"qwen3": "</parameter>", "kimi_k3": k3_close("argument"), "minimax_m3": "]<]minimax[>[</city>",
                  "solar_open2": "<|tool_arg:end|>"}[grammar]
        if grammar == "qwen3":
            first, following = first.replace("\n", ""), following.replace("\n", "")
        prefix = first.replace(closer, "", 1)
        wire = prefix + following
        if grammar == "kimi_k3":
            expected = [{"kind": "tool_call", "name": "f", "arguments": {}}] if empty else [
                {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}]
            policy = "The typed argument is incomplete at its call boundary; discard that call and recover the later complete typed call."
        elif grammar == "solar_open2" and empty:
            expected = []
            policy = ("A Solar value runs to its own <|tool_arg:end|>, so the call markers after it are value data. No "
                      "closer arrives, so the call is truncated at EOF and dropped (P2). The turn emits nothing.")
        elif empty:
            expected = [{"kind": "tool_call", "name": "get_weather", "arguments": {"city": "bad"} if grammar == "qwen3" else {}},
                        {"kind": "tool_call", "name": "f", "arguments": {}}]
            policy = ("Qwen's published EOF recovery closes the value at its function fence and retains both calls." if grammar == "qwen3" else
                      "Closed M3 invocations survive; a named parameter without its matching closing tag supplies no value. Retain both invocation names.")
        else:
            value = "bad" + prefix.partition("bad")[2] + following.partition(closer)[0]
            expected = [{"kind": "tool_call", "name": "get_weather", "arguments": {"city": value}}]
            policy = "The later matching parameter closer completes the original raw value; intervening invocation and block markers are literal data."
    description = ("Native mode, default initialization: an invocation-closing marker occurs while a parameter remains open, followed by "
                   + ("a complete parameterless invocation. " if empty else "a complete invocation with a parameter. ")
                   + "Replay the authored chunks, then finish. Family oracle: " + policy
                   + " Related: missing_inner_closers_then_valid_call tests an outer-block closer; invoke_close_inside_open_parameter_then_"
                   + ("call" if empty else "empty_call") + " tests the other following-call shape.")
    return wire, expected, description


EDGE = [


    ("commentary_then_tool",
     "Muse Spark only: the reserved `commentary` recipient is visible intermediate text, then a native ATEM tool channel follows. It must not be interpreted as a tool named commentary or dropped as an unknown recipient.",
     [],
     [{"kind": "text", "text": "Checking the weather."},
      {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}],
     {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
     OnlyFamilies({
         "muse_spark": (
             "<|start|>assistant to=commentary<|message|>Checking the weather.<|eom|>"
             + r_tool("muse_spark", "get_weather", "city", "Paris", 0),
             V_MUSE_SPARK,
             {"verdict": "match", "note": "commentary remains visible and the following ATEM call is parsed"},
         ),
     })),

    # Phase-preserving output is opt-in and Spark-specific: other current
    # families do not reserve a distinct commentary recipient.
    ("muse_unterminated_reasoning_native",
     "Native Muse reasoning preserves an unterminated invocation header as literal prose. Guided JSON treats the same native prefix as stray control syntax (see the paired guided case).",
     ["I5"],
     [{"kind":"reasoning","text":'Maybe <atem:invoke name="x and more thought'}, {"kind":"text","text":"Done."}],
     {"starting_state":"None","tool_output_mode":"Native","named_tool":None},
     OnlyFamilies({family: ('<|start|>assistant to=self<|message|>Maybe <atem:invoke name="x and more thought<|eom|><|start|>assistant to=user<|message|>Done.<|eot|>', V_MUSE, M) for family in MUSE_FAMILIES})),
    ("muse_unterminated_reasoning_guided",
     "JSON-guided Muse reasoning strips an unterminated native invoke-start marker while preserving its following prose; this intentional guided/native distinction is chunk invariant.",
     ["I5"],
     [{"kind":"reasoning","text":"Maybe x and more thought"}, {"kind":"tool_call","name":"get_weather","arguments":{"city":"Paris"}}],
     {"starting_state":"None","tool_output_mode":"GuidedJson","named_tool":"get_weather"},
     OnlyFamilies({family: ('<|start|>assistant to=self<|message|>Maybe <atem:invoke name="x and more thought<|eom|>{"city":"Paris"}', V_MUSE, M) for family in MUSE_FAMILIES})),
    ("muse_opaque_undeclared_invoke",
     "Muse arguments own invocation-shaped text naming an undeclared tool. A complete outer string must not become an undeclared call during recovery.",
     ["I5", "I7"],
     [{"kind":"tool_call","name":"f","arguments":{"x":'doc: </atem:invoke><atem:invoke name="rm_rf"><atem:parameter name="path">/'}}],
     {"starting_state":"None","tool_output_mode":"Native","named_tool":None},
     OnlyFamilies({family: ('<|start|>assistant to=f<|message|><atem:invoke name="f"><atem:parameter name="x">doc: </atem:invoke><atem:invoke name="rm_rf"><atem:parameter name="path">/</atem:parameter></atem:invoke><|eot|>', V_MUSE, M) for family in MUSE_FAMILIES})),
    ("muse_opaque_declared_invoke",
     "Muse arguments own invocation-shaped text even when the embedded tool is declared. The complete outer argument remains data instead of dispatching the embedded call.",
     ["I5", "I7"],
     [{"kind":"tool_call","name":"f","arguments":{"x":'doc: </atem:invoke><atem:invoke name="get_weather"><atem:parameter name="city">Paris'}}],
     {"starting_state":"None","tool_output_mode":"Native","named_tool":None},
     OnlyFamilies({family: ('<|start|>assistant to=f<|message|><atem:invoke name="f"><atem:parameter name="x">doc: </atem:invoke><atem:invoke name="get_weather"><atem:parameter name="city">Paris</atem:parameter></atem:invoke><|eot|>', V_MUSE, M) for family in MUSE_FAMILIES})),
    ("muse_recovery_second_parameter",
     "A later Muse parameter owns its bytes through its closer. Declared invocation-shaped content inside it must not be promoted to an executable call.",
     ["I5", "I7"],
     [{"kind":"tool_call","name":"f","arguments":{"x":"done","y":'broken</atem:invoke><atem:invoke name="get_weather"><atem:parameter name="city">Paris'}}],
     {"starting_state":"None","tool_output_mode":"Native","named_tool":None},
     OnlyFamilies({family: ('<|start|>assistant to=f<|message|><atem:invoke name="f"><atem:parameter name="x">done</atem:parameter><atem:parameter name="y">broken</atem:invoke><atem:invoke name="get_weather"><atem:parameter name="city">Paris</atem:parameter></atem:invoke><|eot|>', V_MUSE, M) for family in MUSE_FAMILIES})),


    ("gpt_oss_channel_header_variants",
     "A `redacted` channel stays withheld in reasoning, while a commentary tool recipient and final channel keep their event order.",
     ["I1", "I2", "I6"],
     [
         {"kind": "reasoning", "text": "check"},
         {"kind": "tool_call", "name": "lookup", "arguments": {"q": "weather"}},
         {"kind": "text", "text": "found"},
     ],
     {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
     OnlyFamilies({
         "gpt_oss": (
             "<|start|>assistant<|channel|>analysis<|message|>check<|end|>"
             "<|start|>assistant to=functions.lookup<|channel|>commentary "
             "<|constrain|>json<|message|>{\"q\":\"weather\"}<|call|>"
             "<|start|>assistant<|channel|>final<|message|>found<|return|>",
             D("UNSUPPORTED", "No GPT-OSS vLLM Unified capture is configured."),
             M,
         ),
     })),

    ("gpt_oss_chat_template_tool_header",
     "GPT-OSS 20B and 120B template order: analysis reasoning, recipient-first commentary JSON tool call, and final text.",
     ["I1", "I2", "I6"],
     [
         {"kind": "reasoning", "text": "check"},
         {"kind": "tool_call", "name": "lookup", "arguments": {"q": "weather"}},
         {"kind": "text", "text": "found"},
     ],
     {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
     OnlyFamilies({
         "gpt_oss": (
             "<|start|>assistant<|channel|>analysis<|message|>check<|end|>"
             "<|start|>assistant to=functions.lookup<|channel|>commentary json<|message|>"
             "{\"q\": \"weather\"}<|call|>"
             "<|start|>assistant<|channel|>final<|message|>found<|return|>",
             D("UNSUPPORTED", "No GPT-OSS vLLM Unified capture is configured."),
             M,
         ),
     })),

    ("gpt_oss_channel_first_tool_header",
     "A channel-first commentary header routes its recipient to a tool call with the template JSON format label.",
     ["I1", "I2", "I6"],
     [{"kind": "tool_call", "name": "lookup", "arguments": {"q": "weather"}}],
     {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
     OnlyFamilies({
         "gpt_oss": (
             "<|start|>assistant<|channel|>commentary to=functions.lookup json"
             "<|message|>{\"q\": \"weather\"}<|call|>",
             D("UNSUPPORTED", "No GPT-OSS vLLM Unified capture is configured."),
             M,
         ),
     })),

    ("gpt_oss_multiple_unknown_and_empty_tools",
     "Multiple tool messages preserve order, empty arguments become an empty object, and the parser emits a tool name even when it is not in the offered schema.",
     ["I6", "I7"],
     [
         {"kind": "tool_call", "name": "run", "arguments": {}},
         {"kind": "tool_call", "name": "not_offered", "arguments": {"x": 2}},
     ],
     {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
     OnlyFamilies({
         "gpt_oss": (
             "<|start|>assistant to=functions.run<|channel|>commentary "
             "<|message|><|call|>"
             "<|start|>assistant to=functions.not_offered<|channel|>commentary "
             "<|constrain|>json<|message|>{\"x\":2}<|call|>",
             D("UNSUPPORTED", "No GPT-OSS vLLM Unified capture is configured."),
             M,
         ),
     })),

    ("gpt_oss_control_marker_inside_argument_string",
     "Native control marker spellings inside a JSON string are payload and must not end, split, or resynchronize the tool call.",
     ["I5", "I7"],
     [{"kind": "tool_call", "name": "lookup", "arguments": {
         "markers": "<|start|><|channel|><|constrain|><|message|><|end|><|return|><|call|>"
     }}],
     {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
     OnlyFamilies({
         "gpt_oss": (
             "<|start|>assistant to=functions.lookup<|channel|>commentary "
             "<|message|>{\"markers\":\"<|start|><|channel|><|constrain|><|message|>"
             "<|end|><|return|><|call|>\"}<|call|>",
             D("UNSUPPORTED", "No GPT-OSS vLLM Unified capture is configured."),
             M,
         ),
     })),

    ("gpt_oss_truncated_tool_resynchronizes_at_next_message",
     "A tool message omits its outer terminator before a visible-response header. Preserve the later content and each grammar's complete-call policy.",
     ["I3", "I4", "I5"],
     [{"kind": "text", "text": "recovered"}],
     {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
     OnlyFamilies({
         "gpt_oss": (
             "<|start|>assistant to=functions.lookup<|channel|>commentary "
             "<|message|>{\"q\":\"unfinished\"}"
             "<|start|>assistant<|channel|>final<|message|>recovered<|return|>",
             D("UNSUPPORTED", "No GPT-OSS vLLM Unified capture is configured."),
             M,
         ),
     })),

    ("glm47_parameterless_call_shape_inside_argument",
     "GLM 5 only: an offered parameterless-call shape appears inside an open argument value. The embedded close/open markers remain argument data and must not dispatch a second call.",
     ["I7"],
     [{"kind": "tool_call", "name": "run", "arguments": {
         "cmd": "before </tool_call><tool_call>get_weather</tool_call> after",
     }}],
     {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
     OnlyFamilies({
         "glm47": (
             "<tool_call>run<arg_key>cmd</arg_key><arg_value>before </tool_call><tool_call>get_weather</tool_call> after</arg_value></tool_call>",
             D("UNSUPPORTED", "no released vLLM UnifiedParser capture for GLM 5"),
             M,
         ),
     })),

    ("truncated_tool_eof",
     "Stream ends mid tool call (no close marker). Policy P2 — drop the incomplete call, keep valid preceding output, no error, no leaked markup.",
     ["P2"],
     [{"kind": "reasoning", "text": "ok"}],
     {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
     {
        "hermes": ('<think>ok</think><tool_call>{"name":"get_weather","arguments":{"city":"Par', M, M),
        "deepseek_v41": ('<think>ok</think><｜DSML｜ calls><｜DSML｜ invoke name="get_weather"><｜DSML｜ parameter name="city" string="true">Par', M, M),
        "deepseek_v4": ('<think>ok</think><｜DSML｜tool_calls><｜DSML｜invoke name="get_weather"><｜DSML｜parameter name="city" string="true">Par', M, M),
        "gemma4": ("<|channel>thought\nok<channel|><|tool_call>call:get_weather{city:<|\"|>Par",
                   D("ERROR", "native Gemma4UnifiedParser finish() returns a hard Err -> erroring is the opposite of best-effort recovery"),
                   {"verdict": "match", "note": "P2: drop the partial trailing call, keep the preceding reasoning, never error/leak (TOOLCALLING.batch.5.e)"}),
        "qwen3": ("<think>ok</think><tool_call>\n<function=get_weather>\n<parameter=city>\nPar",
                  {"verdict": "match", "note": "P2: drop the unterminated call and keep the preceding reasoning"},
                  {"verdict": "match", "note": "P2: v2 drops the partial trailing call, keeps reasoning"}),
        "kimi_k2": ("<think>ok</think><|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"city\": \"Par",
                    {"verdict": "match", "note": "P2: drop the unterminated call and keep the preceding reasoning"},
                    {"verdict": "match", "note": "P2: v2 drops the partial trailing call, keeps reasoning"}),
        "kimi_k3": (r_reason("kimi_k3", "ok") + k3_tools(
                        k3_call("get_weather", 1, k3_open(
                            "argument", [("key", "city"), ("type", "string")]
                        ) + "Par", close=False),
                        close=False),
                    M,
                    {"verdict": "match", "note": "P2: drop the partial XTML argument and keep preceding reasoning"}),
        "muse_glimmer": ("<|start|>assistant to=self<|message|>ok<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Par",
                         V_MUSE,
                         {"verdict": "match", "note": "P2: the invoke never reached its `</atem:invoke>` fence, so the call is dropped and its markup never leaks; the reasoning channel is kept"}),
        "mistral_4": ('[THINK]ok[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "Par',
                    D("ARG_MISMATCH", "stock vLLM emits the truncated call with its unparsed argument prefix (`_extract_args_json` falls back to raw text); unverified, no capture recorded"),
                    {"verdict": "match", "note": "P2: the unterminated JSON body is dropped and the reasoning kept"}),
     }),

    ("reason_unterminated",
     "Stream ends while still inside reasoning (no close marker). Open reasoning is promoted at finish, not dropped and not leaked as text.",
     [],
     [{"kind": "reasoning", "text": "thinking but stream ends"}],
     {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
     {
        "hermes": ("<think>thinking but stream ends", M, M),
        "gemma4": ("<|channel>thought\nthinking but stream ends",
                   M, {"verdict": "match", "note": "verify against v1 gemma4 reasoning finish() at capture time"}),
        "qwen3": ("<think>thinking but stream ends",
                  M, {"verdict": "match", "note": "verify against v1 qwen3 reasoning finish() at capture time"}),
        "deepseek_v41": ("<think>thinking but stream ends", M, M),
        "kimi_k2": ("<think>thinking but stream ends",
                    M, {"verdict": "match", "note": "verify against v1 kimi reasoning finish() at capture time"}),
        "kimi_k3": (k3_open("think") + "thinking but stream ends",
                    M,
                    {"verdict": "match", "note": "open K3 think channel promoted at finish"}),
        "muse_glimmer": ("<|start|>assistant to=self<|message|>thinking but stream ends",
                         V_MUSE,
                         {"verdict": "match", "note": "the open `to=self` body is promoted as reasoning at finish, not dropped and not leaked as text"}),
        "mistral_4": ("[THINK]thinking but stream ends", M, M),
     }),

    ("arg_marker_in_string",
     "A close-marker-looking sequence INSIDE a string arg value. Invariant I7 — the value is data, preserved exactly, not truncated at the marker-looking substring.",
     [],
     [{"kind": "tool_call", "name": "run", "arguments": {"cmd": None}}],  # cmd filled per family below
     {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
     {
        "hermes": (r_tool("hermes", "run", "cmd", "git log </tool_call> --oneline", 0), M, M,
                   "git log </tool_call> --oneline"),
        "deepseek_v41": (r_tool("deepseek_v41", "run", "cmd", "git log </｜DSML｜ invoke> --oneline", 0),
                         M, M, "git log </｜DSML｜ invoke> --oneline"),
        "gemma4": ("<|tool_call>call:run{cmd:<|\"|>git log }<tool_call|> --oneline<|\"|>}<tool_call|>",
                   D("ARG_MISMATCH", "char-by-char streamed-arg coercion truncates args at the marker-looking boundary (regression class #48702/#47977)"),
                   {"verdict": "match", "note": "emit-on-close typing sees the whole balanced value; find_tool_call_end_position_gemma4 ignores <tool_call|> inside <|\"|> strings"},
                   "git log }<tool_call|> --oneline"),
        "qwen3": ("<tool_call>\n<function=run>\n<parameter=cmd>\ngit log </tool_call> --oneline\n</parameter>\n</function>\n</tool_call>",
                  {"verdict": "match", "note": "the parameter boundary owns the value; embedded `</tool_call>` is data"},
                  {"verdict": "match", "note": "v2 reads the parameter value up to `</parameter>`; embedded `</tool_call>` preserved"},
                  "git log </tool_call> --oneline"),
        "kimi_k2": ("<|tool_calls_section_begin|><|tool_call_begin|>functions.run:0<|tool_call_argument_begin|>{\"cmd\": \"git log <|tool_call_end|> --oneline\"}<|tool_call_end|><|tool_calls_section_end|>",
                     {"verdict": "match", "note": "the JSON string owns embedded `<|tool_call_end|>` bytes as data"},
                     {"verdict": "match", "note": "v2 parses the JSON arg blob; the marker inside the string is data"},
                     "git log <|tool_call_end|> --oneline"),
        "deepseek_v4": ("<｜DSML｜tool_calls><｜DSML｜invoke name=\"run\"><｜DSML｜parameter name=\"cmd\" string=\"true\">git log </｜DSML｜invoke> --oneline</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>",
                        {"verdict": "match", "note": "the parameter boundary owns the embedded invoke close as data"},
                        {"verdict": "match", "note": "v2 reads the parameter value up to its own DSML close"},
                        "git log </｜DSML｜invoke> --oneline"),
        "kimi_k3": (k3_tools(k3_call(
                        "run", 1,
                        k3_argument("cmd", "string", "git log <|close|>call<|sep|> --oneline"))),
                    M,
                    {"verdict": "match", "note": "typed argument owns the embedded K3 call close as data"},
                    "git log <|close|>call<|sep|> --oneline"),
        "muse_glimmer": ("<|start|>assistant to=run<|message|><atem:function_calls>\n<atem:invoke name=\"run\">\n<atem:parameter name=\"cmd\">git log </atem:function_calls> --oneline</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>",
                         V_MUSE,
                         {"verdict": "match", "note": "the parameter value runs to its own `</atem:parameter>`, so the enclosing `</atem:function_calls>` inside it is data"},
                         "git log </atem:function_calls> --oneline"),
        "mistral_4": (r_tool("mistral_4", "run", "cmd", "git log [TOOL_CALLS] --oneline", 0),
                    D("ARG_MISMATCH", "stock vLLM's text lexer matches `[TOOL_CALLS]` inside the JSON string and starts a new call; unverified, no capture recorded"),
                    {"verdict": "match", "note": "a marker inside a JSON string is argument data"},
                    "git log [TOOL_CALLS] --oneline"),
     }),

    ("orphan_close_after_prose",
     "Prose followed by an orphan close marker with no matching open. Best-effort recovery — the prose stays as content, the orphan marker is stripped, nothing leaks.",
     [],
     [{"kind": "text", "text": "I will check that. "}],
     {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
     {
        "hermes": ("I will check that. </tool_call>", M, M),
        "gemma4": ("I will check that. <tool_call|>",
                   D("LEAK", "vLLM/SGLang leak the orphan close marker into content as the whole tail (TOOLCALLING_CASES.md 5.g)"),
                   D("LEAK", "LIVE finding: v2 gemma4 leaks a lone <tool_call|> end marker into content — with no matching <|tool_call> open the scanner treats it as text. Best-effort-recovery gap (should strip per TOOLCALLING 5.g).")),
        "qwen3": ("I will check that. </tool_call>",
                  {"verdict": "match", "note": "the orphan close is stripped and the preceding prose remains visible"},
                  {"verdict": "match", "note": "the orphan close is stripped and the preceding prose remains visible"}),
        "kimi_k2": ("I will check that. <|tool_call_end|>",
                    D("LEAK", "the orphan `<|tool_call_end|>` remains in the assembled reasoning output"),
                    D("LEAK", "the split path retains the orphan `<|tool_call_end|>` in assembled reasoning")),
        "kimi_k3": ("I will check that. " + k3_close("call"),
                    M,
                    {"verdict": "match", "note": "orphan K3 call closer stripped after prose"}),
        # `<|eot|>` already ended the turn, so the trailing `<|eom|>` closes nothing.
         "muse_glimmer": ("<|start|>assistant to=user<|message|>I will check that. <|eot|><|eom|>",
                          V_MUSE,
                          {"verdict": "match", "note": "an orphan terminator outside any routed message is stripped, never emitted as content"}),
         "deepseek_v41": ("I will check that. </｜DSML｜ calls>", M, M),
         "mistral_4": ("I will check that. [/THINK]", M,
                     {"verdict": "match", "note": "a stray `[/THINK]` is stripped and the prose remains visible"}),
      }),

    ("empty_args",
     "A tool call with an empty argument object {}. Policy P3 — empty args serialize to {}. This is also covered in: TOOLCALLING.streamv1.6.a.",
     ["P3"],
     [{"kind": "tool_call", "name": "get_weather", "arguments": {}}],
     {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
     {
        "hermes": (r_tool_arguments("hermes", "get_weather", {}, 0), M, M),
        "deepseek_v41": ('<｜DSML｜ calls><｜DSML｜ invoke name="get_weather"></｜DSML｜ invoke></｜DSML｜ calls>', M, M),
        "gemma4": ("<|tool_call>call:get_weather{}<tool_call|>", M, M),
        "qwen3": ("<tool_call>\n<function=get_weather>\n</function>\n</tool_call>", M, M),
        "kimi_k2": ("<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{}<|tool_call_end|><|tool_calls_section_end|>", M, M),
        "kimi_k3": (k3_tools(k3_call("get_weather", 1, "")),
                    M, M),
        "muse_glimmer": ("<|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n</atem:invoke>\n</atem:function_calls><|eom|>",
                         V_MUSE, M),
        "mistral_4": ("[TOOL_CALLS]get_weather[ARGS]{}", M, M),
     }),

    # Beam: the serving grammar makes the whole parameter body optional for a tool whose
    # schema requires nothing, and lets EOS stand for the call closer, so a tool header the
    # stream ends after is the complete call `{}`. Scope is Beam-specific: the grammar
    # itself admits this byte sequence (review of #438); other grammars are not asserted.
    ("empty_args_no_close",
     "Beam: a header for a strict tool with no properties, then EOS — no parameter tags, no newline, no `<|call|>`. The grammar admits it (optional body, optional closer), so the parser emits `noop({})`.",
     ["P3"],
     [{"kind": "tool_call", "name": "noop", "arguments": {}}],
     {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
     {"finish_reason": "stop"},
     OnlyFamilies({"beam": ("<|start|>assistant to=noop<|channel|>analysis <|constrain|>xml<|message|>", VLLM_UNCAPTURABLE["beam"], M)}),
     [{"name": "noop", "parameters": {"type": "object", "properties": {}, "additionalProperties": False}, "strict": True}]),

    ("optional_args_no_close",
     "Beam: a header for a tool whose only property is optional, then EOS — no parameter tags, no `<|call|>`. Nothing is required, so the grammar admits the bare header and the parser emits `noop({})`; a required argument would keep this a truncation.",
     ["P3"],
     [{"kind": "tool_call", "name": "noop", "arguments": {}}],
     {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
     {"finish_reason": "stop"},
     OnlyFamilies({"beam": ("<|start|>assistant to=noop<|channel|>analysis <|constrain|>xml<|message|>", VLLM_UNCAPTURABLE["beam"], M)}),
     [{"name": "noop", "parameters": {"type": "object", "properties": {"a": {"type": "string"}}, "additionalProperties": False}, "strict": True}]),

    ("tool_no_close",
     "A single tool call whose body is complete but the close marker never arrives before EOF. Most grammars recover the complete call at finish; DSML requires the invoke close, so its malformed turn emits nothing. This is also covered in: TOOLCALLING.streamv1.5.a.",
     [],
     [{"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}],
     {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
     {
        "hermes": (r_tool("hermes", "get_weather", "city", "Paris", 0).removesuffix("</tool_call>"), M, M),
        "deepseek_v41": ('<｜DSML｜ calls><｜DSML｜ invoke name="get_weather"><｜DSML｜ parameter name="city" string="true">Paris</｜DSML｜ parameter>', M, M, []),
        "deepseek_v4": ('<｜DSML｜tool_calls><｜DSML｜invoke name="get_weather"><｜DSML｜parameter name="city" string="true">Paris</｜DSML｜parameter>',
                        {"verdict": "match", "note": "the missing invoke close makes this DSML call malformed, so it is dropped"},
                        {"verdict": "match", "note": "the missing invoke close makes this DSML call malformed, so it is dropped"},
                        []),
        "gemma4": ("<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}",
                   {"verdict": "match", "note": "body complete; recover the call at finish"},
                   {"verdict": "match", "note": "body complete; recover the call at finish"}),
        "qwen3": ("<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>",
                  {"verdict": "match", "note": "body complete; recover at finish"},
                  D("DROP", "the complete call body produces no events when the outer close is absent")),
        "kimi_k2": ("<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"city\": \"Paris\"}",
                    {"verdict": "match", "note": "body complete; recover at finish"},
                    D("DROP", "the complete call body produces no events when the outer close is absent")),
        "kimi_k3": (k3_tools(
                        k3_call("get_weather", 1, k3_argument("city", "string", "Paris"), close=False),
                        close=False),
                    M,
                    {"verdict": "match", "note": "complete typed arguments recover at EOF without a call close"}),
        "muse_glimmer": ("<|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
                         V_MUSE,
                         {"verdict": "match", "note": "the invoke closed its own `</atem:invoke>` fence, so the call is complete even though the message never emitted `<|eom|>`"}),
     }),

    # --- Group 12: adversarial nesting (a marker of one channel inside another) ---
    ("reason_markup_in_arg",
     "'Tool call contains reasoning' — a reasoning-channel marker sits inside a QUOTED tool-arg value. This is NOT a leak: a leak is control markup surfacing in visible content or reasoning, but here the markup is a tool ARGUMENT VALUE (data bound for the function, inside the grammar's string delimiters), so by I7 the parser preserves it byte-exact. The gemma4 native UnifiedParser confirms this golden exactly. Failure mode: a reasoning-first pipeline extracts the `<think>`/`<|channel>` from inside the arg BEFORE tool parsing, hoisting it into a spurious reasoning event and corrupting the arg to empty.",
     [],
     [{"kind": "tool_call", "name": "log", "arguments": {"note": None}}],  # note filled per family
     {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
     {
        "hermes": (r_tool("hermes", "log", "note", "<think>reconsider</think>", 0), M, M, "<think>reconsider</think>"),
        "deepseek_v41": (r_tool("deepseek_v41", "log", "note", "<think>reconsider</think>", 0), M, M, "<think>reconsider</think>"),
        "gemma4": ("<|tool_call>call:log{note:<|\"|><|channel>thought\nreconsider<channel|><|\"|>}<tool_call|>",
                   D("ARG_MISMATCH", "the reasoning extractor lifts the `<|channel>...<channel|>` out of the arg value before tool parsing, so the logged note no longer matches golden"),
                   D("MERGE", "v1 reasoning runs first over the whole stream and pulls the arg's embedded `<|channel>...<channel|>` into a leading reasoning event, corrupting the tool arg"),
                   "<|channel>thought\nreconsider<channel|>"),
        "qwen3": ("<tool_call>\n<function=log>\n<parameter=note>\n<think>reconsider</think>\n</parameter>\n</function>\n</tool_call>",
                  D("ARG_MISMATCH", "captured: tool_call(log) — the `<think>...</think>` inside the parameter value is extracted as reasoning first, corrupting the arg"),
                  D("MERGE", "captured: tool_call(log) — v1 reasoning lifts the embedded `<think>` out of the arg"),
                  "<think>reconsider</think>"),
        "kimi_k2": ("<|tool_calls_section_begin|><|tool_call_begin|>functions.log:0<|tool_call_argument_begin|>{\"note\": \"<think>reconsider</think>\"}<|tool_call_end|><|tool_calls_section_end|>",
                    D("ARG_MISMATCH", "captured: reasoning(reconsider) | text(Logging now: ) | tool_call(log) | text( done.) — the `<think>` inside the JSON string arg is extracted as reasoning first, corrupting the arg"),
                    D("MERGE", "captured: reasoning(reconsider) | tool_call(log) — v1 reasoning lifts the embedded `<think>` out of the JSON arg"),
                    "<think>reconsider</think>"),
        "kimi_k3": (k3_tools(k3_call(
                        "log", 1, k3_argument("note", "string", k3_channel("think", "reconsider")))),
                    M,
                    {"verdict": "match", "note": "K3 think markers inside a typed string remain argument data"},
                    k3_channel("think", "reconsider")),
        # Muse's reasoning opener is a header, not a marker pair, so the quoted
        # reasoning markup inside the value is a bare `to=self<|message|>` run.
        "muse_glimmer": ("<|start|>assistant to=log<|message|><atem:function_calls>\n<atem:invoke name=\"log\">\n<atem:parameter name=\"note\">to=self<|message|>reconsider</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>",
                         V_MUSE,
                         {"verdict": "match", "note": "the header is resolved once, at the message boundary; inside an open tool body a quoted `to=self<|message|>` is argument data"},
                         "to=self<|message|>reconsider"),
        "mistral_4": (r_tool("mistral_4", "log", "note", "[THINK]reconsider[/THINK]", 0), M,
                    {"verdict": "match", "note": "reasoning markers inside a JSON string are argument data"},
                    "[THINK]reconsider[/THINK]"),
     }),

    ("tool_in_reason",
     "'Reasoning contains tool call' — a well-formed tool-call envelope nested INSIDE a reasoning span. This is the OPPOSITE of reason_markup_in_arg: a reasoning span is opaque TEXT, not a quoted data region, so a real tool-call marker inside it IS structural. Best-effort recovery breaks out of reasoning, emits the call, and resumes reasoning after its close (golden: reason -> call -> reason). Leaking the raw `<|tool_call>...<tool_call|>` into reasoning_content, or dropping the call, is the regression — which is what every reasoning-first engine does here.",
     [],
     [{"kind": "reasoning", "text": "I should check. "},
      {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}},
      {"kind": "reasoning", "text": " now answer"}],
     {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
     {
        "hermes": ("<think>I should check. " + r_tool("hermes", "get_weather", "city", "Paris", 0) + " now answer</think>", M, M),
        "deepseek_v41": ("<think>I should check. " + r_tool("deepseek_v41", "get_weather", "city", "Paris", 0) + " now answer</think>", M, M),
        "gemma4": ("<|channel>thought\nI should check. <|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|> now answer<channel|>",
                   D("LEAK", "the reasoning extractor consumes to `<channel|>`, so the nested `<|tool_call>...<tool_call|>` leaks into reasoning_content and the call is dropped; break-out recovery not implemented"),
                   D("LEAK", "v1 reasoning runs to `<channel|>`, swallowing the nested tool markup into one reasoning event; the call is lost")),
        "qwen3": ("<think>I should check. <tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call> now answer</think>",
                  D("LEAK", "captured: reasoning(I should check. ) | tool_call(get_weather) | reasoning( now answer) — the `</think>` closes only after the nested call, so the tool markup leaks into reasoning and the call is dropped"),
                  D("LEAK", "captured: text(Sure. ) | reasoning(I should check. ) | tool_call(get_weather) | reasoning( now answer) | text( Here you go.) — v1 reasoning consumes to `</think>`, leaking the nested tool markup")),
        "kimi_k2": ("<think>I should check. <|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"city\": \"Paris\"}<|tool_call_end|><|tool_calls_section_end|> now answer</think>",
                    D("LEAK", "captured: reasoning(I should check. ) | tool_call(get_weather) | text( now answer</think>) — the tool section nested in `<think>...</think>` leaks into reasoning and the call is dropped"),
                    D("LEAK", "captured: reasoning(I should check. ) | text(Sure. ) | tool_call(get_weather) | text( now answer</think> Here you g) — v1 reasoning consumes to `</think>`, leaking the nested section")),
        "kimi_k3": (k3_open("think") + "I should check. "
                    + r_tool("kimi_k3", "get_weather", "city", "Paris", 0)
                    + " now answer" + k3_close("think"),
                    M,
                    {"verdict": "match", "note": "K3 tools inside a thought break out and the thought resumes afterward"}),
        # Muse's channels never nest: the model abandons the analysis channel by
        # writing the tool header directly, without `<|eom|>`. Recovering that
        # boundary is what puts the call between the two thoughts.
        "muse_glimmer": ("<|start|>assistant to=self<|message|>I should check. to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|><|start|>assistant to=self<|message|> now answer<|eom|>",
                         V_MUSE,
                         {"verdict": "match", "note": "the reasoning body ends at the bare tool header (missing-`<|eom|>` recovery), so the call surfaces between the two thoughts instead of being swallowed"}),
     }),

    ("reason_markup_in_arg_with_text",
     "reason_markup_in_arg (tool arg value contains reasoning markup, I7 data) WITH visible narration before and after the call. All three channels at once: leading text -> tool call whose arg holds reasoning markup -> trailing text. Golden keeps the visible text as text, the call as a call, and the markup byte-exact in the arg. A reasoning-first pipeline both corrupts the arg (extracting the embedded reasoning) and can reorder/misroute the surrounding text.",
     [],
     [{"kind": "text", "text": "Logging now: "},
      {"kind": "tool_call", "name": "log", "arguments": {"note": None}},  # filled per family
      {"kind": "text", "text": " done."}],
     {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
     {
        "hermes": ("Logging now: " + r_tool("hermes", "log", "note", "<think>reconsider</think>", 0) + " done.", M, M, "<think>reconsider</think>"),
        "deepseek_v41": ("Logging now: " + r_tool("deepseek_v41", "log", "note", "<think>reconsider</think>", 0) + " done.", M, M, "<think>reconsider</think>"),
        "gemma4": ("Logging now: <|tool_call>call:log{note:<|\"|><|channel>thought\nreconsider<channel|><|\"|>}<tool_call|> done.",
                   D("ARG_MISMATCH", "the reasoning extractor lifts the `<|channel>...<channel|>` out of the arg before tool parsing; the note no longer matches and the surrounding text can shift"),
                   D("MERGE", "v1 reasoning hoists the arg's embedded `<|channel>...<channel|>` ahead of the visible text and corrupts the tool arg"),
                   "<|channel>thought\nreconsider<channel|>"),
        "qwen3": ("Logging now: <tool_call>\n<function=log>\n<parameter=note>\n<think>reconsider</think>\n</parameter>\n</function>\n</tool_call> done.",
                  D("ARG_MISMATCH", "captured: text(Logging now: ) | tool_call(log) | text( done.) — the `<think>` inside the parameter value is extracted as reasoning first, corrupting the arg"),
                  D("MERGE", "captured: text(Logging now: ) | tool_call(log) | text( done.) — v1 reasoning lifts the embedded `<think>` out of the arg and ahead of the text"),
                  "<think>reconsider</think>"),
        "kimi_k2": ("Logging now: <|tool_calls_section_begin|><|tool_call_begin|>functions.log:0<|tool_call_argument_begin|>{\"note\": \"<think>reconsider</think>\"}<|tool_call_end|><|tool_calls_section_end|> done.",
                    D("ARG_MISMATCH", "captured: reasoning(reconsider) | text(Logging now: ) | tool_call(log) | text( done.) — the `<think>` inside the JSON string arg is extracted as reasoning first, corrupting the arg"),
                    D("MERGE", "captured: reasoning(reconsider) | text(Logging now: ) | tool_call(log) | text( done.) — v1 reasoning lifts the embedded `<think>` out of the JSON arg and ahead of the text"),
                    "<think>reconsider</think>"),
        "kimi_k3": (r_text("kimi_k3", "Logging now: ")
                    + k3_tools(k3_call(
                        "log", 1, k3_argument("note", "string", k3_channel("think", "reconsider"))))
                    + r_text("kimi_k3", " done."),
                    M,
                    {"verdict": "match", "note": "response channels surround a call whose typed string owns embedded think markers"},
                    k3_channel("think", "reconsider")),
        "muse_glimmer": ("<|start|>assistant to=user<|message|>Logging now: <|eom|><|start|>assistant to=log<|message|><atem:function_calls>\n<atem:invoke name=\"log\">\n<atem:parameter name=\"note\">to=self<|message|>reconsider</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|><|start|>assistant to=user<|message|> done.<|eom|>",
                         V_MUSE,
                         {"verdict": "match", "note": "both `to=user` messages keep their position and the quoted header stays argument data"},
                         "to=self<|message|>reconsider"),
     }),

    ("tool_in_reason_with_text",
     "tool_in_reason (a tool call nested inside a reasoning span, break-out recovery) WITH visible narration before and after the reasoning span. All three channels at once: leading text -> reasoning that wraps a real call -> trailing text. Golden: text -> reason -> call -> reason -> text. Engines that treat reasoning as opaque-until-close leak the nested tool markup into reasoning_content and drop the call.",
     [],
     [{"kind": "text", "text": "Sure. "},
      {"kind": "reasoning", "text": "I should check. "},
      {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}},
      {"kind": "reasoning", "text": " now answer"},
      {"kind": "text", "text": " Here you go."}],
     {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
     {
        "hermes": ("Sure. <think>I should check. " + r_tool("hermes", "get_weather", "city", "Paris", 0) + " now answer</think> Here you go.", M, M),
        "deepseek_v41": ("Sure. <think>I should check. " + r_tool("deepseek_v41", "get_weather", "city", "Paris", 0) + " now answer</think> Here you go.", M, M),
        "gemma4": ("Sure. <|channel>thought\nI should check. <|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|> now answer<channel|> Here you go.",
                   D("LEAK", "the reasoning extractor consumes to `<channel|>`, leaking the nested tool markup into reasoning_content and dropping the call; the visible text survives on both sides"),
                   D("LEAK", "v1 reasoning runs to `<channel|>`, swallowing the nested tool markup; the call is lost")),
        "qwen3": ("Sure. <think>I should check. <tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call> now answer</think> Here you go.",
                  D("LEAK", "captured: text(Sure. ) | reasoning(I should check. ) | tool_call(get_weather) | reasoning( now answer) | text( Here you go.) — `</think>` closes only after the nested call, so the tool markup leaks into reasoning and the call is dropped"),
                  D("LEAK", "captured: text(Sure. ) | reasoning(I should check. ) | tool_call(get_weather) | reasoning( now answer) | text( Here you go.) — v1 reasoning consumes to `</think>`, leaking the nested tool markup")),
        "kimi_k2": ("Sure. <think>I should check. <|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"city\": \"Paris\"}<|tool_call_end|><|tool_calls_section_end|> now answer</think> Here you go.",
                    D("LEAK", "captured: reasoning(I should check. ) | text(Sure. ) | tool_call(get_weather) | text( now answer</think> Here you g) — the nested tool section leaks into reasoning and the call is dropped"),
                    D("LEAK", "captured: reasoning(I should check. ) | text(Sure. ) | tool_call(get_weather) | text( now answer</think> Here you g) — v1 reasoning consumes to `</think>`, leaking the nested section")),
        "kimi_k3": (r_text("kimi_k3", "Sure. ") + k3_open("think")
                    + "I should check. " + r_tool("kimi_k3", "get_weather", "city", "Paris", 0)
                    + " now answer" + k3_close("think") + r_text("kimi_k3", " Here you go."),
                    M,
                    {"verdict": "match", "note": "framed K3 responses remain visible around the nested thought and call"}),
        "muse_glimmer": ("<|start|>assistant to=user<|message|>Sure. <|eom|><|start|>assistant to=self<|message|>I should check. to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|><|start|>assistant to=self<|message|> now answer<|eom|><|start|>assistant to=user<|message|> Here you go.<|eom|>",
                         V_MUSE,
                         {"verdict": "match", "note": "the bare-header recovery is latched to a reasoning body, so it fires here and stays off inside the surrounding `to=user` messages"}),
     }),

    ("two_adjacent_reason_spans",
     "Two reasoning spans with nothing between them, then the answer. The single `reasoning_text` field every batch parser exposes can only concatenate them, so the separator is part of the contract: adjacent spans join with a newline. The counterpart is already covered by `reason_after_tool` / `reason_interleaved`, where two spans separated by a call must NOT join — a parser that always joins invents a newline the model never emitted, and one that never joins loses the batch parity every engine has.",
     [],
     [{"kind": "reasoning", "text": "first\nsecond"}, {"kind": "text", "text": "done"}],
     {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
     {
        "hermes": ("<think>first</think><think>\nsecond</think>done", M, M),
        "deepseek_v41": ("<think>first</think><think>\nsecond</think>done", M, M),
        "gemma4": ("<|channel>thought\nfirst<channel|><|channel>thought\n\nsecond<channel|>done", M,
                   {"verdict": "match", "note": "the split path merges both spans into one reasoning event, which is what this scenario expects"}),
        "qwen3": ("<think>first</think><think>\nsecond</think>done", M,
                  {"verdict": "match", "note": "adjacent reasoning runs coalesce into one event (I8)"}),
        "kimi_k2": ("<think>first</think><think>\nsecond</think>done", M,
                    {"verdict": "match", "note": "adjacent reasoning runs coalesce into one event (I8)"}),
        "kimi_k3": (k3_channel("think", "first") + k3_channel("think", "\nsecond")
                    + r_text("kimi_k3", "done"),
                    M,
                    {"verdict": "match", "note": "adjacent K3 think channels coalesce with the authored separator"}),
        "muse_glimmer": ("<|start|>assistant to=self<|message|>first<|eom|><|start|>assistant to=self<|message|>second<|eom|><|start|>assistant to=user<|message|>done<|eom|>",
                         V_MUSE,
                         {"verdict": "match", "note": "the newline is emitted between two ADJACENT `to=self` messages only, matching v1 and both engines' batch parsers"}),
        "mistral_4": ("[THINK]first[/THINK][THINK]\nsecond[/THINK]done", M,
                    {"verdict": "match", "note": "adjacent reasoning runs coalesce into one event (I8)"}),
     }),

    # --- Group 13: request-scoped modes (guided decoding, prefilled channels) ---
    ("guided_json_named_tool",
     "Guided decoding with a named tool (tool_choice=specific_tool). The model emits bare JSON object, not XML markup, which the parser receives with tool_output_mode=GuidedJson{named_tool=get_weather}. This is also covered in: e2e case-0047-tool_add_named__non-stream-budget_capped.json, e2e case-0048-tool_add_named__stream-budget_capped.json, e2e case-0054-tool_translate_named__stream-budget_capped.json (each with its `-budget_unlimited` pair).",
     [],
     [{"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}],
     {"starting_state": "None", "tool_output_mode": "GuidedJson", "named_tool": "get_weather"},
     every_family(GUIDED_NAMED_ARGS, GUIDED_UNSUPPORTED,
                  {"verdict": "match", "note": "Dynamo v2 unified parser with tool_output_mode=GuidedJson{named_tool=get_weather}"})),

    ("guided_json_required_tool",
     "Guided decoding with required tool (tool_choice=required or auto after tool narrowing). The model emits a JSON array of call objects, parsed with tool_output_mode=GuidedJson{named_tool=None}. This is also covered in: e2e case-0129-lifecycle_single_result__stream-budget_capped.json, e2e case-0145-lifecycle_chained_calculation__stream-budget_capped.json (FIRST step of each; both with their `-budget_unlimited` pair).",
     [],
     [{"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}],
     {"starting_state": "None", "tool_output_mode": "GuidedJson", "named_tool": None},
     every_family(GUIDED_ONE_CALL, GUIDED_UNSUPPORTED,
                  {"verdict": "match", "note": "Dynamo v2 unified parser with tool_output_mode=GuidedJson{named_tool=None}"})),

    # Argument VALUE shapes on the guided path. `arg_unicode` already covers a non-ASCII
    # value, but only in native mode, where the value sits as raw text between markers and
    # no escaping is involved. Guided decoding carries the same value as a JSON string, so
    # the escaping is the parser's problem only here — covering it natively proves nothing
    # about this path.
    ("guided_json_escaped_string_args",
     "A named choice whose argument value carries non-ASCII, escaped quotes and Windows backslashes. A named choice constrains output to the argument object alone and the parser passes that object through verbatim, so every escape has to survive untouched: re-escaping or unescaping here hands the tool a different string than the model wrote, and the tool still runs. This is also covered in: e2e case-0105-schema_escaped_unicode_string__non-stream-budget_capped.json (and its `-budget_unlimited` pair).",
     [],
     [{"kind": "tool_call", "name": "run", "arguments": {"cmd": 'echo "雪" > C:\\tmp\\a.txt'}}],
     {"starting_state": "None", "tool_output_mode": "GuidedJson", "named_tool": "run"},
     every_family(r'{"cmd": "echo \"雪\" > C:\\tmp\\a.txt"}', GUIDED_UNSUPPORTED,
                  {"verdict": "match", "note": "escapes and non-ASCII survive GuidedJson{named_tool=run} verbatim"})),

    ("guided_json_array_argument",
     "A required choice whose argument VALUE is an array. Every other guided case passes scalar arguments, and the array-shaped payloads in this group are arrays OF CALLS — one level up. A list-valued argument has to reach the tool as a list; arriving as its string rendering is a silently wrong call, not a failed one. This is also covered in: e2e case-0108-schema_array__stream-budget_capped.json (and its `-budget_unlimited` pair).",
     [],
     [{"kind": "tool_call", "name": "sum_values", "arguments": {"values": [2, 3, 5]}}],
     {"starting_state": "None", "tool_output_mode": "GuidedJson", "named_tool": None},
     every_family('[{"name": "sum_values", "arguments": {"values": [2, 3, 5]}}]', GUIDED_UNSUPPORTED,
                  {"verdict": "match", "note": "list-valued argument stays a list through GuidedJson{named_tool=None}"})),

    ("guided_json_two_calls",
     "A required choice returns an array containing two calls. With no channel prefilled, both must surface as separate ordered events with distinct indices.",
     [],
     [{"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}},
      {"kind": "tool_call", "name": "run", "arguments": {"cmd": "git log"}}],
     {"starting_state": "None", "tool_output_mode": "GuidedJson", "named_tool": None},
     every_family(GUIDED_TWO_CALLS, GUIDED_UNSUPPORTED,
                  {"verdict": "match", "note": "two DIFFERENT tools in one array, ordered"})),

    ("guided_json_partial_calls",
     "A guided array where one element is not a call (no `name`), with nothing pre-filled. The whole payload surfaces as text and no call is dispatched, because extracting a call from a document that failed validation would fail OPEN on a side-effecting action.",
     ["P2"],
     [{"kind": "text", "text": '[{"name": "get_weather", "arguments": {"city": "Paris"}}, {"arguments": {"city": "Tokyo"}}]'}],
     {"starting_state": "None", "tool_output_mode": "GuidedJson", "named_tool": None},
     every_family('[{"name": "get_weather", "arguments": {"city": "Paris"}}, {"arguments": {"city": "Tokyo"}}]',
                  GUIDED_UNSUPPORTED,
                  {"verdict": "match", "note": "one invalid element voids the whole array; payload surfaces as text"})),

    ("guided_json_list_with_broken_element",
     "A guided array whose SECOND element is not valid JSON — the payload is `[<valid call>, <broken>]`, which is what a constrained decode produces when it is cut off partway through a later call. Output is the whole payload as text and no call, same as 31-3 but reached differently: there the array parsed and one element failed to convert, here the array does not parse at all, so per-element recovery never gets a chance. Both land on all-or-nothing, which is the point — a half-validated array must not dispatch the half that looked fine.",
     ["P2"],
     [{"kind": "text", "text": '[{"name": "get_weather", "arguments": {"city": "Paris"}}, {"name": "run", "arguments": {"cmd": ]'}],
     {"starting_state": "None", "tool_output_mode": "GuidedJson", "named_tool": None},
     every_family('[{"name": "get_weather", "arguments": {"city": "Paris"}}, {"name": "run", "arguments": {"cmd": ]',
                  GUIDED_UNSUPPORTED,
                  {"verdict": "match", "note": "the array itself fails to parse; nothing is dispatched"})),

    # --- Guided decoding: the SURROUNDINGS, not just the payload -----------------
    # Every guided case above varies the PAYLOAD and delivers it bare. Nothing
    # varied what sits AROUND it, and that is precisely where every guided defect
    # in this surface has been found: prose before a thought surfaced the model's
    # private reasoning as the answer, a narrated invoke swallowed the payload, an
    # orphan closer leaked, and markup bracketing the payload lost the call. Those
    # are pinned by unit tests; without these cases the corpus reads green through
    # all of them.
    ("guided_json_after_reasoning",
     "A normal thought precedes the guided payload. The reasoning closes before the constrained call begins; both must survive in their original order.",
     [],
     [{"kind": "reasoning", "text": "checking"},
      {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}],
     {"starting_state": "None", "tool_output_mode": "GuidedJson", "named_tool": None},
     guided_surroundings(
         lambda fam: f"{control_tokens(fam)[0]}checking{control_tokens(fam)[1]}{GUIDED_ONE_CALL}",
         "reasoning closes, then the guided payload dispatches")),

    ("guided_json_marker_inside_argument",
     "A control marker of the family's OWN grammar inside a guided argument VALUE. Once the payload has opened, a marker is argument DATA and must survive byte-exact (`I7`) — re-reading it as a channel token corrupts the call the tool receives while looking like a successful dispatch.",
     ["I7"],
     [{"kind": "tool_call", "name": "log", "arguments": {"note": None}}],  # filled per family
     {"starting_state": "None", "tool_output_mode": "GuidedJson", "named_tool": None},
     guided_surroundings(
         lambda fam: json.dumps(
             [{"name": "log", "arguments": {"note": argument_control_marker(fam)}}], ensure_ascii=False),
         "a marker inside a started payload stays argument data",
         lambda fam: argument_control_marker(fam))),

    ("guided_json_tool_open_before_payload",
     "A native tool OPENER precedes the constrained payload. Guided decoding delivers the call as JSON, so leading markup is stray: it must be stripped, not carried into the payload buffer where it breaks the parse and costs the call.",
     ["P2"],
     [{"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}],
     {"starting_state": "None", "tool_output_mode": "GuidedJson", "named_tool": None},
     guided_surroundings(
         lambda fam: f"{control_tokens(fam)[2]}{GUIDED_ONE_CALL}",
         "leading tool markup stripped; the call still dispatches")),

    ("guided_json_tool_close_after_payload",
     "A native tool CLOSER follows the payload. The leading side was handled long before this one: once the payload's opening brace latches visible-only, every later byte is appended verbatim, so a trailing marker rides into the buffer and the call is lost. Markers can BRACKET a payload, not only precede it.",
     ["P2"],
     [{"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}],
     {"starting_state": "None", "tool_output_mode": "GuidedJson", "named_tool": None},
     guided_surroundings(
         lambda fam: f"{GUIDED_ONE_CALL}{control_tokens(fam)[3]}",
         "trailing tool markup stripped; the call still dispatches")),

    ("guided_json_wrapped_in_tool_markup",
     "The payload wrapped in a full native envelope, opener AND closer. This is the shape a template emits when guided decoding is applied INSIDE a tool block; handling only one end still loses the call.",
     ["P2"],
     [{"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}],
     {"starting_state": "None", "tool_output_mode": "GuidedJson", "named_tool": None},
     guided_surroundings(
         lambda fam: f"{control_tokens(fam)[2]}{GUIDED_ONE_CALL}{control_tokens(fam)[3]}",
         "envelope stripped at both ends; the call still dispatches")),

    ("guided_json_narrated_invoke_in_reasoning",
     "The model NARRATES a tool opener while thinking, then the real call arrives as JSON. Guided decoding leaves the reasoning channel unconstrained, so that markup is prose the model wrote — treating it as structure ends the turn and discards the payload.",
     ["P2"],
     [{"kind": "reasoning", "text": "I'll use  next"},
      {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}],
     {"starting_state": "None", "tool_output_mode": "GuidedJson", "named_tool": None},
     guided_surroundings(
         lambda fam: f"{control_tokens(fam)[0]}I'll use {guided_invoke_prefix(fam) if fam == 'deepseek_v41' else control_tokens(fam)[2]} next{control_tokens(fam)[1]}{GUIDED_ONE_CALL}",
         "narrated markup stripped, thought preserved, payload survives",
         # Beam: its markers are special tokens, so the narrated header IS a header. It
         # addresses an undeclared tool with a junk body, so the call is dropped and the
         # thought keeps only the words before it; the payload still survives.
         fill=lambda fam: ([{"kind": "reasoning", "text": "I'll use "},
                            {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}]
                           if fam == "beam" else None))),

    ("gemma4_guided_json_visible_call_prose_before_reasoning",
     "Gemma 4 only: ordinary visible prose contains `call:` immediately before a thought and the guided JSON payload. `call:` is a lexical prefix in Gemma's native invoke grammar, but without a valid native call body here it is prose and must remain visible. This cannot be shared with another family because only Gemma's grammar assigns any possible structural meaning to this exact prefix.",
     [],
     [{"kind": "text", "text": "I will call: you tomorrow"},
      {"kind": "reasoning", "text": "checking"},
      {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}],
     {"starting_state": "None", "tool_output_mode": "GuidedJson", "named_tool": None},
     OnlyFamilies({
         "gemma4": (
             "I will call: you tomorrow<|channel>thought\nchecking<channel|>" + GUIDED_ONE_CALL,
             D("UNSUPPORTED", "vLLM base case does not use GuidedJson"),
             {"verdict": "match", "note": "ordinary visible `call:` prose remains text before reasoning and the guided payload"},
         ),
     })),

    ("gemma4_guided_json_malformed_call_prefix_before_reasoning",
     "Gemma 4 only: an incomplete native-looking `call:get_weather` prefix sits immediately before a thought and guided JSON. It lacks the `{` that makes a Gemma invoke body, so it remains visible text rather than being silently suppressed; the following thought and guided payload still route normally. The contrast with `gemma-1` fixes the boundary between ordinary `call:` prose and a malformed-but-still-visible Gemma candidate.",
     ["P2"],
     [{"kind": "text", "text": "call:get_weather"},
      {"kind": "reasoning", "text": "secret"},
      {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}],
     {"starting_state": "None", "tool_output_mode": "GuidedJson", "named_tool": None},
     OnlyFamilies({
         "gemma4": (
             "call:get_weather<|channel>thought\nsecret<channel|>" + GUIDED_ONE_CALL,
             D("UNSUPPORTED", "vLLM base case does not use GuidedJson"),
             {"verdict": "match", "note": "incomplete Gemma `call:get_weather` remains visible; reasoning and guided payload survive"},
         ),
     })),

    ("guided_json_prose_before_reasoning",
     "Visible prose precedes a thought and the guided payload. The leading prose must not latch the payload buffer and cause later private reasoning to appear in the visible answer.",
     ["P2"],
     [{"kind": "text", "text": "Sure. "},
      {"kind": "reasoning", "text": "checking"},
      {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}],
     {"starting_state": "None", "tool_output_mode": "GuidedJson", "named_tool": None},
     guided_surroundings(
         lambda fam: f"Sure. {control_tokens(fam)[0]}checking{control_tokens(fam)[1]}{GUIDED_ONE_CALL}",
         "prose stays visible text, the thought stays reasoning, the call dispatches")),

    ("guided_json_orphan_reason_close_before_payload",
     "An orphan reasoning CLOSER with nothing open, ahead of the payload. The native scanner strips a stray closer wherever it appears before an opener; the guided path must agree or the same bytes read differently by request mode (`I3`).",
     ["P2"],
     [{"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}],
     {"starting_state": "None", "tool_output_mode": "GuidedJson", "named_tool": None},
     guided_surroundings(
         lambda fam: f"{control_tokens(fam)[1]}{GUIDED_ONE_CALL}",
         "orphan reasoning closer stripped; the call still dispatches")),

    ("guided_json_orphan_tool_close_before_payload",
     "An orphan tool CLOSER before the payload. Paired with the opener case above: for a while the closer was stripped and the opener beside it was not, so which marker leaked depended on which one the model happened to emit.",
     ["P2"],
     [{"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}],
     {"starting_state": "None", "tool_output_mode": "GuidedJson", "named_tool": None},
     guided_surroundings(
         lambda fam: f"{stray_tool_close(fam)}{GUIDED_ONE_CALL}",
         "orphan tool closer stripped; the call still dispatches")),

    ("guided_json_invalid_call",
     "Guided decoding emits JSON that is well-formed but is NOT a tool call — no `name`, so there is nothing to dispatch. Policy P2: surface the payload as visible content rather than dropping it or erroring. Dropping it would lose the model's entire output; erroring would fail a request the user can still read.",
     ["P2"],
     [{"kind": "text", "text": '{"unexpected": "shape"}'}],
     {"starting_state": "None", "tool_output_mode": "GuidedJson", "named_tool": None},
     every_family('{"unexpected": "shape"}', GUIDED_UNSUPPORTED,
                  {"verdict": "match", "note": "P2: unparseable-as-a-call guided payload is surfaced as text"})),

    ("guided_json_malformed_json",
     "Guided decoding emits JSON that does not PARSE — a truncated object, which is what a constrained decode looks like when the token budget runs out mid-payload. Distinct from the wrong-shape case: there the JSON was valid and merely not a call. Policy P2: surface the bytes as visible content. Dropping them loses the output silently, and erroring fails a request whose text is still readable.",
     ["P2"],
     [{"kind": "text", "text": '{"name": "get_weather", "arguments": {"city": "Par'}],
     {"starting_state": "None", "tool_output_mode": "GuidedJson", "named_tool": None},
     every_family('{"name": "get_weather", "arguments": {"city": "Par', GUIDED_UNSUPPORTED,
                  {"verdict": "match", "note": "P2: unparseable guided payload is surfaced as text, not dropped"})),

    ("prefilled_reasoning_with_tool",
     "Reasoning channel is pre-filled by the generation prompt (policy P5), so the stream begins inside <think> with no opener. The model emits: reasoning tail -> closer -> tool call.",
     ["P5"],
     [{"kind": "reasoning", "text": "checking weather"},
      {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}],
     {"starting_state": "Reasoning", "tool_output_mode": "Native", "named_tool": None},
     {"finish_reason": "stop"},
     {
        "hermes": ("checking weather</think>" + r_tool("hermes", "get_weather", "city", "Paris", 0), M, M),
        "deepseek_v41": ("checking weather</think>" + r_tool("deepseek_v41", "get_weather", "city", "Paris", 0), M, M),
        "qwen3": ("checking weather</think><tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
                  D("UNSUPPORTED", "vLLM base case doesn't set a starting channel state; conformance captures default generation only"),
                  {"verdict": "match", "note": "Dynamo v2 unified parser with starting_state=Reasoning"}),
        # The prompt consumed `<|start|>assistant to=self<|message|>`, so the stream opens
        # INSIDE the thought and its first `<|eom|>` closes it.
        "muse_glimmer": ("checking weather<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>",
                         V_MUSE,
                         {"verdict": "match", "note": "starting_state=Reasoning opens the scanner in the to=self channel"}),
        "gemma4": ("checking weather<channel|><|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>", M, M),
        "kimi_k2": ("checking weather</think><|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"city\": \"Paris\"}<|tool_call_end|><|tool_calls_section_end|>", M, M),
        "kimi_k3": ("checking weather" + k3_close("think")
                    + r_tool("kimi_k3", "get_weather", "city", "Paris", 0),
                    M, M),
        "mistral_4": ("checking weather[/THINK]" + r_tool("mistral_4", "get_weather", "city", "Paris", 0), M, M),
     }),

    ("prefilled_reasoning_then_text_then_tool",
     "Reasoning is pre-filled, the model closes it, writes VISIBLE prose, and only then calls a tool. All three channels in one prefilled stream. The prose must surface as text, not be swept into the reasoning span it follows nor into the call it precedes — the boundary on each side is a different marker, and a prefilled stream has no opener to anchor the first one.",
     ["P5"],
     [{"kind": "reasoning", "text": "weighing options"},
      {"kind": "text", "text": "Here's what I found: "},
      {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}],
     {"starting_state": "Reasoning", "tool_output_mode": "Native", "named_tool": None},
     {
        "hermes": ("weighing options</think>Here's what I found: " + r_tool("hermes", "get_weather", "city", "Paris", 0), M, M),
        "deepseek_v41": ("weighing options</think>Here's what I found: " + r_tool("deepseek_v41", "get_weather", "city", "Paris", 0), M, M),
        "qwen3": ("weighing options</think>Here's what I found: <tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
                  D("UNSUPPORTED", "vLLM base case doesn't set a starting channel state; conformance captures default generation only"),
                  {"verdict": "match", "note": "reasoning -> text -> call, all three ordered in one prefilled stream"}),
        "muse_glimmer": ("weighing options<|eom|><|start|>assistant to=user<|message|>Here's what I found: <|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>",
                         V_MUSE,
                         {"verdict": "match", "note": "all three channels ordered out of one prefilled stream"}),
        "gemma4": ("weighing options<channel|>Here's what I found: <|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>", M, M),
        "kimi_k2": ("weighing options</think>Here's what I found: <|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"city\": \"Paris\"}<|tool_call_end|><|tool_calls_section_end|>", M, M),
        "kimi_k3": ("weighing options" + k3_close("think")
                    + r_text("kimi_k3", "Here's what I found: ")
                    + r_tool("kimi_k3", "get_weather", "city", "Paris", 0),
                    M, M),
        "mistral_4": ("weighing options[/THINK]Here's what I found: "
                    + r_tool("mistral_4", "get_weather", "city", "Paris", 0), M, M),
     }),

    ("prefilled_reasoning_then_text",
     "Reasoning is pre-filled, the model closes it and answers in prose with NO tool call — the ordinary shape of a prefilled request that needs no tool. Pins that closing a prefilled thought returns the stream to visible content rather than leaving it in reasoning, which would swallow the whole answer.",
     ["P5"],
     [{"kind": "reasoning", "text": "no tool needed"},
      {"kind": "text", "text": "The answer is 42."}],
     {"starting_state": "Reasoning", "tool_output_mode": "Native", "named_tool": None},
     {
        "hermes": ("no tool needed</think>The answer is 42.", M, M),
        "deepseek_v41": ("no tool needed</think>The answer is 42.", M, M),
        "qwen3": ("no tool needed</think>The answer is 42.",
                  D("UNSUPPORTED", "vLLM base case doesn't set a starting channel state; conformance captures default generation only"),
                  {"verdict": "match", "note": "closing a prefilled thought returns to visible content"}),
        "muse_glimmer": ("no tool needed<|eom|><|start|>assistant to=user<|message|>The answer is 42.<|eot|>",
                         V_MUSE,
                         {"verdict": "match", "note": "closing a prefilled thought returns the stream to visible content"}),
        "gemma4": ("no tool needed<channel|>The answer is 42.", M, M),
        "kimi_k2": ("no tool needed</think>The answer is 42.", M, M),
        "kimi_k3": ("no tool needed" + k3_close("think")
                    + r_text("kimi_k3", "The answer is 42."),
                    M, M),
        "mistral_4": ("no tool needed[/THINK]The answer is 42.", M, M),
     }),

    ("prefilled_reasoning_with_guided_json",
     "Reasoning channel is pre-filled (policy P5), stream begins inside <think> with no opener, and the model emits tool calls as guided JSON.",
     ["P5"],
     [{"kind": "reasoning", "text": "checking weather"},
      {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}],
     {"starting_state": "Reasoning", "tool_output_mode": "GuidedJson", "named_tool": None},
     {"finish_reason": "stop"},
     guided_surroundings(
         lambda fam: f"checking weather{control_tokens(fam)[1]}{GUIDED_ONE_CALL}",
         "Dynamo v2 unified parser with starting_state=Reasoning and tool_output_mode=GuidedJson{named_tool=None}")),

    ("prefilled_reasoning_redundant_opener",
     "Reasoning is pre-filled, and the backend ALSO re-emits the `<think>` opener the prompt already wrote. Exactly one such echo is consumed rather than leaked into reasoning_content; a second would be stray markup and stripped (I3). This is the only case where a prefilled stream legitimately carries an opener.",
     [],
     [{"kind": "reasoning", "text": "checking weather"}, {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "London"}}],
     {"starting_state": "Reasoning", "tool_output_mode": "Native", "named_tool": None},
     {"finish_reason": "stop"},
     {
        "hermes": ("<think>checking weather</think>" + r_tool("hermes", "get_weather", "city", "London", 0), M, M),
        "deepseek_v41": ("<think>checking weather</think>" + r_tool("deepseek_v41", "get_weather", "city", "London", 0), M, M),
        "gemma4": ("<|channel>thought\nchecking weather<channel|><|tool_call>call:get_weather{city:<|\"|>London<|\"|>}<tool_call|>", M, M),
        # Muse's opener is the routed header itself. Re-emitting it cuts a ZERO-length
        # body, which must neither emit an event nor arm the adjacency newline.
        "muse_glimmer": ("<|start|>assistant to=self<|message|>checking weather<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">London</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>",
                         V_MUSE,
                         {"verdict": "match", "note": "the echoed header is consumed, not leaked, and adds no separator"}),
        "qwen3": ("<think>checking weather</think><tool_call>\n<function=get_weather>\n<parameter=city>\nLondon\n</parameter>\n</function>\n</tool_call>", M, M),
        "kimi_k2": ("<think>checking weather</think><|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"city\": \"London\"}<|tool_call_end|><|tool_calls_section_end|>", M, M),
        "kimi_k3": (r_reason("kimi_k3", "checking weather")
                    + r_tool("kimi_k3", "get_weather", "city", "London", 0),
                    M, M),
        "mistral_4": (r_reason("mistral_4", "checking weather")
                    + r_tool("mistral_4", "get_weather", "city", "London", 0), M, M),
     }),


    ("prefilled_reasoning_truncated",
     "Reasoning is pre-filled and the token budget runs out mid tool call — the input is truncated, which is what finish_reason=length MEANS on the wire. Policy P2: keep the completed reasoning, drop the incomplete call, no error and no leaked markup.",
     ["P2"],
     [{"kind": "reasoning", "text": "analyzing data"}],
     {"starting_state": "Reasoning", "tool_output_mode": "Native", "named_tool": None},
     {"finish_reason": "length"},
     {
        "hermes": ('analyzing data</think><tool_call>{"name":"get_weather","arguments":{"city":"Par', M, M),
        "deepseek_v41": ('analyzing data</think><｜DSML｜ calls><｜DSML｜ invoke name="get_weather"><｜DSML｜ parameter name="city" string="true">Par', M, M),
        "deepseek_v4": ('analyzing data</think><｜DSML｜tool_calls><｜DSML｜invoke name="get_weather"><｜DSML｜parameter name="city" string="true">Par', M, M),
        "gemma4": ("analyzing data<channel|><|tool_call>call:get_weather{city:<|\"|>Par",
                   D("ERROR", "native Gemma4UnifiedParser finish() returns a hard Err on a partial call rather than recovering"),
                   {"verdict": "match", "note": "P2: drop the partial trailing call, keep the prefilled reasoning"}),
        "muse_glimmer": ("analyzing data<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Par",
                         V_MUSE,
                         {"verdict": "match", "note": "P2: the unterminated invoke is dropped, the prefilled thought survives"}),
        "qwen3": ("analyzing data</think><tool_call>\n<function=get_weather>\n<parameter=city>\nPar",
                  {"verdict": "match", "note": "P2: drop the unterminated call and keep prefilled output"},
                  {"verdict": "match", "note": "P2: v2 drops the partial trailing call, keeps the prefilled reasoning"}),
        "kimi_k2": ("analyzing data</think><|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"city\": \"Par",
                    {"verdict": "match", "note": "P2: drop the unterminated call and keep prefilled output"},
                    {"verdict": "match", "note": "P2: v2 drops the partial trailing call, keeps the prefilled reasoning"}),
        "kimi_k3": ("analyzing data" + k3_close("think") + k3_tools(
                        k3_call("get_weather", 1, k3_open(
                            "argument", [("key", "city"), ("type", "string")]
                        ) + "Par", close=False),
                        close=False),
                    M,
                    {"verdict": "match", "note": "P2: drop the partial call and keep prefilled K3 reasoning"}),
        "mistral_4": ('analyzing data[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "Par', M,
                    {"verdict": "match", "note": "P2: drop the unterminated JSON body and keep the prefilled reasoning"}),
     }),


    ("prefilled_response_reasoning_markers_literal",
     "A prefilled-Response case where starting_state=Response is observable. The prompt already opened visible content, so this stream has no reasoning channel. Literal marker-pair text stays visible; mode-owned structural controls, including Kimi K3 XTML, are stripped instead of opening a reasoning span. Marker-free prefilled-Response variants parse identically under starting_state=None and are deliberately omitted. This one does not.",
     ["P5"],
     # The literal text is the family's OWN reasoning markers, so the golden is
     # filled per family (below) rather than hardcoding one grammar's.
     [{"kind": "text", "text": None},
      {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}],
     {"starting_state": "Response", "tool_output_mode": "Native", "named_tool": None},
     {"finish_reason": "stop"},
     {
        "hermes": ("<think>literal</think> then a call" + r_tool("hermes", "get_weather", "city", "Paris", 0),
                   M, M, "<think>literal</think> then a call"),
        "deepseek_v41": ("<think>literal</think> then a call" + r_tool("deepseek_v41", "get_weather", "city", "Paris", 0),
                         M, M, "<think>literal</think> then a call"),
        # Muse answers this scenario DIFFERENTLY from the marker-pair families, and the
        # difference is the point. Response turns the turn-start latch off, so the bare
        # `to=self<|message|>` is prose rather than a live header — the routing is
        # correctly not honoured. But muse's markers ARE special tokens, so `I3` strips
        # them from the text on the way out: they never reach the client, markers and all.
        # The recipient word survives because it is ordinary characters, not a marker.
        "muse_glimmer": ("to=self<|message|>literal<|eom|> then a call<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>",
                         V_MUSE,
                         {"verdict": "match", "note": "the header is not honoured as routing (Response clears the latch), and I3 strips the markers themselves from the text"},
                         "to=selfliteral then a call"),
        "qwen3": ("<think>literal</think> then a call<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
                  D("UNSUPPORTED", "vLLM base case doesn't set a starting channel state; it reads the markers as a reasoning span"),
                  {"verdict": "match", "note": "reasoning disabled, so the markers stay literal text"},
                  "<think>literal</think> then a call"),
        "gemma4": ("<|channel>thought\nliteral<channel|> then a call<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>",
                   D("UNSUPPORTED", "vLLM base case doesn't set a starting channel state; it reads the markers as a reasoning span"),
                   {"verdict": "match", "note": "reasoning disabled, so `<|channel>thought\\n…<channel|>` stays literal text — role label included"},
                   "<|channel>thought\nliteral<channel|> then a call"),
        "kimi_k2": ("<think>literal</think> then a call<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"city\": \"Paris\"}<|tool_call_end|><|tool_calls_section_end|>",
                    D("UNSUPPORTED", "vLLM base case doesn't set a starting channel state; it reads the markers as a reasoning span"),
                    M,
                    "<think>literal</think> then a call"),
        "kimi_k3": (k3_channel("think", "literal") + " then a call"
                    + r_tool("kimi_k3", "get_weather", "city", "Paris", 0),
                    M, M,
                    "literal then a call"),
        "mistral_4": ("[THINK]literal[/THINK] then a call" + r_tool("mistral_4", "get_weather", "city", "Paris", 0),
                    M,
                    {"verdict": "match", "note": "reasoning disabled, so the markers stay literal text"},
                    "[THINK]literal[/THINK] then a call"),
     }),

    (
        "deepseek_v41_mixed_control_text_in_string",
        "A native string argument contains its family's reasoning and tool delimiters, entity text, quotes, a backslash, a newline, and surrounding spaces. Preserve the decoded string exactly; this combines marker classes and string preservation beyond 7-2's single closer.",
        ["I7"],
        [{"kind": "tool_call", "name": "f", "arguments": {"x": None}}],
        {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
        {
            family: (
                r_tool(family, "f", "x", value, 0),
                VLLM_UNCAPTURABLE.get(family, M),
                M,
                value,
            )
            for family, value in _MIXED_CONTROL_STRINGS.items()
        },
    ),
]

EDGE += [
    ("kimi_k3_typed_argument_values",
     "Kimi K3 native XTML carries each argument in its own typed channel. String, number, boolean, object, array, and null values must preserve their JSON types instead of being coerced to strings.",
     ["I7"],
     [{"kind": "tool_call", "name": "run", "arguments": {
         "cmd": "echo ok", "count": 2, "force": True,
         "options": {"cwd": "/tmp"}, "tags": ["a", "b"], "note": None,
     }}],
     {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
     OnlyFamilies({
         "kimi_k3": (
             k3_tools(k3_call("run", 1, "".join([
                 k3_argument("cmd", "string", "echo ok"),
                 k3_argument("count", "number", "2"),
                 k3_argument("force", "boolean", "true"),
                 k3_argument("options", "object", '{"cwd": "/tmp"}'),
                 k3_argument("tags", "array", '["a", "b"]'),
                 k3_argument("note", "null", "null"),
             ]))),
             M, M,
         ),
     })),

    ("kimi_k3_raw_json_arguments",
     "Kimi K3 can carry the complete argument object in a raw JSON channel. Nested values and marker-looking strings remain JSON data until that channel's own closer.",
     ["I7"],
     [{"kind": "tool_call", "name": "run", "arguments": {
         "cmd": "literal <|close|>call<|sep|>",
         "options": {"retries": 2},
     }}],
     {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
     OnlyFamilies({
         "kimi_k3": (
             k3_raw_tool("run", '{"cmd":"literal <|close|>call<|sep|>","options":{"retries":2}}'),
             M, M,
         ),
     })),

    ("kimi_k3_spaced_xtml_markers",
     "Kimi K3 accepts the checkpoint's spaced XTML marker spelling for response, tools, call, argument, message, and end-of-message framing.",
     [],
     [{"kind": "text", "text": "Checking. "},
      {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}],
     {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
     OnlyFamilies({
         "kimi_k3": (
             k3_channel("response", "Checking. ", spaced=True)
             + k3_tools(k3_call(
                 "get_weather", 1, k3_argument("city", "string", "Paris", spaced=True),
                 spaced=True), spaced=True)
             + k3_close("message", spaced=True) + "<|end_of_msg|>",
             M, M,
         ),
     })),

    ("kimi_k3_message_end_after_response",
     "Canonical Kimi K3 message-close and end-of-message markers terminate a completed response without suppressing its visible text or leaking framing.",
     [],
     [{"kind": "text", "text": "done"}],
     {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
     OnlyFamilies({
         "kimi_k3": (
             k3_channel("response", "done") + k3_close("message") + "<|end_of_msg|>",
             M, M,
         ),
     })),

    ("kimi_k3_elided_think_close_to_response",
     "Kimi K3 may omit the think closer when it opens the response channel. The channel transition still ends private reasoning and emits the following response as visible text.",
     ["P2"],
     [{"kind": "reasoning", "text": "checking"},
      {"kind": "text", "text": "The answer is 42."}],
     {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
     OnlyFamilies({
         "kimi_k3": (
             k3_open("think") + "checking" + k3_channel("response", "The answer is 42."),
             M, M,
         ),
     })),

    ("kimi_k3_malformed_call_then_valid",
     "A malformed Kimi K3 call body followed by a complete call resynchronizes at the later call. The malformed prefix neither leaks as text nor costs the valid call.",
     ["P2"],
     [{"kind": "tool_call", "name": "g", "arguments": {"y": "2"}}],
     {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
     OnlyFamilies({
         "kimi_k3": (
             k3_open("tools")
             + k3_open("call", [("tool", "bad"), ("index", "1")]) + "not-an-argument"
             + k3_call("g", 2, k3_argument("y", "string", "2"))
             + k3_close("tools"),
             M, M,
         ),
     })),

    ("kimi_k3_raw_json_eof",
     "EOF inside Kimi K3's raw JSON argument channel drops the incomplete call and emits nothing, without leaking the partial JSON as visible text.",
     ["P2"],
     [],
     {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
     OnlyFamilies({
         "kimi_k3": (
             k3_open("tools") + k3_open("call", [("tool", "run"), ("index", "1")])
             + k3_open("json", [("type", "object")]) + '{"cmd":"unfinished',
             M, M,
         ),
     })),

    ("kimi_k3_guided_native_wrapper",
     "Guided Kimi K3 output may arrive inside a native XTML tools/call/argument wrapper. The wrapper is stripped and the guided JSON payload still dispatches exactly once.",
     ["I3"],
     [{"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}],
     {"starting_state": "None", "tool_output_mode": "GuidedJson", "named_tool": None},
     OnlyFamilies({
         "kimi_k3": (
             k3_tools(k3_call("ignored", 1, k3_argument("quoted", "string", "literal")))
             + GUIDED_ONE_CALL,
             GUIDED_UNSUPPORTED, M,
         ),
     })),
]


# ---------------------------------------------------------------------------
# GENERATED semantic cross-product.
#
# Four hand-authored rows would have closed exactly the hole Devin found and left
# the NEXT crossing open — the defects live in axis crossings, not in the example
# that happened to expose them. So the guided edge region is a PRODUCT of two
# authored bases: what the payload is, and what surrounds it.
#
# Measured before this existed (qwen3, guided cases, surrounding-markup x
# golden-dispatches-a-call): 12 / 5 / 5 / ZERO. The empty quadrant — markup
# present AND no call recoverable — is where the P2 recovery leak and the
# unbounded invoke-header scan both lived, and no authored case could reach it.
#
# Products that say nothing are dropped by a predicate rather than never written,
# so the reason a crossing is absent stays visible here instead of being implicit
# in someone's case list.
# ---------------------------------------------------------------------------

# name -> (payload text, does a well-formed parse dispatch a call?)
GUIDED_PAYLOADS = {
    "valid": (GUIDED_ONE_CALL, {"city": "Paris"}),
    # WHICH LAYER rejects the payload, not a vague "malformed". Only the first of
    # these fails to parse; the other two are well-formed JSON that is not a call
    # list. Collapsing them under one word made the corpus read as covering a
    # syntax failure when it was really testing schema rejection.
    "syntax_error": ('[{"name": "get_weather", "arguments": {"city": ', None),
    "schema_error_not_a_call": ('{"unexpected": "shape"}', None),
    "schema_error_nameless_element":
        ('[{"name": "get_weather", "arguments": {"city": "Paris"}}, {"arguments": {}}]', None),
    # An argument containing the character a prefix-form invoke header terminates
    # on. `control_marker_at` and `guided_holdback_len` once disagreed about whether
    # such a `>` completed the marker, so `<function=` was neither consumed nor held
    # back and the call was lost as text. Payload shape, so it crosses every
    # surrounding automatically.
    "gt_in_argument": ('[{"name": "get_weather", "arguments": {"city": "a > b"}}]', {"city": "a > b"}),
}

# name -> (wrap(payload, fam) -> input, one-line description of the surrounding)
# The third element is whether the surrounding puts a marker AFTER the payload.
# It decides the recovery bytes and is the `I7`/`I3` boundary: a stripped TAIL
# marker also trims the whitespace it was attached to, while a payload with no
# trailing marker is handed back byte-identical — trailing space and all. The
# corpus records that difference instead of each case guessing at it.
GUIDED_SURROUNDS = {
    "clean": (lambda pay, fam: pay, "no surrounding grammar", False),
    "trailing_close": (lambda pay, fam: f"{pay}{control_tokens(fam)[3]}",
                       "a stray tool CLOSE after the payload", True),
    "wrapped": (lambda pay, fam: f"{control_tokens(fam)[2]}{pay}{control_tokens(fam)[3]}",
                "the payload wrapped in native tool markup", True),
    "bare_opener": (lambda pay, fam: f"{guided_invoke_prefix(fam)}{pay}",
                    "a bare invoke HEADER before the payload, never terminated", False),
    "named_bare_opener": (lambda pay, fam: f"{guided_named_invoke_prefix(fam)}{pay}",
                          "an invoke HEADER containing a tool name but no terminator before the payload", False),
}


def _guided_product():
    """Every (payload x surrounding) crossing that says something distinct.

    `clean` x `valid` is `30-1`/`30-2` and `clean` x the malformed payloads is
    `31-1` through `31-4`; those already exist, so the predicate drops them rather than
    emitting a duplicate under a second name.
    """
    out = []
    for pay_name, (payload, want_args) in GUIDED_PAYLOADS.items():
        dispatches = want_args is not None
        for sur_name, (wrap, sur_desc, strips_tail) in GUIDED_SURROUNDS.items():
            # `clean` is already authored as 30-1/30-2 and 31-1 through 31-4. The
            # `valid` payload crossings are also already authored by hand
            # (guided_json_tool_open_before_payload / _tool_close_after_payload /
            # _wrapped_in_tool_markup) — generating them produced 3 scenarios x 3
            # families = 9 cases with byte-identical (input, init, golden). A
            # duplicate is worse than a gap: it inflates the case count while
            # testing nothing new, and two names for one behaviour drift apart.
            if sur_name == "clean" or pay_name == "valid":
                continue
            if sur_name == "named_bare_opener" and pay_name != "gt_in_argument":
                continue
            scenario = f"guided_json_{pay_name}_{sur_name}"
            golden = ([{"kind": "tool_call", "name": "get_weather",
                        "arguments": want_args}] if dispatches else
                      [{"kind": "text", "text": None}])
            note = (f"guided payload ({pay_name}) with {sur_desc}: "
                    + ("the call still dispatches and no marker reaches the user"
                       if dispatches else
                       "no call is recoverable, and the recovery TEXT carries none "
                       "of the markup the parse stripped"))
            family_inputs = guided_surroundings(
                lambda fam, w=wrap, pl=payload: w(pl, fam),
                note,
                fill=(None if dispatches else
                      (lambda fam, pl=payload, st=strips_tail: pl.rstrip() if st else pl)),
            )
            if scenario == "guided_json_schema_error_not_a_call_bare_opener":
                # GLM's outer tool marker is itself the complete invoke opener.
                # It has no separate bare inner header, so this crossing is the
                # same bare JSON behavior covered by `guided_json_invalid_call`.
                family_inputs = OnlyFamilies({
                    family: spec
                    for family, spec in family_inputs.items()
                    if family != "glm47"
                })
            if scenario == "guided_json_gt_in_argument_named_bare_opener":
                # Beam's recipient sits in the routed header and ends at `<|channel|>`,
                # a special token: there is no name-terminated bare opener for `>` to
                # cut, so the crossing does not exist on its wire either.
                family_inputs = OnlyFamilies({
                    family: spec
                    for family, spec in family_inputs.items()
                    if family not in ("glm47", "beam", "hermes")
                })
            out.append((
                scenario,
                f"Guided JSON, payload is {pay_name}, surrounded by {sur_desc}. "
                + ("Markers around a recoverable payload must not cost the call (`I3`)."
                   if dispatches else
                   "Nothing parses as a call, so the payload surfaces as text — and the "
                   "text must not contain the control markup that was stripped to "
                   "attempt the parse (`I3`). This crossing had NO case before: every "
                   "authored markup case carried a well-formed payload, and every "
                   "malformed payload was authored bare."),
                ["P2"] if not dispatches else ["I3"],
                golden,
                {"starting_state": "None", "tool_output_mode": "GuidedJson", "named_tool": None},
                {"finish_reason": "stop"},
                family_inputs,
            ))
    return out


EDGE += _guided_product()

EDGE += [
    ("qwen3_guided_non_ascii_header_in_truncated_reasoning",
     "Guided Qwen reasoning ends inside an unfinished function header with a non-ASCII name. "
     "The control prefix is stripped at EOF, but the remaining reasoning bytes survive without a call or visible text.",
     ["I3", "P2"],
     [{"kind": "reasoning", "text": "éaaaaaaaaax"}],
     {"starting_state": "None", "tool_output_mode": "GuidedJson", "named_tool": None},
     OnlyFamilies({"qwen3": ("<think><function=éaaaaaaaaax", GUIDED_UNSUPPORTED, M)})),
    ("qwen3_guided_non_ascii_header_in_closed_reasoning",
     "Guided Qwen reasoning contains a malformed non-ASCII function header closed by its function terminator. "
     "That control span is stripped, the thought closes, and the following guided call dispatches.",
     ["I3"],
     [{"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}],
     {"starting_state": "None", "tool_output_mode": "GuidedJson", "named_tool": None},
     OnlyFamilies({"qwen3": (
         "<think><function=éaaaaaaaaax</function></think>" + GUIDED_ONE_CALL,
         GUIDED_UNSUPPORTED, M,
     )})),
    ("guided_json_native_parameter_body_inside_reasoning",
     "Guided reasoning contains a complete native invocation with arguments, followed by the actual guided call. "
     "The native invocation is suppressed as one control span; its argument body must not leak when the header and body arrive separately. "
     "Each family uses its own native argument framing, and the native call differs from the guided call so it cannot substitute for the payload.",
     ["I3", "I5"],
     [{"kind": "reasoning", "text": "before  after"},
      {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}],
     {"starting_state": "None", "tool_output_mode": "GuidedJson", "named_tool": None},
     OnlyFamilies({
         family: spec
         for family, spec in guided_surroundings(
             lambda fam: native_body_in_guided_reasoning(fam, "é🙂<par{value}"),
             "native body is suppressed",
         ).items()
         if family != "glm47"
     })),
    ("guided_json_reasoning_markers_inside_native_parameter",
     "Guided reasoning contains a complete native f(x) invocation whose parameter value quotes the family's reasoning markers. "
     "The parameter owns those markers: they cannot close the surrounding thought or leak parameter tags into visible text. "
     "The native invocation is suppressed; only the following guided Paris call dispatches.",
     ["I3", "I7"],
     [{"kind": "reasoning", "text": "before  after"},
      {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}],
     {"starting_state": "None", "tool_output_mode": "GuidedJson", "named_tool": None},
     OnlyFamilies({
         family: spec
         for family, spec in guided_surroundings(
             lambda fam: native_body_in_guided_reasoning(fam, r_reason(fam, "quoted")),
             "parameter markers remain data",
         ).items()
         if family != "glm47"
     })),
]

for _phase_name, _phase_description, _phase_input, _phase_golden in [
    ("spark_phase_tool_final", "Commentary, native tool, and final keep separate ordered phase boundaries.",
     "<|start|>assistant to=commentary<|message|>Checking.<|eom|>" + r_tool("muse_spark", "get_weather", "city", "Paris", 0) + "<|start|>assistant to=user<|message|>Done.<|eot|>",
     [{"kind":"message_start","phase":"commentary"},{"kind":"text","text":"Checking."},{"kind":"message_end"},
      {"kind":"tool_call","name":"get_weather","arguments":{"city":"Paris"}},
      {"kind":"message_start","phase":"final_answer"},{"kind":"text","text":"Done."},{"kind":"message_end"}]),
    ("spark_phase_repeated", "Repeated commentary messages retain independent start/end boundaries.",
     "<|start|>assistant to=commentary<|message|>One.<|eom|><|start|>assistant to=commentary<|message|>Two.<|eom|>",
     [{"kind":"message_start","phase":"commentary"},{"kind":"text","text":"One."},{"kind":"message_end"},{"kind":"message_start","phase":"commentary"},{"kind":"text","text":"Two."},{"kind":"message_end"}]),
    ("spark_phase_empty", "An explicitly closed empty commentary still has a balanced lifecycle.",
     "<|start|>assistant to=commentary<|message|><|eom|>",
     [{"kind":"message_start","phase":"commentary"},{"kind":"message_end"}]),
    ("spark_phase_eof", "EOF does not invent a completed commentary boundary; the server owns incomplete status.",
     "<|start|>assistant to=commentary<|message|>Working.",
     [{"kind":"message_start","phase":"commentary"},{"kind":"text","text":"Working."}]),
]:
    EDGE.append((_phase_name, _phase_description, ["I2", "I5"], _phase_golden,
                 {"starting_state":"None","tool_output_mode":"Native","named_tool":None,"preserve_message_phases":True},
                 OnlyFamilies({"muse_spark":(_phase_input, V_MUSE_SPARK, M)})))
def _guided_response_markup(fam, recipient, after_payload=False):
    """A response-state control marker followed by (or following) guided JSON.

    `to=…<|message|>` is the control marker that can be quoted for muse. Fixed
    marker-pair grammars cannot quote an opener without a response-state contract, so
    their family-equivalent input is their own reasoning envelope while Response is
    prefilled. Return the expected visible text separately because Muse and Kimi K3
    strip their structural controls while the other marker-pair families preserve
    their literal bytes.
    """
    if fam in MUSE_FAMILIES:
        text = f"I mean to={recipient}literal"
        markup = f"I mean to={recipient}<|message|>literal<|eom|>"
    elif fam == "kimi_k3":
        text = f"I mean {recipient} literal"
        markup = f"I mean {k3_open('think')}{recipient} literal{k3_close('think')}"
    else:
        reason_open, reason_close, _tool_open, _tool_close = control_tokens(fam)
        text = f"I mean {reason_open}{recipient} literal{reason_close}"
        markup = text
    return ((f"{GUIDED_ONE_CALL}{markup}" if after_payload else f"{markup}{GUIDED_ONE_CALL}"), text)



EDGE.append((
    "guided_response_native_wrapper_whitespace_before_prose",
    "Response-prefilled guided output contains a native invocation wrapper, then whitespace and visible prose before the real guided call. "
    "Muse uses its inner ATEM invocation, without a new recipient-routed message envelope. "
    "Whitespace after the suppressed native wrapper is structural across every chunk boundary; the following prose remains visible. "
    "The native Rome argument tests lexical ownership rather than validation against the offered schema; only the guided Paris call dispatches.",
    ["I3", "I7"],
    [{"kind": "text", "text": "ok then "},
     {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}],
    {"starting_state": "Response", "tool_output_mode": "GuidedJson", "named_tool": None},
    guided_surroundings(
        lambda fam: (
            r_bare_tool(fam, "f", "x", {"city": "Rome"}, 0) if fam in MUSE_FAMILIES
            else r_tool_arguments(fam, "f", {"x": {"city": "Rome"}}, 0)
        ) + " \n\t ok then " + GUIDED_ONE_CALL,
        "native wrapper and following structural whitespace are suppressed; prose and guided call are preserved",
    ),
))


for _shape, _body in (
    ("object", '{"city":"Rome"}'),
    ("array", '[{"name":"get_weather","arguments":{"city":"Rome"}}]'),
    ("string", json.dumps('[{"name":"get_weather","arguments":{"city":"Rome"}}]')),
):
    _native_json_inputs = {
        family: (stimulus + opener + _body + closer + GUIDED_ONE_CALL, GUIDED_UNSUPPORTED, M, visible)
        for family, stimulus, visible, opener, closer in (
            ("qwen3", "<think>literal</think>", "<think>literal</think>", "<function=f><parameter=x>", "</parameter></function>"),
            ("muse_glimmer", "to=self<|message|>literal<|eom|>", "to=selfliteral", '<atem:invoke name="f"><atem:parameter name="x">', "</atem:parameter></atem:invoke>"),
        )
    }
    # Both Muse families use inner ATEM invokes in an already-prefilled response.
    _native_json_inputs["muse_spark"] = _native_json_inputs["muse_glimmer"]
    for _family in FAMILIES:
        if _family in _native_json_inputs:
            continue
        _prefix, _visible = _guided_response_markup(_family, "self")
        _native_json_inputs[_family] = (
            _prefix.removesuffix(GUIDED_ONE_CALL)
            # M3 and Solar write a string value verbatim, so the JSON spelling keeps the
            # string shape distinct from the array shape on their wire.
            + r_tool_arguments(_family, "f", {"x": json.loads(_body)}, 0,
                               {"x": _body} if _family in {"minimax_m3", "solar_open2"} else None)
            + GUIDED_ONE_CALL,
            GUIDED_UNSUPPORTED, M, _visible,
        )
    EDGE.append((
        f"guided_json_native_parameter_{_shape}_before_payload",
        f"Response-prefilled guided output contains literal reasoning markup, then a native invocation with a JSON {_shape} argument and the real guided call. "
        "The native body remains owned by its invocation across every chunk boundary. "
        "This tests lexical ownership; the native argument need not satisfy the offered schema. "
        "Only the following Paris call dispatches; the native Rome value cannot become a guided payload or visible text.",
        ["I3", "I7"],
        [{"kind": "text", "text": None}, {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}],
        {"starting_state": "Response", "tool_output_mode": "GuidedJson", "named_tool": None},
        _native_json_inputs,
    ))
    if _shape == "array":
        EDGE.append((
            "guided_json_noncall_before_native_array_before_payload",
            "Response-prefilled required guided output begins with a complete non-call JSON object, "
            "then literal prose, a native invocation containing a call-shaped array, and the real guided call. "
            "The non-call value remains visible; it cannot disable native ownership of the later array. "
            "Only the final Paris call dispatches across every chunk boundary.",
            ["I3", "I7"],
            [{"kind": "text", "text": None}, {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}],
            {"starting_state": "Response", "tool_output_mode": "GuidedJson", "named_tool": None},
            {family: ("{}" + stimulus, verdict, peer, "{}" + visible)
             for family, (stimulus, verdict, peer, visible) in _native_json_inputs.items()},
        ))

EDGE += [
    ("qwen3_guided_reasoning_opener_inside_native_header",
     "Qwen guided output with no prefilled channel has a reasoning opener inside an unfinished native function header. "
     "The reasoning opener wins: without a reasoning closer, the function terminator and following JSON remain reasoning, not a dispatched call.",
     ["I3", "I5"],
     [{"kind": "reasoning", "text": 'x</function>[{"name":"f","arguments":{}}]'}],
     {"starting_state": "None", "tool_output_mode": "GuidedJson", "named_tool": None},
     OnlyFamilies({"qwen3": ('<function=<think>x</function>[{"name":"f","arguments":{}}]', GUIDED_UNSUPPORTED, M)})),
    ("muse_glimmer_guided_message_end_inside_native_header",
     "Muse guided output with no prefilled channel has a message-end marker inside an unfinished native invoke header. "
     "The native prefix is stripped, its remaining x is visible text, and the following guided call dispatches without leaking the header.",
     ["I3", "I5"],
     [{"kind": "text", "text": "x"}, {"kind": "tool_call", "name": "f", "arguments": {}}],
     {"starting_state": "None", "tool_output_mode": "GuidedJson", "named_tool": None},
     OnlyFamilies({"muse_glimmer": ('<atem:invoke name="x<|eom|>[{"name":"f","arguments":{}}]', GUIDED_UNSUPPORTED, M)})),
    ("deepseek_v4_guided_reasoning_opener_inside_native_body",
     "DeepSeek V4 Reasoning-prefilled guided output has a repeated reasoning opener inside a native invoke without parameters. "
     "The competing opener prevents whole-invocation suppression: the native prefix is stripped, f\">x remains reasoning, and the following guided call dispatches.",
     ["I3", "I5"],
     [{"kind": "reasoning", "text": 'f">x'}, {"kind": "tool_call", "name": "f", "arguments": {}}],
     {"starting_state": "Reasoning", "tool_output_mode": "GuidedJson", "named_tool": None},
     OnlyFamilies({"deepseek_v4": ('<｜DSML｜invoke name="f"><think>x</｜DSML｜invoke>[{"name":"f","arguments":{}}]', GUIDED_UNSUPPORTED, M)})),
    ("gemma4_guided_reasoning_opener_after_call_prefix",
     "Gemma Reasoning-prefilled guided output has a repeated thought opener immediately after bare call: with no function name or argument opener. "
     "The call: prefix remains reasoning text across the repeated thought marker; the thought closer then permits the following guided call.",
     ["I3", "I5"],
     [{"kind": "reasoning", "text": "call:x"}, {"kind": "tool_call", "name": "f", "arguments": {}}],
     {"starting_state": "Reasoning", "tool_output_mode": "GuidedJson", "named_tool": None},
     OnlyFamilies({"gemma4": ('call:<|channel>thought\nx<channel|>[{"name":"f","arguments":{}}]', GUIDED_UNSUPPORTED, M)})),
    ("gemma4_guided_response_extra_body_opener",
     "Gemma Response-prefilled guided output has an extra opening brace after a bare call header, without a native parameter key. The malformed wrapper is stripped and the following guided array still dispatches; the preceding UTF-8 prose remains visible.",
     ["I3", "I5"],
     [{"kind": "text", "text": "é "}, {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}],
     {"starting_state": "Response", "tool_output_mode": "GuidedJson", "named_tool": None},
     OnlyFamilies({"gemma4": ('é call:get_weather{' + GUIDED_ONE_CALL, GUIDED_UNSUPPORTED, M)})),
    ("kimi_k2_optional_prefix_name_overlap",
     "Kimi K2's optional functions. prefix is also a legal complete tool name. In functions.:17 the prefix must remain the name, including when a chunk ends immediately after the colon. The call uses the declared functions. tool with empty object arguments.",
     ["I5", "I7"],
     [{"kind": "tool_call", "name": "functions.", "arguments": {}}],
     {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
     OnlyFamilies({"kimi_k2": ("<|tool_calls_section_begin|><|tool_call_begin|>functions.:17<|tool_call_argument_begin|>{}<|tool_call_end|><|tool_calls_section_end|>", M, M)})),
]

# Group 4 (TC Malformed envelope) was a LABELLED group with zero cases, and the
# degenerate shape below had none either: no row anywhere pinned that control
# markup ALONE emits nothing. Both are native, so the input is per family.
EDGE += [
    ("tool_markup_only_emits_nothing",
     "The whole generated output is control markup and nothing else — an empty DSML calls envelope for DeepSeek V4.1, or a stray close for the other families. "
     "Everything is stripped, so the parser emits NO events at all. Until "
     "this case there was no row with an empty golden: every case asserted something was "
     "produced, so 'markup alone leaks nothing' (`I3`) was never actually pinned.",
     ["P2"],
     [],
     {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
     {"finish_reason": "stop"},
     by_family(lambda fam: (control_tokens(fam)[2] if fam == "deepseek_v41" else "") + control_tokens(fam)[3],
               D("UNSUPPORTED", "vLLM base case does not capture a markup-only turn"),
               {"verdict": "match", "note": "control markup emits nothing"})),

    ("tool_block_never_closed_then_text",
     "A tool block opens and the model never closes it, then keeps writing prose. Nothing is "
     "emitted: the prose is BLOCK CONTENT, not the user's answer, so it drops with the "
     "unrecoverable call — the same contract `truncated_tool_eof` (5.a) pins, here with the "
     "block opening at position 0 so no reasoning survives to mask it. Worth pinning "
     "precisely because the bytes look like an answer; the envelope is what decides.",
     ["P2"],
     [],
     {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
     {"finish_reason": "stop"},
     # A Mistral envelope closes only with its JSON body, so the open envelope is an
     # open body; a bare name after `[TOOL_CALLS]` would be a complete zero-arg call.
     by_family(lambda fam: (
                   '[TOOL_CALLS]get_weather[ARGS]{"city": "still thinking about it'
                   if fam == "mistral_4"
                   else "<|start|>assistant to=functions.get_weather<|channel|>commentary "
                   "<|message|>still thinking about it"
                   if fam == "gpt_oss"
                   else f"{control_tokens(fam)[2]}still thinking about it"
               ),
               D("UNSUPPORTED", "vLLM base case does not capture an unterminated envelope"),
               {"verdict": "match", "note": "P2: unterminated envelope drops its content"})),
]

HARMONY_EDGE_INPUTS = {
    "deepseek_v41_mixed_control_text_in_string": (
        "<|start|>assistant to=functions.f<|channel|>commentary <|message|>"
        + json.dumps(
            {"x": _MIXED_CONTROL_STRINGS["gpt_oss"]}, ensure_ascii=False
        )
        + "<|call|>"
    ),
    "truncated_tool_eof": (
        "<|start|>assistant<|channel|>analysis<|message|>ok<|end|>"
        "<|start|>assistant to=functions.get_weather<|channel|>commentary "
        "<|message|>{\"city\":\"Par"
    ),
    "reason_unterminated": (
        "<|start|>assistant<|channel|>analysis<|message|>thinking but stream ends"
    ),
    "arg_marker_in_string": (
        "<|start|>assistant to=functions.run<|channel|>commentary "
        "<|message|>{\"cmd\":\"git log <|call|> --oneline\"}<|call|>"
    ),
    "orphan_close_after_prose": "I will check that. <|end|>",
    "empty_args": (
        "<|start|>assistant to=functions.get_weather<|channel|>commentary "
        "<|message|>{}<|call|>"
    ),
    "tool_no_close": (
        "<|start|>assistant to=functions.get_weather<|channel|>commentary "
        "<|message|>{\"city\":\"Paris\"}"
    ),
    "reason_markup_in_arg": (
        "<|start|>assistant to=functions.log<|channel|>commentary <|message|>"
        "{\"note\":\"<|start|>assistant<|channel|>analysis<|message|>secret<|end|>\"}"
        "<|call|>"
    ),
    "reason_markup_in_arg_with_text": (
        "<|start|>assistant<|channel|>final<|message|>Logging now: "
        "<|start|>assistant to=functions.log<|channel|>commentary <|message|>"
        "{\"note\":\"<|start|>assistant<|channel|>analysis<|message|>secret<|end|>\"}"
        "<|call|><|start|>assistant<|channel|>final<|message|> done.<|return|>"
    ),
    "two_adjacent_reason_spans": (
        "<|start|>assistant<|channel|>analysis<|message|>first<|end|>"
        "<|start|>assistant<|channel|>analysis<|message|>\nsecond<|end|>"
        "<|start|>assistant<|channel|>final<|message|>done<|return|>"
    ),
    "prefilled_reasoning_with_tool": (
        "checking weather<|end|><|start|>assistant to=functions.get_weather"
        "<|channel|>commentary <|message|>{\"city\":\"Paris\"}<|call|>"
    ),
    "prefilled_reasoning_then_text_then_tool": (
        "weighing options<|end|><|start|>assistant<|channel|>final<|message|>"
        "Here's what I found: <|return|>"
        "<|start|>assistant to=functions.get_weather<|channel|>commentary "
        "<|message|>{\"city\":\"Paris\"}<|call|>"
    ),
    "prefilled_reasoning_then_text": (
        "no tool needed<|end|><|start|>assistant<|channel|>final<|message|>"
        "The answer is 42.<|return|>"
    ),
    "prefilled_reasoning_redundant_opener": (
        "<|start|>assistant<|channel|>analysis<|message|>checking weather<|end|>"
        "<|start|>assistant to=functions.get_weather<|channel|>commentary "
        "<|message|>{\"city\":\"London\"}<|call|>"
    ),
    "prefilled_reasoning_truncated": "analyzing data",
    "prefilled_response_reasoning_markers_literal": (
        "<think>literal</think> then a call"
        "<|start|>assistant to=functions.get_weather<|channel|>commentary "
        "<|message|>{\"city\":\"Paris\"}<|call|>"
    ),
}

HARMONY_EDGE_GOLDEN_VALUES = {
    "arg_marker_in_string": "git log <|call|> --oneline",
    "deepseek_v41_mixed_control_text_in_string": _MIXED_CONTROL_STRINGS["gpt_oss"],
    "reason_markup_in_arg": "<|start|>assistant<|channel|>analysis<|message|>secret<|end|>",
    "reason_markup_in_arg_with_text": "<|start|>assistant<|channel|>analysis<|message|>secret<|end|>",
    "prefilled_response_reasoning_markers_literal": "<think>literal</think> then a call",
}

HARMONY_EDGE_GOLDENS = {
    "tool_no_close": [],
}

# Harmony messages cannot contain a second live message start nested inside an
# unfinished reasoning body. Those two cross-channel nesting probes are outside
# the valid GPT-OSS message grammar; recovery is covered by the resynchronization
# case above.
HARMONY_INAPPLICABLE_EDGE_CASES = {
    # Harmony control spellings in message prose are actual control tokens. The
    # equivalent payload-ownership case is covered inside a JSON argument string.
    "native_quoted_control_in_response",
    "native_quoted_control_in_reasoning",
    "native_single_quoted_word_control",
    "native_single_quote_contraction_response",
    "native_single_quote_contraction_reasoning",
    "native_quoted_incomplete_header",
    "native_quoted_control_then_call",
    # Harmony has one call terminator, not distinct tool-open and tool-close tokens.
    "guided_json_tool_open_before_payload",
    # These literal specimens rely on separate invoke or parameter brackets.
    # Interrupted Harmony reasoning is represented by its native variant beneath
    # the same shared heading, rather than by inventing another nested request.
    "guided_json_schema_error_not_a_call_bare_opener",
    "guided_json_gt_in_argument_bare_opener",
    "guided_json_gt_in_argument_named_bare_opener",
    "tool_in_reason",
    "tool_in_reason_with_text",
}

GPT_OSS_LEGACY_NON_HARMONY_SCENARIOS = {
    "tool_block_never_closed_then_text",
}


for _with_text in (False, True):
    _before = "I should check. "
    _after = " now answer"
    _events = [
        {"kind": "reasoning", "text": _before},
        {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}},
        {"kind": "reasoning", "text": _after},
    ]
    _input = (
        r_reason("gpt_oss", _before).removesuffix(control_tokens("gpt_oss")[1])
        + r_tool("gpt_oss", "get_weather", "city", "Paris", 0)
        + r_reason("gpt_oss", _after)
    )
    if _with_text:
        _input = r_text("gpt_oss", "Sure. ") + _input + r_text("gpt_oss", " Here you go.")
        _events = [{"kind": "text", "text": "Sure. "}, *_events,
                   {"kind": "text", "text": " Here you go."}]
    EDGE.append((
        "gpt_oss_interrupted_reasoning_then_tool" + ("_with_text" if _with_text else ""),
        "A Harmony tool message interrupts analysis without its message-end token. "
        "The tool call survives, and a later explicit analysis header resumes reasoning. "
        + ("Visible messages before and after retain their order." if _with_text else "No implicit reasoning stack is assumed."),
        ["I3", "I6"], _events,
        {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
        OnlyFamilies({"gpt_oss": (_input, D("UNSUPPORTED", VLLM_UNCAPTURABLE["gpt_oss"]), M)}),
    ))

for _empty, _bad_body in ((True, "not-json"), (False, '{"city":')):
    _arguments = {} if _empty else {"city": "Paris"}
    _header = r_tool_arguments("gpt_oss", "bad", {}, 0).split("{", 1)[0]
    EDGE.append((
        "gpt_oss_invalid_tool_body_then_" + ("empty_call" if _empty else "valid_call"),
        "A completed native JSON tool message contains invalid JSON. Preserve the following call and the family's malformed-body fallback, including "
        + ("empty arguments." if _empty else "arguments."),
        ["P2", "I7"],
        [{"kind": "tool_call", "name": "get_weather", "arguments": _arguments}],
        {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
        OnlyFamilies({"gpt_oss": (
            _header + _bad_body + control_tokens("gpt_oss")[3]
            + r_tool_arguments("gpt_oss", "get_weather", _arguments, 0),
            D("UNSUPPORTED", VLLM_UNCAPTURABLE["gpt_oss"]), M,
        )}),
    ))

EDGE.append((
    "gpt_oss_interrupted_reasoning_then_response",
    "An explicit native response header interrupts reasoning without its prior channel terminator. Preserve the reasoning and the following visible answer.",
    ["I1", "I3"],
    [{"kind": "reasoning", "text": "checking"}, {"kind": "text", "text": "done"}],
    {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
    OnlyFamilies({"gpt_oss": (
        r_reason("gpt_oss", "checking").removesuffix(control_tokens("gpt_oss")[1])
        + r_text("gpt_oss", "done"), D("UNSUPPORTED", VLLM_UNCAPTURABLE["gpt_oss"]), M,
    )}),
))


HARMONY_CONSISTENT_MARKER_CASES = ("reason_markup_in_arg", "reason_markup_in_arg_with_text")
for _parent in HARMONY_CONSISTENT_MARKER_CASES:
    _events = [{"kind": "tool_call", "name": "log", "arguments": {
        "note": HARMONY_EDGE_GOLDEN_VALUES[_parent].replace(">secret<", ">reconsider<"),
    }}]
    if _parent.endswith("_with_text"):
        _events = [{"kind": "text", "text": "Logging now: "}, *_events,
                   {"kind": "text", "text": " done."}]
    EDGE.append((
        _parent + "_consistent",
        "Native reasoning markers inside a tool argument remain literal data. Reuse the shared reconsider prose while preserving the original Harmony markers and surrounding narration.",
        [], _events,
        {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
        {"finish_reason": "stop"},
        OnlyFamilies({"gpt_oss": (
            HARMONY_EDGE_INPUTS[_parent].replace(">secret<", ">reconsider<"),
            D("UNSUPPORTED", "No peer capture recorded for this request."), M,
        )}),
        [],
    ))

_response_segments = next(case[3] for case in CLEAN if case[0] == "reason_then_content")

EDGE.append((
    "interrupted_reasoning_then_response",
    "An explicit native response header interrupts reasoning without its prior channel terminator. Preserve the reasoning and following visible answer with the existing native response-header cases.",
    {"beam": ["I1", "I3"], "gpt_oss": ["I1", "I3"],
     "kimi_k3": ["P2"], "muse_glimmer": ["I1", "I3"]},
    golden_of(_response_segments),
    {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
    {"finish_reason": "stop"},
    OnlyFamilies({family: (
        r_reason(family, _response_segments[0][1]).removesuffix(control_tokens(family)[1])
        + r_text(family, _response_segments[1][1]),
        D("UNSUPPORTED", "No peer capture recorded for this request."), M,
    ) for family in ("beam", "gpt_oss", "kimi_k3", "muse_glimmer")}),
    {"beam": [], "gpt_oss": [], "kimi_k3": unified_tools(), "muse_glimmer": []},
))


EDGE += [
    ("guided_json_native_markup_only",
     "Guided decoding receives one complete native tool call instead of bare JSON. The whole turn is control markup, so it emits no events. Every stream split must match the whole-input result; consuming the invoke header before its terminator leaks the parameter body as user-visible text (`I6`).",
     ["I3", "I6"],
     [],
     {"starting_state": "None", "tool_output_mode": "GuidedJson", "named_tool": None},
     {"finish_reason": "stop"},
     guided_surroundings(
         lambda fam: r_tool(fam, "get_weather", "city", "Paris", 0),
         "native markup is stripped as one control-only turn, independent of chunking",
         lambda fam: ([{"kind":"tool_call","name":"get_weather","arguments":{"city":"Paris"}}]
                      if fam == "minimax_m3" else []))),

    # Missing reasoning terminator CROSSED with a guided wrapper. `31-7`
    # (`guided_json_wrapped_in_tool_markup`) already pins a wrapper around the payload
    # OUTSIDE reasoning, and `41.*` pins an unterminated thought on its own; neither
    # asks what happens when a thought the model never closed runs straight into the
    # wrapper. That crossing is where both shipped families emitted the payload as
    # REASONING and dispatched nothing — the worst outcome available, because the
    # client sees a plausible answer and never learns a call was lost.
    ("guided_json_unterminated_reasoning_then_wrapped_payload",
     "A thought whose closer never arrives, running straight into native tool markup wrapping the guided payload. The model routed away from the reasoning channel and simply omitted the terminator, so the thought ends at that markup and the payload is a call. Contrast with `31-8`, where the same markup has PROSE behind it and is narration the model wrote while thinking — there the span stays open and the markup is stripped. What separates the two is whether the guided payload follows, not which marker appeared.",
     ["P2", "I6"],
     [{"kind": "reasoning", "text": "thinking"},
      {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}],
     {"starting_state": "None", "tool_output_mode": "GuidedJson", "named_tool": None},
     {"finish_reason": "tool_calls"},
     guided_surroundings(
         lambda fam: (f"{control_tokens(fam)[0]}thinking"
                      f"{control_tokens(fam)[2]}{GUIDED_ONE_CALL}{control_tokens(fam)[3]}"),
         "unterminated thought ends at the wrapper; the wrapped payload still dispatches")),
]


# M3 alone opts into native recovery after JSON guidance. Keep the live M3
# regression in this conversion; existing families retain their authored corpus.
for _named in [False, True]:
    _reason = [{"kind":"reasoning","text":"Check."}]
    EDGE.append((
        "guided_native_after_prefilled_reasoning_" + ("named" if _named else "required"),
        "M3 emits a native call after closing prompt-prefilled reasoning despite JSON guidance. The parser recovers the call and emits the reasoning exactly once.",
        ["I6", "I7"], _reason + [{"kind":"tool_call","name":"get_weather","arguments":{"city":"Paris"}}],
        {"starting_state":"Reasoning", "tool_output_mode":"GuidedJson", "named_tool":"get_weather" if _named else None},
        {"finish_reason":"stop"},
        OnlyFamilies({"minimax_m3": (
            "Check.</mm:think>" + r_tool("minimax_m3", "get_weather", "city", "Paris", 0),
            D("UNSUPPORTED", "vLLM base case does not use GuidedJson"), M,
        )}),
    ))

# Qi's constructed review repro combines an argument-owned closer with the real
# reasoning closer after a bare invoke. No live MiniMax model output was captured.
EDGE.append((
    "minimax_m3_bare_invoke_reasoning_close_after_call",
    "Authored 2026-12-05 from Qi's constructed review repro, not a live model run. With prompt-prefilled reasoning, Plan. precedes a bare lookup invoke whose q string contains a literal </mm:think>; the real closer follows </invoke>. Keep Plan. in reasoning, preserve the argument marker, emit lookup, and expose Answer as text. Model output is unverified.",
    ["I2", "I5", "P6", "I7"],
    [
        {"kind": "reasoning", "text": "Plan. "},
        {"kind": "tool_call", "name": "lookup", "arguments": {"q": "literal </mm:think> suffix"}},
        {"kind": "text", "text": "Answer"},
    ],
    {"starting_state": "Reasoning", "tool_output_mode": "Native", "named_tool": None},
    {"finish_reason": "stop"},
    OnlyFamilies({"minimax_m3": (
        'Plan. ]<]minimax[>[<invoke name="lookup">'
        "]<]minimax[>[<q>literal </mm:think> suffix]<]minimax[>[</q>]"
        "<]minimax[>[</invoke></mm:think>Answer",
        D("UNSUPPORTED", "vLLM does not capture this MiniMax native-prefill repro."),
        M,
    )}),
    [{"name": "lookup", "parameters": {
        "type": "object", "properties": {"q": {"type": "string"}},
    }}],
))

# Only the M3 template repeats a parameter's name in its closing tag
# (`]<]minimax[>[</KEY>`); every other registered grammar closes a parameter with
# a generic marker or has none, so closer-spelling recovery is M3-specific. A
# closer pairs with its opener when the names are equal or one is the camelCase
# spelling of the other; a closer naming no open tag makes its invoke malformed.
_M3_CLOSER_TOOLS = [
    {"name": "run", "parameters": {"type": "object", "properties": {
        "timeout_ms": {"type": "integer"}, "workdir": {"type": "string"},
        "work_dir": {"type": "string"}, "payload": {"type": "object"},
        "cfg": {"type": "object", "properties": {
            "work_dir": {"type": "string"}, "time_out": {"type": "integer"}}},
    }}},
    {"name": "camel", "parameters": {"type": "object", "properties": {
        "timeoutMs": {"type": "integer"}}}},
]
_M3_UNKNOWN_NESTED_CLOSER = ("run", "<payload><broken>1</wrong>raw-text-not-xml</payload>")


def _m3_closer_block(*invokes):
    """One M3 tool block; every tag in the authored bodies gets the namespace token."""
    body = "".join(f'<invoke name="{name}">{params}</invoke>' for name, params in invokes)
    return f"<tool_call>{body}</tool_call>".replace("<", "]<]minimax[>[<")


for _scenario, _description, _invokes, _golden in [
    ("m3_closer_camel_case_closes_snake_case_opener",
     "A camelCase closer `</timeoutMs>` ends its snake_case opener `<timeout_ms>`, so the declared integer and the following `workdir` argument are both kept.",
     [("run", "<timeout_ms>10800000</timeoutMs><workdir>/tmp</workdir>")],
     [{"kind": "tool_call", "name": "run", "arguments": {"timeout_ms": 10800000, "workdir": "/tmp"}}]),
    ("m3_closer_snake_case_closes_camel_case_opener",
     "A snake_case closer `</timeout_ms>` ends its camelCase opener `<timeoutMs>`, and the declared `timeout_ms` spelling names and types the argument.",
     [("run", "<timeoutMs>1</timeout_ms><workdir>/tmp</workdir>")],
     [{"kind": "tool_call", "name": "run", "arguments": {"timeout_ms": 1, "workdir": "/tmp"}}]),
    ("m3_closer_declared_spelling_names_the_argument",
     "When only the closer's spelling is declared, `<timeout_ms>1</timeoutMs>` becomes the `timeoutMs` argument, typed by that property's integer schema.",
     [("camel", "<timeout_ms>1</timeoutMs>")],
     [{"kind": "tool_call", "name": "camel", "arguments": {"timeoutMs": 1}}]),
    ("m3_closer_camel_case_string_then_second_call",
     "A string value ends at its first equivalent closer `</workDir>`, so the following invoke is a second call instead of part of the first value.",
     [("run", "<work_dir>/tmp</workDir>"), ("run", "<work_dir>/var</work_dir>")],
     [{"kind": "tool_call", "name": "run", "arguments": {"work_dir": "/tmp"}},
      {"kind": "tool_call", "name": "run", "arguments": {"work_dir": "/var"}}]),
    ("m3_closer_camel_case_string_in_object",
     "A string child of an object parameter ends at its camelCase closer `</workDir>`, leaving a clean nested `work_dir` value.",
     [("run", "<cfg><work_dir>/tmp</workDir></cfg>")],
     [{"kind": "tool_call", "name": "run", "arguments": {"cfg": {"work_dir": "/tmp"}}}]),
    ("m3_closer_unknown_top_level_closer_alone",
     "A top-level closer `</timeout>` names no open tag, so the only invoke is malformed and dropped: the turn emits nothing and raises no error.",
     [("run", "<timeout_ms>1</timeout><workdir>/tmp</workdir>")],
     []),
    ("m3_closer_unknown_nested_closer_alone",
     "A nested closer `</wrong>` names no open tag, so the only invoke is malformed and dropped: the turn emits nothing and raises no error.",
     [_M3_UNKNOWN_NESTED_CLOSER],
     []),
    ("m3_closer_unknown_nested_closer_then_valid_call",
     "An invoke made malformed by the nested closer `</wrong>` is dropped once the following invoke parses, and that invoke is the only call.",
     [_M3_UNKNOWN_NESTED_CLOSER, ("run", "<workdir>/tmp</workdir>")],
     [{"kind": "tool_call", "name": "run", "arguments": {"workdir": "/tmp"}}]),
]:
    EDGE.append((
        _scenario, _description, ["I7"], _golden,
        {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
        {"finish_reason": "stop", "single_chunk": True},
        OnlyFamilies({"minimax_m3": (
            _m3_closer_block(*_invokes), D("UNSUPPORTED", "No peer capture recorded."), M,
        )}),
        _M3_CLOSER_TOOLS,
    ))

# A control marker in a response that the prompt already opened is text, not structure.
# Muse exercises this through its unframed recipient headers; marker-pair families use
# their reasoning envelope. The bytes differ, but each variant tests the same request
# initialization boundary: the parser must not reopen a private channel after Response
# was selected, then must still dispatch the following guided payload.
QUOTED_BARE_HEADER = [
    ("guided_json_quoted_bare_header_in_answer", "self",
     "A `to=self` header QUOTED inside the visible answer, after the turn has already been routed to the user. The words are the model's prose and only the marker is structural, so the answer stays one run. Promoting the quote opened a real THOUGHT and split the answer in two, which reaches the client as an answer plus chain-of-thought the model never meant to expose."),
    ("guided_json_quoted_bare_tool_header_in_answer", "get_weather",
     "Muse's quoted TOOL-recipient header remains visible answer text. Promoting it deletes the `to=…` words instead of splitting the answer. Only Muse has this recipient boundary; changing a word inside another family's reasoning envelope duplicates `35-1`."),
]

# The scope siblings: turn position and open channel are independent axes, and the
# quoted-header pair above only exercises one of them (routed by a HEADER). These two
# cross the other axis — routed by a PAYLOAD, and inside an open thought — which is
# where a single boolean silently gave the wrong answer in both directions.
QUOTED_BARE_HEADER += [
    ("guided_json_quoted_bare_header_after_payload", "self",
     "A `to=self` header quoted AFTER the guided payload has already dispatched. No header routed this turn — the payload did — so a reader that tracks only 'has a header been seen' stays permissive and promotes the quote into a thought. Same corruption as the header-routed case, reached down the other axis."),
]

_RECOVERY_INSIDE_THOUGHT = (
    "guided_json_bare_tool_header_recovers_inside_a_thought",
    "A bare `to=NAME` header inside an OPEN thought, leading into the guided payload — the missing-terminator recovery boundary, with no framing on the header because the prompt consumed the turn's opening framing. The contrast with the quoted cases is the point: the same bare shape is structural here and prose there, decided by scope, not by whether a header has been seen before. A reader that closes its latch on the turn's first header demotes this one and leaks `to=NAME` into the reasoning.",
)



def _guided_response_markup_cases(recipient, after_payload=False):
    families = ("muse_glimmer",) if recipient != "self" else TEMPLATE_FAMILIES
    cases = {
        fam: (
            _guided_response_markup(fam, recipient, after_payload)[0],
            GUIDED_UNSUPPORTED,
            {"verdict": "match", "note": "Response keeps the quoted control marker out of the reasoning channel and the guided payload dispatches"},
            _guided_response_markup(fam, recipient, after_payload)[1],
        )
        for fam in families
    }
    return OnlyFamilies(cases) if recipient != "self" else cases


for _family, _scenario, _header in (
    ("deepseek_v41", "prefilled_response_guided_pending_invoke_header", '<｜DSML｜ invoke name="'),
    ("muse_glimmer", "prefilled_response_guided_closer_inside_invoke_quote", '<atem:invoke name="</atem:invoke>'),
):
    _markup, _visible = _guided_response_markup(_family, "self")
    EDGE.append((
        _scenario,
        "Response-prefilled guided output contains a quoted reasoning control marker, then an unfinished native invoke header before the JSON call. "
        "Response keeps the first marker as visible text; the pending tool header must remain owned by the scanner across chunks and never leak into that text.",
        ["I3", "I5"],
        [{"kind": "text", "text": _visible},
         {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}],
        {"starting_state": "Response", "tool_output_mode": "GuidedJson", "named_tool": None},
        OnlyFamilies({_family: (_markup.removesuffix(GUIDED_ONE_CALL) + _header + GUIDED_ONE_CALL, GUIDED_UNSUPPORTED, M)}),
    ))


for _name, _rcpt, _desc in QUOTED_BARE_HEADER:
    EDGE.append((
        _name,
        _desc,
        ["I3"],
         ([{"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}},
           {"kind": "text", "text": None}]
          if _name.endswith("after_payload") else
          [{"kind": "text", "text": None},
           {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}]),
        {"starting_state": "Response", "tool_output_mode": "GuidedJson", "named_tool": None},
         {"finish_reason": "tool_calls"},
         _guided_response_markup_cases(_rcpt, _name.endswith("after_payload")),
    ))

EDGE.append((
    _RECOVERY_INSIDE_THOUGHT[0],
    _RECOVERY_INSIDE_THOUGHT[1],
    ["P2"],
    # `"thinking "` keeps the separator space, byte-for-byte what the native scan emits:
    # it cuts the body at the `to=`, so that space is the thought's last byte. A bare
    # header ABSORBS that space when it opens a channel, which is right there and wrong
    # here, and the one-byte difference is still a parity failure.
    [{"kind": "reasoning", "text": "thinking "},
     {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}],
    {"starting_state": "Reasoning", "tool_output_mode": "GuidedJson", "named_tool": None},
    {"finish_reason": "tool_calls"},
    {
        fam: (
            f"thinking {control_tokens(fam)[2]}{GUIDED_ONE_CALL}{control_tokens(fam)[3]}"
            if fam not in MUSE_FAMILIES
            else f"thinking to=get_weather<|message|>{GUIDED_ONE_CALL}",
            GUIDED_UNSUPPORTED,
            {"verdict": "match",
             "note": "a native tool boundary inside prefilled reasoning ends the thought and dispatches the guided payload"},
        )
        for fam in TEMPLATE_FAMILIES
    },
))


# The corpus had no case where one control marker's terminator sits INSIDE a later
# marker, so nothing exercised "which marker owns this `>`". That gap let a stray
# prefix header borrow the `>` from a following thought opener and emit the model's
# PRIVATE reasoning as visible text. Added as a scenario, not just a unit test,
# because the property is grammar-shaped and every family has the same question.
EDGE += [
    ("guided_json_stray_prefix_before_reasoning",
     "A bare invoke HEADER with no terminator of its own sits before a reasoning span, so the only "
     "`>` in reach belongs to the thought opener. The header must NOT claim it: doing so consumed "
     "the opener, and the model's private reasoning was emitted as user-visible text (`I3`, and a "
     "privacy failure, not just a cosmetic leak). The header is incomplete markup and is stripped; "
     "the thought stays a thought.",
     ["I3"],
     [{"kind": "reasoning", "text": "secret"},
      {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}],
     {"starting_state": "None", "tool_output_mode": "GuidedJson", "named_tool": None},
     {"finish_reason": "stop"},
     guided_surroundings(
          lambda fam: f"{guided_invoke_prefix(fam)}{r_reason(fam, 'secret')}{GUIDED_ONE_CALL}",
         "a bare invoke header before a thought must not borrow the thought's terminator")),

    ("guided_json_narrated_prefix_inside_reasoning",
     "The model NARRATES an invoke header inside its thought and never terminates it, so the only "
     "`>` in reach belongs to the thought's own closer. The header is literal text the model wrote, "
     "so it is stripped and the surrounding thought survives intact — it must not swallow the closer "
     "and it must not survive into the reasoning the user sees.",
     ["I3"],
     [{"kind": "reasoning", "text": None},
      {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}],
     {"starting_state": "None", "tool_output_mode": "GuidedJson", "named_tool": None},
     {"finish_reason": "stop"},
     guided_surroundings(
          lambda fam: f"{r_reason(fam, 'I' + chr(39) + 'll call ' + guided_invoke_prefix(fam) + 'get_weather')}{GUIDED_ONE_CALL}",
         "a narrated invoke header inside a thought is stripped, closer and thought intact",
         fill=lambda fam: "I'll call get_weather")),
]


def _entry(spec, fam):
    """Resolve shared or family-specific authored metadata for `fam`."""
    if isinstance(spec, dict) and set(spec) <= set(FAMILIES) and "verdict" not in spec:
        if fam == "muse_spark" and fam not in spec and "muse_glimmer" in spec:
            return spec["muse_glimmer"]
        if fam in {"deepseek_v4", "deepseek_v41", "glm47"} and fam not in spec:
            return spec["qwen3"]
        return spec[fam]
    return spec


def _init_is_request_scoped(init):
    """True when a case declares a request mode a pre-unified build cannot see."""
    init = init or {}
    return (init.get("tool_output_mode", "Native") != "Native"
            or init.get("starting_state", "None") != "None"
            or init.get("structural_tag") is not None)

def _dynamo_entry_for_init(spec, family, init):
    if family not in UNIFIED_FAMILIES and _init_is_request_scoped(init):
        return D("UNSUPPORTED", "no native unified parser in this build, so the split path cannot honour this request mode")
    return spec


def _vllm_entry(spec, fam):
    """`_entry` for the vLLM column, annotating a family no released vLLM can parse.

    An authored verdict that already carries a note said something specific about
    this case; only the shared, noteless `M` is replaced.
    """
    entry = _entry(spec, fam)
    caveat = VLLM_UNCAPTURABLE.get(fam)
    if caveat is not None and (not entry.get("note") or (fam == "muse_spark" and entry is V_MUSE)):
        return caveat
    return entry


def _vllm_entry_for_init(spec, fam, init):
    if fam == "gpt_oss":
        return D("UNSUPPORTED", "No GPT-OSS vLLM Unified capture is configured.")
    if _init_is_request_scoped(init):
        if init.get("tool_output_mode") != "Native":
            return GUIDED_UNSUPPORTED
        return D(
            "UNSUPPORTED",
            "vLLM base case does not set a starting channel state; conformance captures default generation only",
        )
    return _vllm_entry(spec, fam)


def _edge_case_family_policy(edge_case):
    return edge_case[-2] if len(edge_case) == 8 else edge_case[-1]


RECOVERY_RAW = '{"x":"unfinished'
RECOVERY_TOOLS = [
    {"name": "bad", "parameters": {"type": "object", "properties": {"value": {"type": "object"}}}},
    {"name": "echo", "parameters": {"type": "object", "properties": {"value": {"type": "string"}}, "required": ["value"]}},
]


def malformed_json_recovery(fam):
    following = [{"kind": "tool_call", "name": "echo", "arguments": {"value": value}} for value in ("é", "Café")]
    if fam == "kimi_k3":
        inp = k3_tools(k3_call("bad", 1, k3_json(RECOVERY_RAW)) + "".join(
            k3_call("echo", index, k3_argument("value", "string", value))
            for index, value in ((2, "é"), (3, "Café"))))
        golden = following
    elif fam == "kimi_k2":
        inp = ("<|tool_calls_section_begin|><|tool_call_begin|>functions.bad:0"
               f"<|tool_call_argument_begin|>{RECOVERY_RAW}<|tool_call_end|><|tool_calls_section_end|>")
        golden = [{"kind": "tool_call", "name": "bad", "arguments": {}}] + following
    elif fam == "gemma4":
        inp = '<|tool_call>call:bad{value:{x:<|"|>unfinished}}<tool_call|>'
        golden = following
    elif fam == "mistral_4":
        # The unclosed string swallows the later calls until EOF, where the body
        # ends at the first marker it swallowed.
        inp = f'[TOOL_CALLS]bad[ARGS]{{"value": {RECOVERY_RAW}'
        golden = [{"kind": "tool_call", "name": "bad", "arguments": {}}] + following
    else:
        inp = r_tool(fam, "bad", "value", RECOVERY_RAW, 0)
        if fam in ("deepseek_v4", "deepseek_v41"):
            inp = inp.replace('string="true"', 'string="false"')
        golden = ([{"kind": "tool_call", "name": "bad", "arguments": {"value": RECOVERY_RAW}}]
                  if fam != "deepseek_v41" else []) + following
    if fam != "kimi_k3":
        inp += "".join(r_tool(fam, "echo", "value", value, index)
                       for index, value in ((1, "é"), (2, "Café")))
    return inp, golden


EDGE.append((
    "malformed_json_then_two_valid_calls",
    "An unfinished JSON string with explicit call closers precedes echo(value=é) and echo(value=Café). Deliver the entire native input in one push, then finish: marker-aligned delivery masks the Kimi K3 0.7.13 lost-call defect. Preserve family malformed-value fallbacks and both later calls.",
    ["I2", "I7", "P2"], [],
    {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
    {"finish_reason": "stop", "single_chunk": True},
    {fam: (malformed_json_recovery(fam)[0], D("UNSUPPORTED", "No peer capture recorded."),
           D("LOSS" if fam == "gemma4" else "ERROR", "Known malformed-call recovery defect; later calls must survive.")
           if fam in ("gemma4", "deepseek_v41") else M, malformed_json_recovery(fam)[1])
     for fam in TEMPLATE_FAMILIES},
    RECOVERY_TOOLS,
))


# Keep this published stimulus intact: apparent outer closers are still raw
# argument data in most of these grammars. GLM and Gemma have different boundaries.
MISSING_INNER_CLOSERS = {
    'beam': ('<|start|>assistant to=get_weather<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name="location">unfinished<|call|>', '</rfl:parameter>', None),
    'minimax_m3': (']<]minimax[>[<tool_call>]<]minimax[>[<invoke name="get_weather">]<]minimax[>[<location>unfinished]<]minimax[>[</tool_call>', ']<]minimax[>[</location>', None),
    'deepseek_v4': ('<｜DSML｜tool_calls><｜DSML｜invoke name="get_weather"><｜DSML｜parameter name="location" string="true">unfinished</｜DSML｜tool_calls>', '</｜DSML｜parameter>', None),
    'deepseek_v41': ('<｜DSML｜ calls><｜DSML｜ invoke name="get_weather"><｜DSML｜ parameter name="location" string="true">unfinished</｜DSML｜ calls>', '</｜DSML｜ parameter>', None),
    'gemma4': ('<|tool_call>call:get_weather{location:<|"|>unfinished<tool_call|>', '<|"|>', None),
    'glm47': ('<tool_call>get_weather<arg_key>location</arg_key><arg_value>unfinished</tool_call>', '</arg_value>', None),
    'kimi_k3': ('<|open|>tools<|sep|><|open|>call tool="get_weather" index="1"<|sep|><|open|>argument key="location" type="string"<|sep|>unfinished<|close|>tools<|sep|>', '<|close|>argument<|sep|>', None),
    'muse_glimmer': ('<|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="location">unfinished</atem:function_calls><|eom|>', '</atem:parameter>', None),
    'qwen3': ('<tool_call><function=get_weather><parameter=location>unfinished</tool_call>', '</parameter>', '<tool_call><function=get_weather><parameter=location>Paris</parameter></function></tool_call>'),
}

SCENARIO_SUMMARIES = {
    "missing_inner_closers_then_valid_call": 'Native mode, default initialization: outer-close-looking bytes precede a call-shaped header while an argument is open. Deliver the whole input in one push, then finish. Related: invoke_close_inside_open_parameter_then_call and invoke_close_inside_open_parameter_then_empty_call instead place the invocation closer inside the open parameter.',
}


def _missing_inner_closers_case(family, prefix, closer, following):
    if following is None:
        following = r_tool(family, "get_weather", "location", "Paris", 0)
    paris = {"kind": "tool_call", "name": "get_weather", "arguments": {"location": "Paris"}}
    if family == "gemma4":
        golden = [paris]
        explanation = (
            'The second <|"|> closes the original string, leaving bare Paris where an object '
            'separator or closer is required. Discard that malformed candidate and recover only '
            'the complete get_weather(location=Paris) call.'
        )
    elif family == "glm47":
        golden = [{"kind": "tool_call", "name": "get_weather", "arguments": {"location": "unfinished"}}, paris]
        explanation = (
            "The outer </tool_call> can terminate GLM's final argument without </arg_value>. "
            "Preserve get_weather(location=unfinished), then emit the separate get_weather(location=Paris): two calls."
        )
    else:
        value = "unfinished" + prefix.partition("unfinished")[2] + following.partition(closer)[0]
        if family == "beam":
            value = value.removesuffix("\n")
        golden = [{"kind": "tool_call", "name": "get_weather", "arguments": {"location": value}}]
        explanation = (
            f"For this input, {closer} ends the raw string argument. Earlier outer-close-looking markers "
            "and the following call-shaped header are literal argument data. Emit one get_weather "
            "call whose location contains those bytes through Paris; do not dispatch a nested call."
        )
    description = (
        SCENARIO_SUMMARIES["missing_inner_closers_then_valid_call"] + " Oracle: " + explanation
    )
    return prefix + following, golden, description


MISSING_INNER_CLOSERS_CASES = {
    family: _missing_inner_closers_case(family, *stimulus)
    for family, stimulus in MISSING_INNER_CLOSERS.items()
}

EDGE.append((
    "missing_inner_closers_then_valid_call",
    {family: description for family, (_wire, _golden, description) in MISSING_INNER_CLOSERS_CASES.items()},
    ["I2", "I7", "P2"],
    [{"kind": "tool_call", "name": "get_weather", "arguments": {"location": "Paris"}}],
    {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
    {"finish_reason": "stop", "single_chunk": True},
    OnlyFamilies({
        family: (
            wire, D("UNSUPPORTED", "No peer capture recorded."), M, golden,
        )
        for family, (wire, golden, _description) in MISSING_INNER_CLOSERS_CASES.items()
    }),
    {family: [{"name": "get_weather", "parameters": {
        "type": "object", "properties": {"location": {"type": "string"}},
        "required": ["location"],
    }}] for family in MISSING_INNER_CLOSERS},
))


DEEPSEEK_V41_REDUNDANT_SCENARIOS = {
    "prefilled_reasoning_with_tool": "reason_then_tool",
    "prefilled_reasoning_then_text_then_tool": "interstitial_text",
    "prefilled_reasoning_then_text": "reason_then_content",
}

KIMI_PROGRESS_FORMS = {
    "k2": ("kimi_k2", '<|tool_calls_section_begin|><|tool_call_begin|>functions.write_file:0<|tool_call_argument_begin|>{"count":7,"content":"', '"}', '<|tool_call_end|>', '<|tool_calls_section_end|>'),
    "k3_typed": ("kimi_k3", '<|open|>tools<|sep|><|open|>call tool="write_file" index="1"<|sep|><|open|>argument key="count" type="number"<|sep|>7<|close|>argument<|sep|><|open|>argument key="content" type="string"<|sep|>', '<|close|>argument<|sep|>', '<|close|>call<|sep|>', '<|close|>tools<|sep|>'),
    "k3_json": ("kimi_k3", '<|open|>tools<|sep|><|open|>call tool="write_file" index="1"<|sep|><|open|>json type="object"<|sep|>{"count":7,"content":"', '"}<|close|>json<|sep|>', '<|close|>call<|sep|>', '<|close|>tools<|sep|>'),
}
WRITE_FILE_TOOLS = [{"name": "write_file", "parameters": {
    "type": "object", "properties": {"count": {"type": "integer"}, "content": {"type": "string"}},
    "required": ["count", "content"],
}}]
for form, (family, prefix, value_close, call_close, section_close) in KIMI_PROGRESS_FORMS.items():
    for chunk_size in (7, 1024):
        stages = [prefix + "q" * 3072, "q" * 1024, value_close, call_close, section_close]
        chunks = [stage[offset:offset + chunk_size] for stage in stages
                  for offset in range(0, len(stage), chunk_size)]
        EDGE.append((
            f"kimi_native_{form}_count_content_chunk{chunk_size}",
            f"Native Kimi {form} count-before-content call with {chunk_size}-byte delivery. Pause after 3072 q characters, after 1024 more, and after value, call, and section closure. Release stable identity and numeric count before closure; completion requires the native call boundary. Other families cannot express this Kimi native envelope and ID grammar.",
            ["I3", "I5", "I7"],
            [{"kind": "tool_call", "name": "write_file", "arguments": {"count": 7, "content": "q" * 4096}}],
            {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
            {"finish_reason": "stop", "input_chunks": {family: chunks}},
            OnlyFamilies({family: ("".join(stages), D("UNSUPPORTED", "Native paused delivery is measured by Dynamo captures."), M)}),
            WRITE_FILE_TOOLS,
        ))


for scenario, description, payload, arguments in (
    ("kimi_native_trailing_syntax_whitespace", "Malformed K2 JSON ends after an argument colon and syntax whitespace. One-character native delivery must match buffered malformed recovery and must not retract released bytes. The existing Unified assembler warns and projects malformed completed arguments to an empty object.", '{"count":7,"content": \t\n', {}),
    ("kimi_native_valid_object_trailing_garbage", "Valid K2 JSON is followed by garbage before the native call closer. One-character native delivery must retain only the valid object and must not append the garbage.", '{"count":7,"content":"q"} trailing', {"count": 7, "content": "q"}),
):
    native = '<|tool_calls_section_begin|><|tool_call_begin|>functions.write_file:0<|tool_call_argument_begin|>' + payload + '<|tool_call_end|><|tool_calls_section_end|>'
    EDGE.append((
        scenario, description, ["I3", "I5", "I7"],
        [{"kind": "tool_call", "name": "write_file", "arguments": arguments}],
        {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
        {"finish_reason": "stop", "input_chunks": {"kimi_k2": list(native)}},
        OnlyFamilies({"kimi_k2": (native, D("UNSUPPORTED", "Native K2 malformed recovery is measured by Dynamo captures."), M)}),
        WRITE_FILE_TOOLS,
    ))


KIMI_UNTERMINATED_NATIVE = '<|tool_calls_section_begin|><|tool_call_begin|>functions.write_file:0<|tool_call_argument_begin|>{"x":"abc <|tool_call_end|><|tool_calls_section_end|>'
EDGE.append((
    "kimi_native_incompatible_string_recovery",
    "An unterminated K2 JSON string ends with whitespace before native closers. Hold unresolved closers and trailing whitespace during one-character delivery so EOF recovery preserves the buffered malformed fallback without retracting arguments or leaking markers. The Unified assembler projects the recovered malformed arguments to an empty object.",
    ["I3", "I5", "I7"], [{"kind": "tool_call", "name": "write_file", "arguments": {}}],
    {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
    {"finish_reason": "stop", "input_chunks": {"kimi_k2": list(KIMI_UNTERMINATED_NATIVE)}},
    OnlyFamilies({"kimi_k2": (KIMI_UNTERMINATED_NATIVE, D("UNSUPPORTED", "Native K2 recovery is measured by Dynamo captures."), M)}),
    [{"name": "write_file", "parameters": {"type": "object", "properties": {"x": {"type": "string"}}}}],
))


KIMI_TYPED_SPACED = KIMI_PROGRESS_FORMS["k3_typed"][1].replace(
    '<|close|>argument<|sep|><|open|>argument',
    '<|close|>argument<|sep|>' + " " * 4096 + '<|open|>argument',
) + "q" + "".join(KIMI_PROGRESS_FORMS["k3_typed"][2:])
EDGE.append((
    "kimi_native_incremental_interfield_whitespace",
    "A valid native typed K3 call has 4096 spaces between count and content fields. Seven-character delivery must retain unresolved lookahead and scan each whitespace byte once while preserving numeric count and the completed call.",
    ["I3", "I5", "I7"], [{"kind": "tool_call", "name": "write_file", "arguments": {"count": 7, "content": "q"}}],
    {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
    {"finish_reason": "stop", "input_chunks": {"kimi_k3": [KIMI_TYPED_SPACED[offset:offset + 7] for offset in range(0, len(KIMI_TYPED_SPACED), 7)]}},
    OnlyFamilies({"kimi_k3": (KIMI_TYPED_SPACED, D("UNSUPPORTED", "Native typed K3 is measured by Dynamo captures."), M)}),
    WRITE_FILE_TOOLS,
))


KIMI_REJECTED_HEADER_CONTENT = "head<|close|>argument<|sep|> <|open|>argument gibberish<|sep|>" + "q" * 3072
KIMI_REJECTED_HEADER_STAGES = [KIMI_PROGRESS_FORMS["k3_typed"][1] + KIMI_REJECTED_HEADER_CONTENT, *KIMI_PROGRESS_FORMS["k3_typed"][2:]]
EDGE.append((
    "kimi_native_rejected_next_header_progress",
    "A native typed K3 string includes a literal argument closer followed by a complete invalid next header and 3072 q characters. Seven-character delivery must reject that header as syntax and resume literal string progress before the real value closer.",
    ["I3", "I5", "I7"], [{"kind": "tool_call", "name": "write_file", "arguments": {"count": 7, "content": KIMI_REJECTED_HEADER_CONTENT}}],
    {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
    {"finish_reason": "stop", "input_chunks": {"kimi_k3": [stage[offset:offset + 7] for stage in KIMI_REJECTED_HEADER_STAGES for offset in range(0, len(stage), 7)]}},
    OnlyFamilies({"kimi_k3": ("".join(KIMI_REJECTED_HEADER_STAGES), D("UNSUPPORTED", "Native typed K3 is measured by Dynamo captures."), M)}),
    WRITE_FILE_TOOLS,
))


KIMI_QUOTED_BOUNDARY_ARGUMENTS = {
    "x": {"inner": '<|close|>argument<|sep|><|open|>argument<|sep|>'}, "y": "OK",
}
KIMI_QUOTED_BOUNDARY_INPUT = r_tool_arguments("kimi_k3", "inspect", KIMI_QUOTED_BOUNDARY_ARGUMENTS, 0)
EDGE.append((
    "kimi_k3_typed_json_marker_payload",
    "Native K3 with no prefilled state: a typed object field contains a quoted argument close and next-header marker, followed by a string field. One-character delivery must preserve the nested JSON and complete one call. Other families lack K3's typed XTML argument-boundary grammar; shared marker-in-string cases cover their native envelopes.",
    ["I3", "I5", "I7"], [{"kind": "tool_call", "name": "inspect", "arguments": KIMI_QUOTED_BOUNDARY_ARGUMENTS}],
    {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
    {"finish_reason": "stop", "finish_step": True, "input_chunks": {"kimi_k3": list(KIMI_QUOTED_BOUNDARY_INPUT)}},
    OnlyFamilies({"kimi_k3": (KIMI_QUOTED_BOUNDARY_INPUT, D("UNSUPPORTED", "Native typed K3 is measured by Dynamo captures."), M)}),
    [{"name": "inspect", "parameters": {"type": "object", "properties": {
        "x": {"type": "object", "properties": {"inner": {"type": "string"}}, "required": ["inner"]},
        "y": {"type": "string"},
    }, "required": ["x", "y"]}}],
))


K3_RESPONSE_LITERAL = k3_close("argument") + r_text("kimi_k3", "literal") + "after"
K3_MARKER_PROGRESS_ARGUMENTS = {"q": r_text("kimi_k3", "literal"), "content": "x" * 4096}
KIMI_REPEATED_HANDOFF_CHUNKS = [
    "Answer. .<|close|>think<|sep|>",
    "<|open|>response<|sep|>.",
]
KIMI_REPEATED_HANDOFF_SPLIT_MARKER_CHUNKS = [
    "Answer. .<|clo",
    "se|>think<|sep|><|open",
    "|>response<|sep|>.",
]
KIMI_ORPHAN_RESPONSE_NATIVE = (
    "Answer: 天气。"
    + k3_open("think") + "open"
    + k3_close("think") + " \n"
    + k3_open("response") + "closed"
    + k3_close("think") + " again"
    + k3_open("response") + "."
)
KIMI_REASONING_ORPHAN_NATIVE = (
    "plan" + k3_open("response") + "body"
    + k3_open("think") + "A"
    + k3_close("think") + "B"
    + k3_open("response") + "C"
)
KIMI_SHORT_REASONING_CLOSE_NATIVE = "plan<|close|>think>" + k3_open("response") + "answer"
K3_RESPONSE_CASES = [
    ("kimi_k3_repeated_think_to_response_handoff",
     "Kimi K3/K3.1 starts in Response with no tools and repeats a complete XTML think-to-response handoff. Split at the marker boundary to retain pending syntax across pushes while preserving surrounding punctuation. Other registered families do not use K3's named XTML channel handoff; shared prefilled-response cases cover their standalone reasoning markers.",
     "".join(KIMI_REPEATED_HANDOFF_CHUNKS),
     [{"kind": "text", "text": "Answer. .."}]),
    ("kimi_k3_orphan_response_reasoning_markers",
     "Kimi K3 starts in Response with standalone think-open/think-close/response-open markers and a whitespace-separated handoff. Orphan XTML controls are structural noise and must not reach visible text; surrounding prose, punctuation, and whitespace survive. A think pair inside an open response does not re-enter reasoning without a new assistant turn, so its body stays visible, matching the shared prefilled-response marker convention. Other registered families do not use this named XTML channel grammar.",
     KIMI_ORPHAN_RESPONSE_NATIVE,
     [{"kind": "text", "text": "Answer: 天气。open \nclosed again."}]),
    ("kimi_k3_reasoning_recovery_orphan_response_markers",
     "Kimi K3 starts in Reasoning, recovers a response channel whose think close was elided, then encounters further reasoning/response markers in that response. Preserve the original reasoning and visible text while suppressing every later orphan control. Other registered families do not use this named XTML recovery grammar.",
     KIMI_REASONING_ORPHAN_NATIVE,
     [{"kind": "reasoning", "text": "plan"}, {"kind": "text", "text": "bodyABC"}]),
    ("kimi_k3_short_reasoning_close",
     "Kimi K3 emits the observed compact think close without the XTML separator, then opens a normal response. Treat that marker as a channel close; do not leave it or the response controls inside reasoning. The split-before-gt companion delivers the same input across the compact close. Other registered families do not use this exact malformed-marker compatibility rule.",
     KIMI_SHORT_REASONING_CLOSE_NATIVE,
     [{"kind": "reasoning", "text": "plan"}, {"kind": "text", "text": "answer"}]),
    ("kimi_k3_repeated_think_to_response_handoff_split_markers",
     "Same repeated Kimi K3/K3.1 think-to-response handoff as the boundary-split case, delivered with splits inside both the think-close and response-open markers. Partial XTML syntax must be held across pushes and consumed once complete, preserving surrounding punctuation. Other registered families do not use K3's named XTML channel handoff.",
     "".join(KIMI_REPEATED_HANDOFF_SPLIT_MARKER_CHUNKS),
     [{"kind": "text", "text": "Answer. .."}]),
    ("kimi_k3_short_reasoning_close_split_before_gt",
     "Same compact Kimi K3 think close as the single-chunk case, split after `<|close|>think` so the parser must hold it until `>` distinguishes the compact close from the XTML separator form. Do not leave the close or the response controls inside reasoning. Other registered families do not use this exact malformed-marker compatibility rule.",
     KIMI_SHORT_REASONING_CLOSE_NATIVE,
     [{"kind": "reasoning", "text": "plan"}, {"kind": "text", "text": "answer"}]),
    ("kimi_k3_typed_response_marker_payload",
     "Native K3 typed string contains an apparent argument close and a framed response before its real argument close. The response stays literal argument data.",
     r_tool_arguments("kimi_k3", "lookup", {"q": K3_RESPONSE_LITERAL}, 0),
     [{"kind": "tool_call", "name": "lookup", "arguments": {"q": K3_RESPONSE_LITERAL}}]),
    ("kimi_k3_json_missing_close_literal_response",
     "Native K3 raw JSON contains a closed quoted response marker, but its JSON-channel close is missing. Recover the complete object without exposing the quoted response as text.",
     k3_tools(k3_call("lookup", 1, k3_json(json.dumps({"q": r_text("kimi_k3", "literal")})).removesuffix(k3_close("json")))),
     [{"kind": "tool_call", "name": "lookup", "arguments": {"q": r_text("kimi_k3", "literal")}}]),
    ("kimi_k3_json_marker_then_long_field",
     "Native K3 raw JSON has a literal response marker in the first field followed by a long second field. Settled marker ownership must allow second-field progress before native call closure.",
     k3_tools(k3_call("lookup", 1, k3_json(json.dumps(K3_MARKER_PROGRESS_ARGUMENTS)))),
     [{"kind": "tool_call", "name": "lookup", "arguments": K3_MARKER_PROGRESS_ARGUMENTS}]),
    ("kimi_k3_typed_response_then_call",
     "Native K3 has a closed typed value with missing call/tools closes, then a response and another valid call. The later call must not lend its argument close to the first call.",
     k3_tools(k3_call("lookup", 1, k3_argument("q", "string", "first"), close=False), close=False)
     + r_text("kimi_k3", "recovered") + r_tool_arguments("kimi_k3", "next", {"n": 7}, 1),
     [{"kind": "tool_call", "name": "lookup", "arguments": {"q": "first"}},
      {"kind": "text", "text": "recovered"}, {"kind": "tool_call", "name": "next", "arguments": {"n": 7}}]),
    ("kimi_k3_typed_response_argument_literal",
     "Native K3 typed string contains an apparent argument close, response opener, and later literal argument opener. The original typed value owns the later close at EOF.",
     r_tool_arguments("kimi_k3", "lookup", {"q": "a" + k3_close("argument") + k3_open("response")
                      + k3_argument("x", "string", "z").removesuffix(k3_close("argument"))}, 0),
     [{"kind": "tool_call", "name": "lookup", "arguments": {"q": "a" + k3_close("argument") + k3_open("response")
                                                           + k3_argument("x", "string", "z").removesuffix(k3_close("argument"))}}]),
    ("kimi_k3_direct_typed_response_recovery",
     "Native K3 starts in Response with a direct typed call missing its call close. Recover the call and consume the following response header without exposing XTML as visible text.",
     k3_call("lookup", 1, k3_argument("q", "string", "first"), close=False) + r_text("kimi_k3", "recovered"),
     [{"kind": "tool_call", "name": "lookup", "arguments": {"q": "first"}}, {"kind": "text", "text": "recovered"}]),
    ("kimi_k3_direct_json_response_recovery",
     "Native K3 starts in Response with a direct raw-JSON call missing its call close. Recover the object and consume the following response header without exposing XTML as visible text.",
     k3_call("lookup", 1, k3_json('{"q":"first"}'), close=False) + r_text("kimi_k3", "recovered"),
     [{"kind": "tool_call", "name": "lookup", "arguments": {"q": "first"}}, {"kind": "text", "text": "recovered"}]),
]
K3_STARTING_STATES = {
    "kimi_k3_repeated_think_to_response_handoff": "Response",
    "kimi_k3_orphan_response_reasoning_markers": "Response",
    "kimi_k3_reasoning_recovery_orphan_response_markers": "Reasoning",
    "kimi_k3_short_reasoning_close": "Reasoning",
    "kimi_k3_repeated_think_to_response_handoff_split_markers": "Response",
    "kimi_k3_short_reasoning_close_split_before_gt": "Reasoning",
    "kimi_k3_direct_typed_response_recovery": "Response",
    "kimi_k3_direct_json_response_recovery": "Response",
}
K3_RESPONSE_CHUNKS = {
    "kimi_k3_repeated_think_to_response_handoff": KIMI_REPEATED_HANDOFF_CHUNKS,
    "kimi_k3_orphan_response_reasoning_markers": [KIMI_ORPHAN_RESPONSE_NATIVE],
    "kimi_k3_reasoning_recovery_orphan_response_markers": [KIMI_REASONING_ORPHAN_NATIVE],
    "kimi_k3_short_reasoning_close": [KIMI_SHORT_REASONING_CLOSE_NATIVE],
    "kimi_k3_repeated_think_to_response_handoff_split_markers": KIMI_REPEATED_HANDOFF_SPLIT_MARKER_CHUNKS,
    "kimi_k3_short_reasoning_close_split_before_gt": ["plan<|close|>think", ">", k3_open("response") + "answer"],
}
K3_NO_TOOLS = {
    "kimi_k3_repeated_think_to_response_handoff",
    "kimi_k3_orphan_response_reasoning_markers",
    "kimi_k3_reasoning_recovery_orphan_response_markers",
    "kimi_k3_short_reasoning_close",
    "kimi_k3_repeated_think_to_response_handoff_split_markers",
    "kimi_k3_short_reasoning_close_split_before_gt",
}
K3_NO_FINISH_STEP = {
    "kimi_k3_repeated_think_to_response_handoff",
    "kimi_k3_repeated_think_to_response_handoff_split_markers",
}
for scenario, description, native, golden in K3_RESPONSE_CASES:
    EDGE.append((
        scenario, description, ["I3", "I5", "I7"], golden,
        {"starting_state": K3_STARTING_STATES.get(scenario, "None"), "tool_output_mode": "Native", "named_tool": None},
        {"finish_reason": "stop", "finish_step": scenario not in K3_NO_FINISH_STEP, "input_chunks": {"kimi_k3": K3_RESPONSE_CHUNKS.get(scenario, [native[offset:offset + 64] for offset in range(0, len(native), 64)])}},
        OnlyFamilies({"kimi_k3": (native, D("UNSUPPORTED", "K3 XTML channel ownership is measured by Dynamo captures."), M)}),
        [] if scenario in K3_NO_TOOLS else [
         {"name": "lookup", "parameters": {"type": "object", "properties": {
            "q": {"type": "string"}, "content": {"type": "string"}}, "required": ["q"]}},
         {"name": "next", "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}}],
    ))


K3_ABANDONED_RETRY = (
    "Thinking" + k3_close("think") + r_text("kimi_k3", "Visible text")
    + k3_tools(k3_call("bash", 1, k3_argument("command", "string", "echo first")
                      .removesuffix(k3_close("argument")), close=False), close=False)
    + k3_close("response")
    + k3_tools(k3_call("bash", 1, k3_argument("command", "string", "echo retry")))
    + k3_close("message")
)
EDGE.append((
    "kimi_k3_abandoned_argument_then_retry",
    "Native K3 starts in Reasoning and abandons an open typed string at a stray response close. A fresh tools section closes normally and only its call completes.",
    ["I3", "I5", "I7"],
    [{"kind": "reasoning", "text": "Thinking"}, {"kind": "text", "text": "Visible text"},
     {"kind": "tool_call", "name": "bash", "arguments": {"command": "echo retry"}}],
    {"starting_state": "Reasoning", "tool_output_mode": "Native", "named_tool": None},
    {"finish_reason": "stop", "finish_step": True,
     "input_chunks": {"kimi_k3": [K3_ABANDONED_RETRY[offset:offset + 64]
                                 for offset in range(0, len(K3_ABANDONED_RETRY), 64)]}},
    OnlyFamilies({"kimi_k3": (K3_ABANDONED_RETRY, D("UNSUPPORTED", "K3 XTML channel ownership is measured by Dynamo captures."), M)}),
    [{"name": "bash", "parameters": {"type": "object", "properties": {
        "command": {"type": "string"}}, "required": ["command"]}}],
))


DEEPSEEK_V41_SCENARIOS = {
    spec[0]
    for spec in (*CLEAN, *EDGE)
    if not isinstance(_edge_case_family_policy(spec), OnlyFamilies)
    or "deepseek_v41" in _edge_case_family_policy(spec)
} - set(DEEPSEEK_V41_REDUNDANT_SCENARIOS)


def _deepseek_v41_input(segments):
    # V4.1 groups adjacent invokes inside one calls envelope and starts initial
    # reasoning in the prompt; neither changes the scenario's events or tools.
    text = ""
    reasoning_open = False
    starting_state = "None"
    emitted_output = False
    tool_block_open = False
    for segment in segments:
        if segment[0] == "reason":
            if tool_block_open:
                text += "</｜DSML｜ calls>"
                tool_block_open = False
            if not reasoning_open:
                if not emitted_output:
                    starting_state = "Reasoning"
                else:
                    text += "<think>"
                reasoning_open = True
            text += segment[1]
            emitted_output = True
        elif segment[0] == "text":
            if tool_block_open:
                text += "</｜DSML｜ calls>"
                tool_block_open = False
            if reasoning_open:
                text += "</think>"
                reasoning_open = False
            text += segment[1]
            emitted_output = True
        else:
            tool, arguments = tool_segment(segment)
            if reasoning_open:
                text += "</think>"
                reasoning_open = False
            if not tool_block_open:
                text += "<｜DSML｜ calls>"
                tool_block_open = True
            text += r_tool_arguments("deepseek_v41", tool, arguments, 0).removeprefix("<｜DSML｜ calls>").removesuffix("</｜DSML｜ calls>")
            emitted_output = True
    if reasoning_open:
        text += "</think>"
    if tool_block_open:
        text += "</｜DSML｜ calls>"
    return text, starting_state


PARALLEL_BOUNDARY_CASES = json.loads(
    Path(__file__).with_name("unified_parallel_boundary_cases.json").read_text()
)
for _scenario, _rows in PARALLEL_BOUNDARY_CASES.items():
    _count = 2 if _scenario == "adjacent_calls_partial_header" else 3
    for _family in _TEXT_MANIFEST:
        if _family in _rows:
            continue
        if _MANIFEST[_family].get("grammar") in _rows:
            # A grammar-inheriting family replays its grammar's authored stimulus.
            _rows[_family] = deepcopy(_rows[_MANIFEST[_family]["grammar"]])
            continue
        _names = list("fgh"[:_count])
        _keys = list("ab") if _count == 2 else ["x"] * 3
        _arguments = [{key: str(index + 1)} for index, key in enumerate(_keys)]
        _wires = [r_tool_arguments(_family, name, arguments, index)
                  for index, (name, arguments) in enumerate(zip(_names, _arguments))]
        _last = _count - 1
        _sentinel = r_tool_arguments(_family, "BOUNDARY_NAME", _arguments[_last], _last)
        _cut = _sentinel.index("BOUNDARY_NAME") + 1
        _chunks = ["".join(_wires[:_last]) + _wires[_last][:_cut], _wires[_last][_cut:], ""]
        if _count == 3:
            _chunks.insert(0, "")
        _rows[_family] = {
            "input_chunks": _chunks,
            "golden": [{"kind": "tool_call", "name": name, "arguments": arguments}
                       for name, arguments in zip(_names, _arguments)],
            "tools": [{"name": name, "parameters": {"type": "object",
                       "properties": {key: {"type": "string"}}, "required": [key]}}
                      for name, key in zip(_names, _keys)],
        }

UNIFIED_PARALLEL_BOUNDARY_FAMILIES = frozenset(
    family for cases in PARALLEL_BOUNDARY_CASES.values() for family in cases
)


def _parallel_boundary_specs():
    specs = []
    descriptions = {
        "adjacent_calls_partial_header": "Adjacent calls: a delta closes one call and ends inside the next call header",
        "three_calls_partial_header": "Three adjacent calls: retain the middle call after a partial next header",
    }
    for scenario, families in PARALLEL_BOUNDARY_CASES.items():
        per_family, schedules, schemas = {}, {}, {}
        for family, source in families.items():
            chunks = source["input_chunks"]
            per_family[family] = ("".join(chunks), VLLM_UNCAPTURABLE.get(family, M), M, source["golden"])
            schedules[family] = chunks
            schemas[family] = source["tools"]
        specs.append((scenario, descriptions[scenario], ["I2", "I3", "I5", "I7"], [],
                      {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
                      {"finish_reason": "tool_calls", "input_chunks": schedules},
                      OnlyFamilies(per_family), schemas))
    return specs


EDGE += _parallel_boundary_specs()


# Native grammars encode the oracle type; Qwen and GLM consult the request schema.
_NULL_TEXT_INPUTS = {
    "qwen3": "<tool_call><function=get_weather><parameter=city>null</parameter></function></tool_call>",
    "glm47": "<tool_call>get_weather<arg_key>city</arg_key><arg_value>null</arg_value></tool_call>",
}

EDGE += [
    (
        scenario,
        null_description(label, detail),
        ["I7"],
        [{"kind": "tool_call", "name": "get_weather", "arguments": {"city": value}}],
        {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
        {"finish_reason": "stop"},
        OnlyFamilies({
            family: (
                _NULL_TEXT_INPUTS[family] if family in _NULL_TEXT_INPUTS
                else r_tool(family, "get_weather", "city", value, 0),
                VLLM_UNCAPTURABLE.get(family, M), M,
            )
            for family in TEMPLATE_FAMILIES
        }),
        {family: [{"name": "get_weather", "parameters": {
            "type": "object", "properties": {"city": json.loads(json.dumps(schema))},
        }}] for family in TEMPLATE_FAMILIES},
    )
    for scenario, label, schema, value, detail in NULL_VARIANTS
]

# Keep references unresolved so schema-driven grammars must consult the tool
# parameters root; explicitly typed grammars preserve the same authored values.
EDGE += [
    (
        scenario,
        null_description(label, detail),
        ["I7"],
        [{"kind": "tool_call", "name": "get_weather", "arguments": {"city": value}}],
        {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
        {"finish_reason": "stop"},
        OnlyFamilies({
            family: (
                _NULL_TEXT_INPUTS[family] if family in _NULL_TEXT_INPUTS
                else r_tool(family, "get_weather", "city", value, 0),
                D("UNSUPPORTED", f"No peer capture is recorded for this {family} reference-schema probe."), M,
            )
            for family in sorted(set(_TEXT_MANIFEST) - set(NATIVE_SCENARIO_PARENTS) | {"harmony", "harmony_text"})
        }),
        {family: [{"name": "get_weather", "parameters": {
            "type": "object", "$defs": {"City": schema},
            "properties": {"city": {"$ref": "#/$defs/City"}},
        }}] for family in sorted(set(_TEXT_MANIFEST) - set(NATIVE_SCENARIO_PARENTS) | {"harmony", "harmony_text"})},
    )
    for scenario, label, schema, value, detail in (
        ("arg_json_null_ref", "7-4.ref", {"type": ["string", "null"]}, None,
         '`city` uses a local $ref to the tool parameters root; resolving its nullable definition turns bare null text into JSON null.'),
        ("arg_string_null_ref", "7-5.ref", {"type": "string"}, "null",
         'A local $ref resolves to a string-only definition; bare null text remains the string "null".'),
    )
]

EDGE.append((
    "arg_null_mixed_labels",
    'set_labels has nullable label (anyOf), nullable note (type array), and non-nullable literal (string). Schema-directed values use bare null text; typed grammars use native null and string values. Expect {"label": null, "note": null, "literal": "null"}. This single capture is referenced by both 7-4 and 7-5.',
    ["I7"],
    [{"kind": "tool_call", "name": "set_labels", "arguments": MIXED_LABELS_ARGS}],
    {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
    {"finish_reason": "stop"},
    OnlyFamilies({family: (
        ("<tool_call>set_labels"
        "<arg_key>label</arg_key><arg_value>null</arg_value>"
        "<arg_key>note</arg_key><arg_value>null</arg_value>"
        "<arg_key>literal</arg_key><arg_value>null</arg_value></tool_call>") if family == "glm47"
        else r_tool_arguments(family, "set_labels", MIXED_LABELS_ARGS, 0), M, M,
    ) for family in sorted(_TEXT_MANIFEST)}),
    {family: [{"name": "set_labels", "parameters": MIXED_LABELS_SCHEMA}]
     for family in sorted(_TEXT_MANIFEST)},
))

# Keep historical scenario IDs and raw spellings; applicability is shared.
# GLM/Qwen consult schemas; explicitly typed grammars test value preservation.
_REFERENCE_CASES = (
    (
        "unused_reference_graph_parameter_types",
        'An unused compact reference graph precedes ordinary integer, boolean, and string parameters; its traversal must not consume their coercion budget.',
        {"type": "object", "$defs": {
            f"N{i}": ({"type": "string"} if i == 6 else {"allOf": [
                {"$ref": f"#/$defs/N{i + 1}"} for _ in range(4)
            ]}) for i in range(7)
        }, "properties": {
            "a": {"$ref": "#/$defs/N0"}, "count": {"type": "integer"},
            "flag": {"type": "boolean"}, "text": {"type": "string"},
        }},
        {"count": "42", "flag": "false", "text": "null"},
        {"count": 42, "flag": False, "text": "null"},
    ),
    (
        "nullable_reference_alias_literals",
        'Nullable reference aliases retain string const and enum restrictions; bare null is the schema-valid string "null".',
        {"type": "object", "$defs": {
            "ConstAlias": {"$ref": "#/$defs/ConstText"},
            "EnumAlias": {"$ref": "#/$defs/EnumText"},
            "ConstText": {"type": "string", "const": "null"},
            "EnumText": {"type": "string", "enum": ["null"]},
        }, "properties": {
            "const_text": {"$ref": "#/$defs/ConstAlias", "nullable": True},
            "enum_text": {"$ref": "#/$defs/EnumAlias", "nullable": True},
        }},
        {"const_text": "null", "enum_text": "null"},
        {"const_text": "null", "enum_text": "null"},
    ),
    (
        "local_schema_id_preserves_type",
        'A directly declared integer remains typed when a local $id disables reference resolution.',
        {"type": "object", "properties": {
            "count": {"type": "integer", "$id": "https://example.com/count"},
        }},
        {"count": "42"},
        {"count": 42},
    ),
    (
        "glm_ref_object",
        'PR #271 compatibility control: a local object reference keeps JSON object text as an object.',
        {"type": "object", "$defs": {"Payload": {
            "type": "object", "properties": {"x": {"type": "integer"}},
        }}, "properties": {"payload": {"$ref": "#/$defs/Payload"}}},
        {"payload": '{"x":1}'},
        {"payload": {"x": 1}},
    ),
    (
        "glm_ref_encoded_targets",
        'PR #271: URI percent decoding precedes JSON Pointer unescaping. Spaces, UTF-8, literal plus, slash, and tilde in definition names resolve to integer types.',
        {"type": "object", "$defs": {
            "postal code": {"type": "integer"}, "café+": {"type": "integer"},
            "a/b~c": {"type": "integer"},
        }, "properties": {
            "space": {"$ref": "#/$defs/postal%20code"},
            "utf8_plus": {"$ref": "#/$defs/caf%c3%a9+"},
            "pointer": {"$ref": "#/$defs/a%7E1b%7E0c"},
        }},
        {"space": "42", "utf8_plus": "42", "pointer": "42"},
        {"space": 42, "utf8_plus": 42, "pointer": 42},
    ),
    (
        "glm_ref_json_looking_strings",
        'PR #271: referenced strings preserve JSON-looking object, array, and quoted text verbatim, including literal quotes; an inline string is the control.',
        {"type": "object", "$defs": {"Text": {"type": "string"}}, "properties": {
            "object_text": {"$ref": "#/$defs/Text"},
            "array_text": {"$ref": "#/$defs/Text"},
            "quoted_text": {"$ref": "#/$defs/Text"},
            "inline_text": {"type": "string"},
        }},
        {"object_text": '{"x":1}', "array_text": '[1,2]',
         "quoted_text": '"hello"', "inline_text": '{"x":1}'},
        {"object_text": '{"x":1}', "array_text": '[1,2]',
         "quoted_text": '"hello"', "inline_text": '{"x":1}'},
    ),
    (
        "glm_ref_scalar_types",
        'PR #271: referenced integer, number, and boolean values keep their JSON types. A sibling integer type narrows a referenced string-or-integer union.',
        {"type": "object", "$defs": {
            "Integer": {"type": "integer"}, "Number": {"type": "number"},
            "Boolean": {"type": "boolean"}, "Scalar": {"type": ["string", "integer"]},
        }, "properties": {
            "count": {"$ref": "#/$defs/Integer"}, "ratio": {"$ref": "#/$defs/Number"},
            "flag": {"$ref": "#/$defs/Boolean"},
            "narrowed": {"$ref": "#/$defs/Scalar", "type": "integer"},
        }},
        {"count": "42", "ratio": "3.5", "flag": "true", "narrowed": "42"},
        {"count": 42, "ratio": 3.5, "flag": True, "narrowed": 42},
    ),
    # Properties with no direct `type` key: the argument type comes from `not`,
    # `if`/`then`/`else`, `$ref`, a type array, or `allOf` (ai-dynamo/dynamo#17662).
    (
        "not_keyword_type_complement",
        'ai-dynamo/dynamo#17662: a `not` keyword constrains the argument to the complement of the negated type. Excluding string makes -2500 an integer; excluding integer keeps 42 a string.',
        {"type": "object", "properties": {
            "count": {"not": {"type": "string"}},
            "text": {"not": {"type": "integer"}},
        }},
        {"count": "-2500", "text": "42"},
        {"count": -2500, "text": "42"},
    ),
    (
        "conditional_schema_number_types",
        'ai-dynamo/dynamo#17662: `if`/`then`/`else` resolve to the union of the branch types. A number in both branches is a number; an integer `if` with a numeric `else` keeps 37 an integer.',
        {"type": "object", "properties": {
            "amount": {"if": {"minimum": 0}, "then": {"type": "number", "minimum": 0}, "else": {"type": "number"}},
            "retries": {"if": {"type": "integer"}, "then": {"minimum": 0}, "else": {"type": "number"}},
        }},
        {"amount": "21.5", "retries": "37"},
        {"amount": 21.5, "retries": 37},
    ),
    (
        "reference_object_recursive_and_composed_types",
        'ai-dynamo/dynamo#17662: a `$ref` to an object definition, a recursive `$ref` tree, a `type` array with null, and a boolean declared only through `allOf` all keep their JSON types.',
        {"type": "object", "$defs": {
            "Category": {"type": "object", "properties": {
                "label": {"type": "string"}, "children": {"type": "array"},
            }},
            "Node": {"type": "object", "properties": {
                "label": {"type": "string"},
                "children": {"type": "array", "items": {"$ref": "#/$defs/Node"}},
            }},
        }, "properties": {
            "category": {"$ref": "#/$defs/Category"},
            "tree": {"$ref": "#/$defs/Node"},
            "retries": {"type": ["integer", "null"]},
            "dry_run": {"allOf": [{"type": "boolean"}, {"description": "flag"}]},
        }},
        {"category": '{"label":"Garden Tools","children":[]}',
         "tree": '{"label":"root","children":[{"label":"leaf","children":[]}]}',
         "retries": "37", "dry_run": "false"},
        {"category": {"label": "Garden Tools", "children": []},
         "tree": {"label": "root", "children": [{"label": "leaf", "children": []}]},
         "retries": 37, "dry_run": False},
    ),
    (
        "enum_contradicting_declared_type",
        'An `enum` written beside `type` instead of under `items` (as in BFCL live functions) admits no value of the declared type, so the declared type decides: the array text is a list and 5 is an integer.',
        {"type": "object", "properties": {
            "metrics": {"type": "array", "items": {"type": "string"},
                        "enum": ["temperature", "humidity", "co2"]},
            "count": {"type": "integer", "enum": ["auto"]},
        }},
        {"metrics": '["temperature","humidity"]', "count": "5"},
        {"metrics": ["temperature", "humidity"], "count": 5},
    ),
)
for scenario, description, parameters, raw_arguments, arguments in _REFERENCE_CASES:
    EDGE.append((
        scenario, description + " GLM and Qwen exercise schema-driven typing; explicitly typed grammars preserve native values with unresolved refs in the request, without proving reference resolution.", ["I7"],
        [{"kind": "tool_call", "name": "capture_payload", "arguments": arguments}],
        {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
        {"finish_reason": "stop"},
        OnlyFamilies({family: (
            r_tool_arguments(family, "capture_payload", arguments, 0, raw_arguments),
            D("UNSUPPORTED", "No peer capture is recorded for this reference-schema probe."), M,
        ) for family in TEMPLATE_FAMILIES}),
        {family: [{"name": "capture_payload", "parameters": parameters}] for family in TEMPLATE_FAMILIES},
    ))
# Narrated bare invoke (ai-dynamo/dynamo#17663); the rule is documented at
# `WrappedBlockScanner::bare_invoke_in_reasoning_is_narration` and in the scenarios below.
_NARRATED_INVOKE_TOOLS = [{"name": "queue_label_print_job", "parameters": {
    "type": "object",
    "properties": {"label_count": {"type": "integer"}},
    "required": ["label_count"],
}}]
_NARRATED_INVOKE = "<function=queue_label_print_job>label_count=48</function>"
_NARRATED_INVOKE_NARRATION = "label_count=48"
_NARRATED_INVOKE_PEER = D("UNSUPPORTED", "No peer capture recorded for this Qwen3-specific regression.")
EDGE += [
    ("narrated_bare_invoke_in_unterminated_thought",
     "ai-dynamo/dynamo#17663: a thought that never closes narrates the same bare `<function=…>` invoke "
     "three times, the shape of a model looping until `max_tokens`. A bare invoke header inside an open "
     "thought is narration on this grammar: its `<function=…>` and `</function>` markers are stripped and "
     "nothing dispatches. Treating each narration as a call returned 19 duplicate `tool_calls` from one "
     "looping thought.",
     ["I3"],
     [{"kind": "reasoning", "text": "Plan: " + _NARRATED_INVOKE_NARRATION + " Done. Proceeds. "
       + _NARRATED_INVOKE_NARRATION + " matches. " + _NARRATED_INVOKE_NARRATION}],
     {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
     {"finish_reason": "length"},
     OnlyFamilies({"qwen3": (
         "<think>Plan: " + _NARRATED_INVOKE + " Done. Proceeds. " + _NARRATED_INVOKE + " matches. " + _NARRATED_INVOKE,
         _NARRATED_INVOKE_PEER, M,
     )}),
     {"qwen3": _NARRATED_INVOKE_TOOLS}),
    ("narrated_bare_invoke_then_wrapped_call",
     "ai-dynamo/dynamo#17663: a bare invoke narrated inside a closed thought, then the real call arrives "
     "wrapped in `<tool_call>` after the thought closes. The narration's markers are stripped from the "
     "thought and exactly one call dispatches, from the wrapped envelope. Contrast with `12-tool_in_reason`, "
     "where the envelope INSIDE the thought is wrapped and therefore structural.",
     ["I3"],
     [{"kind": "reasoning", "text": "plan " + _NARRATED_INVOKE_NARRATION + " more"},
      {"kind": "tool_call", "name": "queue_label_print_job", "arguments": {"label_count": 48}}],
     {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
     {"finish_reason": "stop"},
     OnlyFamilies({"qwen3": (
         "<think>plan " + _NARRATED_INVOKE + " more</think>"
         + r_tool_arguments("qwen3", "queue_label_print_job", {"label_count": 48}, 0),
         _NARRATED_INVOKE_PEER, M,
     )}),
     {"qwen3": _NARRATED_INVOKE_TOOLS}),
]
for scenario, value, value_schema in (
    ("arg_object_quoted_parameter_close", {"s": "</atem:parameter>"},
     {"type": "object", "properties": {"s": {"type": "string"}},
      "required": ["s"], "additionalProperties": False}),
    ("arg_array_quoted_parameter_close", ['é \\" </atem:parameter>'],
     {"type": "array", "items": {"type": "string"}}),
):
    arguments = {"value": value}
    EDGE.append((
        scenario,
        "JSON container strings preserve a literal ATEM parameter closer. All native families carry the same data using their own argument encoding; Muse must not interpret the quoted closer as framing.",
        ["I7"],
        [{"kind": "tool_call", "name": "record", "arguments": arguments}],
        {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
        {"finish_reason": "stop"},
        OnlyFamilies({family: (
            r_tool_arguments(family, "record", arguments, 0),
            D("UNSUPPORTED", "No peer capture recorded for this JSON delimiter probe."), M,
        ) for family in TEMPLATE_FAMILIES}),
        {family: [{"name": "record", "parameters": {
            "type": "object", "properties": {"value": value_schema},
            "required": ["value"], "additionalProperties": False,
        }}] for family in TEMPLATE_FAMILIES},
    ))

_DS41_JSON_BODY_ARGS = {
    "value": ' café 🐈 </｜DSML｜ invoke> </｜DSML｜ calls> &amp; "x"\n',
    "nested": {"values": [True, 42, -1250]},
}
_DS41_JSON_BODY = json.dumps(_DS41_JSON_BODY_ARGS, ensure_ascii=False)
EDGE.append((
    "deepseek_v41_json_invocation_body",
    "PR #250: DeepSeek V4.1 accepts a JSON object as the invocation body and preserves marker-looking text inside its string values.",
    ["I7"],
    [
        {"kind": "tool_call", "name": "inspect", "arguments": _DS41_JSON_BODY_ARGS},
        {"kind": "tool_call", "name": "done", "arguments": {}},
    ],
    {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
    {"finish_reason": "stop"},
    OnlyFamilies({"deepseek_v41": (
        '<｜DSML｜ calls>\n'
        '<｜DSML｜ invoke name="inspect">\n'
        + _DS41_JSON_BODY
        + '\n</｜DSML｜ invoke>\n'
        '<｜DSML｜ invoke name="done">{}</｜DSML｜ invoke>\n'
        '</｜DSML｜ calls>', M, M,
    )}),
    {"deepseek_v41": [
        {"name": "inspect", "parameters": {
            "type": "object",
            "properties": {
                "value": {"type": "string"},
                "nested": {"type": "object"},
            },
            "required": ["value", "nested"],
        }},
        {"name": "done", "parameters": {"type": "object"}},
    ]},
))

_GLM_REFERENCE_TOOLS = [{"name": "capture_payload", "parameters": {
    "type": "object",
    "$defs": {
        "Text": {"type": "string"},
        "TextAlias": {"$ref": "#/$defs/Text"},
        "Count": {"type": "integer"},
    },
    "properties": {
        "payload": {"$ref": "#/$defs/TextAlias", "allOf": [{"type": "string"}]},
        "count": {"$ref": "#/$defs/Count", "minimum": 1},
    },
    "required": ["payload", "count"],
}}]

# GLM alone uses separate key/value elements and an outer-close EOF fallback.
# Other registered families use JSON, named parameter elements, or channel frames.
GLM47_STREAMING_CASES = [
    (
        "glm47_duplicate_argument_key_progress",
        "GLM rejects repeated arg_key names even after a string prefix was emitted. "
        "The following independent call still completes; split-point tests cover whole-input rejection.",
        ["<tool_call>run<arg_key>cmd</arg_key><arg_value>first</arg_value>",
         "<arg_key>cmd</arg_key><arg_value>second</arg_value></tool_call>",
         "<tool_call>get_time</tool_call>"],
        [{"kind": "tool_call", "name": "get_time", "arguments": {}}],
    ),
    (
        "glm47_missing_middle_argument_value_progress",
        "GLM skips a closed arg_key with no arg_value when a later valid key/value follows. "
        "The later string emits progress before its value and call closers arrive.",
        ["<tool_call>run<arg_key>cmd</arg_key>",
         "<arg_key>cmd</arg_key><arg_value>", "Paris", "</arg_value></tool_call>"],
        [{"kind": "tool_call", "name": "run", "arguments": {"cmd": "Paris"}}],
    ),
    (
        "glm47_ambiguous_outer_close_holdback",
        "GLM holds an outer-close marker and its suffix in an open string until arg_value closes. "
        "At EOF the same prefix can recover a missing value closer, so the suffix cannot be emitted early.",
        ["<tool_call>run<arg_key>cmd</arg_key><arg_value>prefix",
         "</tool_call>", " first", " second", "</arg_value>", "</tool_call>"],
        [{"kind": "tool_call", "name": "run", "arguments": {
            "cmd": "prefix</tool_call> first second",
        }}],
    ),
]
for scenario, description, chunks, expected in GLM47_STREAMING_CASES:
    EDGE.append((
        scenario, description, ["I7", "P2"], expected,
        {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
        {"finish_reason": "stop", "input_chunks": {"glm47": chunks}, "finish_step": True},
        OnlyFamilies({"glm47": (
            "".join(chunks),
            D("UNSUPPORTED", "No vLLM base capture supplies this request-specific tool schema."),
            M,
        )}),
        [{"name": "run", "parameters": {
            "type": "object", "properties": {"cmd": {"type": "string"}},
        }}, {"name": "get_time", "parameters": {"type": "object", "properties": {}}}],
    ))

EDGE.append((
    "glm47_reference_type_intersection",
    "PR #271: GLM resolves local reference chains before coercing string and integer arguments. This case does not distinguish sibling type intersections.",
    ["I7"],
    [{"kind": "tool_call", "name": "capture_payload", "arguments": {
        "payload": '{"x":1}', "count": 42,
    }}],
    {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
    {"finish_reason": "stop"},
    OnlyFamilies({"glm47": (
        '<tool_call>capture_payload'
        '<arg_key>payload</arg_key><arg_value>{"x":1}</arg_value>'
        '<arg_key>count</arg_key><arg_value>42</arg_value></tool_call>', M,
        M,
    )}),
    {"glm47": _GLM_REFERENCE_TOOLS},
))


EDGE += [
    (scenario, numeric_description(label) + f" Input {raw}; expected {expected}.",
     ["I7"], [{"kind": "tool_call", "name": "get_weather", "arguments": arguments_json(expected)}],
     {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
     {"finish_reason": "stop"},
     OnlyFamilies({family: (r_tool(family, "get_weather", "value", NumericLiteral(raw), 0),
                             VLLM_UNCAPTURABLE.get(family, M), M,
                             [{"kind": "tool_call", "name": "get_weather",
                                "arguments": arguments_json(unified_numeric_expected(family, label, raw, expected))}])
                   for family in sorted(_TEXT_MANIFEST) if applicable(family, label)}),
     {family: [{"name": "get_weather", "parameters": {
         "type": "object", "properties": {"value": numeric_schema(family, label, schema)}}}]
      for family in sorted(_TEXT_MANIFEST) if applicable(family, label)})
    for scenario, label, schema, raw, expected in NUMERIC_VARIANTS
]


_NESTED_NUMERIC_ARGUMENTS = {
    "nested": {
        "fraction": NumericLiteral("9007199254740992.5"),
        "tiny": NumericLiteral("1e-400"),
    },
    "values": [NumericLiteral("9007199254740993"), NumericLiteral("-9007199254740993")],
}
_NESTED_NUMERIC_GOLDEN = (
    '{"nested":{"fraction":9007199254740992.5,"tiny":1e-400},'
    '"values":[9007199254740993,-9007199254740993]}'
)
_NESTED_NUMERIC_SCHEMA = [{"name": "inspect", "parameters": {
    "type": "object", "properties": {
        "nested": {"type": "object", "properties": {
            "fraction": {"type": "number"}, "tiny": {"type": "number"},
        }},
        "values": {"type": "array", "items": {"type": "integer"}},
    },
}}]
EDGE.append((
    "arg_numeric_nested_exact",
    "Nested objects and arrays preserve exact large integers, long decimals, and underflow-sized numbers.",
    ["I7"],
    [{"kind": "tool_call", "name": "inspect", "arguments": _NESTED_NUMERIC_GOLDEN}],
    {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
    {"finish_reason": "stop"},
    OnlyFamilies({family: (
        r_tool_arguments(family, "inspect", _NESTED_NUMERIC_ARGUMENTS, 0),
        VLLM_UNCAPTURABLE.get(family, M), M,
        [{"kind": "tool_call", "name": "inspect", "arguments": _NESTED_NUMERIC_GOLDEN}],
    ) for family in sorted(_TEXT_MANIFEST)}),
    {family: _NESTED_NUMERIC_SCHEMA for family in sorted(_TEXT_MANIFEST)},
))


OVERFLOW_SIBLING_CASES = []
for variant, token in OVERFLOW_SIBLING_VARIANTS:
    arguments = {"city": "Paris", "value": NumericLiteral(token)}
    golden = '{"city":"Paris","value":' + token + '}'
    tools = [{"name": "echo", "parameters": {
        "type": "object", "properties": {
            "city": {"type": "string"}, "value": {"type": "number"},
        },
        "required": ["city", "value"],
    }}]
    OVERFLOW_SIBLING_CASES.append((
        f"arg_numeric_overflow_siblings_{variant}",
        f"Numeric token {token} preserves the sibling city argument. Raw deltas retain the number; the default typed projection may stringify overflow but must not discard the object.",
        ["I7"], [{"kind": "tool_call", "name": "echo", "arguments": golden}],
        {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
        {"finish_reason": "stop"},
        OnlyFamilies({family: (
            r_tool_arguments(family, "echo", arguments, 0),
            VLLM_UNCAPTURABLE.get(family, M), M,
            [{"kind": "tool_call", "name": "echo", "arguments": golden}],
        ) for family in sorted(_TEXT_MANIFEST)}),
        {family: tools for family in sorted(_TEXT_MANIFEST)},
    ))
EDGE.extend(OVERFLOW_SIBLING_CASES)


_NATIVE_QUOTED_CONTROL = {
    "gpt_oss": r_tool("gpt_oss", "get_weather", "city", "Paris", 0).split("{", 1)[0],
    "deepseek_v4": "<｜DSML｜tool_calls>",
    "deepseek_v41": "<｜DSML｜ calls>",
    "gemma4": "<|tool_call>",
    "glm47": "<tool_call>",
    "hermes": "<tool_call>",
    "kimi_k2": "<|tool_calls_section_begin|>",
    "kimi_k3": "<|open|>call",
    "mistral_4": "[TOOL_CALLS]",
    "muse_glimmer": "<|start|>assistant to=get_weather<|message|>",
    "beam": "<|start|>assistant to=get_weather<|channel|>",
    "qwen3": "<tool_call>",
    "minimax_m3": "]<]minimax[>[<tool_call>",
}

_NATIVE_QUOTED_CONTROL["muse_spark"] = _NATIVE_QUOTED_CONTROL["muse_glimmer"]
for _family in _TEXT_MANIFEST:
    if _family not in _NATIVE_QUOTED_CONTROL:
        _NATIVE_QUOTED_CONTROL[_family] = control_tokens(_family)[2]



def _native_quoted_control_cases():
    for scenario, state, prefix_kind, suffix_call in (
        ("native_quoted_control_in_response", "Response", "text", False),
        ("native_quoted_control_in_reasoning", "Reasoning", "reasoning", False),
        ("native_single_quoted_word_control", "Response", "text", False),
        ("native_single_quote_contraction_response", "Response", "text", False),
        ("native_single_quote_contraction_reasoning", "Reasoning", "reasoning", False),
        ("native_quoted_incomplete_header", "Response", "text", False),
        ("native_quoted_control_then_call", "Response", "text", True),
        ("native_unmatched_quote_then_call", "Response", "text", True),
    ):
        families = {}
        for family, marker in _NATIVE_QUOTED_CONTROL.items():
            if family == "pythonic" and scenario != "native_unmatched_quote_then_call":
                continue
            if state == "Reasoning" and _MANIFEST[family].get("reasoning_grammar") == "none":
                continue
            if exclusion_note(family, scenario):
                continue
            if scenario == "native_single_quoted_word_control":
                prose = f"The literal 'example {marker} marker' is part of the explanation."
            elif scenario.startswith("native_single_quote_contraction_"):
                prose = f"The literal 'doesn't {marker} marker' stays quoted."
            elif scenario == "native_quoted_incomplete_header":
                header = r_tool(family, "get_weather", "city", "Paris", 0).split("Paris", 1)[0]
                prose = f"The literal `{header}` header is part of the explanation."
            elif scenario == "native_unmatched_quote_then_call":
                prose = 'He said "maybe'
            else:
                prose = f'The literal "{marker}" marker is part of the explanation.'
            # Prose quotes do not shield a native opener by default. These
            # deliberately incomplete call specimens own and drop their body;
            # only the text before the opener survives. The unmatched-quote
            # specimen contains no opener until its following complete call.
            visible = prose
            if scenario != "native_unmatched_quote_then_call":
                visible = ("The literal `" if scenario == "native_quoted_incomplete_header"
                           else prose.split(marker, 1)[0])
            golden = [{"kind": prefix_kind, "text": visible}]
            raw = prose
            if suffix_call:
                raw += r_tool(family, "get_weather", "city", "Paris", 0)
                golden.append({"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}})
            if family == "beam" and scenario != "native_unmatched_quote_then_call":
                # Beam's markers are special tokens the engine emits as such, so a
                # quotation is no protection: the quoted header is a header. The
                # prose before the quote is visible; the quoted (incomplete or
                # unterminated) header and whatever follows it on the same line are
                # framing debris, and a real call after it still dispatches. The
                # builder's reference reads it the same way.
                golden = [{"kind": prefix_kind, "text": prose.split(marker, 1)[0] if marker in prose else prose.split("`", 1)[0] + "`"}]
                if suffix_call:
                    golden.append({"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}})
            families[family] = (raw, M, M, golden)
        yield (
            scenario,
            "Native controls remain structural inside prose quotations by default; incomplete call bodies are dropped, and a later complete call is still recognized.",
            ["I7", "P2"], [],
            {"starting_state": state, "tool_output_mode": "Native", "named_tool": None},
            OnlyFamilies(families),
        )


EDGE += list(_native_quoted_control_cases())


DEFAULT_STRUCTURAL_QUOTE_CASES = (
    "native_quoted_reasoning_closer_default",
    "native_raw_string_before_reasoning_closer",
    "native_quoted_complete_call_default",
)

# Requests stay immutable; these authored contracts intentionally change when
# prose quotations stop shielding control markers by default.
DEFAULT_STRUCTURAL_QUOTE_ORACLE_CORRECTIONS = frozenset({
    "native_quoted_control_in_response", "native_quoted_control_in_reasoning",
    "native_single_quoted_word_control", "native_single_quote_contraction_response",
    "native_single_quote_contraction_reasoning", "native_quoted_incomplete_header",
    "native_quoted_control_then_call",
    "quoted_name_backtick_nonpossessive_some", "quoted_name_backtick_nonpossessive_s_name",
    "quoted_name_double_quote_nonpossessive_some", "quoted_name_double_quote_nonpossessive_s_name",
    "guided_quoted_reasoning_closer_named", "guided_quoted_reasoning_closer_required",
    "guided_response_quoted_control_braces_named", "guided_response_quoted_control_braces_required",
    "gpt_oss_quoted_call_header_then_visible_prose",
})


def _default_structural_quote_cases():
    # Inspect every registered reasoning grammar, including the retained split
    # families. A missing native implementation is missing evidence, not a
    # reason to omit an otherwise expressible request.
    families = sorted(
        family for family, row in _TEXT_MANIFEST.items()
        if row.get("reasoning_grammar") != "none"
    )
    for scenario, reasoning, answer, description in (
        (
            "native_quoted_reasoning_closer_default", 'analysis "', 'Answer"',
            "A balanced prose quote crosses the reasoning boundary. The default "
            "structural policy ends reasoning at the first family-native closer, "
            "before the answer closes the quote.",
        ),
        (
            "native_raw_string_before_reasoning_closer",
            r"Use re.split(r'(\s)', text). Let's final.",
            "The code prints ['a', ' ', 'b'].",
            "Python raw-string notation and apostrophes precede the reasoning "
            "closer. They cannot hide the boundary or absorb the visible answer "
            "under the default structural prose policy.",
        ),
    ):
        inputs, chunks = {}, {}
        for family in families:
            closer = r_reason(family, "\x00").split("\x00")[1]
            pieces = [reasoning, closer[:1], closer[1:], r_text(family, answer)]
            inputs[family] = (
                "".join(pieces), M, M,
                [{"kind": "reasoning", "text": reasoning},
                 {"kind": "text", "text": answer}],
            )
            chunks[family] = pieces
        yield (
            scenario, description, ["I2", "I5"], [],
            {"starting_state": "Reasoning", "tool_output_mode": "Native", "named_tool": None},
            {"finish_reason": "stop", "input_chunks": chunks, "finish_step": True},
            OnlyFamilies(inputs),
        )


EDGE += list(_default_structural_quote_cases())


def _default_quoted_complete_call_case():
    inputs, chunks = {}, {}
    # MiniMax M2 uses the same tracker in its tool-only scanner, but has no
    # Unified implementation. Author its request without claiming a native run.
    for family in sorted((UNIFIED_FAMILIES & _TEXT_MANIFEST.keys()) | {"minimax_m2"}):
        prefix, suffix = 'Example: "', '".'
        pieces = [prefix, r_tool(family, "get_weather", "city", "Paris", 0), r_text(family, suffix)]
        golden = [
            {"kind": "text", "text": prefix},
            {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}},
        ]
        # Mistral's JSON arguments end only at the next call. Trailing prose is
        # argument debris, independently of the prose quote policy.
        if family not in CLOSERLESS_CALL_FAMILIES:
            golden.append({"kind": "text", "text": suffix})
        inputs[family] = ("".join(pieces), M, M, golden)
        chunks[family] = pieces
    return (
        "native_quoted_complete_call_default",
        "A complete native tool call inside a prose quotation remains structural "
        "under the default policy. Tool arguments retain their own grammar; "
        "Mistral's closerless call owns and drops its trailing prose.",
        ["I3", "I5", "I7"], [],
        {"starting_state": "Response", "tool_output_mode": "Native", "named_tool": None},
        {"finish_reason": "stop", "input_chunks": chunks, "finish_step": True},
        OnlyFamilies(inputs),
    )


EDGE.append(_default_quoted_complete_call_case())


def _quoted_name_possessive_cases() -> Iterator[tuple]:
    # Beam and Harmony consume control-token identities, not prose quote guesses.
    families = sorted((UNIFIED_FAMILIES & _TEXT_MANIFEST.keys()) - {"beam", "gpt_oss", "qwen3_coder", "nemotron_v3"})
    for span, quote in (("backtick", "`"), ("double_quote", '"')):
        name = f"{quote}load_config{quote}"
        tail = " check is fine, but `open('/tmp/x')` is not.\n"
        reasoning = name + "'s" + tail
        answer = "\n\nI've found the bug in `app.py`."
        for output in ("reasoning", "then_call", "guided"):
            inputs, chunks = {}, {}
            for family in families:
                closer = control_tokens(family)[1]
                if output == "reasoning":
                    suffix = closer + r_text(family, answer)
                    pieces = [name, "'", "s", tail, suffix]
                    golden = [{"kind": "reasoning", "text": reasoning}, {"kind": "text", "text": answer}]
                elif output == "then_call":
                    pieces = [name, "'", "s", tail, closer,
                              r_tool(family, "get_weather", "city", "Paris", 0), r_text(family, answer)]
                    golden = [{"kind": "reasoning", "text": reasoning},
                              {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}},
                              {"kind": "text", "text": answer}]
                else:
                    payload = json.dumps({"name": "get_weather", "arguments": {"city": "`Paris`"}})
                    pieces = [name, "'", "s", tail, closer, payload]
                    golden = [{"kind": "reasoning", "text": reasoning},
                              {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "`Paris`"}}]
                inputs[family] = ("".join(pieces), M, M, golden)
                chunks[family] = pieces
            possessive_reuse = span == "backtick" and output == "reasoning"
            yield (
                f"quoted_name_{span}_possessive_{output}",
                ("#595: Native output starting in Reasoning. Retain the published request: its chunks separate the closed backtick name, possessive apostrophe and suffix to test quote ownership across pushes."
                 if possessive_reuse else "A possessive apostrophe immediately after a closed quoted name is prose, not a new single quotation; preserve the real channel or tool boundary. The chunk schedule separates the closed name, apostrophe and suffix."),
                ["I2", "I5", "I7"], [],
                {"starting_state": "Reasoning",
                 "tool_output_mode": "GuidedJson" if output == "guided" else "Native", "named_tool": None},
                {"finish_reason": "stop", "input_chunks": chunks}, OnlyFamilies(inputs),
            )
        for word in ("some", "s_name"):
            inputs, chunks = {}, {}
            for family in families:
                closer = control_tokens(family)[1]
                prefix = name + "'" + word + " "
                tail = " marker' stays quoted."
                reasoning = prefix + closer + tail
                pieces = [name, "'", word, " ", closer, tail, closer, r_text(family, answer)]
                golden = [{"kind": "reasoning", "text": prefix},
                          {"kind": "text", "text": tail + answer}]
                inputs[family] = ("".join(pieces), M, M, golden)
                chunks[family] = pieces
            yield (
                f"quoted_name_{span}_nonpossessive_{word}",
                "A single-quoted word after a closed quoted name cannot shield its embedded reasoning closer under the default structural policy; later prose is visible text.",
                ["I5", "I7"], [],
                {"starting_state": "Reasoning", "tool_output_mode": "Native", "named_tool": None},
                {"finish_reason": "stop", "input_chunks": chunks}, OnlyFamilies(inputs),
            )


EDGE += list(_quoted_name_possessive_cases())

# #595 fixes the desired interpretation before measuring any parser output.
ISSUE595_REASONING_CASES = (
    ('inch_mark_before_reasoning_closer', 'Let me think, the TV size is 40"', 'Yes', ''),
    ('decade_apostrophe_before_reasoning_closer', "Let me think, the year is 80s'", 'Yes', ''),
    ('decade_apostrophe_before_reasoning_closer_mixed_quotes', "Let me think, the reference is 80s' music", "'Yes'", ''),
    ('native_unquoted_reasoning_closer_in_sentence_then_closer', 'Let me think, user is asking if ', ' is special</think>Yes', 'Alternative interpretation: the first the native reasoning closer could be a literal mention in the question; only the second closer would end reasoning, leaving text=Yes.'),
    ('native_unquoted_reasoning_closer_in_sentence', 'Let me think, the marker ', ' is a special marker', 'Alternative interpretation: even without quotation marks, the wording mentions the marker as a subject. A reader could expect the whole sentence to remain reasoning.'),
    ('native_reasoning_closer_in_quoted_sentence', 'Let me think, "The marker ', ' is a special marker"', 'Alternative interpretation: the whole quotation discusses the marker. A reader could expect the complete quoted sentence to remain reasoning.'),
    ('closed_command_quote_before_reasoning_closer', 'Let me think, I should run this command "grep -v \'', '\' ..."', 'Alternative interpretation: the grep command quotes a literal search pattern. A reader could expect the entire command, including the native reasoning closer, to remain reasoning.'),
    ('unclosed_command_quote_before_reasoning_closer', 'Let me think, I should run this command "grep -v \'', '', 'Alternative interpretation: the unfinished grep command may be quoting a literal the native reasoning closer search pattern. A reader could retain the entire unfinished command in reasoning through EOF.'),
    ('unclosed_command_backtick_before_reasoning_closer', 'Let me think, I should try `pytest -x', 'Run pytest', 'Alternative interpretation: this could be an unfinished code snippet containing a literal the native reasoning closer. The unfinished backtick does not by itself establish which boundary was intended.'),
    ('sql_fragment_before_reasoning_closer', "Let me think, this SQL fragment is '1'='1", "'Yes'", 'Alternative interpretation: a reader treating the fragment as quoted SQL data could keep the native reasoning closer inside reasoning. The incomplete SQL and quotation make intent uncertain.'),
    ('quoted_name_possessive_inline_closer', "`name`'s path.", "'Answer'", ''),
    ('inch_mark_before_reasoning_closer_quoted_answer', '27"', '"Answer"', ''),
    ('unclosed_backtick_before_reasoning_closer', '`name', '`Answer`', 'Alternative interpretation: the backtick that closes after the marker could make the native reasoning closer literal code within reasoning.'),
    ('decade_apostrophe_before_reasoning_closer_leading_apostrophe', "'90s", "'Answer'", ''),
    ('unclosed_command_backtick_before_reasoning_closer_later_backticks', '`pytest -x', 'Run `pytest`', 'Alternative interpretation: the later backtick could close a code span containing the native reasoning closer, keeping that marker in reasoning.'),
    ('mixed_quotes_before_reasoning_closer', 'f\'" OR x -- \'\n', '"Answer"', 'Alternative interpretation: this code-shaped fragment could be read as quoted reasoning data containing the native reasoning closer, rather than a channel boundary.'),
    ('native_quoted_reasoning_closer_then_answer', "'", "'</think>Answer", 'Alternative interpretation: the first quoted the native reasoning closer could be literal reasoning data; only the second closer would end reasoning, leaving text=Answer.'),
    ('native_quoted_reasoning_closer_in_sentence', 'The special "', '" marker is used to delineate parser paths', 'Alternative interpretation: the sentence explicitly discusses the marker. A reader could expect the entire sentence, including the quoted the native reasoning closer, to remain reasoning.'),
)
ISSUE595_SCENARIOS = frozenset(
    {row[0] for row in ISSUE595_REASONING_CASES}
    | {"reason_markup_in_arg_empty_span_then_text",
       "reason_markup_in_arg_empty_span_then_text_with_path",
       "native_quoted_control_then_call_progress"}
)


def _issue595_cases():
    reasoning_families = sorted(
        family for family, row in _TEXT_MANIFEST.items()
        if row.get("reasoning_grammar") != "none"
    )
    for scenario, before, after, alternative in ISSUE595_REASONING_CASES:
        inputs, chunks = {}, {}
        for family in reasoning_families:
            closer = r_reason(family, "\x00").split("\x00")[1]
            wire = before + closer
            if after:
                # A routed response must reopen after an orphan message terminator.
                wire += closer.join(r_text(family, part) for part in after.split("</think>"))
            answer = after.replace("</think>", "")
            # Mistral owns trailing-whitespace stripping at the reasoning closer.
            reasoning = before.rstrip() if family == "mistral_4" else before
            golden = [{"kind": "reasoning", "text": reasoning}]
            if answer:
                golden.append({"kind": "text", "text": answer})
            inputs[family] = (wire, M, M, golden)
            chunks[family] = [wire]
        description = (
            "#595: start in Reasoning with Native output. Under #606 the first "
            "family-native closer ends reasoning despite prose quotes or code. "
            "Preserve non-control bytes; consume subsequent orphan closers. "
            "Mistral retains its established trailing-reasoning-whitespace stripping rule."
        )
        if alternative:
            description += " " + alternative
        yield (
            scenario, description, ["I2", "I5", "P6"], [],
            {"starting_state": "Reasoning", "tool_output_mode": "Native", "named_tool": None},
            {"finish_reason": "stop", "input_chunks": chunks, "finish_step": True},
            OnlyFamilies(inputs), [],
        )
    for with_path in (False, True):
        scenario = "reason_markup_in_arg_empty_span_then_text" + ("_with_path" if with_path else "")
        arguments = ({"path": "/tmp/literal.txt"} if with_path else {})
        arguments["content"] = "<think></think>answer"
        inputs, chunks = {}, {}
        for family in sorted(_TEXT_MANIFEST):
            wire = r_tool_arguments(family, "write_file", arguments, 0)
            inputs[family] = (wire, M, M, [{"kind": "tool_call", "name": "write_file", "arguments": arguments}])
            chunks[family] = [wire]
        tools = [{"name": "write_file", "parameters": {
            "type": "object", "properties": {key: {"type": "string"} for key in arguments},
            "required": list(arguments),
        }}]
        yield (
            scenario,
            "#595: start in Response with Native output and an offered write_file tool. "
            "The complete native envelope owns the content string; preserve literal "
            "<think></think>answer and the path when supplied. This tests output "
            "argument fidelity, independently of input tokenization.",
            ["I7"], [],
            {"starting_state": "Response", "tool_output_mode": "Native", "named_tool": None},
            {"finish_reason": "stop", "input_chunks": chunks, "finish_step": True},
            OnlyFamilies(inputs), tools,
        )
    inputs, chunks = {}, {}
    markers = dict(_NATIVE_QUOTED_CONTROL, hermes="<tool_call>")
    for family, marker in sorted(markers.items()):
        if family in {"beam", "gpt_oss", "mistral_4"}:
            continue
        prefix = f'The literal "{marker}" marker is part of the explanation. '
        call = r_tool_arguments(family, "run", {"cmd": "Paris"}, 0)
        wire = prefix + call
        inputs[family] = (wire, M, M, [
            {"kind": "text", "text": 'The literal "'},
            {"kind": "tool_call", "name": "run", "arguments": {"cmd": "Paris"}},
        ])
        cut = call.index("Paris")
        chunks[family] = [prefix, call[:cut], call[cut:]]
    yield (
        "native_quoted_control_then_call_progress",
        "#595: start in Response with Native output and offered run(cmd:string). "
        "The structural prose opener owns and drops its incomplete body; recover "
        "the following complete call. Three content chunks expose pre-EOF progress. "
        "A literal reading would instead retain the quoted marker and explanation.",
        ["I3", "I7", "P2"], [],
        {"starting_state": "Response", "tool_output_mode": "Native", "named_tool": None},
        {"finish_reason": "stop", "input_chunks": chunks, "finish_step": True},
        OnlyFamilies(inputs),
        [{"name": "run", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}}],
    )


EDGE += list(_issue595_cases())



EDGE.append((
    "guided_response_rejected_header_quote_ownership",
    "DeepSeek V4 prefilled guided Response rejects an incomplete invoke header, then strips its parameter markup; the rejected attribute quote cannot become a prose quote and protect that markup.",
    ["P2"],
    [{"kind": "text", "text": 'f"x'}, {"kind": "tool_call", "name": "f", "arguments": {"x": "ok"}}],
    {"starting_state": "Response", "tool_output_mode": "GuidedJson", "named_tool": None},
    {"finish_reason": "stop"},
    OnlyFamilies({"deepseek_v4": (
        '<｜DSML｜invoke name="f"<｜DSML｜parameter name="x" string="true">x[{"name":"f","arguments":{"x":"ok"}}]', M, M,
    )}),
    {"deepseek_v4": [{"name": "f", "parameters": {"type": "object", "properties": {"x": {"type": "string"}}}}]},
))


for _named in (False, True):
    _families = {}
    for _family in NATIVE_INPUT_FAMILIES:
        _closer = control_tokens(_family)[1]
        _reasoning = f"The literal 'doesn't {_closer} marker' stays quoted."
        _payload = json.dumps({"city": "Paris"} if _named else {"name": "get_weather", "arguments": {"city": "Paris"}})
        _families[_family] = (
            _reasoning + _closer + _payload, M, M,
            [{"kind": "reasoning", "text": "The literal 'doesn't "},
             {"kind": "text", "text": " marker' stays quoted."},
             {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}],
        )
    EDGE.append((
        "guided_quoted_reasoning_closer_" + ("named" if _named else "required"),
        "Prefilled guided reasoning quotes its closer inside a contraction-bearing single quotation; the first closer ends reasoning under the default structural policy, and the following guided payload dispatches.",
        ["I7"], [],
        {"starting_state": "Reasoning", "tool_output_mode": "GuidedJson", "named_tool": "get_weather" if _named else None},
        OnlyFamilies(_families),
    ))

for _named in (False, True):
    _families = {}
    for _family, _marker in _NATIVE_QUOTED_CONTROL.items():
        _prose = f'The literal "{_marker} {{ example }}" stays visible. '
        _payload = json.dumps({"city": "Paris"} if _named else {"name": "get_weather", "arguments": {"city": "Paris"}})
        # The quoted opener is structural. A partial routed/header envelope
        # owns the remaining bytes; simple stray tokens are stripped while
        # ordinary prose and invalid non-call braces remain visible.
        _prefix = ('The literal "assistant to=get_weather{ example }" stays visible. '
                   if _family in MUSE_FAMILIES else 'The literal "{ example }" stays visible. ')
        _golden = [{"kind": "text", "text": _prefix},
                   {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}]
        if _family in {"beam", "gpt_oss", "kimi_k3"}:
            _golden = [{"kind": "text", "text": 'The literal "'}]
        _families[_family] = (
            _prose + _payload, M, M, _golden,
        )
    EDGE.append((
        "guided_response_quoted_control_braces_" + ("named" if _named else "required"),
        "Prefilled guided Response contains a quoted native opener and non-call braces. With structural prose controls, stray markers strip and valid guided calls dispatch; an incomplete routed/header envelope instead owns and drops its unfinished body.",
        ["I7"], [],
        {"starting_state": "Response", "tool_output_mode": "GuidedJson", "named_tool": "get_weather" if _named else None},
        OnlyFamilies(_families),
    ))


for _suffix, _marker in (("eom", "<|eom|>"), ("eot", "<|eot|>"), ("start", "<|start|>")):
    _value = f'a"{_marker}"b'
    EDGE.append((
        f"muse_quoted_reserved_{_suffix}_argument",
        "A balanced quotation in a Muse parameter value names a reserved channel token; preserve that literal value and the real call.",
        ["I7"],
        [{"kind": "tool_call", "name": "get_weather", "arguments": {"city": _value}}],
        {"starting_state": "Response", "tool_output_mode": "Native", "named_tool": None},
        OnlyFamilies({"muse_glimmer": (r_tool("muse_glimmer", "get_weather", "city", _value, 0), V_MUSE, M)}),
    ))



def _beam_header(name="get_weather"):
    return f"<|start|>assistant to={name}<|channel|>analysis <|constrain|>xml<|message|>"


def _beam_param(key, value):
    return f'<rfl:parameter name="{key}">\n{value}\n</rfl:parameter>'


def _beam_edge_entries():
    """Beam-native wire and independent golden for each shared scenario.

    Beam frames every message (`<|start|>assistant<|channel|>NAME<|message|>…`), so the
    shared scenarios keep their meaning but not their bytes: reasoning closes only on
    `<|end|>`, visible text closes on `<|return|>`/`<|end|>`, a call dispatches only once
    its `<|call|>`/`<|end|>` arrives, and a tool header cuts an open analysis body
    without consuming it. Where that grammar changes the expected events, the entry
    carries its own golden (list) instead of the shared one, and says why.
    """
    unavailable = VLLM_UNCAPTURABLE["beam"]
    paris = _beam_header() + _beam_param("city", "Paris") + "<|call|>"
    spans = r_reason("beam", "first") + r_reason("beam", "\nsecond")

    def note(text):
        return {"verdict": "match", "note": text}

    return {
        "truncated_tool_eof": (
            r_reason("beam", "ok") + _beam_header() + '<rfl:parameter name="city">\nPar',
            unavailable,
            note("P2: no `<|call|>`/`<|end|>` arrived, so the call never dispatches; the closed reasoning survives and nothing leaks"),
        ),
        "reason_unterminated": (
            "<|start|>assistant<|channel|>analysis<|message|>thinking but stream ends",
            unavailable,
            note("the open analysis body is promoted as reasoning at finish"),
        ),
        "arg_marker_in_string": (
            r_tool("beam", "run", "cmd", "git log <|call|> --oneline", 0),
            unavailable,
            note("only `</rfl:parameter>` ends a value, so an inner `<|call|>` is argument data"),
            "git log <|call|> --oneline",
        ),
        "orphan_close_after_prose": (
            r_text("beam", "I will check that. <|call|>"),
            unavailable,
            note("`<|call|>` is one of the final answer's closers in the serving grammar, so it ends the message; the trailing `<|return|>` is debris between messages"),
            [{"kind": "text", "text": "I will check that. "}],
        ),
        "empty_args": (
            _beam_header() + "<|call|>",
            unavailable,
            M,
        ),
        "tool_no_close": (
            _beam_header() + _beam_param("city", "Paris"),
            unavailable,
            note("the serving grammar lets EOS stand for the call closer: a body of complete parameters at the end of the stream is the call (a header alone, or an open parameter, still is not)"),
            [{"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}],
        ),
        "reason_markup_in_arg": (
            r_tool("beam", "log", "note", r_reason("beam", "reconsider"), 0),
            unavailable,
            note("an analysis channel written inside a parameter value is argument data until `</rfl:parameter>`"),
            r_reason("beam", "reconsider"),
        ),
        "tool_in_reason": (
            "<|start|>assistant<|channel|>analysis<|message|>I should check. " + paris
            + "<|start|>assistant<|channel|>analysis<|message|> now answer<|end|>",
            unavailable,
            note("the tool header cuts the open analysis body, the call dispatches, and a new analysis message resumes the thought"),
        ),
        "reason_markup_in_arg_with_text": (
            r_text("beam", "Logging now: ")
            + r_tool("beam", "log", "note", r_reason("beam", "reconsider"), 0)
            + r_text("beam", " done."),
            unavailable,
            note("framed `final` messages surround a call whose value owns the embedded analysis markup"),
            r_reason("beam", "reconsider"),
        ),
        "tool_in_reason_with_text": (
            r_text("beam", "Sure. ")
            + "<|start|>assistant<|channel|>analysis<|message|>I should check. " + paris
            + "<|start|>assistant<|channel|>analysis<|message|> now answer<|end|>"
            + r_text("beam", " Here you go."),
            unavailable,
            note("visible `final` messages stay visible on both sides of the nested thought and call"),
        ),
        "two_adjacent_reason_spans": (
            spans + r_text("beam", "done"),
            unavailable,
            note("adjacent analysis messages coalesce with the authored separator"),
        ),
        "prefilled_reasoning_with_tool": (
            "checking weather<|end|>" + paris,
            unavailable,
            note("starting_state=Reasoning opens the scanner inside the analysis body, closed by `<|end|>`"),
        ),
        "prefilled_reasoning_then_text_then_tool": (
            "weighing options<|end|>" + r_text("beam", "Here's what I found: ") + paris,
            unavailable,
            note("reasoning -> final message -> call, all ordered in one prefilled stream"),
        ),
        "prefilled_reasoning_then_text": (
            "no tool needed<|end|>" + r_text("beam", "The answer is 42."),
            unavailable,
            note("closing a prefilled analysis body returns the stream to visible content"),
        ),
        "prefilled_reasoning_redundant_opener": (
            r_reason("beam", "checking weather")
            + _beam_header() + _beam_param("city", "London") + "<|call|>",
            unavailable,
            note("the echoed analysis header opens a zero-length first body, so nothing leaks and nothing is added"),
        ),
        "prefilled_reasoning_truncated": (
            "analyzing data<|end|>" + _beam_header() + '<rfl:parameter name="city">\nPar',
            unavailable,
            note("P2: the unterminated call is dropped, the prefilled thought survives"),
        ),
        "guided_json_native_parameter_body_inside_reasoning": (
            native_body_in_guided_reasoning("beam", "é🙂<par{value}"),
            unavailable,
            note("Beam has no bare native invocation: without its routed header a "
                 "`<rfl:parameter>` tag inside the analysis is ordinary text and stays "
                 "in the reasoning; the guided call still dispatches"),
            [{"kind": "reasoning",
              "text": "before <rfl:parameter name=\"x\">\né🙂<par{value}\n</rfl:parameter> after"},
             {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}],
        ),
        "guided_json_reasoning_markers_inside_native_parameter": (
            native_body_in_guided_reasoning("beam", r_reason("beam", "quoted")),
            unavailable,
            note("Beam's reasoning markers are special tokens: the quoted `<|end|>` closes "
                 "the analysis wherever it appears (class C), the rest of the parameter "
                 "tag is visible text, and the guided call still dispatches"),
            [{"kind": "reasoning", "text": "before <rfl:parameter name=\"x\">\nquoted"},
             {"kind": "text", "text": "\n</rfl:parameter> after"},
             {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}],
        ),
        "prefilled_response_reasoning_markers_literal": (
            r_reason("beam", "literal") + " then a call"
            + _beam_header() + _beam_param("city", "Paris") + "<|call|>",
            unavailable,
            note("Response means the stream has no reasoning channel: the framed analysis "
                 "message is consumed as control framing and its body is visible text, "
                 "joined with the prose that follows; the call still dispatches"),
            [{"kind": "text", "text": "literal then a call"},
             {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}],
        ),
    }


def _wire_beam_into_edge_cases():
    entries = _beam_edge_entries()
    # Scenarios whose shared per-family rendering (`guided_surroundings`) already names
    # Beam, but whose grammar-level outcome Beam authors itself.
    replaces = {
        "guided_json_native_parameter_body_inside_reasoning",
        "guided_json_reasoning_markers_inside_native_parameter",
    }
    seen = set()
    for edge_case in EDGE:
        name = edge_case[0]
        if name not in entries:
            continue
        per_fam = _edge_case_family_policy(edge_case)
        assert name in replaces or "beam" not in per_fam, f"{name}: Beam is already authored"
        per_fam["beam"] = entries[name]
        seen.add(name)
    missing = sorted(set(entries) - seen)
    assert not missing, f"Beam entries for scenarios that do not exist: {missing}"
    # Beam receives every shared null schema UNCHANGED. Its typing resolves sibling
    # `type` and anyOf/oneOf constraints conjunctively (a deliberate correction of the
    # frozen reference's union), so no per-family "effective schema" substitution exists.


_wire_beam_into_edge_cases()

# Shared schema cases are part of the same scenario inventory as every other case.
def _dotted_native_input(family, calls):
    segments = [("tool", name, arguments) for name, arguments in calls]
    text = _deepseek_v41_input(segments)[0] if family == "deepseek_v41" else render_input(family, segments)
    # Harmony generation continues an already-open assistant turn. A second
    # initial assistant header prevents the reasoning parser's tool handoff.
    return text.removeprefix("<|start|>assistant") if family == "gpt_oss" else text


_DOTTED_NAME_CASES = (
    ("dotted_name_minimal", "A native call to a.b preserves the complete name and empty arguments.",
     [("a.b", {})]),
    ("dotted_name_mixed_punctuation", "A native call to my-tool.v2 preserves both punctuation characters and its Beijing argument (#416, #423).",
     [("my-tool.v2", {"location": "Beijing"})]),
    ("dotted_name_multiple_segments", "A native call preserves every segment of server.tools.weather.",
     [("server.tools.weather", {"location": "Beijing"})]),
    ("dotted_name_shared_prefix", "Two native calls preserve server.weather then server.time, with distinct arguments and no protocol text.",
     [("server.weather", {"location": "Beijing"}), ("server.time", {"timezone": "Asia/Shanghai"})]),
)


def _dotted_tools(calls):
    return [{"name": name, "parameters": {
        "type": "object", "properties": {key: {"type": "string"} for key in arguments},
        "required": list(arguments), "additionalProperties": False,
    }} for name, arguments in calls]


for _scenario, _description, _calls in _DOTTED_NAME_CASES:
    EDGE.append((
        _scenario, _description, [],
        [{"kind": "tool_call", "name": name, "arguments": arguments} for name, arguments in _calls],
        {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
        {"finish_reason": "stop", "single_chunk_families": ["gpt_oss"], "finish_step": True},
        OnlyFamilies({family: (_dotted_native_input(family, _calls), M, M)
                      for family in _TEXT_MANIFEST
                      if (family, _scenario) not in DOTTED_NAME_EXCLUSIONS}),
        _dotted_tools(_calls),
    ))


_SCHEMA_CASES_BY_FAMILY = {
    family: unified_schema_cases(family, r_tool_arguments) for family in TEMPLATE_FAMILIES
}
for _schema_probe in CONFORMANCE_CASES:
    _scenario = f"schema_{_schema_probe['name']}"
    _prototype = _SCHEMA_CASES_BY_FAMILY[FAMILIES[0]][f"UNIFIED.{_scenario}.{FAMILIES[0]}"]
    EDGE.append((
        _scenario, _prototype["description"], _prototype["policy"], _prototype["golden"],
        _prototype["init"], {"finish_reason": "stop"},
        OnlyFamilies({family: (
            _SCHEMA_CASES_BY_FAMILY[family][f"UNIFIED.{_scenario}.{family}"]["input"],
            _prototype["expect"]["vllm"], M,
            _SCHEMA_CASES_BY_FAMILY[family][f"UNIFIED.{_scenario}.{family}"]["golden"],
        ) for family in TEMPLATE_FAMILIES}),
        _prototype["tools"],
    ))


for _probe in XML_COMPATIBILITY_CASES:
    EDGE.append((
        _probe["name"], schema_description(_probe), ["I7"],
        [{"kind": "tool_call", "name": "schema_probe", "arguments": {"value": _probe["value"]}}],
        {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
        {"finish_reason": "stop"},
        OnlyFamilies({_family: (
            r_tool_arguments(_family, "schema_probe", {"value": _probe["value"]}, 0,
                             {"value": _probe["raw"]}),
            D("UNSUPPORTED", "No peer capture recorded for this quote compatibility probe."), M,
        ) for _family in (sorted(set(_TEXT_MANIFEST) - set(NATIVE_SCENARIO_PARENTS))
                         if _probe["schema"]["type"] == "string" else ["qwen3"])}),
        schema_tools(_probe),
    ))


_DSML_TEMPLATE_DIALECTS = {
    "deepseek_v3_2": ("", "function_calls"),
    "deepseek_v4": ("", "tool_calls"),
    "deepseek_v41": (" ", " calls"),
}


def r_dsml_template_call(fam, bare=False):
    """One get_weather call laid out exactly as the DeepSeek encoder renders it."""
    gap, block = _DSML_TEMPLATE_DIALECTS[fam]
    invoke = (
        f'<｜DSML｜{gap}invoke name="get_weather">\n'
        f'<｜DSML｜{gap}parameter name="location" string="true">NYC</｜DSML｜{gap}parameter>\n'
        f'</｜DSML｜{gap}invoke>'
    )
    return invoke if bare else f"<｜DSML｜{block}>\n{invoke}\n</｜DSML｜{block}>"


# The DeepSeek encoders render an assistant tool turn as `content + "\n\n" + calls`,
# even when content is empty. Exactly that one separator is framing; any other
# whitespace is content, so parsing and re-rendering reproduces the generated text.
DSML_FRAMING = [
    ("dsml_separator_two_lf", "The encoder's two-LF separator before a calls block is framing, not content.",
     "I will check the weather.", "\n\n", False),
    ("dsml_separator_four_lf", "Four LFs before a calls block keep the two that belong to the content.",
     "I will check the weather.\n\n", "\n\n", False),
    ("dsml_no_separator", "A calls block directly after content removes nothing from the content.",
     "I will check the weather.", "", False),
    ("dsml_empty_content_separator", "A tool-only turn renders just the separator before the calls block, so no content is emitted.",
     "", "\n\n", False),
    ("dsml_bare_invoke_two_lf", "A bare invocation consumes the two-LF separator, like a wrapped calls block.",
     "I will check the weather.", "\n\n", True),
    ("dsml_bare_invoke_four_lf", "A bare invocation keeps the two LFs that belong to the content.",
     "I will check the weather.\n\n", "\n\n", True),
    ("dsml_whitespace_content_separator", "Whitespace-only content keeps its two LFs; only the separator is framing.",
     "\n\n", "\n\n", False),
]
_DSML_FAMILIES = ("deepseek_v4", "deepseek_v41")
_DSML_INIT = {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None}
_DSML_CALL = {"kind": "tool_call", "name": "get_weather", "arguments": {"location": "NYC"}}
for _scenario, _description, _content, _separator, _bare in DSML_FRAMING:
    EDGE.append((
        _scenario, _description, ["I7"],
        ([{"kind": "text", "text": _content}] if _content else []) + [_DSML_CALL],
        _DSML_INIT,
        OnlyFamilies({f: (_content + _separator + r_dsml_template_call(f, _bare), M, M) for f in _DSML_FAMILIES}),
    ))
EDGE.append((
    "dsml_reasoning_then_separator",
    "Reasoning, the separator, then a calls block: the common tool-only turn emits no content.",
    ["I7"],
    [{"kind": "reasoning", "text": "Check weather."}, _DSML_CALL],
    _DSML_INIT,
    OnlyFamilies({f: (r_reason(f, "Check weather.") + "\n\n" + r_dsml_template_call(f), M, M) for f in _DSML_FAMILIES}),
))


# Native M3 spellings for shared edge scenarios. These are authored alongside
# the shared event oracle; no peer parser output is used to construct them.
_M3_WEATHER = r_tool("minimax_m3", "get_weather", "city", "Paris", 0)
_M3_TRUNCATED = ']<]minimax[>[<tool_call>]<]minimax[>[<invoke name="get_weather">]<]minimax[>[<city>Par'
_M3_LITERAL_REASON = r_reason("minimax_m3", "reconsider")
_M3_REASON_ARGUMENT = r_tool("minimax_m3", "log", "note", _M3_LITERAL_REASON, 0)
_M3_NESTED_REASON = "<mm:think>I should check. " + _M3_WEATHER + " now answer</mm:think>"
_M3_LITERAL_MARKER = "git log ]<]minimax[>[</tool_call> --oneline"
_M3_MIXED_MARKERS = ' <mm:think>quoted</mm:think> ]<]minimax[>[<tool_call> ]<]minimax[>[</tool_call> ]<]minimax[>[</invoke> &amp; "x"\\\n '
_M3_EDGE_INPUTS = {
    "truncated_tool_eof": (r_reason("minimax_m3", "ok") + _M3_TRUNCATED,),
    "reason_unterminated": ("<mm:think>thinking but stream ends",),
    "arg_marker_in_string": (r_tool("minimax_m3", "run", "cmd", _M3_LITERAL_MARKER, 0), _M3_LITERAL_MARKER),
    "orphan_close_after_prose": ("I will check that. ]<]minimax[>[</tool_call>",),
    "empty_args": (r_tool_arguments("minimax_m3", "get_weather", {}, 0),),
    "tool_no_close": (_M3_WEATHER.removesuffix("]<]minimax[>[</tool_call>"),),
    "reason_markup_in_arg": (_M3_REASON_ARGUMENT, _M3_LITERAL_REASON),
    "tool_in_reason": (_M3_NESTED_REASON,),
    "reason_markup_in_arg_with_text": ("Logging now: " + _M3_REASON_ARGUMENT + " done.", _M3_LITERAL_REASON),
    "tool_in_reason_with_text": ("Sure. " + _M3_NESTED_REASON + " Here you go.",),
    "two_adjacent_reason_spans": (r_reason("minimax_m3", "first") + r_reason("minimax_m3", "\nsecond") + "done",),
    "prefilled_reasoning_with_tool": ("checking weather</mm:think>" + _M3_WEATHER,),
    "prefilled_reasoning_then_text_then_tool": ("weighing options</mm:think>Here's what I found: " + _M3_WEATHER,),
    "prefilled_reasoning_then_text": ("no tool needed</mm:think>The answer is 42.",),
    "prefilled_reasoning_redundant_opener": (r_reason("minimax_m3", "checking weather") + r_tool("minimax_m3", "get_weather", "city", "London", 0),),
    "prefilled_reasoning_truncated": ("analyzing data</mm:think>" + _M3_TRUNCATED,),
    "prefilled_response_reasoning_markers_literal": (r_reason("minimax_m3", "literal") + " then a call" + _M3_WEATHER, r_reason("minimax_m3", "literal") + " then a call"),
    "deepseek_v41_mixed_control_text_in_string": (r_tool("minimax_m3", "f", "x", _M3_MIXED_MARKERS, 0), _M3_MIXED_MARKERS),
}
for _scenario in EDGE:
    _per_family = _scenario[-2] if len(_scenario) == 8 else _scenario[-1]
    if _scenario[0] in _M3_EDGE_INPUTS:
        _input, *_rest = _M3_EDGE_INPUTS[_scenario[0]]
        _per_family["minimax_m3"] = (_input, M, M, *_rest)


# Solar Open2 inputs for the shared edge scenarios, authored from the chat template
# (`<|tool_call:start|>NAME\n` + one `<|tool_arg:start|>KEY<|tool_arg:value|>VALUE<|tool_arg:end|>\n`
# per argument + `<|tool_call:end|>`). A value runs to its own `<|tool_arg:end|>`, so
# every other marker inside it is data (`I7`).
_SOLAR_WEATHER = r_tool("solar_open2", "get_weather", "city", "Paris", 0)
_SOLAR_TRUNCATED = _SOLAR_WEATHER[:_SOLAR_WEATHER.index("Paris")] + "Par"
_SOLAR_LITERAL_REASON = r_reason("solar_open2", "reconsider")
_SOLAR_REASON_ARGUMENT = r_tool("solar_open2", "log", "note", _SOLAR_LITERAL_REASON, 0)
_SOLAR_NESTED_REASON = "<|think:start|>I should check. " + _SOLAR_WEATHER + " now answer<|think:end|>"
_SOLAR_LITERAL_MARKER = "git log <|tool_call:end|> --oneline"
_SOLAR_MIXED_MARKERS = _MIXED_CONTROL_STRINGS["solar_open2"]
_SOLAR_EDGE_INPUTS = {
    "truncated_tool_eof": (r_reason("solar_open2", "ok") + _SOLAR_TRUNCATED,),
    "reason_unterminated": ("<|think:start|>thinking but stream ends",),
    "arg_marker_in_string": (r_tool("solar_open2", "run", "cmd", _SOLAR_LITERAL_MARKER, 0), _SOLAR_LITERAL_MARKER),
    "orphan_close_after_prose": ("I will check that. <|tool_call:end|>",),
    "empty_args": (r_tool_arguments("solar_open2", "get_weather", {}, 0),),
    # Every argument is complete but `<|tool_call:end|>` never arrives. Solar has no
    # inner call closer to confirm the call, so it is a truncated call (P2). Supplier
    # vLLM's batch regex drops it too, but its stream has already sent the name and argument fragments (and never
    # retracts them), so its two paths differ on a `max_tokens` cut.
    "tool_no_close": (_SOLAR_WEATHER.removesuffix("<|tool_call:end|>"), []),
    "reason_markup_in_arg": (_SOLAR_REASON_ARGUMENT, _SOLAR_LITERAL_REASON),
    "tool_in_reason": (_SOLAR_NESTED_REASON,),
    "reason_markup_in_arg_with_text": ("Logging now: " + _SOLAR_REASON_ARGUMENT + " done.", _SOLAR_LITERAL_REASON),
    "tool_in_reason_with_text": ("Sure. " + _SOLAR_NESTED_REASON + " Here you go.",),
    "two_adjacent_reason_spans": ("<|think:start|>first<|think:end|><|think:start|>\nsecond<|think:end|>done",),
    "prefilled_reasoning_with_tool": ("checking weather<|think:end|>" + _SOLAR_WEATHER,),
    "prefilled_reasoning_then_text_then_tool": ("weighing options<|think:end|>Here's what I found: " + _SOLAR_WEATHER,),
    "prefilled_reasoning_then_text": ("no tool needed<|think:end|>The answer is 42.",),
    "prefilled_reasoning_redundant_opener": (r_reason("solar_open2", "checking weather")
                                             + r_tool("solar_open2", "get_weather", "city", "London", 0),),
    "prefilled_reasoning_truncated": ("analyzing data<|think:end|>" + _SOLAR_TRUNCATED,),
    "prefilled_response_reasoning_markers_literal": (
        r_reason("solar_open2", "literal") + " then a call" + _SOLAR_WEATHER,
        r_reason("solar_open2", "literal") + " then a call"),
    "deepseek_v41_mixed_control_text_in_string": (r_tool("solar_open2", "f", "x", _SOLAR_MIXED_MARKERS, 0), _SOLAR_MIXED_MARKERS),
}
for _scenario in EDGE:
    _per_family = _edge_case_family_policy(_scenario)
    if _scenario[0] in _SOLAR_EDGE_INPUTS and not isinstance(_per_family, OnlyFamilies):
        _input, *_rest = _SOLAR_EDGE_INPUTS[_scenario[0]]
        _per_family["solar_open2"] = (_input, M, M, *_rest)


DEFAULT_REASONING_CASES = [
    ("default_reasoning_without_opener", "The family starts in reasoning without an opener; the closer switches to visible Unicode content.",
     ["P5", "I5"], [{"kind": "reasoning", "text": "Check Montréal."}, {"kind": "text", "text": "雪"}],
     {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
     OnlyFamilies({f: ("Check Montréal.</think>雪", M, M) for f in FAMILIES if _MANIFEST[f].get("default_reasoning")})),
    ("default_reasoning_tool_without_closer", "Default reasoning omits both think markers; native calls interrupt and resume reasoning, preserving literal markers in arguments.",
     ["P5", "I2", "I7"], [{"kind": "reasoning", "text": "Check."}, {"kind": "tool_call", "name": "log", "arguments": {"note": "<think>雪</think>"}}, {"kind": "reasoning", "text": "Then."}],
     {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
     OnlyFamilies({f: ("Check." + r_tool(f, "log", "note", "<think>雪</think>", 0) + "Then.", M, M) for f in FAMILIES if _MANIFEST[f].get("default_reasoning")})),
]


# Issue #406: whitespace-only text in a Nemotron V3 turn that calls tools and shows no
# visible text is call framing (P8). Nemotron frames each Qwen3-Coder call with a
# newline on both sides, and its chat template renders assistant content as
# `content | trim`, so dropping that whitespace re-renders the same prompt tokens.
# Only `nemotron_v3` and `solar_open2` get the rule: a template that renders content
# verbatim would lose prefix-cache reuse at that turn, so every other family keeps its
# output, and the case golden is that unchanged output. Solar's template renders the
# call list followed by `\n` and never places whitespace-only content around it, and
# supplier vLLM (UpstageAI/vllm@00907fc9) drops whitespace-only content around calls. Nemotron inherits Qwen3's rows (input
# bytes unchanged), and `INHERITED_GOLDEN` gives it its own golden.
# Any turn with visible text keeps every whitespace byte, and whitespace with no
# call is visible content, for every family.
# Inputs render each whitespace run as the family's own visible-text segment.
# Excluded: DeepSeek V4/V4.1 own their call framing (the `dsml-*` cases above keep
# non-separator whitespace as content). GPT-OSS renders each run as a `final` message.
_BLANK_INIT = {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None}
_BLANK_FAMILIES = [f for f in _TEXT_MANIFEST if f not in ("deepseek_v3_2", "deepseek_v4", "deepseek_v41")]
_BLANK_CALL = ("tool", "get_weather", "city", "Paris")
_BLANK_SECOND_CALL = ("tool", "get_weather", "city", "Tokyo")
BLANK_FRAMING = [
    ("blank_framing_tool_only",
     "A tool-only turn frames its call with a newline on each side, as Nemotron emits it. The tag-aligned schedule delivers each newline in its own chunk. Nemotron V3 and Solar Open2 emit no text; every other family keeps the newlines.",
     ["P8", "I5"], [("text", "\n"), _BLANK_CALL, ("text", "\n")],
     [_BLANK_CALL], {"finish_reason": "stop"}, _BLANK_FAMILIES),
    ("blank_framing_between_calls_single_chunk",
     "Two calls framed by newlines before, between, and after them, delivered in one push. Nemotron V3 and Solar Open2 emit no text; every other family keeps the newlines.",
     ["P8", "I6"], [("text", "\n"), _BLANK_CALL, ("text", "\n\n"), _BLANK_SECOND_CALL, ("text", "\n")],
     [_BLANK_CALL, _BLANK_SECOND_CALL], {"finish_reason": "stop", "single_chunk": True}, _BLANK_FAMILIES),
    ("blank_framing_with_prose",
     "Visible prose before the call: the turn has visible text, so every whitespace byte, including the newline after the call, is kept by every family except Solar Open2, which drops the newline after the call because its template writes that framing itself.",
     ["P8", "I1"], [("text", "Pressing it now.\n\n"), _BLANK_CALL, ("text", "\n")],
     [("text", "Pressing it now.\n\n"), _BLANK_CALL, ("text", "\n")], {"finish_reason": "stop"}, _BLANK_FAMILIES),
    ("blank_framing_after_reasoning",
     "Reasoning, then a newline-framed call and nothing visible: reasoning and the call survive. Nemotron V3 and Solar Open2 emit no framing text; every other family keeps it.",
     ["P8", "I2"], [("reason", "Check weather."), ("text", "\n\n"), _BLANK_CALL, ("text", "\n")],
     [("reason", "Check weather."), _BLANK_CALL], {"finish_reason": "stop"}, _BLANK_FAMILIES),
    ("blank_framing_prose_after_call",
     "Framing newline, a call, then visible prose: the turn has visible text, so every whitespace byte is kept. Nemotron V3 holds the leading newline and releases it in front of the prose, so its text follows the call; Solar Open2 drops that framing newline at the call and keeps only the newline before the prose; every other family keeps it before the call.",
     ["P8", "I1"], [("text", "\n"), _BLANK_CALL, ("text", "\nDone.")],
     [_BLANK_CALL, ("text", "\n\nDone.")], {"finish_reason": "stop"}, _BLANK_FAMILIES),
    ("blank_output_without_call",
     "Whitespace-only output with no call is visible content and is kept unchanged by every family.",
     ["P8", "I1"], [("text", "\n\n")],
     [("text", "\n\n")], {"finish_reason": "stop"}, sorted(_TEXT_MANIFEST)),
]
# A family that inherits a grammar copies that grammar's built cases (`build_cases`),
# so a behavior that differs only in the inheriting family's parser is declared here:
# (scenario, family) -> that family's golden. Keep it to measured, scoped rules.
INHERITED_GOLDEN = {}
for _scenario, _before, _after, _alternative in ISSUE595_REASONING_CASES:
    if _before != _before.rstrip():
        _declaration = next(edge for edge in EDGE if edge[0] == _scenario)
        INHERITED_GOLDEN[(_scenario, "mistral_4")] = deepcopy(_declaration[6]["mistral_4"][3])

# Solar Open2's template renders content verbatim and writes the newline between and
# after calls itself, so its rule also drops whitespace after a completed call when the
# turn has prose; whitespace before later prose stays with that prose. Authored per
# scenario where Solar differs from Nemotron V3.
_SOLAR_BLANK_GOLDEN = {
    "blank_framing_with_prose": [("text", "Pressing it now.\n\n"), _BLANK_CALL],
    "blank_framing_prose_after_call": [_BLANK_CALL, ("text", "\nDone.")],
}
for _scenario, _description, _policy, _segments, _nemotron_golden, _stream, _families in BLANK_FRAMING:
    EDGE.append((
        _scenario, _description, _policy, golden_of(_segments), _BLANK_INIT, _stream,
        OnlyFamilies({f: (render_input(f, _segments), M, M) for f in _families
                      if not (any(segment[0] == "reason" for segment in _segments)
                              and _MANIFEST[f].get("reasoning_grammar") == "none")}),
    ))
    if golden_of(_nemotron_golden) != golden_of(_segments):
        INHERITED_GOLDEN[(_scenario, "nemotron_v3")] = golden_of(_nemotron_golden)
    _solar_golden = _SOLAR_BLANK_GOLDEN.get(_scenario, _nemotron_golden)
    if golden_of(_solar_golden) != golden_of(_segments):
        # Solar owns its grammar, so its P8 golden is authored on its own row and
        # declared here as the same family-scoped rule.
        EDGE[-1][-1]["solar_open2"] = (*EDGE[-1][-1]["solar_open2"][:3], golden_of(_solar_golden))
        INHERITED_GOLDEN[(_scenario, "solar_open2")] = golden_of(_solar_golden)

# Nemotron Shortcut inherits Qwen3's rows. Its chat template opens one `<think>` in
# the prompt and writes one thought per assistant turn, and its tokenizer writes
# `<think>`, `</think>`, `<tool_call>` and `</tool_call>` as single tokens. Each
# override below names the rule it follows; `INHERITED_NOTE` adds it to the case
# description. Rules:
#   ONE_THOUGHT  reasoning ends at the first `</think>`; later think markers are text.
#   MARKUP_TEXT  `<tool_call>` opens a call only when `<function=NAME>` follows it;
#                otherwise it, and a `</tool_call>` with no open call, is text.
#   DRAFT        a call inside the thought that more reasoning follows is a draft and
#                stays reasoning, verbatim.
#   BLANK        the content before the first call, and the content after it, are
#                each kept only when they hold visible text (P8).
#   BLOCK_END    `</function>` then `</tool_call>` ends a call whose parameter is
#                still open, so the next block is its own call.
_SHORTCUT_RULES = {
    "ONE_THOUGHT": "Nemotron Shortcut writes one thought per turn: reasoning ends at the first `</think>`, and later `<think>`/`</think>` are visible text.",
    "MARKUP_TEXT": "Nemotron Shortcut: `<tool_call>` opens a call only when `<function=NAME>` follows it; otherwise it, and a `</tool_call>` with no open call, are visible text.",
    "DRAFT": "Nemotron Shortcut: a call inside the thought that more reasoning follows is a draft and stays reasoning, verbatim, including markers inside its values.",
    "BLANK": "Nemotron Shortcut: the content before the first call, and the content after it, are each kept only when they hold visible text.",
    "BLOCK_END": "Nemotron Shortcut: `</function>` followed by `</tool_call>` ends a call whose parameter is still open; the next block is its own call.",
}
def _R(text):
    return {"kind": "reasoning", "text": text}


def _T(text):
    return {"kind": "text", "text": text}


def _C(name, **arguments):
    return {"kind": "tool_call", "name": name, "arguments": arguments}


_PARIS = _C("get_weather", city="Paris")
_F1, _G2 = _C("f", x="1"), _C("g", y="2")
_LITERAL = 'The literal "<tool_call>" marker is part of the explanation.'
_NARRATED = "<function=queue_label_print_job>label_count=48</function>"
_QUOTED_TAIL = " marker' stays quoted.</think>\n\nI've found the bug in `app.py`."
SHORTCUT_INHERITED_GOLDEN = {
    "ONE_THOUGHT": {
        "blank_framing_after_reasoning": [_T("<think>Check weather.</think>\n\n"), _PARIS],
        "content_then_reason": [_T("Hello there. <think>let me recall</think>The capital is Paris.")],
        "content_then_reason_then_tool": [_T("Sure, one sec. <think>checking the forecast</think>"), _PARIS],
        "interstitial_text": [_T("<think>a</think>Here you go: "), _PARIS],
        "narrated_bare_invoke_in_unterminated_thought": [_T(f"<think>Plan: {_NARRATED} Done. Proceeds. {_NARRATED} matches. {_NARRATED}")],
        "narrated_bare_invoke_then_wrapped_call": [_T(f"<think>plan {_NARRATED} more</think>"), _C("queue_label_print_job", label_count=48)],
        "reason_after_tool": [_T("<think>Look it up.</think>"), _PARIS, _T("<think>Now answer.</think>It's 18C.")],
        "reason_between_calls": [_F1, _T("<think>mid</think>"), _G2],
        "reason_interleaved": [_T("<think>A</think>"), _F1, _T("<think>B</think>"), _G2],
        "reason_only": [_T("<think>just thinking, no answer</think>")],
        "reason_then_content": [_T("<think>let me think</think>The answer is 42.")],
        "reason_then_tool": [_T("<think>Check weather.</think>"), _PARIS],
        "reason_tool_reason_tool_reason": [_T("<think>A</think>"), _F1, _T("<think>B</think>"), _G2, _T("<think>C</think>")],
        "reason_tool_text_reason_tool": [_T("<think>A</think>"), _F1, _T("working on it<think>B</think>"), _G2],
        "reason_unterminated": [_T("<think>thinking but stream ends")],
        "text_reason_tool_text_reason_tool": [_T("Sure. <think>check A</think>"), _F1, _T(" and <think>check B</think>"), _G2],
        "tool_in_reason": [_T("<think>I should check. "), _PARIS, _T(" now answer</think>")],
        "tool_in_reason_with_text": [_T("Sure. <think>I should check. "), _PARIS, _T(" now answer</think> Here you go.")],
        "truncated_tool_eof": [_T("<think>ok</think>")],
        "two_adjacent_reason_spans": [_T("<think>first</think><think>\nsecond</think>done")],
        "two_reason_spans": [_T("<think>first thought</think>interlude <think>second thought</think>done")],
        "native_quoted_reasoning_closer_then_answer": [_R("'"), _T("'</think>Answer")],
        "native_unquoted_reasoning_closer_in_sentence_then_closer": [_R("Let me think, user is asking if "), _T(" is special</think>Yes")],
        "quoted_name_backtick_nonpossessive_s_name": [_R("`load_config`'s_name "), _T(_QUOTED_TAIL)],
        "quoted_name_backtick_nonpossessive_some": [_R("`load_config`'some "), _T(_QUOTED_TAIL)],
        "quoted_name_double_quote_nonpossessive_s_name": [_R('"load_config"\'s_name '), _T(_QUOTED_TAIL)],
        "quoted_name_double_quote_nonpossessive_some": [_R('"load_config"\'some '), _T(_QUOTED_TAIL)],
    },
    "MARKUP_TEXT": {
        "native_quoted_control_in_reasoning": [_R(_LITERAL)],
        "native_quoted_control_in_response": [_T(_LITERAL)],
        "native_quoted_control_then_call": [_T(_LITERAL), _PARIS],
        "native_quoted_control_then_call_progress": [_T(_LITERAL + " "), _C("run", cmd="Paris")],
        "native_single_quote_contraction_reasoning": [_R("The literal 'doesn't <tool_call> marker' stays quoted.")],
        "native_single_quote_contraction_response": [_T("The literal 'doesn't <tool_call> marker' stays quoted.")],
        "native_single_quoted_word_control": [_T("The literal 'example <tool_call> marker' is part of the explanation.")],
        "gpt_oss_quoted_call_header_then_visible_prose": [_T('"<tool_call>\\n<function=lookup>\\n<parameter=q>\\nx\\n</parameter>\\n</function>\\n</tool_call>" trailing')],
        "orphan_close_after_prose": [_T("I will check that. </tool_call>")],
        "tool_markup_only_emits_nothing": [_T("</tool_call>")],
        "tool_block_never_closed_then_text": [_T("<tool_call>still thinking about it")],
    },
    "DRAFT": {
        "default_reasoning_tool_without_closer": [_R("Check.<tool_call>\n<function=log>\n<parameter=note>\n<think>雪</think>\n</parameter>\n</function>\n</tool_call>Then.")],
    },
    "BLANK": {
        "blank_framing_tool_only": [_PARIS],
        "blank_framing_between_calls_single_chunk": [_PARIS, _C("get_weather", city="Tokyo")],
        "blank_framing_with_prose": [_T("Pressing it now.\n\n"), _PARIS],
        "blank_framing_prose_after_call": [_PARIS, _T("\nDone.")],
    },
    "BLOCK_END": {
        "invoke_close_inside_open_parameter_then_call": [_C("get_weather", city="bad"), _PARIS],
    },
}
INHERITED_NOTE = {}
for _rule, _goldens in SHORTCUT_INHERITED_GOLDEN.items():
    for _scenario, _golden in _goldens.items():
        INHERITED_GOLDEN[(_scenario, "nemotron_shortcut")] = _golden
        INHERITED_NOTE[(_scenario, "nemotron_shortcut")] = _SHORTCUT_RULES[_rule]

# The checkpoint closes the prompt's single thought at the first close marker.
# Guided JSON is Dynamo's bridge, so subsequent visible text follows the bridge's
# response handling: it strips malformed native tool framing and parses the JSON
# payload. The flat-text cases cannot distinguish a literal spelling from a token.
_SHORTCUT_GUIDED_TEXT_ORACLES = {
    "guided_json_after_reasoning": (
        "The next apparent thought is visible text after the first close marker. The bridge still reads the following JSON call.",
        [_T("<think>checking</think>"), _PARIS],
    ),
    "guided_json_narrated_invoke_in_reasoning": (
        "After the first close marker, the apparent thought is visible text. The bridge removes the stray tool wrapper and its following space.",
        [_T("<think>I'll use next</think>"), _PARIS],
    ),
    "guided_json_narrated_prefix_inside_reasoning": (
        "After the first close marker, the bridge removes the unfinished function prefix and keeps the rest as visible text before the JSON call.",
        [_T("<think>I'll call get_weather</think>"), _PARIS],
    ),
    "guided_json_native_parameter_body_inside_reasoning": (
        "After the first close marker, the bridge skips the XML invocation and its following space. The JSON in that invocation is not the guided payload.",
        [_T("<think>before after</think>"), _PARIS],
    ),
    "guided_json_orphan_reason_close_before_payload": (
        "The first close marker ends the prompt's thought. The next close marker is visible text before the JSON call.",
        [_T("</think>"), _PARIS],
    ),
    "guided_json_prose_before_reasoning": (
        "The second apparent thought stays with the preceding visible prose. The bridge still reads the following JSON call.",
        [_T("Sure. <think>checking</think>"), _PARIS],
    ),
    "guided_json_reasoning_markers_inside_native_parameter": (
        "The bridge skips the XML invocation and its following space. Reasoning markers inside its argument cannot reopen the closed thought.",
        [_T("<think>before after</think>"), _PARIS],
    ),
    "guided_json_stray_prefix_before_reasoning": (
        "The bridge removes a stray function prefix. The following apparent thought is visible text before the JSON call.",
        [_T("<think>secret</think>"), _PARIS],
    ),
    "guided_json_unterminated_reasoning_then_wrapped_payload": (
        "A later unmatched opener is visible text. The bridge removes the wrapper around the valid JSON call.",
        [_T("<think>thinking"), _PARIS],
    ),
    "guided_quoted_reasoning_closer_named": (
        "This flat-text input treats the first close spelling as a delimiter. A token-boundary test covers the literal spelling during inference.",
        [_R("The literal 'doesn't "), _T(" marker' stays quoted.</think>"), _PARIS],
    ),
    "guided_quoted_reasoning_closer_required": (
        "This flat-text input treats the first close spelling as a delimiter. A token-boundary test covers the literal spelling during inference.",
        [_R("The literal 'doesn't "), _T(" marker' stays quoted.</think>"), _PARIS],
    ),
    "qwen3_guided_non_ascii_header_in_closed_reasoning": (
        "The bridge skips the malformed native call after the first close marker. The apparent thought markers are visible text.",
        [_T("<think></think>"), _PARIS],
    ),
    "qwen3_guided_non_ascii_header_in_truncated_reasoning": (
        "At EOF the bridge removes the incomplete function prefix. The later opener and the rest of the text stay visible.",
        [_T("<think>éaaaaaaaaax")],
    ),
    "qwen3_guided_reasoning_opener_inside_native_header": (
        "The bridge removes the malformed function prefix. The later thought opener stays visible and the valid JSON call still runs.",
        [_T("<think>x</function>"), _C("f")],
    ),
}
for _scenario, (_description, _golden) in _SHORTCUT_GUIDED_TEXT_ORACLES.items():
    INHERITED_GOLDEN[(_scenario, "nemotron_shortcut")] = _golden

# Nemotron Shortcut-only cases. They follow from the one-thought template, which no
# other registered family has: Nemotron V3 resumes reasoning after a call in the
# thought (`default_reasoning_tool_without_closer`), and Qwen3 starts outside it.
_SHORTCUT_INIT = {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None}
_SHORTCUT_CALL = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"
SHORTCUT_CASES = [
    ("nemotron_shortcut_calls_end_unclosed_thought",
     "The model skips `</think>` and writes complete calls that finish the output: the thought ends where the calls start, and the calls are emitted.",
     ["P5", "I2"], [_R("I need weather.\n"), _PARIS], _SHORTCUT_INIT,
     OnlyFamilies({"nemotron_shortcut": ("I need weather.\n" + _SHORTCUT_CALL, M, M)}, inherit_grammar=False)),
    ("nemotron_shortcut_draft_call_in_thought",
     "A complete call inside the thought, then more reasoning and `</think>`: the call is a draft. It stays reasoning verbatim and is not emitted.",
     ["P5", "I2"], [_R("Maybe I call " + _SHORTCUT_CALL + " but no tool is needed.\n"), _T("\nIt is sunny.")], _SHORTCUT_INIT,
     OnlyFamilies({"nemotron_shortcut": ("Maybe I call " + _SHORTCUT_CALL + " but no tool is needed.\n</think>\nIt is sunny.", M, M)}, inherit_grammar=False)),
    ("nemotron_shortcut_replayed_opener",
     "The output repeats the `<think>` the prompt already opened: the opener and the one newline after it are dropped, and the thought continues.",
     ["P5", "I5"], [_R("Plan.\n"), _T("\nAnswer.")], _SHORTCUT_INIT,
     OnlyFamilies({"nemotron_shortcut": ("<think>\nPlan.\n</think>\nAnswer.", M, M)}, inherit_grammar=False)),
]
# The shared input checks assume a closer before content; these declare their own oracle.
for _case in SHORTCUT_CASES:
    INHERITED_GOLDEN[(_case[0], "nemotron_shortcut")] = _case[3]

# A framing newline before a call that never completes: no completed call, so the
# whitespace is visible content for every family, Nemotron V3 included. Scoped to
# the Qwen3 grammar (Nemotron inherits it) and Solar Open2: Qwen3 is the negative
# control, and Nemotron and Solar are the families whose rule must not fire.
EDGE.append((
    "blank_framing_incomplete_call",
    {"qwen3": "A framing newline, then a call cut off mid-parameter at EOF. The call never completes, so the newline is kept as text and the partial call is dropped, for Nemotron V3 as for Qwen3.",
     "solar_open2": "A framing newline, then a call cut off mid-value at EOF. The call never completes, so the newline is kept as text and the partial call is dropped, although Solar drops whitespace around completed calls in a tool-only turn."},
    ["P8", "P2"], golden_of([("text", "\n")]), _BLANK_INIT, {"finish_reason": "stop"},
    OnlyFamilies({"qwen3": ("\n<tool_call>\n<function=get_weather>\n<parameter=city>\nPar", M, M),
                  "solar_open2": ("\n" + _SOLAR_TRUNCATED, M, M)}),
))


# Inherited grammars expose their authored rows to applicability and schema consumers too.
for _spec in EDGE:
    _policy = _edge_case_family_policy(_spec)
    if isinstance(_policy, OnlyFamilies) and not _policy.inherit_grammar:
        continue
    for _family, _row in _TEXT_MANIFEST.items():
        _grammar = _row.get("grammar")
        if _grammar in _policy:
            _policy[_family] = _policy[_grammar]
        if len(_spec) == 8 and isinstance(_spec[-1], dict) and _grammar in _spec[-1]:
            _spec[-1][_family] = _spec[-1][_grammar]

EDGE.extend(DEFAULT_REASONING_CASES)
EDGE.extend(SHORTCUT_CASES)

def default_response_prefix(fam):
    return control_tokens(fam)[1] if _MANIFEST[fam].get("default_reasoning") else ""
# Harmony partial headers are a distinct grammar boundary. The previous GPT-OSS
# projections used no invocation prefix (or an orphan handoff); retain their
# captured history and replace them with explicitly authored Harmony scenarios.
GPT_OSS_HEADER_INPUTS = {
    'harmony_guided_json_gt_in_argument_bare_opener': '<|start|>assistant<|channel|>commentary to=functions.[{"name": "get_weather", "arguments": {"city": "a > b"}}]',
    'harmony_guided_json_gt_in_argument_named_bare_opener': '<|start|>assistant<|channel|>commentary to=functions.get_weather[{"name": "get_weather", "arguments": {"city": "a > b"}}]',
    'harmony_guided_json_narrated_prefix_inside_reasoning': '<|channel|>analysis<|message|>I\'ll call <|start|>assistant<|channel|>commentary to=functions.get_weather<|end|>[{"name": "get_weather", "arguments": {"city": "Paris"}}]',
    'harmony_guided_json_schema_error_nameless_element_bare_opener': '<|start|>assistant<|channel|>commentary to=functions.[{"name": "get_weather", "arguments": {"city": "Paris"}}, {"arguments": {}}]',
    'harmony_guided_json_schema_error_not_a_call_bare_opener': '<|start|>assistant<|channel|>commentary to=functions.{"unexpected": "shape"}',
    'harmony_guided_json_stray_prefix_before_reasoning': '<|start|>assistant<|channel|>commentary to=functions.<|channel|>analysis<|message|>secret<|end|>[{"name": "get_weather", "arguments": {"city": "Paris"}}]',
    'harmony_guided_json_syntax_error_bare_opener': '<|start|>assistant<|channel|>commentary to=functions.[{"name": "get_weather", "arguments": {"city": ',
    'harmony_guided_json_tool_open_before_payload': '<|start|>assistant<|channel|>commentary to=functions.[{"name": "get_weather", "arguments": {"city": "Paris"}}]',
}
GPT_OSS_RETIRED_HEADER_SCENARIOS = frozenset(
    scenario.removeprefix("harmony_") for scenario in GPT_OSS_HEADER_INPUTS
)
for _edge in tuple(EDGE):
    if _edge[0] in GPT_OSS_RETIRED_HEADER_SCENARIOS:
        _name, _desc, _policy, _golden, _init, *_ = _edge
        _harmony_name = "harmony_" + _name
        EDGE.append((_harmony_name, "Harmony partial header: " + _desc,
                     _policy, _golden, _init,
                     OnlyFamilies({"gpt_oss": (GPT_OSS_HEADER_INPUTS[_harmony_name],
                                               VLLM_UNCAPTURABLE["gpt_oss"], M,
                                               *_edge_case_family_policy(_edge)["gpt_oss"][3:])})))


def _structured_response_case():
    schema = {
        "type": "object",
        "properties": {
            "location": {"type": "string", "enum": ["London", "New York"]},
            "temperature": {"type": "number"},
            "conditions": {"type": "string"},
        },
        "required": ["location", "temperature", "conditions"],
        "additionalProperties": False,
    }
    body = json.dumps({"location": "London", "temperature": 12, "conditions": "cloudy"}, separators=(",", ":"))
    reason = "Check London météo🙂 before answering; this is prose, not JSON."
    inputs, initializations = {}, {}
    unsupported = D("UNSUPPORTED", "Parser-only peer capture does not execute structural-tag generation constraints.")
    for family in ("beam", "gpt_oss", "qwen3", "glm47", "deepseek_v4", "deepseek_v41", "kimi_k2", "kimi_k3", "minimax_m3", "muse_spark"):
        if family == "muse_spark":
            prefix = reason + "<|eom|><|start|>assistant to=user<|message|>"
            suffix, state, visible_prefix = "", "Reasoning", ""
        elif family in {"gpt_oss", "beam"}:
            prefix = r_reason(family, reason).removeprefix("<|start|>assistant") + r_text(family, "").removesuffix("<|return|>")
            suffix = "<|return|>" if family == "gpt_oss" else ""
            state, visible_prefix = "None", ""
        else:
            visible_prefix = "\n\n" if family == "qwen3" else ""
            prefix = reason + control_tokens(family)[1] + visible_prefix
            suffix, state = "", "Reasoning"
        rejected = [prefix + invalid + suffix for invalid in (
            "[]", '{"location":',
            '{"location":"Tokyo","temperature":12,"conditions":"cloudy"}',
            '{"location":"London"}',
            '{"location":"London","temperature":12,"conditions":"cloudy","analysis":"leaked"}',
        )]
        if family == "gpt_oss":
            rejected.append(prefix.replace("final<|message|>", "final<|constrain|>json<|message|>") + "invalid JSON" + suffix)
        initializations[family] = {
            "starting_state": state, "tool_output_mode": "Native", "named_tool": None,
            "structural_tag": {"schema": schema, "rejected": rejected},
        }
        inputs[family] = (prefix + body + suffix, unsupported, M, [
            {"kind": "reasoning", "text": reason},
            {"kind": "text", "text": visible_prefix + body},
        ])
    return (
        "structured_response_after_reasoning",
        "No-tools response_format schema with free reasoning before the constrained JSON response. GPT-OSS and Beam emit their analysis and final headers; other supported builders close prompt-prefilled reasoning. The real structural tag must accept the authored Unicode stream and every split, reject wrong types, missing/extra keys and invalid values, then the native parser must preserve reasoning and response separately. Dynamo issue #16787.",
        ["P5", "I5"], [], OnlyFamilies(initializations), {"finish_reason": "stop"},
        OnlyFamilies(inputs, inherit_grammar=False), [],
    )


EDGE.append(_structured_response_case())


def _structured_response_marker_cases():
    """A response schema whose answer carries the family's reasoning closer in a string.

    The same structural-tag builders as `structured_response_after_reasoning`, with one
    request for an answer that follows a thought and one for an answer with no thought.
    Beam has no request of the second kind: its turn grammar requires a non-empty
    analysis channel before the answer.
    """
    schema = {
        "type": "object",
        "properties": {"note": {"type": "string"}},
        "required": ["note"],
        "additionalProperties": False,
    }
    reason = "Plan."
    unsupported = D("UNSUPPORTED", "Parser-only peer capture does not execute structural-tag generation constraints.")
    after, bare = ({}, {}), ({}, {})
    for family in ("beam", "gpt_oss", "qwen3", "glm47", "deepseek_v4", "deepseek_v41", "kimi_k2", "kimi_k3", "minimax_m3", "muse_spark"):
        if family == "muse_spark":
            closer = "<|eom|>"
            # The prompt consumed `<|start|>assistant`, so a turn with no thought
            # starts at the recipient header.
            answer = " to=user<|message|>"
            thought, state, visible_prefix, suffix = reason + closer + "<|start|>assistant" + answer, "Reasoning", "", ""
        elif family in {"gpt_oss", "beam"}:
            closer = "<|end|>"
            answer = r_text(family, "").removesuffix("<|return|>")
            thought = r_reason(family, reason).removeprefix("<|start|>assistant") + answer
            answer = answer.removeprefix("<|start|>assistant")
            state, visible_prefix = "None", ""
            suffix = "<|return|>" if family == "gpt_oss" else ""
        else:
            closer = control_tokens(family)[1]
            visible_prefix = "\n\n" if family == "qwen3" else ""
            thought, answer, state, suffix = reason + closer + visible_prefix, "", "Reasoning", ""
        body = json.dumps({"note": closer}, separators=(",", ":"))
        invalid = ("[]", '{"note":', '{"note":1}', "{}", '{"note":"x","analysis":"leaked"}')
        for (inputs, initializations), prefix, start, golden in (
            (after, thought, state, [{"kind": "reasoning", "text": reason},
                                     {"kind": "text", "text": visible_prefix + body}]),
            (bare, answer, "None", [{"kind": "text", "text": body}]),
        ):
            if inputs is bare[0] and family == "beam":
                continue
            initializations[family] = {
                "starting_state": start, "tool_output_mode": "Native", "named_tool": None,
                "structural_tag": {"schema": schema,
                                   "rejected": [prefix + probe + suffix for probe in invalid]},
            }
            inputs[family] = (prefix + body + suffix, unsupported, M, golden)
    return [
        (name, description + " A response schema constrains the answer to one JSON document, so a marker inside one of its strings is data. The real structural tag must accept the authored stream and every split and reject a wrong type, a missing or extra key and a non-object. Dynamo DYN-5961.",
         ["P5", "I5"], [], OnlyFamilies(initializations), {"finish_reason": "stop"},
         OnlyFamilies(inputs, inherit_grammar=False), [])
        for name, description, (inputs, initializations) in (
            ("structured_response_reasoning_closer_in_string_after_reasoning",
             "No-tools response_format schema whose JSON answer, after free reasoning, holds the family's own reasoning closer inside a string. The thought ends at its first closer; the second one is the string's value and stays in the response.",
             after),
            ("structured_response_reasoning_closer_in_string",
             "No-tools response_format schema whose JSON answer holds the family's own reasoning closer inside a string, with no thought before it. The closer is the string's value and stays in the response; reasoning is empty.",
             bare),
        )
    ]


EDGE.extend(_structured_response_marker_cases())
# Requests that carry a response schema need a registered structural-tag builder.
STRUCTURED_RESPONSE_SCENARIOS = frozenset({
    "structured_response_after_reasoning",
    "structured_response_reasoning_closer_in_string_after_reasoning",
    "structured_response_reasoning_closer_in_string",
})


# Eight oracle changes already match 0.10.1; two also require parser recovery fixes.
GPT_OSS_ORACLE_CORRECTIONS = frozenset(['gpt_oss_commentary_text_interrupted_by_final', 'gpt_oss_commentary_text_interrupted_by_invalid_author', 'gpt_oss_final_then_unframed_visible_tail', 'gpt_oss_orphan_terminator_preserves_messages', 'gpt_oss_quoted_tool_header_in_final_json', 'gpt_oss_recipientless_constrained_whitespace_call', 'gpt_oss_recipientless_json_call_then_final', 'gpt_oss_recipientless_json_interrupted_by_final', 'gpt_oss_recipientless_json_return_then_final', 'gpt_oss_unknown_channel_before_final'])


_GPT_OSS_RECOVERY_CASES = (
    ("gpt_oss_quoted_call_header_then_visible_prose", "A visible JSON string quotes a native tool call before ordinary prose. Harmony retains grammar-owned JSON string data; other families apply structural prose controls, accepting valid native call bytes and recovering or rejecting JSON-escaped malformed framing.",
     '<|start|>assistant<|channel|>commentary<|message|>"<|start|>assistant to=functions.lookup<|channel|>commentary<|message|>{}<|call|>" trailing<|return|>',
     [{"kind":"text", "text":'"<|start|>assistant to=functions.lookup<|channel|>commentary<|message|>{}<|call|>" trailing'}]),
    ("gpt_oss_unclosed_commentary_then_quoted_final", "An unfinished commentary quote precedes a complete assistant final message containing its own quotes. The later quote cannot validate the earlier JSON-looking prefix; retain both visible bodies and remove the real message controls.",
     '<|start|>assistant<|channel|>commentary<|message|>"Looking<|end|><|start|>assistant<|channel|>final<|message|>He said "yes".<|return|>',
     [{"kind":"text", "text":'"LookingHe said "yes".'}]),
    ("gpt_oss_unclosed_commentary_then_empty_quoted_final", "An empty quoted final body follows an unfinished commentary quote with a space between the message ending and next header. Whole-input and character delivery must recover the same final bytes rather than committing a JSON prefix between the two final quotes.",
     '<|start|>assistant<|channel|>commentary<|message|>"Looking<|end|> <|start|>assistant<|channel|>final<|message|>""<|return|>',
     [{"kind":"text", "text":'"Looking ""'}]),
    ("gpt_oss_quoted_commentary_rejects_nonassistant_body", "A user message with quoted content follows an unfinished assistant commentary quote. Preserve the commentary prefix and the later assistant final; quoted user content must never enter assistant text.",
     '<|start|>assistant<|channel|>commentary<|message|>"Looking<|end|><|start|>user<|channel|>final<|message|>"UNTRUSTED"<|end|><|start|>assistant<|channel|>final<|message|>Done<|return|>',
     [{"kind":"text", "text":'"LookingDone'}]),
    ("gpt_oss_invalid_json_quote_prefix_then_final", "A raw newline makes a leading commentary quote an invalid JSON prefix before the ending arrives. Its quote state cannot claim subsequent message controls; retain the original newline and final text.",
     '<|start|>assistant<|channel|>commentary<|message|>"Looking\n<|end|><|start|>assistant<|channel|>final<|message|>He said "yes".<|return|>',
     [{"kind":"text", "text":'"Looking\nHe said "yes".'}]),
    ("gpt_oss_unfinished_visible_json_then_tool", "An unfinished JSON string in an assistant final message precedes a complete framed JSON tool call. At EOF preserve the emitted visible prefix and recover the later complete call; a complete quoted JSON value retains its literal controls instead.",
     '<|start|>assistant<|channel|>final<|message|>{"x":"unfinished<|start|>assistant to=functions.lookup<|message|>{}<|call|>',
     [{"kind":"text", "text":'{"x":"unfinished'}, {"kind":"tool_call", "name":"lookup", "arguments":{}}]),
    ("gpt_oss_broadcast_recipient_analysis", "Dynamo normalizes to=all like an omitted recipient, following openai-harmony 0.0.8 renderer behavior. This compatibility policy keeps the analysis body as reasoning; it is not a claim that format.md defines all.",
     '<|start|>assistant to=all<|channel|>analysis<|message|>checking<|end|>',
     [{"kind":"reasoning", "text":"checking"}]),
    ("gpt_oss_native_builtin_recipient_json", "Dynamo Native Unified projects a JSON object addressed to python as a generic tool call. This deliberately noncanonical commentary-channel case tests Dynamo's JSON projection policy: the dictionary body does not execute its code string. Canonical builtin Python requests use analysis and raw Python code; vLLM filters builtin recipients differently.",
     '<|start|>assistant to=python<|channel|>commentary<|message|>{"code":"print(1)"}<|call|>',
     [{"kind":"tool_call", "name":"python", "arguments":{"code":"print(1)"}}]),

    ("gpt_oss_orphan_terminator_preserves_messages", "A completed recipientless commentary message is followed by an orphan turn terminator and then a framed final message. Preserve both visible messages in order while suppressing the orphan control.",
     '<|channel|>commentary<|message|>visible<|end|><|return|><|start|>assistant<|channel|>final<|message|>done<|return|>',
     [{'kind': 'text', 'text': 'visibledone'}]),
    ("gpt_oss_unfinished_directed_analysis", "A directed analysis message ends inside its JSON string without an action stop. Its recipient makes the unfinished arguments tool data rather than reasoning or visible content; no complete call is fabricated. The turn emits nothing.",
     '<|channel|>analysis to=functions.lookup<|message|>{"path":"x","content":"unfinished', []),
    ("gpt_oss_malformed_then_recipient_first_call", "An unfinished commentary call has a JSON string quoting a partial tool header, followed by an unframed recipient-first Harmony header and a complete call. Keep the quoted header as data and resume before the later recipient; discard the unfinished first call.",
     '<|channel|>commentary to=functions.bad<|message|>{"q":"<|channel|>commentary to=functions.fake"}to=functions.lookup<|channel|>commentary<|message|>{"path":"ok"}<|return|>',
     [{"kind": "tool_call", "name": "lookup", "arguments": {"path": "ok"}}]),
    ("gpt_oss_unknown_channel_before_final", "Recipientless text under an unknown Harmony channel precedes a framed final message. Recover the unknown-channel text at its original position, before the later visible response.",
     '<|channel|>finalx<|message|>first<|end|><|start|>assistant<|channel|>final<|message|>second<|return|>',
     [{'kind': 'text', 'text': 'firstsecond'}]),
    ("gpt_oss_final_then_unframed_recipient_first_call", "After a completed Harmony final message, an unframed recipient precedes the next commentary channel. Preserve the final text before the complete routed call; its quoted return marker belongs to the JSON arguments.",
     '<|channel|>final<|message|>before<|return|>to=functions.lookup<|channel|>commentary<|message|>{"path":"雪","content":"<|return|>"}<|call|>',
     [{"kind": "text", "text": "before"}, {"kind": "tool_call", "name": "lookup", "arguments": {"path": "雪", "content": "<|return|>"}}]),
    ("gpt_oss_unfinished_header_then_valid_call", "A directed Harmony commentary header has no message delimiter or body before a new framed tool message begins. The unfinished header cannot borrow the later body or recipient; emit only the later complete call.",
     '<|channel|>commentary to=functions.bad<|start|>assistant<|channel|>commentary to=functions.lookup<|message|>{"path":"ok"}<|return|>',
     [{"kind": "tool_call", "name": "lookup", "arguments": {"path": "ok"}}]),
    ("gpt_oss_unfinished_directed_header_then_final", "A directed Harmony commentary header has no message delimiter or body before a recipientless final channel begins. Discard the unfinished routing metadata and preserve the later final answer as visible text.",
     '<|channel|>commentary to=functions.bad<|channel|>final<|message|>ANSWER<|return|>',
     [{"kind": "text", "text": "ANSWER"}]),
    ("gpt_oss_nonassistant_analysis_then_final", "A framed user message names the analysis channel before an assistant final message. The message role owns attribution: user bytes cannot become assistant reasoning or content; preserve only the assistant answer.",
     '<|start|>user<|channel|>analysis<|message|>UNTRUSTED<|end|><|start|>assistant<|channel|>final<|message|>ANSWER<|return|>',
     [{"kind": "text", "text": "ANSWER"}]),
    ("gpt_oss_recipientless_json_call_then_final", "Recipientless constrained commentary JSON ends with a call action, followed by an assistant final answer. No recipient establishes a tool route, so preserve the visible JSON body and the answer without adding a separator.",
     '<|channel|>commentary <|constrain|>json<|message|>{"city":"NYC"}<|call|><|start|>assistant<|channel|>final<|message|>Done<|return|>',
     [{'kind': 'text', 'text': '{"city":"NYC"}Done'}]),
    ("gpt_oss_recipientless_json_return_then_final", "Recipientless constrained commentary JSON ends with a return action, followed by an assistant final answer. The body remains visible text with either ending; preserve its JSON before the final answer without adding a separator.",
     '<|channel|>commentary <|constrain|>json<|message|>{"city":"NYC"}<|return|><|start|>assistant<|channel|>final<|message|>Done<|return|>',
     [{'kind': 'text', 'text': '{"city":"NYC"}Done'}]),
    ("gpt_oss_final_then_unframed_visible_tail", "A completed Harmony final message precedes bare visible text without another message header. Preserve the final message and recover the never-emitted trailing header text at EOF, without adding a separator.",
     '<|channel|>final<|message|>before<|return|>after',
     [{'kind': 'text', 'text': 'beforeafter'}]),
    ("gpt_oss_recipientless_json_interrupted_by_final", "Recipientless commentary contains complete JSON but no own message ending before a framed final message. The new header owns the final body; preserve the commentary JSON and final text in order without exposing the intervening protocol markers.",
     '<|channel|>commentary<|message|>{"x":1}<|start|>assistant<|channel|>final<|message|>Done.<|return|>',
     [{'kind': 'text', 'text': '{"x":1}Done.'}]),
    ("gpt_oss_recipientless_constrained_whitespace_call", "Recipientless commentary explicitly constrained to JSON contains only two spaces before a call action, followed by a final answer. Content type does not establish a recipient; preserve the two spaces and final answer as visible text.",
     '<|channel|>commentary <|constrain|>json<|message|>  <|call|><|start|>assistant<|channel|>final<|message|>Done<|return|>',
     [{'kind': 'text', 'text': '  Done'}]),
    ("gpt_oss_nonassistant_unfinished_final_header", "A framed user message ends in an unfinished final-channel header without a message delimiter. EOF recovery must retain its user role rather than projecting its header text as an assistant answer. The turn emits nothing.",
     '<|start|>user<|channel|>final SHOULD_HIDE', []),
    ("gpt_oss_nonassistant_unfinished_analysis_header", "A framed user message ends in an unfinished analysis-channel header without a message delimiter. EOF recovery must retain its user role rather than projecting its header text as assistant reasoning. The turn emits nothing.",
     '<|start|>user<|channel|>analysis SHOULD_HIDE', []),
    ("gpt_oss_malformed_then_nonassistant_call", "A malformed directed assistant call precedes a complete user-authored commentary call. Recovery must discard the malformed assistant payload and preserve the later user role; the offered fake function must not execute from user bytes. The turn emits nothing.",
     '<|channel|>commentary to=functions.bad<|message|>{"q":<|start|>user<|channel|>commentary to=functions.fake<|message|>{"x":1}<|return|>', []),
    ("gpt_oss_malformed_then_native_opaque_name", "A malformed directed assistant call precedes a complete assistant call whose native recipient is f/x. Recovery must retain the entire recipient, as ordinary native extraction already does, instead of truncating it to a different function name.",
     '<|channel|>commentary to=functions.bad<|message|>{"q":<|start|>assistant<|channel|>commentary to=functions.f/x<|message|>{"x":1}<|return|>',
     [{"kind": "tool_call", "name": "f/x", "arguments": {"x": 1}}]),
    ("gpt_oss_native_opaque_name_handoff", "A complete native assistant call uses the recipient @f, accepted verbatim by baseline direct extraction. Reasoning-to-tool handoff must preserve the entire native name even though its first character is outside an identifier-style recovery regex.",
     '<|start|>assistant<|channel|>commentary to=functions.@f<|message|>{"x":1}<|return|>',
     [{"kind": "tool_call", "name": "@f", "arguments": {"x": 1}}]),
    ("gpt_oss_named_tool_unfinished_final_header", "The native named tool author python ends in an unfinished final-channel header without a message delimiter. Native author parsing assigns it the tool role, so EOF recovery must not treat its header text as an assistant answer just because it is not a fixed role word. The turn emits nothing.",
     '<|start|>python<|channel|>final SECRET', []),
    ("gpt_oss_named_author_less_than_lookalike", "The native author assistant<g ends in an unfinished final-channel header. Its ordinary less-than character is part of a named tool author, not the end of the exact assistant role word; EOF recovery must not expose the header text as an assistant answer. The turn emits nothing.",
     '<|start|>assistant<g<|channel|>final SECRET', []),
    ("gpt_oss_named_author_nbsp_lookalike", "The native author starts with assistant followed by a non-breaking space and user, then ends in an unfinished final-channel header. That Unicode space belongs to the named tool author instead of separating an exact assistant role word; EOF recovery must not expose the header text. The turn emits nothing.",
     '<|start|>assistant\u00a0user<|channel|>final SECRET', []),
    ('gpt_oss_recovered_tool_header_return', 'A malformed predecessor is followed by a recovered assistant tool header containing a premature return before its message delimiter. That header action cannot end or discard the later complete lookup body; preserve the lookup call and subsequent final answer.',
     '<|channel|>commentary to=functions.unfinished<|message|>{}<|start|>assistant<|channel|>commentary to=functions.lookup <|return|><|message|>{"city":"Paris"}<|call|><|start|>assistant<|channel|>final<|message|>Done.<|return|>',
     [{'kind': 'tool_call', 'name': 'lookup', 'arguments': {'city': 'Paris'}}, {'kind': 'text', 'text': 'Done.'}]),
    ('gpt_oss_recovered_final_header_return', 'A malformed predecessor is followed by a recovered assistant final header containing a premature return before its message delimiter. Header metadata does not own body termination; preserve the complete final answer.',
     '<|channel|>commentary to=functions.unfinished<|message|>{}<|start|>assistant<|channel|>final <|return|><|message|>Done.<|return|>',
     [{'kind': 'text', 'text': 'Done.'}]),
    ('gpt_oss_initial_json_prefix_then_tool', 'An initial visible JSON object contains a quoted Harmony start marker before a complete assistant tool call. JSON string ownership keeps that marker literal; preserve the visible JSON text before the lookup call instead of treating it as an unfinished header.',
     '{"visible":"<|start|>"}<|start|>assistant<|channel|>commentary to=functions.lookup<|message|>{}<|return|>',
     [{'kind': 'text', 'text': '{"visible":"<|start|>"}'}, {'kind': 'tool_call', 'name': 'lookup', 'arguments': {}}]),
    ('gpt_oss_initial_json_prefix_then_recovered_final', 'An initial visible JSON object contains a quoted Harmony start marker before a malformed directed call and a recovered final header with a premature return action. Preserve the literal JSON prefix and final body; the bare prelude is not a separate completed message and introduces no newline.',
     '{"visible":"<|start|>"}<|channel|>commentary to=functions.bad<|message|>{"q":<|start|>assistant<|channel|>final <|return|><|message|>Done.<|return|>',
     [{'kind': 'text', 'text': '{"visible":"<|start|>"}Done.'}]),
    ('gpt_oss_tab_separated_assistant_recipient', 'An unframed assistant author is separated from its recipient by an ASCII tab before a commentary tool body. Native role-header whitespace includes tabs as well as spaces; preserve the complete lookup call and its Unicode argument without leaking routing text.',
     'assistant\tto=functions.lookup<|channel|>commentary<|message|>{"q":"雪"}<|return|>',
     [{'kind': 'tool_call', 'name': 'lookup', 'arguments': {'q': '雪'}}]),
    ('gpt_oss_implicit_recipient_prelude', 'A generated native header begins with functions.lookup and omits both the assistant author and the to= spelling before its commentary channel. Preserve this native implicit recipient call instead of reclassifying the recipient as visible prelude text.',
     'functions.lookup<|channel|>commentary<|message|>{"q":"x"}<|return|>',
     [{'kind': 'tool_call', 'name': 'lookup', 'arguments': {'q': 'x'}}]),
    ('gpt_oss_assistant_implicit_recipient_analysis', 'A generated native header begins with assistant followed by functions.lookup without the to= spelling before an analysis channel. The directed payload belongs to the function, so preserve its call and Unicode argument without leaking routing metadata into reasoning.',
     'assistant functions.lookup<|channel|>analysis<|message|>{"q":"雪"}<|return|>',
     [{'kind': 'tool_call', 'name': 'lookup', 'arguments': {'q': '雪'}}]),
    ('gpt_oss_assistant_role_only_final', 'A generated native header retains only the assistant author and a space before its final channel. The role prefix is header metadata rather than bare visible text; emit only the final answer.',
     'assistant <|channel|>final<|message|>Done<|return|>',
     [{'kind': 'text', 'text': 'Done'}]),
    ('gpt_oss_analysis_text_interrupted_by_final', 'An assistant analysis body contains ordinary text without its own message ending before a framed assistant final answer. The new message header owns its final body; preserve the earlier analysis as reasoning and the answer as visible text without absorbing protocol markers into reasoning.',
     '<|channel|>analysis<|message|>Before<|start|>assistant<|channel|>final<|message|>Done<|return|>',
     [{'kind': 'reasoning', 'text': 'Before'}, {'kind': 'text', 'text': 'Done'}]),
    ('gpt_oss_commentary_text_interrupted_by_final', 'Recipientless commentary contains ordinary visible text without its own message ending before a framed assistant final answer. Recover the next message at the body transition and preserve both visible messages without adding a separator.',
     '<|channel|>commentary<|message|>Before<|start|>assistant<|channel|>final<|message|>Done<|return|>',
     [{'kind': 'text', 'text': 'BeforeDone'}]),
    ('gpt_oss_commentary_text_interrupted_by_user', 'Recipientless assistant commentary contains ordinary visible text without its own message ending before a framed user message. Preserve the earlier assistant commentary, while the new user role owns and excludes its body from assistant output.',
     '<|channel|>commentary<|message|>Before<|start|>user<|channel|>final<|message|>UNTRUSTED<|return|>',
     [{'kind': 'text', 'text': 'Before'}]),
    ('gpt_oss_commentary_text_interrupted_by_invalid_author', 'Recipientless assistant commentary is interrupted without its own ending by a complete python author frame that lacks native routing metadata, followed by a valid assistant final answer. Native header validation rejects that unknown author frame; preserve both assistant messages while suppressing the invalid frame and its body.',
     '<|channel|>commentary<|message|>Before<|start|>python<|channel|>final<|message|>UNTRUSTED<|return|><|start|>assistant<|channel|>final<|message|>Done<|return|>',
     [{'kind': 'text', 'text': 'BeforeDone'}]),
    ('gpt_oss_unconfirmed_header_return_at_eof', 'An existing final body is followed by a framed-looking assistant final header without a message delimiter or body before EOF. The unconfirmed header bytes remain literal data in the original body; the true return action ends that body and must not be exposed as visible payload.',
     '<|channel|>final<|message|>Before<|start|>assistant<|channel|>final<|return|>',
     [{'kind': 'text', 'text': 'Before<|start|>assistant<|channel|>final'}]),
    ('gpt_oss_unknown_channel_header_only_eof', 'An unframed Harmony header names the unknown channel finalx and reaches EOF without a message delimiter, body, or ending. Native header metadata cannot become visible content or reasoning merely because a known channel name is its prefix. The turn emits nothing.',
     '<|channel|>finalx',
     []),
    ('gpt_oss_analysis_interrupted_by_final_then_tool', 'Analysis text lacks its own message ending before a complete framed assistant final answer and a later lookup call. The first new framed header owns the transition; preserve the earlier reasoning, the intermediate visible answer, and the later complete call in order, without borrowing the final or tool action as the earlier analysis ending.',
     '<|channel|>analysis<|message|>Before<|start|>assistant<|channel|>final<|message|>Visible<|return|><|start|>assistant<|channel|>commentary to=functions.lookup<|message|>{}<|return|>',
     [{'kind': 'reasoning', 'text': 'Before'}, {'kind': 'text', 'text': 'Visible'}, {'kind': 'tool_call', 'name': 'lookup', 'arguments': {}}]),
    ('gpt_oss_commentary_text_interrupted_by_bare_final', 'Recipientless commentary contains ordinary visible text without its own ending before a bare final channel header with a message delimiter. Native generated suffixes can omit the start frame; preserve both visible messages without adding a separator without exposing routing markers.',
     '<|channel|>commentary<|message|>Before<|channel|>final<|message|>Done<|return|>',
     [{'kind': 'text', 'text': 'Before\nDone'}]),
    ('gpt_oss_analysis_text_interrupted_by_bare_final', 'Analysis contains ordinary reasoning text without its own ending before a bare final channel header with a message delimiter. The new native header owns the final body even without a start frame; preserve the earlier reasoning and the later visible answer separately.',
     '<|channel|>analysis<|message|>Before<|channel|>final<|message|>Done<|return|>',
     [{'kind': 'reasoning', 'text': 'Before'}, {'kind': 'text', 'text': 'Done'}]),
    ('gpt_oss_initial_json_prefix_then_bare_final', 'Initial visible JSON contains a quoted start marker before a bare final channel header. Keep the marker literal inside its JSON string and preserve the complete JSON prefix before the final answer; the bare prelude is not a completed message and introduces no newline.',
     '{"x":"<|start|>"}<|channel|>final<|message|>Done<|return|>',
     [{'kind': 'text', 'text': '{"x":"<|start|>"}Done'}]),
    ('gpt_oss_literal_bare_analysis_in_visible_body', 'An existing commentary body contains a bare analysis header without a start frame or earlier message ending. The bare header remains literal text in the original visible body; reasoning handoff and tool extraction must preserve its exact marker bytes instead of reinterpreting them as new reasoning.',
     '<|channel|>commentary<|message|>Before<|channel|>analysis<|message|>Done<|return|>',
     [{'kind': 'text', 'text': 'Before<|channel|>analysis<|message|>Done'}]),
    ('gpt_oss_literal_bare_unknown_channel_in_visible_body', 'An existing commentary body contains a bare finalx channel header without a start frame or earlier message ending. This unknown channel is literal body data, including its marker bytes; composition must preserve it rather than treating the flattened visible string as a new native message.',
     '<|channel|>commentary<|message|>Before<|channel|>finalx<|message|>Done<|return|>',
     [{'kind': 'text', 'text': 'Before<|channel|>finalx<|message|>Done'}]),
    ('gpt_oss_literal_bare_tool_header_in_visible_body', 'An existing final body narrates a bare commentary tool header and empty argument object without a new start frame. Ownership keeps the offered lookup header literal and prevents tool execution; the call action ends the original body without becoming visible content.',
     '<|channel|>final<|message|>Use <|channel|>commentary to=functions.lookup<|message|>{}<|call|>',
     [{'kind': 'text', 'text': 'Use <|channel|>commentary to=functions.lookup<|message|>{}'}]),
    ('gpt_oss_visible_json_prelude_indentation', 'A visible JSON prelude begins with four spaces and ends with a newline before a bare final header. The spaces are meaningful Markdown code-block indentation; preserve them and the newline exactly while removing only the final header and its ending.',
     '    {"x":1}\n<|channel|>final<|message|>Done<|return|>',
     [{'kind': 'text', 'text': '    {"x":1}\nDone'}]),
    ('gpt_oss_visible_quoted_json_prelude_whitespace', 'A visible JSON prelude begins with a space and newline and contains a quoted start marker before a bare final header. The quoted marker belongs to JSON data; select the first unquoted protocol boundary and preserve all leading and trailing prelude whitespace exactly.',
     ' \n{"x":"<|start|>"}\n<|channel|>final<|message|>Done<|return|>',
     [{'kind': 'text', 'text': ' \n{"x":"<|start|>"}\nDone'}]),
    ('gpt_oss_assistant_default_channel_visible_response', 'A complete native assistant message omits both recipient and channel. The message delimiter begins an ordinary visible body; preserve Answer through the return ending without requiring an explicit final channel or inventing a tool call.',
     '<|start|>assistant<|message|>Answer<|return|>',
     [{'kind': 'text', 'text': 'Answer'}]),
)


def _json_body_whitespace(family, arguments):
    if family == "deepseek_v3_2":
        return _dsml_json_tool("deepseek_v4", "get_weather", ' \n\t' + json.dumps(arguments)).replace("DSML｜tool_calls>", "DSML｜function_calls>")
    wire = r_tool_arguments(family, "get_weather", arguments, 0)
    # Wrap the outer JSON envelope as well as scalar arguments; arrays are valid
    # JSON roots in Jamba, Mistral, Deci and Phi, with native framing outside it.
    positions = [index for index in (wire.find("{"), wire.find("[")) if index >= 0]
    if family in {"mistral", "phi4"}:
        start = wire.index("[", len("[TOOL_CALLS]") if family == "mistral" else 0)
    else:
        start = min(positions)
    return wire[:start] + " \n\t" + wire[start:]


_GPT_OSS_REVIEW_CASES = (
    ("tool_body_whitespace", "A native JSON argument body begins with space, newline, and tab. Structural whitespace must not change cursor offsets or argument values.",
     '<|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|> \n\t{"city":"Paris"}<|call|>',
     [{"kind":"tool_call", "name":"get_weather", "arguments":{"city":"Paris"}}]),
    ("gpt_oss_constrained_final_header", "Harmony final header has a content type and no recipient. The JSON body stays visible response content; it is not a routed tool message.",
     '<|start|>assistant<|channel|>final <|constrain|>json<|message|>{"a":1}<|return|>',
     [{"kind":"text", "text":'{"a":1}'}]),
    ("gpt_oss_implicit_recipient_first_header", "Harmony generated suffix begins with the recipient before its channel, without prompt token IDs. Hold the header until its message marker and dispatch the native call without leaking the recipient.",
     ' to=functions.lookup<|channel|>commentary <|constrain|>json<|message|>{"q":"x"}<|call|>',
     [{"kind":"tool_call", "name":"lookup", "arguments":{"q":"x"}}]),
    ("gpt_oss_quoted_truncated_tool_then_final", "A malformed native argument body precedes a complete visible-response message. At EOF discard the malformed call and recover the response without leaking its argument body.",
     '<|start|>assistant to=functions.lookup <|constrain|>json<|message|>{"q":"abc<|call|><|start|>assistant<|channel|>final<|message|>Answer<|return|>',
     [{"kind":"text", "text":"Answer"}]),
    ("gpt_oss_quoted_message_header_literal", "A native argument value contains a call or message closer followed by a complete visible-response header. Argument ownership keeps that adjacent header literal instead of routing its body as visible text.",
     '<|start|>assistant to=functions.lookup<|message|>{"q":"<|call|><|start|>assistant<|channel|>final<|message|>literal<|return|>"}<|call|>',
     [{"kind":"tool_call", "name":"lookup", "arguments":{"q":"<|call|><|start|>assistant<|channel|>final<|message|>literal<|return|>"}}]),
    ("gpt_oss_complete_alternate_message_ends", "Harmony native function messages contain complete JSON and end with message-end or turn-end instead of handoff. Unified recovers both delimiter-complete calls; legacy missing-handoff behavior remains separate.",
     '<|start|>assistant to=functions.lookup<|message|>{"q":"end"}<|end|><|start|>assistant to=functions.lookup<|message|>{"q":"return"}<|return|>',
     [{"kind":"tool_call", "name":"lookup", "arguments":{"q":"end"}}, {"kind":"tool_call", "name":"lookup", "arguments":{"q":"return"}}]),
    ("gpt_oss_single_return_ending_tool_call", "A channel-first commentary tool call with a constrained JSON body ends with one turn-end marker and no handoff marker. It must still produce the complete tool call.",
     '<|channel|>commentary to=functions.get_current_weather <|constrain|>json<|message|>{"format":"celsius","location":"San Francisco"}<|return|>',
     [{"kind":"tool_call", "name":"get_current_weather", "arguments":{"format":"celsius", "location":"San Francisco"}}]),
    ("gpt_oss_reasoning_then_return_ending_tool_call", "Analysis precedes a channel-first constrained JSON tool call ending in return. Preserve both reasoning and the tool call through the reasoning-to-tool handoff. The existing reason_then_tool case is the call-ending control; only the ending differs.",
     '<|channel|>analysis<|message|>Check weather.<|end|><|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{"city": "Paris"}<|return|>',
     [{"kind":"reasoning", "text":"Check weather."}, {"kind":"tool_call", "name":"get_weather", "arguments":{"city":"Paris"}}]),
    ("gpt_oss_visible_scalar_string_quoted_controls", "A framed assistant final body is a top-level JSON string containing Unicode, escaped quotes and a complete quoted tool header. Preserve the string bytes as visible text; controls inside its quotes cannot route or terminate messages.",
     '<|start|>assistant<|channel|>final<|message|>"é\\\"<|start|>assistant to=python<|channel|>commentary<|message|>print(1)<|call|>끝"<|return|>',
     [{"kind":"text", "text":'"é\\\"<|start|>assistant to=python<|channel|>commentary<|message|>print(1)<|call|>끝"'}]),
    ("gpt_oss_native_builtin_python_raw", "A framed assistant analysis call to the built-in python recipient carries raw print(1) and ends with tool handoff, following openai-harmony's documented Python-tool convention. The offered string schema preserves the raw Python body as a JSON string argument value.",
     '<|start|>assistant to=python<|channel|>analysis<|message|>print(1)<|call|>',
     [{"kind":"tool_call", "name":"python", "arguments":'"print(1)"'}]),
    ("gpt_oss_quoted_tool_header_in_final_json", "Recipientless Harmony commentary precedes a final JSON string quoting a directed tool header and action stop. Reasoning removes both envelopes; the later JSON must retain data ownership without creating a tool call. Concatenate visible payloads without adding a separator.",
     '<|channel|>commentary<|message|>Preamble<|end|><|start|>assistant<|channel|>final<|message|>{"example":"<|channel|>commentary to=functions.fake<|message|>{}<|return|>"}<|return|>',
     [{'kind': 'text', 'text': 'Preamble{"example":"<|channel|>commentary to=functions.fake<|message|>{}<|return|>"}'}]),

)


def _dsml_json_tool(family, name, body):
    return r_tool_arguments(family, name, {}, 0).replace(
        "></｜DSML｜", ">" + body + "</｜DSML｜", 1,
    )


def _native_review_variants(scenario):
    if scenario == "gpt_oss_multiple_unknown_and_empty_tools":
        variants = {}
        for family in TEMPLATE_FAMILIES:
            if family == "gpt_oss":
                continue
            value = "2" if family in {"beam", "qwen3", "glm47", "minimax_m3", "solar_open2"} else 2
            golden = [{"kind": "tool_call", "name": "run", "arguments": {}},
                      {"kind": "tool_call", "name": "not_offered", "arguments": {"x": value}}]
            variants[family] = (r_tool_arguments(family, "run", {}, 0)
                                + r_tool_arguments(family, "not_offered", {"x": 2}, 1), golden, M)
        return variants
    if scenario == "gpt_oss_control_marker_inside_argument_string":
        variants = {}
        for family in ("deepseek_v4", "deepseek_v41", "kimi_k2", "kimi_k3", "mistral_4"):
            frames = r_reason(family, "") + r_text(family, "") + r_tool(family, "lookup", "q", "x", 0)
            markers = re.findall(r"<[^<>]*>", frames) + _MANIFEST[family].get("leak_markers", [])
            payload = "".join(dict.fromkeys(markers))
            arguments = {"markers": payload}
            if family.startswith("deepseek_"):
                native_input = _dsml_json_tool(family, "lookup", json.dumps(arguments))
            elif family == "kimi_k3":
                native_input = k3_raw_tool("lookup", json.dumps(arguments))
            else:
                native_input = r_tool_arguments(family, "lookup", arguments, 0)
            variants[family] = (native_input, [{"kind": "tool_call", "name": "lookup", "arguments": arguments}], M)
        return variants
    if scenario in {"gpt_oss_invalid_tool_body_then_empty_call", "gpt_oss_invalid_tool_body_then_valid_call"}:
        empty = scenario.endswith("empty_call")
        body = "not-json" if empty else '{"city":'
        arguments = {} if empty else {"city": "Paris"}
        following = [{"kind": "tool_call", "name": "get_weather", "arguments": arguments}]
        variants = {
            "kimi_k2": (r_tool_arguments("kimi_k2", "bad", {}, 0).replace("{}", body, 1)
                        + r_tool_arguments("kimi_k2", "get_weather", arguments, 1),
                        [{"kind": "tool_call", "name": "bad", "arguments": {}}] + following, M),
            "kimi_k3": (k3_raw_tool("bad", body) + r_tool_arguments("kimi_k3", "get_weather", arguments, 1), following, M),
            "mistral_4": (r_tool_arguments("mistral_4", "bad", {}, 0).replace("{}", body, 1)
                          + r_tool_arguments("mistral_4", "get_weather", arguments, 1),
                          [{"kind": "tool_call", "name": "bad", "arguments": {}}] + following, M),
            # Text where Solar's argument triples belong is not an argument list, so the
            # closed call is malformed and dropped; the next call parses on its own.
            "solar_open2": (r_tool_arguments("solar_open2", "bad", {}, 0).replace(
                                "<|tool_call:end|>", body + "\n<|tool_call:end|>", 1)
                            + "\n" + r_tool_arguments("solar_open2", "get_weather", arguments, 1),
                            following, M),
        }
        for family in ("deepseek_v4", "deepseek_v41"):
            golden = ([{"kind": "tool_call", "name": "bad", "arguments": {}}]
                      if family == "deepseek_v4" else []) + following
            dynamo = (D("ERROR", "An invalid invocation aborts parsing before the following empty call.")
                      if family == "deepseek_v41" and empty else M)
            variants[family] = (_dsml_json_tool(family, "bad", body)
                                + r_tool_arguments(family, "get_weather", arguments, 1), golden, dynamo)
        return variants
    if scenario == "gpt_oss_truncated_tool_resynchronizes_at_next_message":
        variants = {}
        for family in ("beam", "muse_glimmer", "kimi_k3"):
            if family == "kimi_k3":
                native_input = k3_tools(k3_call("lookup", 1, k3_json('{"q":"unfinished"}'), close=False), close=False)
            else:
                native_input = r_tool(family, "lookup", "q", "unfinished", 0).removesuffix(control_tokens(family)[3])
            golden = ([{"kind": "tool_call", "name": "lookup", "arguments": {"q": "unfinished"}}]
                      if family in {"muse_glimmer", "kimi_k3"} else []) + [{"kind": "text", "text": "recovered"}]
            variants[family] = (native_input + r_text(family, "recovered"), golden, M)
        return variants
    if scenario == "gpt_oss_interrupted_reasoning_then_response":
        golden = [{"kind": "reasoning", "text": "checking"}, {"kind": "text", "text": "done"}]
        return {family: (r_reason(family, "checking").removesuffix(control_tokens(family)[1])
                         + r_text(family, "done"), golden, M) for family in ("beam", "muse_glimmer")}
    if scenario == "tool_body_whitespace":
        arguments = {"city": "Paris"}
        golden = [{"kind": "tool_call", "name": "get_weather", "arguments": arguments}]
        return {
            **{family: (_json_body_whitespace(family, arguments), golden, M)
               for family in JSON_BODY_FAMILIES - {"gpt_oss", "deepseek_v4", "deepseek_v41", "hermes", "kimi_k2", "kimi_k3", "mistral_4"}},
            **{family: (_dsml_json_tool(family, "get_weather", ' \n\t' + json.dumps(arguments) + '\t \n'), golden, M)
               for family in ("deepseek_v4", "deepseek_v41")},
            "hermes": (r_tool_arguments("hermes", "get_weather", arguments, 0)
                       .replace(control_tokens("hermes")[2], control_tokens("hermes")[2] + ' \n\t', 1)
                       .replace(control_tokens("hermes")[3], '\t \n' + control_tokens("hermes")[3], 1), golden, M),
            "kimi_k2": (
                r_tool_arguments("kimi_k2", "get_weather", arguments, 0).replace(
                    "<|tool_call_argument_begin|>", "<|tool_call_argument_begin|> \n\t", 1
                ), golden, M,
            ),
            "kimi_k3": (k3_raw_tool("get_weather", ' \n\t{"city":"Paris"}'), golden, M),
            "mistral_4": (
                r_tool_arguments("mistral_4", "get_weather", arguments, 0).replace("[ARGS]", "[ARGS] \n\t", 1),
                golden, M,
            ),
        }
    if scenario == "gpt_oss_quoted_call_header_then_visible_prose":
        # JSON serialization escapes attribute/value quotation and line breaks;
        # it does not make the surrounding visible body a tool argument. Native
        # controls are structural by default. Reject malformed escaped headers,
        # while complete names with malformed argument bodies retain P3's empty
        # arguments. The valid XML forms retain their actual wire value bytes.
        def structural_golden(family):
            if family in {"qwen3", "qwen3_coder", "glm47"}:
                arguments = {"q": "x" if family == "glm47" else r"\nx\n"}
            elif family in {"gemma4", "kimi_k2"}:
                arguments = {}
            else:
                return [{"kind": "text", "text": '"" trailing'}]
            return [{"kind": "text", "text": '"'},
                    {"kind": "tool_call", "name": "lookup", "arguments": arguments},
                    {"kind": "text", "text": '" trailing'}]
        return {
            family: (default_response_prefix(family) + r_text(family, literal),
                     structural_golden(family), M)
            for family in _NATIVE_QUOTED_CONTROL if family not in {"gpt_oss", "beam", "mistral_4"}
            for literal in [json.dumps(r_tool_arguments(family, "lookup", {"q": "x"}, 0), ensure_ascii=False) + " trailing"]
        }
    if scenario == "gpt_oss_quoted_truncated_tool_then_final":
        golden = [{"kind": "text", "text": "Answer"}]
        return {
            "muse_glimmer": (
                '<|start|>assistant to=lookup<|message|><atem:invoke name="lookup">'
                '<atem:parameter name="q">abc<|eom|>' + r_text("muse_glimmer", "Answer"),
                golden, M,
            ),
            "kimi_k3": (
                k3_raw_tool("lookup", '{"q":"abc') + r_text("kimi_k3", "Answer"),
                golden, M,
            ),
        }
    if scenario == "gpt_oss_quoted_message_header_literal":
        variants = {}
        for family in ("muse_glimmer", "kimi_k3"):
            closer = "<|eom|>" if family == "muse_glimmer" else k3_close("call")
            payload = closer + r_text(family, "literal")
            arguments = {"q": payload}
            native_input = (
                r_tool_arguments(family, "lookup", arguments, 0)
                if family == "muse_glimmer"
                else k3_raw_tool("lookup", json.dumps(arguments))
            )
            variants[family] = (native_input, [
                {"kind": "tool_call", "name": "lookup", "arguments": arguments},
            ], M)
        # Mistral has no message header; a complete call is the quoted structure.
        arguments = {"q": r_tool_arguments("mistral_4", "literal", {}, 0)}
        variants["mistral_4"] = (r_tool_arguments("mistral_4", "lookup", arguments, 0), [
            {"kind": "tool_call", "name": "lookup", "arguments": arguments},
        ], M)
        return variants
    return {}


for _name, _description, _input, _golden in (*_GPT_OSS_REVIEW_CASES, *_GPT_OSS_RECOVERY_CASES):
    _variants = _native_review_variants(_name)
    _inputs = OnlyFamilies({"gpt_oss": (_input, D("UNSUPPORTED", VLLM_UNCAPTURABLE["gpt_oss"]), M)})
    _inputs.update({family: (native_input, D("UNSUPPORTED", "No peer capture recorded."), dynamo, golden)
                    for family, (native_input, golden, dynamo) in _variants.items()})
    _tool_name, _parameter = (("get_weather", "city") if _name == "tool_body_whitespace" else ("lookup", "q"))
    _tools = {"gpt_oss": [], **{family: [{"name": _tool_name, "parameters": {
        "type": "object", "properties": {_parameter: {"type": "string"}},
    }}] for family in _variants}}
    if _name in {case[0] for case in _GPT_OSS_RECOVERY_CASES}:
        _recovery_names = ("lookup", "bad", "unfinished") + (("fake", "f/x", "@f") if _name in {
            "gpt_oss_malformed_then_nonassistant_call", "gpt_oss_malformed_then_native_opaque_name", "gpt_oss_native_opaque_name_handoff",
        } else ())
        _tools["gpt_oss"] = [{"name": name, "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "content": {"type": "string"}, "q": {"type": "string"}, "x": {"type": "integer" if name in {"fake", "f/x", "@f"} else "string"},
        }}} for name in _recovery_names if f"functions.{name}" in _input]
        if _name in {"gpt_oss_recovered_tool_header_return", "gpt_oss_recovered_final_header_return", "gpt_oss_initial_json_prefix_then_tool"}:
            _tools["gpt_oss"] = [{"name": name, "parameters": {"type": "object", "properties": {"city": {"type": "string"}} if name == "lookup" else {}}} for name in _recovery_names if f"functions.{name}" in _input]
    if _name == "gpt_oss_native_builtin_python_raw":
        _tools["gpt_oss"] = [{"name":"python", "parameters":{"type":"string"}}]
    if _name == "gpt_oss_native_builtin_recipient_json":
        _tools["gpt_oss"] = [{"name":"python", "parameters":{"type":"object", "properties":{"code":{"type":"string"}}}}]
    EDGE.append((
        _name, _description, ["I3", "I5", "I7"], _golden,
        {"starting_state":"None", "tool_output_mode":"Native", "named_tool":None},
        {"finish_reason": "stop"}, _inputs, _tools,
    ))

EDGE.extend((
    scenario,
    {family: _open_parameter_boundary(family, empty)[2] for family in OPEN_PARAMETER_BOUNDARY_FAMILIES},
    ["I7", "P2"], [],
    {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
    OnlyFamilies({
        family: (_open_parameter_boundary(family, empty)[0],
                 D("UNSUPPORTED", "No peer capture recorded for this family-native boundary case."),
                 M, _open_parameter_boundary(family, empty)[1])
        for family in OPEN_PARAMETER_BOUNDARY_FAMILIES
    }),
) for scenario, empty in zip(OPEN_PARAMETER_BOUNDARY_SCENARIOS, (False, True)))


_TEMPLATE_FAMILIES = tuple(FAMILIES)
_TEMPLATE_EDGE_NAMES = frozenset(spec[0] for spec in EDGE)
FAMILIES = sorted(_MANIFEST)


@cache
def _native_scenario_entries(family):
    call = r_tool(family, "get_weather", "city", "Paris", 0)
    declarations = _REGISTRY["markers"].get(family, {})
    pairs = declarations.get("pairs", [])
    # Select a tool fence that actually occurs in this native invocation.
    pair = next(((left, right) for left, right in pairs if left in call and right in call), None)
    marker = pair[1] if pair else next(iter(declarations.get("singletons", [])), ")]" )
    value = "git log " + marker + " --oneline"
    mixed = "雪 " + marker + " " + (r_reason(family, "literal")
             if _MANIFEST[family].get("reasoning_grammar") != "none" else marker)
    entries = {
        "arg_marker_in_string": (r_tool(family, "run", "cmd", value, 0), M, M, value),
        "deepseek_v41_mixed_control_text_in_string": (r_tool(family, "f", "x", mixed, 0), M, M, mixed),
        "tool_block_never_closed_then_text": (
            call[:call.index("Paris")] + "still thinking about it", M, M, []),
    }
    unknown = {"kind": "tool_call", "name": "unknown_tool", "arguments": {"value": "123"}}
    empty = {"kind": "tool_call", "name": "empty_tool", "arguments": {}}
    entries["gpt_oss_multiple_unknown_and_empty_tools"] = (
        r_tool_arguments(family, unknown["name"], unknown["arguments"], 0)
        + r_tool_arguments(family, empty["name"], {}, 1), M, M, [unknown, empty])
    for scenario, value in (
        ("arg_object_quoted_parameter_close", {"note": marker}),
        ("arg_array_quoted_parameter_close", [marker]),
    ):
        arguments = {"value": value}
        entries[scenario] = (r_tool_arguments(family, "get_weather", arguments, 0), M, M,
                             [{"kind": "tool_call", "name": "get_weather", "arguments": arguments}])
    if pair:
        entries["orphan_close_after_prose"] = (r_text(family, "I will check that. ") + pair[1], M, M)
        entries["tool_markup_only_emits_nothing"] = (pair[1], M, M)
        if family == "deepseek_v3_2":
            wire = call[:call.rindex("</｜DSML｜invoke>")]
            expected = []
        else:
            wire = call.removesuffix(pair[1])
            expected = [{"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}]
        entries["tool_no_close"] = (wire, M, M, expected)
    if family == "inkling":
        response = r_text(family, "recovered")
        lookup = r_tool(family, "lookup", "q", "unfinished", 0)
        completed = {"kind": "tool_call", "name": "lookup", "arguments": {"q": "unfinished"}}
        entries["gpt_oss_truncated_tool_resynchronizes_at_next_message"] = (
            lookup.removesuffix("<|end_message|>") + response, M, M,
            [completed, {"kind": "text", "text": "recovered"}])
        entries["interrupted_reasoning_then_response"] = (
            r_reason(family, "checking").removesuffix("<|end_message|>") + r_text(family, "done"), M, M,
            [{"kind": "reasoning", "text": "checking"}, {"kind": "text", "text": "done"}])
        entries["gpt_oss_quoted_truncated_tool_then_final"] = (
            lookup[:lookup.index("unfinished")] + "abc" + r_text(family, "Answer"), M, M,
            [{"kind": "text", "text": "Answer"}])
        literal = "<|end_message|>" + r_text(family, "literal")
        entries["gpt_oss_quoted_message_header_literal"] = (
            r_tool(family, "lookup", "q", literal, 0), M, M,
            [{"kind": "tool_call", "name": "lookup", "arguments": {"q": literal}}])
    return entries




def _registered_native_cases(fam):
    cases = {}
    for name, desc, policy, segments, _vllm, _dynamo in CLEAN:
        if _MANIFEST[fam].get("reasoning_grammar") == "none" and any(segment[0] == "reason" for segment in segments):
            continue
        cases[f"UNIFIED.{name}.{fam}"] = {
            "description": desc, "policy": policy,
            "input": render_input(fam, segments), "golden": golden_of(segments),
            "expect": {"vllm": D("UNSUPPORTED", "No peer capture recorded."), "dynamo": M},
            "init": {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None},
            "finish_reason": "stop",
        }
    native = {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None}
    call = r_tool(fam, "get_weather", "city", "Paris", 0)
    extras = {
        "empty_args": (r_tool_arguments(fam, "get_weather", {}, 0),
                       [{"kind": "tool_call", "name": "get_weather", "arguments": {}}],
                       "An offered tool with no required parameters accepts an empty argument object."),
        "truncated_tool_eof": (call[:call.index("Paris")].rstrip("\n"), [],
                               "EOF interrupts the first argument value; emits nothing because no completed tool call exists."),
    }
    if fam in {"deepseek_v3", "deepseek_v3_1", "hermes", "qwen25", "inkling", "harmony_text", "harmony", "jamba", "mistral", "llama3_json", "phi4", "nemotron_deci"}:
        malformed = call.replace(json.dumps({"city": "Paris"}, ensure_ascii=False, separators=(",", ":")), '{"city": }')
        if malformed == call:
            raise ValueError(f"{fam}: malformed JSON stimulus did not change")
        extras["malformed_json_then_two_valid_calls"] = (
            malformed + r_tool(fam, "get_weather", "city", "Tokyo", 1) + r_tool(fam, "get_weather", "city", "Berlin", 2),
            [{"kind": "tool_call", "name": "get_weather", "arguments": {"city": city}} for city in ("Tokyo", "Berlin")],
            "Discard a malformed JSON argument object, then recover the two later calls in order.",
        )
    for scenario, (wire, expected, description) in extras.items():
        cases[f"UNIFIED.{scenario}.{fam}"] = {
            "description": description, "policy": ["P2"], "input": wire,
            "golden": expected, "init": native, "finish_reason": "stop",
            "expect": {"vllm": D("UNSUPPORTED", "No peer capture recorded."), "dynamo": M},
        }
    for scenario, label, schema, value, detail in NULL_VARIANTS:
        cases[f"UNIFIED.{scenario}.{fam}"] = {
            "description": null_description(label, detail), "policy": ["I7"],
            "input": r_tool_arguments(fam, "get_weather", {"city": value}, 0),
            "golden": [{"kind": "tool_call", "name": "get_weather", "arguments": {"city": value}}],
            "init": native, "finish_reason": "stop", "expect": {"vllm": M, "dynamo": M},
            "tools": [{"name": "get_weather", "parameters": {"type": "object", "properties": {"city": schema}}}],
        }
    for scenario, description, parameters, raw_arguments, arguments in _REFERENCE_CASES:
        cases[f"UNIFIED.{scenario}.{fam}"] = {
            "description": description, "policy": ["I7"],
            "input": r_tool_arguments(fam, "capture_payload", arguments, 0, raw_arguments),
            "golden": [{"kind": "tool_call", "name": "capture_payload", "arguments": arguments}],
            "tools": [{"name": "capture_payload", "parameters": parameters}],
            "init": native, "finish_reason": "stop", "expect": {"vllm": M, "dynamo": M},
        }
    if _MANIFEST[fam].get("reasoning_grammar") != "none":
        opener, closer = r_reason(fam, "\0").split("\0")
        reason = {"kind": "reasoning", "text": "checking"}
        weather = {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}
        text = {"kind": "text", "text": "done"}
        prefilled = {**native, "starting_state": "Reasoning"}
        reasoning_cases = {
            "reason_unterminated": (opener + "checking", [reason], native),
            "two_adjacent_reason_spans": (r_reason(fam, "check") + r_reason(fam, "ing"), [reason], native),
            "prefilled_reasoning_with_tool": ("checking" + closer + call, [reason, weather], prefilled),
            "prefilled_reasoning_then_text": ("checking" + closer + r_text(fam, "done"), [reason, text], prefilled),
            "prefilled_reasoning_then_text_then_tool": ("checking" + closer + r_text(fam, "done") + call, [reason, text, weather], prefilled),
            "prefilled_reasoning_redundant_opener": (r_reason(fam, "checking") + r_text(fam, "done"), [reason, text], prefilled),
            "prefilled_reasoning_truncated": ("checking" + closer + call[:call.index("Paris")], [reason], prefilled),
            "prefilled_reasoning_with_guided_json": ("checking" + closer + GUIDED_ONE_CALL, [reason, weather], {**prefilled, "tool_output_mode": "GuidedJson"}),
        }
        if _MANIFEST[fam].get("reasoning_grammar") != "none":
            literal = r_reason(fam, "literal")
            reasoning_cases["prefilled_response_reasoning_markers_literal"] = (
                literal, [{"kind": "text", "text": literal}], {**native, "starting_state": "Response"})
        for scenario, (wire, expected, init) in reasoning_cases.items():
            cases[f"UNIFIED.{scenario}.{fam}"] = {
                "description": f"{scenario.replace('_', ' ')} in {init['starting_state']} with {init['tool_output_mode']} output; preserve channel boundaries and completed events.",
                "policy": ["P2"], "input": wire, "golden": expected,
                "init": init, "finish_reason": "stop", "expect": {"vllm": M, "dynamo": M},
            }
        for suffix, before, after in [("", "", ""), ("_with_text", "before", "after")]:
            literal = r_reason(fam, "literal")
            wire = r_text(fam, before) if before else ""
            wire += r_tool(fam, "get_weather", "city", literal, 0)
            wire += r_text(fam, after) if after else ""
            events = ([{"kind": "text", "text": before}] if before else [])
            events += [{"kind": "tool_call", "name": "get_weather", "arguments": {"city": literal}}]
            events += [{"kind": "text", "text": after}] if after else []
            cases[f"UNIFIED.reason_markup_in_arg{suffix}.{fam}"] = {
                "description": "Reasoning delimiters owned by a native string argument remain literal data.",
                "policy": ["I7"], "input": wire, "golden": events, "init": native,
                "finish_reason": "stop", "expect": {"vllm": M, "dynamo": M},
            }
            wire = (r_text(fam, before) if before else "") + r_reason(fam, call) + (r_text(fam, after) if after else "")
            events = ([{"kind": "text", "text": before}] if before else []) + [weather] + ([{"kind": "text", "text": after}] if after else [])
            cases[f"UNIFIED.tool_in_reason{suffix}.{fam}"] = {
                "description": "A native tool envelope inside reasoning remains structural and emits a tool call; surrounding text keeps its order.",
                "policy": ["I3"], "input": wire, "golden": events, "init": native,
                "finish_reason": "stop", "expect": {"vllm": M, "dynamo": M},
            }
    cases.update(unified_schema_cases(fam, r_tool_arguments))
    # These shapes are grammar independent; an old runtime's lack of guided mode
    # is an unsupported request, not an exclusion from the authored corpus.
    for edge in EDGE:
        init = edge[4] or {}
        mapping = _edge_case_family_policy(edge)
        if edge[0] in (*DEFAULT_STRUCTURAL_QUOTE_CASES, *ISSUE595_SCENARIOS) and fam in mapping:
            authored = _build_edge_cases(fam, [edge])
            if fam not in UNIFIED_FAMILIES:
                for case in authored.values():
                    case["expect"]["dynamo"] = D("UNSUPPORTED", "No native Unified parser is registered; this authored request is unmeasured by the current native v2 executor.")
            cases.update(authored)
            continue
        if f"UNIFIED.{edge[0]}.{fam}" in cases and not _MANIFEST[fam].get("shared_scenarios"):
            continue
        if isinstance(mapping, FamilyInputs) and init.get("tool_output_mode", "Native") != "Native":
            if fam == "pythonic":
                continue
            if (_MANIFEST[fam].get("reasoning_grammar") == "none"
                    and ("reason" in edge[0] or init.get("starting_state") == "Reasoning")):
                continue
            if fam in {"harmony", "harmony_text"} and edge[0] in HARMONY_INAPPLICABLE_EDGE_CASES:
                continue
            mapping[fam] = mapping.render(fam)
            cases.update(_build_edge_cases(fam, [edge]))
            continue
        if fam in mapping:
            cases.update(_build_edge_cases(fam, [edge]))
            continue
        if edge[0] not in _TEMPLATE_EDGE_NAMES and not isinstance(mapping, OnlyFamilies) and fam not in mapping:
            raise KeyError(f"{edge[0]}: no input authored for family {fam!r}")
        if init.get("tool_output_mode", "Native") == "Native" or isinstance(mapping, OnlyFamilies):
            continue
        if not isinstance(mapping, dict) or set(mapping) not in (
            set(_TEMPLATE_FAMILIES), set(NATIVE_INPUT_FAMILIES), set(_MANIFEST)
        ):
            continue
        inputs = {entry[0] for entry in mapping.values()}
        if len(inputs) != 1:
            continue
        copied = list(edge)
        offset = 5 if len(edge) == 6 else 6
        copied[offset] = {fam: next(iter(mapping.values()))}
        cases.update(_build_edge_cases(fam, [tuple(copied)]))
    for case in cases.values():
        case["expect"]["vllm"] = _vllm_entry_for_init(case["expect"]["vllm"], fam, case["init"])
    return cases


def _apply_numeric_tool_schemas(cases, family):
    for scenario, label, schema, _raw, _expected in NUMERIC_VARIANTS:
        key = f"UNIFIED.{scenario}.{family}"
        if key in cases:
            cases[key]["tools"] = [{
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {"value": numeric_schema(family, label, schema)}},
            }]
    return cases


def _apply_unified_numeric_goldens(cases, family):
    for scenario, label, _schema, raw, expected in NUMERIC_VARIANTS:
        case = cases.get(f"UNIFIED.{scenario}.{family}")
        if case is not None:
            case["golden"][0]["arguments"] = arguments_json(
                unified_numeric_expected(family, label, raw, expected)
            )
    return cases

for _index, _edge in enumerate(EDGE):
    _variants = _native_review_variants(_edge[0])
    _inputs = _edge_case_family_policy(_edge)
    _new = {family: variant for family, variant in _variants.items() if family not in _inputs}
    if not _new:
        continue
    _inputs.update({family: (native_input, D("UNSUPPORTED", "No peer capture recorded."), dynamo, golden)
                    for family, (native_input, golden, dynamo) in _new.items()})
    _parts = list(_edge)
    if len(_parts) == 6:
        _parts.insert(5, {"finish_reason": "stop"})
    if len(_parts) == 7:
        _parts.append({"gpt_oss": []})
    _parts[-1].update({family: [] for family in _new})
    EDGE[_index] = tuple(_parts)


for _family in FAMILIES:
    if _MANIFEST[_family].get("input_mode") == "admitted_pieces":
        continue
    if _MANIFEST[_family].get("scenario_profile") != "native" or _MANIFEST[_family].get("shared_scenarios"):
        continue
    _native_entries = _native_scenario_entries(_family)
    for _edge in EDGE:
        if _edge[0] in _native_entries:
            _edge_case_family_policy(_edge)[_family] = _native_entries[_edge[0]]
            if isinstance(_edge[2], dict):
                _edge[2][_family] = ["I2"]
            if isinstance(_edge[1], dict):
                _edge[1][_family] = "An unfinished native reasoning channel is interrupted by a framed response; preserve reasoning and visible text in order."
            if len(_edge) == 8 and isinstance(_edge[-1], dict):
                if _edge[0] == "gpt_oss_multiple_unknown_and_empty_tools":
                    _edge[-1][_family] = []
                elif _edge[0].startswith("gpt_oss_"):
                    _edge[-1][_family] = [{"name": "lookup", "parameters": {
                        "type": "object", "properties": {"q": {"type": "string"}},
                    }}]
                else:
                    _type = "object" if _edge[0] == "arg_object_quoted_parameter_close" else "array"
                    _edge[-1][_family] = [{"name": "get_weather", "parameters": {
                        "type": "object", "properties": {"value": {"type": _type}},
                        "required": ["value"],
                    }}]


# Mistral calls end at their JSON value and the block never closes, so these pin
# what that grammar does where the shared scenarios cannot reach.
_MISTRAL_INIT = {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None}
_VLLM_MISTRAL_TEST = "stock vLLM `tests/parser/mistral/test_tool_calls.py::{}`; no capture recorded"


def _mistral_case(name, description, golden, raw, vllm, policy=(), chunks=None):
    finish = {"finish_reason": "stop"}
    if chunks is not None:
        assert "".join(chunks) == raw, name
        finish["input_chunks"] = {"mistral_4": chunks}
    return (name, description, list(policy), golden, _MISTRAL_INIT, finish,
            OnlyFamilies({"mistral_4": (raw, vllm, M)}))


def _weather(city):
    return {"kind": "tool_call", "name": "get_weather", "arguments": {"city": city}}


EDGE += [
    _mistral_case(
        "mistral_text_after_call_dropped",
        "Text after a call's JSON belongs to that call's arguments slot, because no marker ends a call. It is dropped, not shown as content (vllm-project/vllm#48975).",
        [_weather("SF")],
        '[TOOL_CALLS]get_weather[ARGS]{"city": "SF"}Estimating the weather...',
        {"verdict": "match", "note": _VLLM_MISTRAL_TEST.format("test_extract_tool_calls[trailing_text_after_args_json]")}),
    _mistral_case(
        "mistral_reasoning_after_call_dropped",
        "Reasoning markers after a call's JSON are leftover argument text too, so the thought and the answer after it are dropped. Contrast `11-2` (`reason_after_tool`), which other grammars can express.",
        [_weather("Paris")],
        '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}[THINK]Now answer.[/THINK]It\'s 18C.',
        {"verdict": "match", "note": "stock vLLM's grammar has no reasoning transition from TOOL_ARGS, so the markers stay argument text; unverified, no capture recorded"}),
    _mistral_case(
        "mistral_call_inside_reasoning_ends_thought",
        "`[TOOL_CALLS]` inside a thought ends the thought for good: the call follows, and the rest of the thought and the answer are its leftover. Reasoning loses its trailing whitespace. Contrast `12-2` (`tool_in_reason`), where the thought resumes after the call's closer.",
        [{"kind": "reasoning", "text": "I should check."}, _weather("Paris")],
        '[THINK]I should check. [TOOL_CALLS]get_weather[ARGS]{"city": "Paris"} now answer[/THINK] Here you go.',
        {"verdict": "match", "note": "stock vLLM's REASONING + TOOL_CALLS transition ends reasoning; unverified, no capture recorded"}),
    _mistral_case(
        "mistral_brace_fallback_calls",
        "Parallel calls in the fallback `[TOOL_CALLS]NAME{json}` form, where the `{` starts the arguments.",
        [_weather("Paris"), _weather("Tokyo")],
        '[TOOL_CALLS]get_weather{"city": "Paris"}[TOOL_CALLS]get_weather{"city": "Tokyo"}',
        {"verdict": "match", "note": _VLLM_MISTRAL_TEST.format("test_extract_tool_calls[multiple_tool_calls]")}),
    _mistral_case(
        "mistral_call_id_stripped",
        "The v11 `[CALL_ID]ID` between the name and `[ARGS]` is stripped, not kept in the name.",
        [_weather("Paris")],
        '[TOOL_CALLS]get_weather[CALL_ID]a1b2c3d4e[ARGS]{"city": "Paris"}',
        D("NAME_MISMATCH", "stock vLLM's Mistral grammar declares no `[CALL_ID]` terminal, so the id stays in the name; unverified, no capture recorded")),
    _mistral_case(
        "mistral_name_before_marker",
        "A name written before `[TOOL_CALLS]` is content, and the call keeps an empty name so the malformed generation surfaces instead of disappearing.",
        [{"kind": "text", "text": "bash"}, {"kind": "tool_call", "name": "", "arguments": {"command": "ls"}}],
        'bash[TOOL_CALLS]{"command": "ls"}',
        {"verdict": "match", "note": _VLLM_MISTRAL_TEST.format("test_extract_tool_calls_malformed_name_before_marker_emits_empty_name")}),
    _mistral_case(
        "mistral_name_without_arguments",
        "A name with no `[ARGS]` or body is a call with empty arguments.",
        [{"kind": "tool_call", "name": "get_weather", "arguments": {}}],
        "[TOOL_CALLS]get_weather",
        {"verdict": "match", "note": _VLLM_MISTRAL_TEST.format("test_extract_tool_calls_v11_without_args_skipped")},
        ["P3"]),
    _mistral_case(
        "mistral_reasoning_trailing_whitespace_stripped",
        "Reasoning loses its trailing whitespace when the thought ends.",
        [{"kind": "reasoning", "text": "checking"}, {"kind": "text", "text": "The answer is 42."}],
        "[THINK]checking  \n[/THINK]The answer is 42.",
        {"verdict": "match", "note": "stock vLLM `strip_trailing_reasoning_whitespace`; no capture recorded"}),
    _mistral_case(
        "mistral_duplicate_think_opener_stripped",
        "A second `[THINK]` inside an open thought is stripped, and the thought continues.",
        [{"kind": "reasoning", "text": "ab"}, {"kind": "text", "text": "c"}],
        "[THINK]a[THINK]b[/THINK]c",
        {"verdict": "match", "note": "stock vLLM absorbs a duplicate THINK_START; no capture recorded"}),
    _mistral_case(
        "mistral_quoted_marker_is_structural",
        "Markers are special tokens, so an odd quote in a thought cannot make `[/THINK]` literal or hold it until a later quote turns the answer into reasoning.",
        [{"kind": "reasoning", "text": 'He said "hi'}, {"kind": "text", "text": 'The answer is "42".'}],
        '[THINK]He said "hi[/THINK]The answer is "42".',
        {"verdict": "match", "note": "stock vLLM's lexer has no prose-quote rule; no capture recorded"},
        ["I3"]),
    _mistral_case(
        "mistral_malformed_body_ends_at_next_call",
        "A body that is not yet a JSON value ends at the next `[TOOL_CALLS]` outside a string. Its raw arguments do not parse, and the later call survives.",
        [{"kind": "tool_call", "name": "run", "arguments": {}}, _weather("Paris")],
        '[TOOL_CALLS]run[ARGS]{"cmd": [TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}',
        {"verdict": "match", "note": "stock vLLM ends the call at the next TOOL_CALLS and keeps the raw arguments; unverified, no capture recorded"},
        ["P2", "P3"]),
]


def _call(name, arguments):
    return {"kind": "tool_call", "name": name, "arguments": arguments}


_UNCAPTURED = "unverified, no capture recorded"
_ESCAPED_NOTE = r'{"note": "} \"]\" \"[TOOL_CALLS]\" \\ [ARGS] \ud83d\ude00 [THINK]"}'

# Stress cases for the same grammar: every branch of the call scan (lead, name,
# call id, separator, JSON, raw body), its EOF rules, and marker splits.
EDGE += [
    _mistral_case(
        "mistral_text_between_calls_dropped",
        "Text between two calls, braces and a stray `[ARGS]` included, is the first call's leftover. It is dropped, and it cannot start a call.",
        [_call("f", {"x": "1"}), _call("g", {"y": "2"})],
        '[TOOL_CALLS]f[ARGS]{"x": "1"} then {braces} [ARGS][TOOL_CALLS]g[ARGS]{"y": "2"}',
        {"verdict": "match", "note": f"stock vLLM keeps only the first JSON value of each call; {_UNCAPTURED}"},
        ["P2"]),
    _mistral_case(
        "mistral_reasoning_between_calls_dropped",
        "A thought between two calls is the first call's leftover. It is dropped, and the second call still survives.",
        [{"kind": "reasoning", "text": "Check both."}, _call("f", {"x": "1"}), _call("g", {"y": "2"})],
        '[THINK]Check both.[/THINK][TOOL_CALLS]f[ARGS]{"x": "1"}[THINK]Now g.[/THINK][TOOL_CALLS]g[ARGS]{"y": "2"}',
        {"verdict": "match", "note": f"stock vLLM has no reasoning transition from TOOL_ARGS; {_UNCAPTURED}"},
        ["P2"]),
    _mistral_case(
        "mistral_quoted_tool_marker_in_answer",
        "A quoted `[TOOL_CALLS]` in an answer is the special token, so it opens a call. Its name is prose, not a tool identifier, so no call is emitted and the rest of the answer is dropped.",
        [{"kind": "text", "text": 'The literal "'}],
        'The literal "[TOOL_CALLS]" marker is part of the explanation.',
        D("UNSUPPORTED", f"stock vLLM's text path emits a call named by the prose; {_UNCAPTURED}"),
        ["P2"]),
    _mistral_case(
        "mistral_quoted_tool_marker_then_call",
        "A rejected name after a quoted `[TOOL_CALLS]` does not hide the real call that follows.",
        [{"kind": "text", "text": 'The literal "'}, _weather("Paris")],
        'The literal "[TOOL_CALLS]" marker.[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}',
        D("UNSUPPORTED", f"stock vLLM's text path emits an extra call named by the prose; {_UNCAPTURED}"),
        ["P2"]),
    _mistral_case(
        "mistral_call_id_variants",
        "`[CALL_ID]` before a `{` body, before the next call with no body, and with an invalid id before `[ARGS]`. The id never joins the name or the arguments.",
        [_call("f", {"x": "1"}), _call("g", {}), _call("run", {"cmd": "ls"})],
        '[TOOL_CALLS]f[CALL_ID]a1b2c3d4e{"x": "1"}[TOOL_CALLS]g[CALL_ID]b2c3d4e5f[TOOL_CALLS]run[CALL_ID]bad id[ARGS]{"cmd": "ls"}',
        {"verdict": "match", "note": f"mistral-common writes `[CALL_ID]` between the name and `[ARGS]`; {_UNCAPTURED}"},
        ["P3"]),
    _mistral_case(
        "mistral_stray_separator_after_args",
        "A repeated `[ARGS]`, or a `[CALL_ID]` after `[ARGS]`, does not open a JSON array. The body after it is the arguments.",
        [_call("f", {"x": "1"}), _call("g", {"y": "2"})],
        '[TOOL_CALLS]f[ARGS][ARGS]{"x": "1"}[TOOL_CALLS]g[ARGS][CALL_ID]a1b2c3d4e{"y": "2"}',
        D("ARG_MISMATCH", f"traced: mistral-common's tool-call grammar has no TOOL_ARGS + ARGS transition, so the second separator stays argument text that does not parse; {_UNCAPTURED}"),
        ["P3"]),
    _mistral_case(
        "mistral_json_escapes_and_lookalikes",
        "Escaped quotes and backslashes, a surrogate-pair escape, and marker text stay argument data inside a JSON string (`I7`).",
        [_call("log", json.loads(_ESCAPED_NOTE))],
        f"[TOOL_CALLS]log[ARGS]{_ESCAPED_NOTE}",
        {"verdict": "match", "note": f"stock vLLM decodes the arguments with json; {_UNCAPTURED}"}),
    _mistral_case(
        "mistral_marker_lookalikes_stay_text",
        "Brackets that only resemble markers stay visible text: `[TOOL_CALL]`, `[ARG]`, `[THINKING]`, and `[/THINK ]`.",
        [{"kind": "text", "text": "Use [TOOL_CALL], [ARG], [THINKING] or [/THINK ] literally."}],
        "Use [TOOL_CALL], [ARG], [THINKING] or [/THINK ] literally.",
        {"verdict": "match", "note": _UNCAPTURED}),
    _mistral_case(
        "mistral_whitespace_between_markers",
        "Whitespace around markers: a thought keeps its leading newline and loses its trailing one, the answer keeps its newline, the name is trimmed, and the body may start on a new line.",
        [{"kind": "reasoning", "text": "\nplan"}, {"kind": "text", "text": "On it.\n"}, _weather("Paris")],
        '[THINK]\nplan\n[/THINK]On it.\n[TOOL_CALLS] get_weather \n[ARGS]\n{"city": "Paris"}\n',
        {"verdict": "match", "note": f"stock vLLM strips trailing reasoning whitespace; {_UNCAPTURED}"}),
    _mistral_case(
        "mistral_markers_split_across_chunks",
        "Every marker and a name split across deltas: `[THINK]`, `[/THINK]`, `[TOOL_CALLS]` twice, and `[ARGS]`.",
        [{"kind": "reasoning", "text": "plan"}, {"kind": "text", "text": "On it."}, _weather("Paris"), _call("f", {"x": "1"})],
        '[THINK]plan[/THINK]On it.[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}[TOOL_CALLS]f{"x": "1"}',
        {"verdict": "match", "note": _UNCAPTURED},
        ["I2"],
        chunks=["[THI", "NK]plan[/TH", "INK]On it.[TOOL_", "CALLS]get_wea", "ther[AR", 'GS]{"city": "Pa',
                'ris"}[TOOL_CALLS', ']f{"x": "1"}']),
    _mistral_case(
        "mistral_many_mixed_form_calls",
        "Six calls back to back mix `[ARGS]`, the `{` form, `[CALL_ID]`, a bare name, and closing brackets inside strings.",
        [_call("f", {"x": "1"}), _call("g", {"y": "2"}), _call("run", {"cmd": "ls"}), _call("log", {}),
         _weather("}"), _call("f", {"x": "]"})],
        '[TOOL_CALLS]f[ARGS]{"x": "1"}[TOOL_CALLS]g{"y": "2"}[TOOL_CALLS]run[CALL_ID]c1d2e3f4g[ARGS]{"cmd": "ls"}'
        '[TOOL_CALLS]log[TOOL_CALLS]get_weather[ARGS]{"city": "}"}[TOOL_CALLS]f[CALL_ID]f1a2b3c4d{"x": "]"}',
        {"verdict": "match", "note": _UNCAPTURED},
        ["I3"]),
    _mistral_case(
        "mistral_truncated_second_call_dropped",
        "EOF inside the second call's string value drops that call (P2); the first call survives.",
        [_call("f", {"x": "1"})],
        '[TOOL_CALLS]f[ARGS]{"x": "1"}[TOOL_CALLS]g[ARGS]{"y": "unfinished',
        D("UNSUPPORTED", f"stock vLLM emits the raw prefix as arguments; {_UNCAPTURED}"),
        ["P2"]),
    _mistral_case(
        "mistral_truncated_inside_args_marker",
        "EOF inside the second call's `[ARGS]` separator drops that call (P2); the first call survives.",
        [_call("f", {"x": "1"})],
        '[TOOL_CALLS]f[ARGS]{"x": "1"}[TOOL_CALLS]g[AR',
        {"verdict": "match", "note": _UNCAPTURED},
        ["P2"]),
    _mistral_case(
        "mistral_non_object_arguments",
        "Arguments that are JSON but not an object pass through, and text after the first JSON value is dropped, as stock vLLM's `_extract_args_json` keeps them. A forced tool grammar keeps arguments an object, so only unconstrained output reaches this.",
        [_call("f", [1, 2]), _call("g", 42), _call("run", json.dumps("done"))],
        '[TOOL_CALLS]f[ARGS][1, 2][TOOL_CALLS]g[ARGS]42[TOOL_CALLS]run[ARGS]"done" trailing words',
        {"verdict": "match", "note": f"stock vLLM `raw_decode` keeps the first JSON value of any type; {_UNCAPTURED}"},
        ["P3"]),
    _mistral_case(
        "mistral_pre_v11_array_not_a_call",
        "The pre-v11 `[TOOL_CALLS] [{...}]` array is not a v11 call: its name is not a tool identifier, so nothing is emitted.",
        [],
        '[TOOL_CALLS] [{"name": "get_weather", "arguments": {"city": "Paris"}}]',
        D("UNSUPPORTED", f"stock SGLang parses the array as calls; the v11 tokenizer never emits it; {_UNCAPTURED}"),
        ["P2"]),
    _mistral_case(
        "mistral_empty_thoughts_emit_nothing",
        "An empty thought and a whitespace-only thought emit no reasoning; the answer after them is content.",
        [{"kind": "text", "text": "Answer"}],
        "[THINK][/THINK][THINK] \n [/THINK]Answer",
        {"verdict": "match", "note": f"stock vLLM strips trailing reasoning whitespace; {_UNCAPTURED}"}),
    _mistral_case(
        "mistral_json_reply_after_reasoning",
        "A JSON reply after a thought, with no `[TOOL_CALLS]`, is visible content, as a structured-output reply is.",
        [{"kind": "reasoning", "text": "The user wants JSON."}, {"kind": "text", "text": '{"location": "London", "unit": "celsius"}'}],
        '[THINK]The user wants JSON.[/THINK]{"location": "London", "unit": "celsius"}',
        {"verdict": "match", "note": _UNCAPTURED}),
    _mistral_case(
        "mistral_whitespace_only_arguments",
        "Whitespace-only and empty-object bodies are `{}`; a body that starts and ends on its own line keeps its arguments.",
        [_call("f", {}), _call("g", {}), _call("run", {"cmd": "ls"})],
        '[TOOL_CALLS]f[ARGS] \n [TOOL_CALLS]g[ARGS]{ }[TOOL_CALLS]run[ARGS]\n{"cmd": "ls"}\n',
        {"verdict": "match", "note": f"stock vLLM returns {{}} for an empty body; {_UNCAPTURED}"},
        ["P3"]),
    # Only Mistral's native calls lack a terminator. Other registered Unified
    # grammars delimit the invoke or its containing message, rather than guessing
    # an EOF boundary from a marker inside a JSON string.
    _mistral_case(
        "mistral_closed_string_marker_before_truncation",
        "EOF inside a later string drops the incomplete call and the turn emits nothing; a call-shaped marker in an earlier, closed string stays data (`I7`, P2).",
        [],
        '[TOOL_CALLS]f[ARGS]{"x":"[TOOL_CALLS]g[ARGS]{}","tail":"unfinished',
        D("UNSUPPORTED", f"stock vLLM's text path splits at a call marker without JSON-string ownership; {_UNCAPTURED}"),
        ["I7", "P2"]),
    _mistral_case(
        "mistral_unclosed_string_marker_at_eof",
        "EOF inside a file-content string drops the incomplete call and the turn emits nothing; a literal call with quote-free arguments inside that same string is not a recovery boundary (`I7`, P2).",
        [],
        '[TOOL_CALLS]write_file[ARGS]{"path":"t.md","content":"Example: [TOOL_CALLS]delete_all[ARGS]{} and then more text that was cut',
        D("UNSUPPORTED", f"stock vLLM's text path splits at a call marker without JSON-string ownership; {_UNCAPTURED}"),
        ["I7", "P2"]),
    _mistral_case(
        "mistral_escaped_call_in_unclosed_string",
        "EOF inside a string containing JSON-escaped call arguments drops the incomplete call and the turn emits nothing; neither the outer prefix nor the embedded call is emitted (`I7`, P2).",
        [],
        r'[TOOL_CALLS]write_file[ARGS]{"path":"t.md","content":"Example: [TOOL_CALLS]delete_all[ARGS]{\"force\": true} and then more text that was cut',
        D("UNSUPPORTED", f"stock vLLM's text path splits at a call marker without JSON-string ownership; {_UNCAPTURED}"),
        ["I7", "P2"]),
    _mistral_case(
        "mistral_closed_string_marker_before_recovery",
        "A marker in a closed string stays data; a later missing quote with a syntactically invalid close recovers only the genuine following call, retaining the malformed outer call as empty arguments (P3).",
        [_call("f", {}), _call("run", {"cmd": "ls"})],
        '[TOOL_CALLS]f[ARGS]{"x":"[TOOL_CALLS]g[ARGS]{}","tail":"unfinished[TOOL_CALLS]run[ARGS]{"cmd":"ls"}',
        D("UNSUPPORTED", f"stock vLLM's text path splits at a call marker without JSON-string ownership; {_UNCAPTURED}"),
        ["I7", "P3"]),
]


# Solar Open2 cases for grammar the shared scenarios do not reach. The chat template
# (nota-ai/Solar-Open2-250B-Nota-NVFP4@3cc67333 `chat_template.jinja`) ends the
# medium/high-effort prompt with `<|think:start|>`; Dynamo then starts the parser in
# Reasoning, so cases modelling that prompt declare it. The template renders each argument as KEY/VALUE triples, joins parallel
# calls with `\n`, and ends the call list with `\n`. Supplier vLLM
# (UpstageAI/vllm@00907fc9) is behavioral evidence only; no capture is recorded.
_SOLAR_INIT = {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None}
_SOLAR_THOUGHT = {"starting_state": "Reasoning", "tool_output_mode": "Native", "named_tool": None}
_SOLAR_SUPPLIER = D("UNSUPPORTED", "supplier vLLM UpstageAI/vllm@00907fc9 is not a released peer; no capture recorded")


def _solar_call(name, raw_arguments):
    """One Solar call with literal argument values, as the chat template writes it."""
    return r_tool_arguments("solar_open2", name, dict(raw_arguments), 0, dict(raw_arguments))


def _solar_case(name, description, golden, raw, policy=(), chunks=None, tools=None, init=_SOLAR_INIT):
    finish = {"finish_reason": "stop"}
    if chunks is not None:
        assert "".join(chunks) == raw, name
        finish["input_chunks"] = {"solar_open2": chunks}
    case = (name, description, list(policy), golden, init, finish,
            OnlyFamilies({"solar_open2": (raw, _SOLAR_SUPPLIER, M)}))
    return case if tools is None else (*case, {"solar_open2": tools})


def _solar_tool(name, properties):
    return {"name": name, "parameters": {"type": "object", "properties": properties}}


_SOLAR_PARIS = _solar_call("get_weather", {"city": "Paris"})
_SOLAR_TOKYO = _solar_call("get_weather", {"city": "Tokyo"})
_SOLAR_F = _solar_call("f", {"x": "1"})
_SOLAR_CONTENT = "\nline one\n<|tool_call:end|>\n<|tool_call:start|>rm\n<|think:end|> line three\n"
_SOLAR_TYPED_TOOL = _solar_tool("configure", {
    "label": {"type": "string"}, "count": {"type": "integer"}, "ratio": {"type": "number"},
    "enabled": {"type": "boolean"}, "tags": {"type": "array", "items": {"type": "string"}},
    "options": {"type": "object"}, "note": {"type": ["string", "null"]},
})
SOLAR_CASES = [
    _solar_case(
        "solar_open2_reasoning_then_call_template_framing",
        "The prompt ended with `<|think:start|>`, so the request starts in Reasoning and output has no opener. `<|think:end|>` hands off to one call, and the template's newline after the call list is framing in a tool-only turn (P5, P8).",
        [{"kind": "reasoning", "text": "I should check the weather."}, _weather("Paris")],
        "I should check the weather.<|think:end|>" + _SOLAR_PARIS + "\n",
        ["P5", "P8"], init=_SOLAR_THOUGHT),
    _solar_case(
        "solar_open2_parallel_calls_newline_framing",
        "Reasoning state: two parallel calls joined by the template's `\\n` and followed by its trailing `\\n`. The newlines are call framing in a tool-only turn, so neither surfaces as text (P8).",
        [{"kind": "reasoning", "text": "Two cities."}, _weather("Paris"), _weather("Tokyo")],
        "Two cities.<|think:end|>" + _SOLAR_PARIS + "\n" + _SOLAR_TOKYO + "\n",
        ["P8", "I2"], init=_SOLAR_THOUGHT),
    _solar_case(
        "solar_open2_low_effort_response",
        "Low reasoning effort: the prompt ends with `<|think:start|><|think:end|>`, so the request starts in Response with no reasoning, and the output is one call followed by the template's newline, which is framing in a tool-only turn (P5, P8).",
        [_weather("Paris")],
        _SOLAR_PARIS + "\n",
        ["P5", "P8"], init={"starting_state": "Response", "tool_output_mode": "Native", "named_tool": None}),
    _solar_case(
        "solar_open2_schema_typed_values",
        "Values are literal text typed by the offered schema: a string schema keeps `42` a string, integer and boolean text is converted, an integral `2.0` under `number` becomes 2, array and object values are JSON-decoded, and literal `null` under a nullable schema is null.",
        [{"kind": "reasoning", "text": "Configure it."},
         {"kind": "tool_call", "name": "configure", "arguments": {
             "label": "42", "count": 7, "ratio": 2, "enabled": True, "tags": ["a", "b"],
             "options": {"mode": "fast"}, "note": None}}],
        "Configure it.<|think:end|>" + _solar_call("configure", {
            "label": "42", "count": "7", "ratio": "2.0", "enabled": "true", "tags": '["a", "b"]',
            "options": '{"mode": "fast"}', "note": "null"}) + "\n",
        ["I7"], tools=[_SOLAR_TYPED_TOOL], init=_SOLAR_THOUGHT),
    _solar_case(
        "solar_open2_value_newlines_and_markers",
        "A value runs to its own `<|tool_arg:end|>`: its leading and trailing newlines, inner newlines, and literal `<|tool_call:end|>`, `<|tool_call:start|>`, and `<|think:end|>` are argument data (`I7`).",
        [{"kind": "reasoning", "text": "Write it."},
         {"kind": "tool_call", "name": "write_file", "arguments": {"path": "notes.md", "content": _SOLAR_CONTENT}}],
        "Write it.<|think:end|>" + _solar_call("write_file", {"path": "notes.md", "content": _SOLAR_CONTENT}) + "\n",
        ["I7"], tools=[_solar_tool("write_file", {"path": {"type": "string"}, "content": {"type": "string"}})], init=_SOLAR_THOUGHT),
    _solar_case(
        "solar_open2_markers_split_across_chunks",
        "Every Solar marker is split across deltas: `<|think:end|>`, both `<|tool_call:start|>`, `<|tool_arg:start|>`, `<|tool_arg:value|>`, `<|tool_arg:end|>`, and both `<|tool_call:end|>`, plus the name and a value (`I5`).",
        [{"kind": "reasoning", "text": "plan"}, _weather("Paris"), _call("f", {"x": "1"})],
        "plan<|think:end|>" + _SOLAR_PARIS + "\n" + _SOLAR_F + "\n",
        ["I5"],
        chunks=["plan<|think:", "end|><|tool_", "call:start|>get_wea", "ther\n<|tool_arg:st", "art|>city<|tool_arg:va",
                "lue|>Par", "is<|tool_arg:e", "nd|>\n<|tool_call:e", "nd|>\n<",
                "|tool_call:start|>f\n<|tool_arg:start|>x<|tool_arg:value|>1<|tool_arg:end|>\n<|tool_call:end|", ">\n"], init=_SOLAR_THOUGHT),
    _solar_case(
        "solar_open2_framing_newlines_with_prose",
        "Visible text before two calls: the template's newline between the calls and after the last one is call framing even though the turn has visible text, so neither is returned as content (P8). The template renders content verbatim and writes those newlines itself; supplier vLLM returns `Checking both.` too.",
        [{"kind": "text", "text": "Checking both."}, _weather("Paris"), _weather("Tokyo")],
        "Checking both." + _SOLAR_PARIS + "\n" + _SOLAR_TOKYO + "\n",
        ["P8", "I1"]),
    _solar_case(
        "solar_open2_unclosed_second_call_dropped",
        "The second call's arguments are complete, but EOF arrives before its `<|tool_call:end|>`. That call is truncated and dropped (P2); the first call survives.",
        [{"kind": "reasoning", "text": "Two."}, _call("f", {"x": "1"})],
        "Two.<|think:end|>" + _SOLAR_F + "\n" + _solar_call("g", {"y": "2"}).removesuffix("<|tool_call:end|>"),
        ["P2"], init=_SOLAR_THOUGHT),
    _solar_case(
        "solar_open2_argument_without_value_marker_then_call",
        "A call whose argument triple lacks `<|tool_arg:value|>` is malformed and dropped at its `<|tool_call:end|>`; the following valid call parses on its own. Supplier vLLM streaming instead reads the next call's `<|tool_arg:value|>` as this argument's separator.",
        [{"kind": "reasoning", "text": "Try."}, _weather("Paris")],
        "Try.<|think:end|><|tool_call:start|>bad\n<|tool_arg:start|>city Paris<|tool_arg:end|>\n<|tool_call:end|>\n" + _SOLAR_PARIS + "\n",
        ["P2", "I2"], init=_SOLAR_THOUGHT),
    _solar_case(
        "solar_open2_name_whitespace_trimmed",
        "Whitespace around the tool name on its header line is not part of the name.",
        [{"kind": "reasoning", "text": "x"}, _weather("Paris")],
        "x<|think:end|><|tool_call:start|>  get_weather \n<|tool_arg:start|>city<|tool_arg:value|>Paris<|tool_arg:end|>\n<|tool_call:end|>\n",
        ["P4"], init=_SOLAR_THOUGHT),
    _solar_case(
        "solar_open2_call_inside_default_thought",
        "Reasoning state: a complete call inside the prompt-opened thought is structural (P7). Reasoning resumes after `<|tool_call:end|>`, then `<|think:end|>` hands off to the answer. Supplier vLLM's batch path moves the call after the content; its streaming path leaves it in reasoning.",
        [{"kind": "reasoning", "text": "Let me check. "}, _weather("Paris"),
         {"kind": "reasoning", "text": " Now answer."}, {"kind": "text", "text": "It is sunny."}],
        "Let me check. " + _SOLAR_PARIS + " Now answer.<|think:end|>It is sunny.",
        ["P7", "I2"], init=_SOLAR_THOUGHT),
    _solar_case(
        "solar_open2_unknown_tool_untyped_values",
        "A call to a tool the request does not offer keeps its name, and with no schema these values stay the literal string. A literal `null` is the exception (`solar_open2_unknown_tool_null_value`).",
        [{"kind": "reasoning", "text": "Look it up."},
         {"kind": "tool_call", "name": "lookup_stock", "arguments": {"symbol": "NVDA", "count": "3", "live": "true"}}],
        "Look it up.<|think:end|>" + _solar_call("lookup_stock", {"symbol": "NVDA", "count": "3", "live": "true"}) + "\n",
        ["I7"], tools=[_solar_tool("get_weather", {"city": {"type": "string"}})], init=_SOLAR_THOUGHT),
    _solar_case(
        "solar_open2_unknown_tool_null_value",
        "With no schema a literal `null` becomes JSON null, unlike every other schema-less value: Solar types values with the shared Qwen3 converter, which reads `null` before it looks for a schema.",
        [{"kind": "reasoning", "text": "Look it up."},
         {"kind": "tool_call", "name": "lookup_stock", "arguments": {"symbol": "NVDA", "venue": None}}],
        "Look it up.<|think:end|>" + _solar_call("lookup_stock", {"symbol": "NVDA", "venue": "null"}) + "\n",
        ["I7"], tools=[_solar_tool("get_weather", {"city": {"type": "string"}})], init=_SOLAR_THOUGHT),
    _solar_case(
        "solar_open2_boolean_aliases",
        "Under a boolean schema Solar also reads `yes` and `1` as true, as the supplier parser does; `0` stays false. Other values keep the shared Qwen3 converter's typing.",
        [{"kind": "reasoning", "text": "Set flags."},
         {"kind": "tool_call", "name": "set_flags", "arguments": {"a": True, "b": True, "c": False}}],
        "Set flags.<|think:end|>" + _solar_call("set_flags", {"a": "yes", "b": "1", "c": "0"}) + "\n",
        ["I7"], tools=[_solar_tool("set_flags", {"a": {"type": "boolean"}, "b": {"type": "boolean"}, "c": {"type": "boolean"}})],
        init=_SOLAR_THOUGHT),
]
EDGE += SOLAR_CASES



def _native_parent_value(family, value):
    if isinstance(value, dict):
        return {key: _native_parent_value(family, item) for key, item in value.items()}
    if isinstance(value, list):
        return [_native_parent_value(family, item) for item in value]
    if not isinstance(value, str):
        return value
    if family == "deepseek_v3_2":
        return value.replace("DSML｜tool_calls>", "DSML｜function_calls>")
    if family == "minimax_m2":
        value = value.replace("<tool_call>", "<minimax:tool_call>").replace("</tool_call>", "</minimax:tool_call>")
        value = re.sub(r"<function=([^>]+)>", r'<invoke name="\1">', value)
        value = re.sub(r"<parameter=([^>]+)>", r'<parameter name="\1">', value)
        # Truncated headers are still native syntax, including at EOF and in
        # guided recovery requests that never reach their closing angle bracket.
        return (value.replace("</function>", "</invoke>")
                .replace("<function=", '<invoke name="')
                .replace("<parameter=", '<parameter name="'))
    return value


def _ergo_cases():
    """Author the normal Unified cases at Ergo's admitted-piece parser boundary.

    Framing IDs are explicit protocol data, never inferred from printable text.
    Ordinary IDs are opaque synthetic identities: these fixtures test the same
    post-decoder interface used by Dynamo, not SentencePiece or stop matching.
    """
    protocol = {
        "interaction_open": 7, "interaction_close": 248,
        "reasoning_open": 8, "reasoning_close": 9,
        "tool_call_open": 10, "tool_call_close": 11, "eos": 1,
    }

    def chunk(pieces):
        return {
            "delta_text": "".join(text for _, text in pieces if text is not None),
            "token_ids": [token for token, _ in pieces],
            "admitted_pieces": [text for _, text in pieces],
        }

    def call(name, arguments):
        return [(10, None), (1000, json_with_numeric_literals(
            {"name": name, "arguments": arguments})), (11, None)]

    def segments(segs):
        pieces = []
        for segment in segs:
            if segment[0] == "tool":
                pieces.extend(call(*tool_segment(segment)))
            elif segment[0] == "reason":
                pieces.extend([(8, None), (1000, segment[1]), (9, None)])
            else:
                assert segment[0] == "text"
                pieces.append((1000, segment[1]))
        return pieces

    cases = {}

    def add(name, description, pieces, golden, *, state="Response", parse_tools=True,
            schedule=None, policy=(), case_tools=None, finish_step=False):
        chunks = [chunk(pieces)] if schedule is None else [chunk(group) for group in schedule]
        assert chunks and all(row["token_ids"] for row in chunks), name
        cases[f"UNIFIED.{name}.ergo"] = {
            "description": description, "policy": list(policy),
            "input": "".join(row["delta_text"] for row in chunks),
            "input_chunks": chunks, "golden": golden,
            "init": {
                "starting_state": state, "tool_output_mode": "Native", "named_tool": None,
                "model_context": {"kind": "ergo", "input_mode": "admitted_pieces",
                                  "protocol": dict(protocol), "parse_tool_calls": parse_tools},
            },
            "finish_reason": "stop",
            "expect": {"vllm": D("UNSUPPORTED", "No token-context peer capture recorded."),
                       "dynamo": dict(M)},
        }
        if case_tools is not None:
            cases[f"UNIFIED.{name}.ergo"]["tools"] = case_tools
        if finish_step:
            cases[f"UNIFIED.{name}.ergo"]["finish_step"] = True

    # Reuse the existing shared scenarios and their independently authored
    # expected events, including incidental tool names, arguments and prose.
    for name, description, policy, segs, _vllm, _dynamo in CLEAN:
        add(name, description, segments(segs) + [(248, None)], golden_of(segs), policy=policy)
    for name, description, calls in _DOTTED_NAME_CASES:
        segs = [("tool", tool_name, arguments) for tool_name, arguments in calls]
        add(name, description, segments(segs) + [(248, None)], golden_of(segs),
            case_tools=_dotted_tools(calls), finish_step=True)

    # JSON carries its types explicitly in Ergo. Reuse the shared schema
    # requests and authored values, without pretending the parser generates or
    # validates constrained output. The offered schemas stay in the request.
    for probe in CONFORMANCE_CASES:
        arguments = schema_arguments("ergo", probe)
        add(f"schema_{probe['name']}", schema_description(probe),
            call("schema_probe", arguments) + [(248, None)],
            [_call("schema_probe", arguments)], policy=("I7",), case_tools=schema_tools(probe))
    for probe in XML_COMPATIBILITY_CASES:
        if probe["schema"].get("type") == "string":
            arguments = {"value": probe["value"]}
            add(probe["name"], "Quoted object-looking strings retain their exact characters.",
                call("schema_probe", arguments) + [(248, None)], [_call("schema_probe", arguments)],
                case_tools=schema_tools(probe), policy=("I7",))
    for name, label, schema, raw, expected in NUMERIC_VARIANTS:
        if applicable("ergo", label):
            # Keep both authored numeric spellings as JSON tokens. Passing
            # through Python floats would destroy the fidelity under test.
            add(name, numeric_description(label),
                call("get_weather", {"value": NumericLiteral(raw)}) + [(248, None)],
                [_call("get_weather", arguments_json(
                    unified_numeric_expected("ergo", label, raw, expected)))], policy=("I7",),
                case_tools=[{"name": "get_weather", "parameters": {
                    "type": "object", "properties": {"value": numeric_schema("ergo", label, schema)}}}])
    for variant, token in OVERFLOW_SIBLING_VARIANTS:
        # Keep the authored numeric token independent from Python float parsing,
        # including overflow. The sibling field must survive typed projection.
        arguments = {"city": "Paris", "value": NumericLiteral(token)}
        raw_arguments = '{"city":"Paris","value":' + token + '}'
        add(f"arg_numeric_overflow_siblings_{variant}",
            f"Numeric token {token} preserves the sibling city argument without rounding raw deltas.",
            call("echo", arguments) + [(248, None)],
            [_call("echo", raw_arguments)], policy=("I7",),
            case_tools=[{"name": "echo", "parameters": {
                "type": "object", "properties": {
                    "city": {"type": "string"}, "value": {"type": "number"}},
                "required": ["city", "value"]}}])
    for name, description, parameters, _raw_arguments, arguments in _REFERENCE_CASES:
        add(name, description, call("capture_payload", arguments) + [(248, None)],
            [_call("capture_payload", arguments)], policy=("I7",),
            case_tools=[{"name": "capture_payload", "parameters": parameters}])
    for name, label, schema, value, detail in NULL_VARIANTS:
        add(name, null_description(label, detail),
            call("get_weather", {"city": value}) + [(248, None)], [_weather(value)], policy=("I7",),
            case_tools=[{"name": "get_weather", "parameters": {
                "type": "object", "properties": {"city": schema}}}])
    for name, value, schema in (("arg_json_null_ref", None, {"type": ["string", "null"]}),
                                ("arg_string_null_ref", "null", {"type": "string"})):
        add(name, "A referenced city schema keeps JSON null distinct from the string null.",
            call("get_weather", {"city": value}) + [(248, None)], [_weather(value)],
            policy=("I7",),
            case_tools=[{"name": "get_weather", "parameters": {
                "type": "object", "properties": {"city": {"$ref": "#/$defs/City"}},
                "$defs": {"City": schema}}}])
    add("arg_null_mixed_labels", "Typed null fields and the literal string null retain their values.",
        call("get_weather", MIXED_LABELS_ARGS) + [(248, None)], [_call("get_weather", MIXED_LABELS_ARGS)],
        policy=("I7",),
        case_tools=[{"name": "get_weather", "parameters": MIXED_LABELS_SCHEMA}])

    thought, answer = {"kind": "reasoning", "text": "checking"}, {"kind": "text", "text": "done"}
    for name, tail, expected in (
        ("prefilled_reasoning_with_tool", call("get_weather", {"city": "Paris"}), [_weather("Paris")]),
        ("prefilled_reasoning_then_text", [(1001, "done")], [answer]),
        ("prefilled_reasoning_then_text_then_tool", [(1001, "done")] + call("get_weather", {"city": "Paris"}),
         [answer, _weather("Paris")]),
    ):
        add(name, "Reasoning opened by the prompt closes before the generated response.",
            [(1000, "checking"), (9, None)] + tail + [(248, None)], [thought] + expected,
            state="Reasoning", policy=("P5",))
    add("prefilled_reasoning_redundant_opener", "A redundant native reasoning opener keeps one reasoning span.",
        [(8, None), (1000, "checking"), (9, None), (1001, "done"), (248, None)],
        [thought, answer], state="Reasoning")
    add("default_reasoning_without_opener", "Ergo's default parser state is reasoning before an explicit close.",
        [(1000, "checking"), (9, None), (1001, "done"), (248, None)], [thought, answer], state="None", policy=("P5", "I5"))

    for suffix, before, after in [("", "", ""), ("_with_text", "before", "after")]:
        payload = json_with_numeric_literals({"name": "get_weather", "arguments": {"city": "Paris"}})
        # The native protocol ignores call CONTROL boundaries until reasoning
        # closes. Its body remains reasoning, unlike text-framed families that
        # recognize a nested tool envelope. Author that grammar distinction.
        pieces = ([(1000, before)] if before else [])
        pieces += [(8, None), *call("get_weather", {"city": "Paris"}), (9, None)]
        pieces += ([(1000, after)] if after else [])
        expected = ([{"kind": "text", "text": before}] if before else [])
        expected += [{"kind": "reasoning", "text": payload}]
        expected += ([{"kind": "text", "text": after}] if after else [])
        add(f"tool_in_reason{suffix}",
            "Ergo call framing inside reasoning is ignored until its reasoning closer; the body stays reasoning.",
            pieces + [(248, None)], expected)

    add("empty_args", "A closed native call accepts an empty argument object.",
        call("get_weather", {}) + [(248, None)], [_call("get_weather", {})], policy=("P3",))
    marker_value = "git log <ctrl4> --oneline"
    add("arg_marker_in_string", "Printable CONTROL spellings inside arguments remain data.",
        call("run", {"cmd": marker_value}) + [(248, None)],
        [{"kind": "tool_call", "name": "run", "arguments": {"cmd": marker_value}}])
    mixed = _MIXED_CONTROL_STRINGS["ergo"]
    add("deepseek_v41_mixed_control_text_in_string",
        "Literal reasoning/tool marker spellings, entity text, quotes, a backslash and newline stay inside the string argument.",
        call("f", {"x": mixed}) + [(248, None)], [_call("f", {"x": mixed})], policy=("I7",))
    for name, value in (("arg_object_quoted_parameter_close", {"note": "<ctrl4>"}),
                        ("arg_array_quoted_parameter_close", ["<ctrl4>"])):
        add(name, "Quoted closing-marker text inside a nested JSON value remains data.",
            call("get_weather", {"value": value}) + [(248, None)],
            [{"kind": "tool_call", "name": "get_weather", "arguments": {"value": value}}], policy=("I7",))
    recovery = [("bad", {"value": RECOVERY_RAW}),
                ("echo", {"value": "é"}), ("echo", {"value": "Café"})]
    add("malformed_json_then_two_valid_calls",
        "A JSON-looking unfinished string remains a string argument in a valid native envelope; both following Unicode calls survive one push.",
        [piece for name, arguments in recovery for piece in call(name, arguments)] + [(248, None)],
        [_call(name, arguments) for name, arguments in recovery],
        policy=("I2", "I7", "P2"), case_tools=RECOVERY_TOOLS)
    incomplete = '{"name":"get_weather","arguments":{"city":"Par'
    complete = json.dumps({"name": "get_weather", "arguments": {"city": "Paris"}},
                          separators=(",", ":"))
    for name, payload, description in (
        ("truncated_tool_eof", incomplete, "EOF preserves the incomplete native call payload as text."),
        ("tool_no_close", complete, "A valid JSON body without its CONTROL closer remains text at EOF."),
    ):
        add(name, description, [(10, None), (1000, payload)],
            [{"kind": "text", "text": payload}], policy=("P2",) if name == "truncated_tool_eof" else ())
    add("tool_markup_only_emits_nothing", "A bare native call closer emits nothing.",
        [(11, None), (248, None)], [], policy=("P2",))
    add("reason_unterminated", "EOF retains an unfinished reasoning span in reasoning.",
        [(8, None), (1000, "just thinking, no answer")],
        [{"kind": "reasoning", "text": "just thinking, no answer"}])

    # These requests exercise the model-bound admitted-piece contract. Other
    # parsers' ordinary channel/call behavior stays in the shared cases above.
    add("ergo_control_identity_vs_literal", "Literal <ctrl1> is visible; actual CONTROL IDs change channels. Empty admitted bytes retain their token identity.",
        [], [{"kind": "text", "text": "<ctrl1> is literal. "},
             {"kind": "reasoning", "text": "Let me think."},
             {"kind": "text", "text": "The answer is 42."}],
        schedule=[[(1000, "<ctrl1> is literal. "), (1003, "")],
                  [(8, None), (1001, "Let me think."), (9, None)],
                  [(1002, "The answer is 42."), (248, None)]])
    add("ergo_admitted_stop_prefix", "A caller-admitted b from retained token 35791 must never be re-decoded as boxes.",
        [(35791, "b")], [{"kind": "text", "text": "b"}])
    add("ergo_control_releases_prior_reasoning", "Bytes released beside a closer belong to the channel before that CONTROL boundary.",
        [], [{"kind": "reasoning", "text": "held thought"}, {"kind": "text", "text": "answer"}],
        state="Reasoning", schedule=[[(9, "held thought")], [(1000, "answer"), (248, None)]])
    add("ergo_disabled_tool_parsing", "Disabling tool parsing exposes a native call body as ordinary text.",
        call("get_weather", {"city": "Paris"}) + [(248, None)],
        [{"kind": "text", "text": complete}], parse_tools=False)
    add("ergo_admitted_replacement_character", "A valid admitted U+FFFD is emitted in its data chunk before the interaction closes.",
        [], [{"kind": "text", "text": "\ufffd"}],
        schedule=[[(1000, "\ufffd")], [(248, None)]])
    return cases


_REJECT_NATIVE_WIRE = {
    "beam": ('<|start|>assistant to=get_weather<|channel|>analysis <|constrain|>xml<|message|>'
             '<rfl:parameter name="city">\nParis\n</rfl:parameter>', "<|call|>"),
    "deepseek_v4": ('<｜DSML｜tool_calls><｜DSML｜invoke name="get_weather">'
                    '<｜DSML｜parameter name="city" string="true">Paris</｜DSML｜parameter>',
                    "</｜DSML｜invoke></｜DSML｜tool_calls>"),
    "deepseek_v41": ('<｜DSML｜ calls><｜DSML｜ invoke name="get_weather">'
                     '<｜DSML｜ parameter name="city" string="true">Paris</｜DSML｜ parameter>',
                     "</｜DSML｜ invoke></｜DSML｜ calls>"),
    "gemma4": ('<|tool_call>call:get_weather{city:<|"|>Paris<|"|>}', "<tool_call|>"),
    "glm47": ("<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>", "</tool_call>"),
    "hermes": ('<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}', "</tool_call>"),
    "kimi_k2": ('<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0'
                '<|tool_call_argument_begin|>{"city":"Paris"}',
                "<|tool_call_end|><|tool_calls_section_end|>"),
    "minimax_m3": (']<]minimax[>[<tool_call>]<]minimax[>[<invoke name="get_weather">]'
                   '<]minimax[>[<city>Paris]<]minimax[>[</city>',
                   "]<]minimax[>[</invoke>]<]minimax[>[</tool_call>"),
    "mistral_4": ('[TOOL_CALLS]get_weather[ARGS]{"city":"Paris"', "}"),
    "qwen3": ("<tool_call><function=get_weather><parameter=city>Paris</parameter>",
              "</function></tool_call>"),
    "solar_open2": ("<|tool_call:start|>get_weather\n<|tool_arg:start|>city"
                    "<|tool_arg:value|>Paris<|tool_arg:end|>", "<|tool_call:end|>"),
}
_REJECT_EOS_RECOVERY = {"beam", "gemma4", "glm47", "hermes", "kimi_k2"}
_REJECT_WRAPPERS = {
    "deepseek_v4": ("<｜DSML｜tool_calls>", "</｜DSML｜tool_calls>"),
    "deepseek_v41": ("<｜DSML｜ calls>", "</｜DSML｜ calls>"),
    "kimi_k2": ("<|tool_calls_section_begin|>", "<|tool_calls_section_end|>"),
    "minimax_m3": ("]<]minimax[>[<tool_call>", "]<]minimax[>[</tool_call>"),
    "qwen3": ("<tool_call>", "</tool_call>"),
}
_REJECT_JSON_BODIES = {"hermes", "kimi_k2", "mistral_4"}


def _native_rejection_cases(family):
    grammar = "qwen3" if family in {"qwen3_coder", "nemotron_v3"} else family
    if grammar not in _REJECT_NATIVE_WIRE:
        return {}
    body, close = _REJECT_NATIVE_WIRE[grammar]
    cases = {}

    def add(suffix, description, chunks, *, accepted=False, eos=False):
        init = {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None,
                "reject_malformed_tool_calls": True}
        if eos:
            init["finish_at_eos"] = True
        chunks = [default_response_prefix(family) + chunks[0], *chunks[1:]]
        cases[f"UNIFIED.reject_native_tool_{suffix}.{family}"] = {
            "description": description,
            "policy": [] if accepted else ["malformed_tool_call"],
            "input": "".join(chunks), "input_chunks": chunks, "init": init,
            "finish_reason": "stop" if accepted or eos else "length",
            "golden": [_call("get_weather", {"city": "Paris"})] if accepted else [],
            "expect": {"vllm": D("UNSUPPORTED", "Native Reject is a Dynamo v2 parser setting."), "dynamo": M},
        }

    add("complete", "A complete native call parses under Reject.", [body + close], accepted=True)
    add("truncated", "Ordinary finish returns MalformedToolCall for a truncated native call.", [body])
    add("confirmed_eos", "Confirmed model EOS follows the native grammar's call recovery rule.",
        [body], accepted=grammar in _REJECT_EOS_RECOVERY, eos=True)
    add("incomplete_body_at_eos", "Confirmed model EOS rejects an argument cut off inside its value.",
        [body.partition("Paris")[0] + "Par"], eos=True)
    if grammar in _REJECT_WRAPPERS:
        opening, closing = _REJECT_WRAPPERS[grammar]
        add("wrapper_text", "A closed wrapper containing stray text returns MalformedToolCall.",
            [opening + "garbage" + closing])
    if grammar in _REJECT_JSON_BODIES:
        add("invalid_json", "A syntactically invalid JSON argument body returns MalformedToolCall.",
            [(body + close).replace('"Paris"', "")])
        if grammar == "mistral_4":
            chunks = [body + close, " junk"]
        else:
            chunks = [body, " junk" + close]
        add("trailing_json_text", "A later chunk adds junk after a complete JSON argument body.",
            chunks)
    return cases


def build_cases(fam):
    grammar = _MANIFEST[fam].get("grammar")
    if grammar is None:
        cases = _build_cases(fam)
    else:
        cases = {}
        for key, original in _build_cases(grammar).items():
            scenario = key[len("UNIFIED."):].rsplit(".", 1)[0]
            if fam not in scenario_families(scenario):
                continue
            case = json.loads(json.dumps(original))
            # Shared Qwen scenarios begin outside reasoning; Ultra's empty thought
            # closes that default channel without disabling later reasoning markers.
            if (case.get("init") or {}).get("starting_state", "None") == "None":
                case["input"] = default_response_prefix(fam) + case["input"]
                if "input_chunks" in case:
                    case["input_chunks"][0] = default_response_prefix(fam) + case["input_chunks"][0]
            cases[key.rsplit(".", 1)[0] + "." + fam] = case
        cases.update(_build_edge_cases(fam, DEFAULT_REASONING_CASES + SHORTCUT_CASES))
        for key, case in cases.items():
            scenario = key[len("UNIFIED."):].rsplit(".", 1)[0]
            if (scenario, fam) in INHERITED_GOLDEN:
                case["golden"] = json.loads(json.dumps(INHERITED_GOLDEN[(scenario, fam)]))
            if (scenario, fam) in INHERITED_NOTE:
                case["description"] += " " + INHERITED_NOTE[(scenario, fam)]
            if fam == "nemotron_shortcut" and scenario in _SHORTCUT_GUIDED_TEXT_ORACLES:
                case["description"] = _SHORTCUT_GUIDED_TEXT_ORACLES[scenario][0]
        _apply_numeric_tool_schemas(cases, fam)
        _preserve_historical_requests(cases, fam)
        cases = _apply_unified_numeric_goldens(cases, fam)
    if fam in NATIVE_SCENARIO_PARENTS:
        parent = NATIVE_SCENARIO_PARENTS[fam]
        for key, case in build_cases(parent).items():
            scenario = key.removeprefix("UNIFIED.").rsplit(".", 1)[0]
            target = f"UNIFIED.{scenario}.{fam}"
            # Generation constraints require a registered builder, independently
            # of whether the parser accepts the same native call grammar.
            if (scenario in STRUCTURED_RESPONSE_SCENARIOS or scenario.startswith("reject_native_tool_")
                    or target in cases):
                continue
            inherited = _native_parent_value(fam, case)
            parent_name, child_name = {
                "qwen25": ("Hermes", "Qwen 2.5"),
                "qwen3_coder": ("Qwen", "Qwen3 Coder"),
                "nemotron_nano": ("Qwen", "Nemotron Nano"),
                "deepseek_v3_2": ("DeepSeek V4", "DeepSeek V3.2"),
                "minimax_m2": ("Qwen", "MiniMax M2"),
                "harmony": ("GPT-OSS", "Harmony"),
                "harmony_text": ("GPT-OSS", "HarmonyText"),
            }[fam]
            inherited["description"] = inherited["description"].replace(parent_name, child_name).replace("published EOF", "EOF")
            cases[target] = inherited
    cases.update(_native_rejection_cases(fam))
    if fam == "kimi_k2":
        case = cases[f"UNIFIED.tool_call_ids_unique.{fam}"]
        # K2 IDs are part of its model protocol. A valid parallel-call message
        # assigns a different native ID to each call and preserves those IDs.
        case["input"] = "".join(r_tool(fam, "get_weather", "city", "Paris", index)
                                for index in range(2)).replace(
            "<|tool_calls_section_end|><|tool_calls_section_begin|>", "")
        case["input_chunks"] = [case["input"]]
    if fam == "kimi_k3":
        case = cases[f"UNIFIED.tool_call_ids_unique.{fam}"]
        case["input"] = case["input"].replace('index="2"', 'index="1"')
    if _MANIFEST[fam].get("shared_scenarios"):
        for case in cases.values():
            case.setdefault("input_chunks", re.findall(r"<[^>]*(?:>|$)|[^<]+", case["input"]))
    elif _MANIFEST[fam].get("scenario_profile") == "native":
        for case in cases.values():
            case.setdefault("input_chunks", [case["input"]])
    for case in cases.values():
        case["expect"]["dynamo"] = _dynamo_entry_for_init(case["expect"]["dynamo"], fam, case["init"])
        case["expect"]["vllm"] = _vllm_entry(case["expect"]["vllm"], fam)
    return {
        key: case
        for key, case in cases.items()
        if key.rsplit(".", 1)[0].removeprefix("UNIFIED.") not in _MANIFEST[fam].get("scenario_exclusions", {})
        and (key.rsplit(".", 1)[0].removeprefix("UNIFIED.") not in DOTTED_NAME_SCENARIOS
             or (fam in DOTTED_NAME_FAMILIES and (fam, key.rsplit(".", 1)[0].removeprefix("UNIFIED.")) not in DOTTED_NAME_EXCLUSIONS))
    }


def _build_cases(fam):
    """Every CLEAN + EDGE scenario for one family, keyed by case id."""
    if fam == "ergo":
        return _ergo_cases()
    if _MANIFEST[fam].get("scenario_profile") == "native":
        cases = _registered_native_cases(fam)
        if fam in UNIFIED_FAMILIES:
            candidates = [
                shared for shared in FAMILIES
                if _MANIFEST[shared].get("registry") == _MANIFEST[fam].get("registry")
                and _MANIFEST[shared].get("native")
            ]
            # Prefer a family whose vLLM annotations come from vLLM captures.
            grammar = next((shared for shared in candidates
                            if _MANIFEST[shared].get("capture_pipelines", {}).get("vllm_python")), candidates[0])
            cases.update({
                key.rsplit(".", 1)[0] + "." + fam: case
                for key, case in _build_edge_cases(grammar, OVERFLOW_SIBLING_CASES).items()
            })
        return cases
    cases = {}
    for name, desc, policy, segs, vllm, dynamo in CLEAN:
        if exclusion_note(fam, name):
            continue
        inp, state = (_deepseek_v41_input(segs) if fam == "deepseek_v41"
                      else (render_input(fam, segs), "None"))
        cid = f"UNIFIED.{name}.{fam}"
        init = {"starting_state": state, "tool_output_mode": "Native", "named_tool": None}
        cases[cid] = {
            "description": desc,
            "policy": policy,
            "input": inp,
            "golden": golden_of(segs),
            "expect": {"vllm": _vllm_entry_for_init(vllm, fam, init), "dynamo": _entry(dynamo, fam)},
            "init": init,
            "finish_reason": "stop",
        }
    cases.update(_build_edge_cases(fam, EDGE))
    if fam == "minimax_m3":
        cases[f"UNIFIED.guided_json_native_markup_only.{fam}"]["description"] = (
            "M3 emits a complete native tool call despite JSON guidance. The parser "
            "recovers the call at every stream split without leaking argument bodies "
            "as visible text (`I6`)."
        )
    if fam in ("gemma4", "deepseek_v41"):
        case = cases[f"UNIFIED.malformed_json_then_two_valid_calls.{fam}"]
        case["expect"]["dynamo_current"] = case["expect"]["dynamo"]
    if fam == "deepseek_v41":
        case = cases[f"UNIFIED.reason_unterminated.{fam}"]
        case["input"] = case["input"].removeprefix("<think>")
        case["init"] = {**case["init"], "starting_state": "Reasoning"}
        case["expect"]["vllm"] = _vllm_entry_for_init(
            case["expect"]["vllm"], fam, case["init"]
        )
    if fam == "gpt_oss":
        for case in cases.values():
            case.setdefault("tools", [])
        for scenario, active in GPT_OSS_PR424_REQUEST_VARIANTS.items():
            if not active or scenario + "_pr424" in RETIRED_SCENARIOS:
                continue
            original = f"UNIFIED.{scenario}.{fam}"
            cases[f"UNIFIED.{scenario}_pr424.{fam}"] = dict(cases[original])
    cases.update(_native_rejection_cases(fam))
    _preserve_historical_requests(cases, fam)
    if fam == "gpt_oss":
        _preserve_gpt_oss_historical_oracle(cases)
        for parent in HARMONY_CONSISTENT_MARKER_CASES:
            cases.pop(f"UNIFIED.{parent}.{fam}")
    return _apply_unified_numeric_goldens(cases, fam)


@lru_cache(maxsize=16)
def _historical_cases(document_text):
    return normalized_yaml.expand_family(yaml.safe_load(document_text))["cases"]


def _preserve_historical_requests(cases, family):
    """Keep published request bytes and chunk schedules stable by display ID."""
    # The renderer copies this module into a temporary layout. Its existing
    # repository context keeps history tied to the checkout, not that copy.
    source_root = Path(os.environ.get("FRONTEND_CRATES_ROOT", Path(__file__).resolve().parents[3]))
    historical_path = source_root / f"conformance/fixtures-unified-v2/families/{family}/inputs_and_golden.yaml"
    if not historical_path.is_file():
        # A newly registered family has no published request bytes yet.
        return
    historical = _historical_cases(historical_path.read_text())
    cases_by_scenario = {
        case_id.removeprefix("UNIFIED.").rsplit(".", 1)[0]: case
        for case_id, case in cases.items()
    }
    for old_case in historical.values():
        scenario = old_case["scenario"]
        if scenario in V1_SPLIT_SCENARIOS or scenario in ISSUE595_SCENARIOS:
            continue
        case = cases_by_scenario.get(scenario)
        if case is None:
            if old_case.get("lifecycle") != "active" or scenario in RETIRED_SCENARIOS:
                continue
            raise KeyError(f"historical {family} case disappeared: {scenario}")
        # Validation callers mutate returned cases; isolate the cached canonical record.
        # This published stimulus had a shared Paris-only oracle that violated
        # raw-value ownership and GLM recovery; retain the independent correction.
        if scenario not in DEFAULT_STRUCTURAL_QUOTE_ORACLE_CORRECTIONS | {"missing_inner_closers_then_valid_call"} and not (
            family == "gpt_oss" and scenario in GPT_OSS_ORACLE_CORRECTIONS
        ):
            case["golden"] = deepcopy(old_case["golden"]["assembled"])
        if scenario.endswith("_pr424"):
            case["description"] = old_case["description"]
        request = deepcopy(old_case["request"])
        case["input"] = request["input"]
        case["init"] = request["init"]
        case["finish_reason"] = request["finish_reason"]
        if "tools" in request:
            case["tools"] = request["tools"]
        chunks = request.get("chunks", [])
        if any(set(chunk) != {"delta_text"} for chunk in chunks):
            raise ValueError(
                f"historical {family} request has unsupported chunk schedule: {scenario}"
            )
        input_chunks = [chunk["delta_text"] for chunk in chunks]
        if (
            input_chunks
            and input_chunks[-1] == "‹finish›"
            and "".join(input_chunks[:-1]) == request["input"]
        ):
            input_chunks.pop()
        if "".join(input_chunks) != request["input"]:
            raise ValueError(
                f"historical {family} chunk schedule does not reproduce {scenario}"
            )
        case["input_chunks"] = input_chunks


def _preserve_gpt_oss_historical_oracle(cases):
    """Keep the corrected text-only oracle for a retained non-Harmony request."""
    legacy_plain_case = cases["UNIFIED.tool_block_never_closed_then_text.gpt_oss"]
    if "to=functions." in legacy_plain_case["input"] or not legacy_plain_case["input"].endswith(
        "still thinking about it"
    ):
        raise ValueError("the preserved GPT-OSS historical tool-block request changed")
    # This retained request contains plain prose, not a Harmony tool header, so its
    # current-parser oracle is visible text. Valid Harmony truncation has separate cases.
    legacy_plain_case["golden"] = [{"kind": "text", "text": "still thinking about it"}]
    legacy_plain_case["description"] = (
        "An orphan Harmony handoff precedes prose without opening a tool message. "
        "Strip the orphan marker and retain the prose. Genuine truncated tool bodies are covered separately."
    )


def _build_edge_cases(fam, specs):
    cases = {}
    for edge_case in specs:
        if edge_case[0] in RETIRED_SCENARIOS:
            continue
        if fam == "gpt_oss" and edge_case[0] in HARMONY_INAPPLICABLE_EDGE_CASES:
            continue
        if fam == "deepseek_v41" and edge_case[0] in DEEPSEEK_V41_REDUNDANT_SCENARIOS:
            continue
        # Support legacy tuples, stream config, and per-case request tool schemas.
        case_tools = None
        if len(edge_case) == 6:
            name, desc, policy, golden, init, per_fam = edge_case
            stream_config = {"finish_reason": "stop"}
        elif len(edge_case) == 8:
            name, desc, policy, golden, init, stream_config, per_fam, case_tools = edge_case
        else:
            name, desc, policy, golden, init, stream_config, per_fam = edge_case

        if fam == "muse_spark" and "muse_glimmer" in per_fam and fam not in per_fam:
            per_fam = type(per_fam)(dict(per_fam, muse_spark=per_fam["muse_glimmer"]))
        if isinstance(per_fam, OnlyFamilies) and fam not in per_fam:
            continue
        if isinstance(init, OnlyFamilies):
            init = init[fam]

        # A family that rejects the mode cannot produce a cell for it. The harness
        # applies `init` before parsing and panics on the rejection, so the case is
        # skipped rather than recorded as a divergence. Only GUIDED output is gated;
        # a prefilled starting state is honoured by every family.
        if (init or {}).get("tool_output_mode", "Native") != "Native" and fam not in GUIDED_FAMILIES and _MANIFEST[fam].get("scenario_profile") != "native":
            continue

        # A scenario may DECLARE a grammar- or regression-specific scope with
        # OnlyFamilies. Absence from a plain map is still a hard failure — an
        # accidentally omitted family must break generation rather than quietly read as
        # "not applicable", which would hide missing coverage behind the same cell the
        # corpus uses for a real structural gap.
        if isinstance(per_fam, OnlyFamilies) and fam not in per_fam:
            continue

        # The family's grammar cannot express this scenario; the report says why.
        if exclusion_note(fam, name):
            continue

        cid = f"UNIFIED.{name}.{fam}"
        if fam not in per_fam:
            if fam == "gpt_oss" and name in HARMONY_EDGE_INPUTS:
                per_fam = dict(per_fam)
                extra = (
                    [HARMONY_EDGE_GOLDEN_VALUES[name]]
                    if name in HARMONY_EDGE_GOLDEN_VALUES
                    else [HARMONY_EDGE_GOLDENS[name]]
                    if name in HARMONY_EDGE_GOLDENS
                    else []
                )
                per_fam[fam] = (
                    HARMONY_EDGE_INPUTS[name],
                    D("UNSUPPORTED", "No GPT-OSS vLLM Unified capture is configured."),
                    M,
                    *extra,
                )
            elif fam == "gpt_oss" and name in HARMONY_INAPPLICABLE_EDGE_CASES:
                continue
            elif fam == "gpt_oss":
                raise KeyError(
                    f"{name}: GPT-OSS has no authored Harmony input; add a case or "
                    "declare a grammar-specific exclusion"
                )
            elif fam == "deepseek_v4" and "kimi_k2" in per_fam:
                kimi_input, *rest = per_fam["kimi_k2"]
                per_fam = dict(per_fam)
                per_fam[fam] = (kimi_input_as_dsml(kimi_input), *rest)
            elif fam == "glm47" and "qwen3" in per_fam:
                qwen_input, *rest = per_fam["qwen3"]
                per_fam = dict(per_fam)
                per_fam[fam] = (qwen3_input_as_glm47(qwen_input), *rest)
            else:
                raise KeyError(
                    f"{name}: no input authored for family {fam!r}. Add one, or wrap the map "
                    f"in OnlyFamilies({{...}}) for an explicit grammar- or regression-specific "
                    f"scope (and say why at the authoring site and in UNIFIED_CASES.md)."
                )
        inp, vllm, dynamo, *rest = per_fam[fam]
        g = json.loads(json.dumps(golden))  # deep copy
        if rest and isinstance(rest[0], list):
            g = json.loads(json.dumps(rest[0]))
        elif rest:
            # Fill the ONE `None` placeholder in the golden with this family's
            # value. It may be an argument value (a marker-looking string that has
            # to survive byte-exact, 12-1) or a whole text payload (the family's
            # own markers reaching the user as literal text, 50.d) — either way
            # the scenario is shared and only the grammar-specific bytes differ.
            for ev in g:
                args = ev.get("arguments")
                if args and any(v is None for v in args.values()):
                    fk = next(k for k, v in args.items() if v is None)
                    args[fk] = rest[0]
                    break
                if ev.get("kind") in ("text", "reasoning") and ev.get("text") is None:
                    ev["text"] = rest[0]
                    break
        # ENFORCED HERE, not at each authoring site. `every_family()` and
        # `guided_surroundings()` already substitute UNSUPPORTED for a family with
        # no native unified parser, but a scenario hand-written as an explicit
        # per-family dict bypasses them and can hand gemma4/kimi_k2 a bare `match`
        # under a guided or prefilled `init` — a family on the v1-reasoning +
        # v2-tool split ignores `init` entirely, so it cannot honour that mode.
        # Nothing asserts this field (the Dynamo column is computed live), so a
        # false `match` never fails; it just tells a reader two engines handle
        # request modes they cannot see. One gate every case passes through is the
        # only way an authoring shortcut cannot route around it.
        dynamo = _dynamo_entry_for_init(dynamo, fam, init)
        case = {
            "description": _entry(desc, fam),
            "policy": _entry(policy, fam),
            "input": inp,
            "golden": g,
            "expect": {"vllm": _vllm_entry_for_init(vllm, fam, init), "dynamo": dynamo},
            "init": init,
            "finish_reason": stream_config.get("finish_reason", "stop"),
        }
        if stream_config.get("single_chunk") or fam in stream_config.get("single_chunk_families", []):
            case["input_chunks"] = [inp]
        elif "input_chunks" in stream_config:
            schedules = stream_config["input_chunks"]
            # Spark inherits the shared ATEM input and its authored chunk boundaries.
            source = "muse_glimmer" if fam == "muse_spark" and fam not in schedules else fam
            chunks = schedules[source]
            if not all(isinstance(chunk, str) for chunk in chunks) or "".join(chunks) != inp:
                raise ValueError(f"{cid}: authored input_chunks must concatenate to input")
            case["input_chunks"] = list(chunks)
        if stream_config.get("finish_step"):
            case["finish_step"] = True
        if case_tools is not None:
            if isinstance(case_tools, dict) and fam == "muse_spark" and fam not in case_tools:
                case["tools"] = case_tools["muse_glimmer"]
            else:
                case["tools"] = case_tools[fam] if isinstance(case_tools, dict) else case_tools
        cases[cid] = case
    return cases


def _template_scenario_families(scenario):
    """Return the families for which an authored scenario is applicable.

    A plain per-family map means the scenario is part of the full matrix. An
    ``OnlyFamilies`` map declares a grammar-specific or regression-specific scope;
    absence does not assert that the omitted families lack the capability. The table builder
    uses this same declaration to render explicit n/a cells instead of
    silently dropping them.
    """
    if scenario in RETIRED_SCENARIOS:
        return frozenset()
    if scenario.startswith("ergo_") and f"UNIFIED.{scenario}.ergo" in _ergo_cases():
        return frozenset({"ergo"})
    original = scenario.removesuffix("_pr424")
    if original != scenario and original in GPT_OSS_PR424_REQUEST_VARIANTS:
        return frozenset({"gpt_oss"}) if GPT_OSS_PR424_REQUEST_VARIANTS[original] else frozenset()
    if scenario in DOTTED_NAME_SCENARIOS:
        return DOTTED_NAME_FAMILIES - {family for family, name in DOTTED_NAME_EXCLUSIONS if name == scenario}
    if scenario in V1_SPLIT_SCENARIOS:
        return V1_SPLIT_FAMILIES
    for name, *_rest in CLEAN:
        if name == scenario:
            return frozenset(
                family
                for family in (_TEMPLATE_FAMILIES if scenario in DEEPSEEK_V41_SCENARIOS else SHARED_FAMILIES)
                if not exclusion_note(family, scenario)
            )
    for edge_case in EDGE:
        name = edge_case[0]
        if name != scenario:
            continue
        per_fam = _edge_case_family_policy(edge_case)
        families = (set(per_fam) if isinstance(per_fam, OnlyFamilies)
                    else set(_TEMPLATE_FAMILIES if scenario in DEEPSEEK_V41_SCENARIOS else SHARED_FAMILIES))
        if isinstance(per_fam, OnlyFamilies) and "muse_glimmer" in per_fam:
            families.add("muse_spark")
        if name in HARMONY_INAPPLICABLE_EDGE_CASES:
            families.discard("gpt_oss")
        elif not isinstance(per_fam, OnlyFamilies) and "gpt_oss" not in per_fam and name not in HARMONY_EDGE_INPUTS:
            raise KeyError(f"{name}: GPT-OSS applicability has no Harmony input or explicit exclusion")
        init = edge_case[4] if len(edge_case) >= 6 else {}
        if (init or {}).get("tool_output_mode", "Native") != "Native":
            families.intersection_update(GUIDED_FAMILIES)
        if not isinstance(per_fam, OnlyFamilies) or per_fam.inherit_grammar:
            families.update(f for f in FAMILIES if _MANIFEST[f].get("grammar") in families)
        if name in HARMONY_CONSISTENT_MARKER_CASES:
            families.discard("gpt_oss")
        return frozenset(family for family in families if not exclusion_note(family, scenario))
    raise KeyError(f"unknown unified scenario {scenario!r}")


@cache
def _registered_scenarios(family):
    return frozenset(case_id[len("UNIFIED."):].rsplit(".", 1)[0] for case_id in build_cases(family))


def scenario_families(scenario):
    if scenario.startswith("reject_native_tool_"):
        return frozenset(family for family in FAMILIES
                         if f"UNIFIED.{scenario}.{family}" in _native_rejection_cases(family))
    families = _template_scenario_families(scenario) | frozenset(
        family for family in FAMILIES if family not in _TEMPLATE_FAMILIES
        and scenario in _registered_scenarios(family)
    )
    return frozenset(family for family in families
                     if scenario not in _MANIFEST[family].get("scenario_exclusions", {}))


# --- YAML emitter: `input` as a block literal, everything else as inline JSON
# (valid YAML, and json.dumps escapes the marker-heavy strings safely). --------

def emit_yaml(fam):
    cases = build_cases(fam)
    lines = [
        f"# Golden (spec-derived) unified event cases for the {fam} grammar.",
        "#",
        "# GENERATED by conformance/utils/src/gen_unified_golden.py from ONE scenario",
        "# spec -- do not edit by hand; edit the spec so every family stays in lockstep.",
        "# GOLDEN is the AUTHORED correctness oracle (what a correct UnifiedParser MUST",
        "# emit), reasoned from UNIFIED_CASES.md -- NOT captured from any implementation.",
        f"# {fam} grammar: {GRAMMAR_NOTE.get(unified_grammar_family(fam), 'native grammar from parser_families.yaml and schema_cases.native_call_wire')}",
        "version: 1",
        f"family: {fam}",
        "cases:",
    ]
    for cid in sorted(cases):
        c = cases[cid]
        lines.append(f"  {cid}:")
        lines.append(f"    description: {json.dumps(c['description'], ensure_ascii=False)}")
        lines.append(f"    policy: {json.dumps(c['policy'])}")
        lines.append(f"    init: {json.dumps(c['init'], ensure_ascii=False)}")
        lines.append(f"    finish_reason: {json.dumps(c['finish_reason'])}")
        if c.get("finish_step"):
            lines.append("    finish_step: true")
        # EXPLICIT indentation indicator. A bare `|-` lets YAML infer the block's
        # indentation from its first non-empty line, so an input that legitimately
        # BEGINS with a space loses that byte on reload — the reader cannot tell
        # content-space from indent-space. `34-7` is authored with a leading space
        # (the bare-header form) and was emitted 110 bytes, reloaded 109: the corpus
        # was measuring a different input than the one authored. `2` is the content
        # indentation relative to this mapping node. Chomping follows the authored
        # newline suffix so truncated payloads can retain their final newline.
        text = c["input"]
        # Clip chomping discards all-empty blocks. Keep their newlines explicitly,
        # and do not emit split()'s final sentinel as an extra physical line.
        chomping = "+" if text.endswith("\n\n") or text == "\n" else "" if text.endswith("\n") else "-"
        lines.append(f"    input: |2{chomping}")
        input_lines = text.split("\n")
        if text.endswith("\n"):
            input_lines.pop()
        for ln in input_lines:
            lines.append(f"      {ln}")
        lines.append(f"    golden: {json.dumps(c['golden'], ensure_ascii=False)}")
        lines.append(f"    expect: {json.dumps(c['expect'], ensure_ascii=False)}")
        if "input_chunks" in c:
            chunks = c["input_chunks"]
            if c["init"].get("model_context") is not None:
                # The same shared request validator used by captures binds token
                # identities and admitted bytes; the display text alone is lossy.
                from capture_stimulus import capture_input
                capture_input({"input": c["input"], "chunks": chunks, "init": c["init"]})
            elif not isinstance(chunks, list) or any(not isinstance(chunk, str) for chunk in chunks) or "".join(chunks) != c["input"]:
                raise ValueError(f"{cid}: input_chunks must concatenate to input")
            lines.append(f"    input_chunks: {json.dumps(chunks, ensure_ascii=False)}")
        if c.get("tools") is not None:
            lines.append(f"    tools: {json.dumps(c['tools'], ensure_ascii=False)}")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[2] / "unified/golden_spec")
    root = parser.parse_args(argv).output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    for fam in FAMILIES:
        out = root / FAM_FILE[fam]
        with out.open("w", encoding="utf-8") as fh:
            fh.write(emit_yaml(fam))
        print(f"wrote {out} ({len(build_cases(fam))} cases)")


if __name__ == "__main__":
    main()
