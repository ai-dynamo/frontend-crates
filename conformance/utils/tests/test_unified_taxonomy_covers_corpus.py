# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every unified corpus scenario carries a taxonomy number.

`tax()` answers an unmapped scenario with `(9, <slug>)` instead of raising, so a case
added to `gen_unified_golden.py` without a `UNIFIED_TAX` entry still renders — it just
silently lands in group 9 under its raw slug rather than the group it belongs to. That
is a wrong answer delivered confidently: the page looks complete, the case is numbered,
and nothing says the number is a fallback.

It has already happened: `guided_json_escaped_string_args` and `guided_json_array_argument`
were added to the corpus and rendered as `UNIFIED.9.*` for a full render cycle before
anyone noticed they were missing from the map. These two tests make that a failure at
the point the case is added, and name the file to edit.
"""
from __future__ import annotations

import ast
from collections import defaultdict
from dataclasses import replace
from decimal import Decimal
from copy import deepcopy
import json
import hashlib
import re
import sys
from pathlib import Path

UTILS = Path(__file__).resolve().parents[1]
SRC = UTILS / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from conformance.utils.tests import GPT_OSS_STANDALONE_HEADER_SCENARIOS, MODEL_CONTRACTS
from conformance.utils.tests.schema_oracle import _local_reference, matches_schema
from conformance.utils.tests.fixture_test_support import assert_unique_behaviour, semantic_key

import pytest  # noqa: E402
import yaml  # noqa: E402

import gen_unified_golden as G  # noqa: E402
from schema_cases import CONFORMANCE_CASES, JSON_FIRST_FAMILIES, XML_COMPATIBILITY_CASES, schema_arguments  # noqa: E402
import unified_history  # noqa: E402
import unified_archives
from fixture_test_support import retained_source_bytes
import ci_coverage
import capture_stimulus  # noqa: E402
import unified_taxonomy as taxonomy  # noqa: E402
from capture_stimulus import _without_synthetic_finish_step  # noqa: E402
from dynamo_version import dynamo_v2_label  # noqa: E402
from fixture_disposition import historical_unified_case_key  # noqa: E402
from gen_unified_golden import (  # noqa: E402
    PARALLEL_BOUNDARY_CASES,
    UNIFIED_PARALLEL_BOUNDARY_FAMILIES,
    CLEAN,
    OnlyFamilies,
    EDGE,
    FAMILIES,
    build_cases,
    control_tokens,
    invoke_header_prefix,
)
from numeric_cases import NUMERIC_VARIANTS, OVERFLOW_SIBLING_VARIANTS, applicable as numeric_applicable, canonical_events, numeric_expected, unified_numeric_expected
from unified_taxonomy import (  # noqa: E402
    historical_case_label,
    UNIFIED_GROUP_LABEL,
    UNIFIED_TAX,
    case_label,
    numbered_id,
    tax,
    taxonomy_sort_key,
)

TAXONOMY_FILE = "conformance/utils/src/unified_taxonomy.py"
NATIVE_FAMILIES = tuple(family for family in FAMILIES if family in G.UNIFIED_FAMILIES
                        and (G._MANIFEST[family].get("scenario_profile") != "native"
                             or G._MANIFEST[family].get("shared_scenarios")
                             or G._MANIFEST[family].get("input_mode") == "admitted_pieces"))
V1_SPLIT_SCENARIOS = frozenset(G.V1_SPLIT_SCENARIOS)
NATIVE_UNIFIED_TAX = {scenario: entry for scenario, entry in UNIFIED_TAX.items() if scenario not in V1_SPLIT_SCENARIOS and scenario not in taxonomy.RETIRED_SCENARIOS}
# Native families that also accept guided tool output (Mistral refuses it).
GUIDED_NATIVE_FAMILIES = tuple(family for family in NATIVE_FAMILIES if family in G.GUIDED_FAMILIES)


def test_descriptive_ids_and_all_published_aliases():
    labels = [case_label(s) for s in UNIFIED_TAX]
    assert len(set(labels)) == len(labels)
    for scenario in UNIFIED_TAX:
        label = case_label(scenario)
        assert re.fullmatch(r"[\w]+(?:-[\w]+)+", label), label
        legacy = taxonomy.legacy_case_label(scenario)
        if len(taxonomy._LABEL_OWNERS[legacy]) > 1:
            with pytest.raises(ValueError, match="conflicting Unified alias ownership"):
                historical_case_label(legacy)
        else:
            assert historical_case_label(legacy) == label
        assert historical_case_label(legacy, scenario=scenario) == label
        assert historical_case_label(label) == label
        assert historical_case_label(label, scenario=scenario) == label
        for prefix in taxonomy.GROUP_DESCRIPTION_PREFIXES.get(tax(scenario)[0], ()):
            assert not label.split("-", 1)[1].startswith(prefix)
    for alias, scenario in taxonomy.LEGACY_CASE_LABELS.items():
        assert historical_case_label(alias) == case_label(scenario)
    for probe in CONFORMANCE_CASES:
        assert case_label("schema_" + probe["name"]) == taxonomy.ARGUMENT_SECTIONS[taxonomy.argument_section("schema_" + probe["name"])] + "-" + probe["name"]
    assert historical_case_label("31-29", family="gemma4") == case_label(
        "gemma4_guided_json_visible_call_prose_before_reasoning")
    assert historical_case_label("31.a") == case_label("guided_json_invalid_call")


def test_numeric_taxonomy_ordinals_have_one_owner():
    owners = defaultdict(list)
    for scenario, (group, ordinal) in UNIFIED_TAX.items():
        if isinstance(group, int):
            owners[(group, ordinal)].append(scenario)
    conflicts = {key: scenarios for key, scenarios in owners.items() if len(scenarios) > 1}
    assert not conflicts, conflicts


def test_reasoning_payload_variants_preserve_historical_aliases():
    scenarios = (
        ("12-5", "default_reasoning_tool_without_closer"),
        ("12-6", "reason_markup_in_arg_consistent"),
        ("12-7", "reason_markup_in_arg_with_text_consistent"),
    )
    for alias, scenario in scenarios:
        assert historical_case_label(alias) == case_label(scenario)
    assert historical_unified_case_key("nemotron_v3", "UNIFIED.12-5") == (
        "UNIFIED.12-default_reasoning_tool_without_closer"
    )
    keys = [taxonomy_sort_key(scenario) for _, scenario in scenarios]
    assert keys == sorted(keys)
    assert len(set(keys)) == len(keys)


def test_alias_conflicts_and_wrong_scenario_ownership_are_rejected(monkeypatch):
    with pytest.raises(ValueError, match="conflicting Unified scenario ownership"):
        historical_case_label("7-1", scenario="arg_marker_in_string")
    owners = taxonomy._label_owners(
        {"arg_marker_in_string": ("7-arg_unicode",), "arg_unicode": ("7-arg_unicode",)},
        {"7-1": "arg_unicode"},
    )
    assert owners["7-arg_unicode"] == {"arg_marker_in_string", "arg_unicode"}
    assert owners["7-1"] == {"arg_unicode"}
    monkeypatch.setattr(taxonomy, "_LABEL_OWNERS", owners)
    with pytest.raises(ValueError, match="conflicting Unified alias ownership"):
        historical_case_label("7-arg_unicode")
    assert taxonomy.scenario_for_label("7-arg_unicode", scenario="arg_marker_in_string") == "arg_marker_in_string"


def corpus_scenarios() -> list[str]:
    """Include dynamically authored request variants and retained v1 scenarios."""
    variants = {scenario + "_pr424" for scenario, active in taxonomy.GPT_OSS_PR424_REQUEST_VARIANTS.items() if active}
    # Token-native cases are authored outside the printable CLEAN/EDGE tables.
    # Inventory their actual generator owner rather than dropping the stable
    # taxonomy IDs merely because text-only tables cannot express their input.
    token_scenarios = {
        case.removeprefix("UNIFIED.").removesuffix(".ergo")
        for case in G.build_cases("ergo")
        if case.startswith("UNIFIED.ergo_")
    }
    return sorted(({spec[0] for spec in (*CLEAN, *EDGE)} | variants | token_scenarios | V1_SPLIT_SCENARIOS) - taxonomy.RETIRED_SCENARIOS)


def test_every_corpus_scenario_has_a_taxonomy_entry() -> None:
    unmapped = sorted(s for s in corpus_scenarios() if s not in UNIFIED_TAX)
    assert not unmapped, (
        f"{len(unmapped)} corpus scenario(s) have no UNIFIED_TAX entry and would render "
        f"as UNIFIED.9.<slug> instead of their real group: {unmapped}. "
        f"Add them to UNIFIED_TAX in {TAXONOMY_FILE}."
    )


def test_every_active_taxonomy_scenario_has_a_generator_owner():
    for scenario in UNIFIED_TAX:
        owners = G.scenario_families(scenario)
        assert bool(owners) == (scenario not in taxonomy.RETIRED_SCENARIOS), scenario
    with pytest.raises(KeyError, match="unknown unified scenario"):
        G.scenario_families("not_an_authored_scenario")
    for scenario in V1_SPLIT_SCENARIOS:
        assert not (G.scenario_families(scenario) & G.MUSE_FAMILIES)


def _assert_rust_family_test_registry(source):
    expected = {
        "unified_family_tests": set(FAMILIES),
        "native_family_tests": set(G.UNIFIED_FAMILIES),
    }
    for name, families in expected.items():
        body = re.search(r"macro_rules! " + name + r"\s*\{(.*?)\n\}", source, re.S)
        assert body is not None, (name, "missing family test macro")
        registered = re.findall(r'\$runner\("([^"]+)"\)', body[1])
        assert len(registered) == len(set(registered)), (name, "duplicate family test")
        assert set(registered) == families, (name, "family registry differs", families - set(registered), set(registered) - families)


def test_rust_capture_and_replay_macros_cover_the_declared_families():
    source = (UTILS.parent / "tests/common/mod.rs").read_text()
    _assert_rust_family_test_registry(source)


@pytest.mark.parametrize("macro", ["unified_family_tests", "native_family_tests"])
def test_rust_family_registry_rejects_a_silently_dropped_token_family(macro):
    source = (UTILS.parent / "tests/common/mod.rs").read_text()
    at = source.index("macro_rules! " + macro)
    corrupted = source[:at] + source[at:].replace('$runner("ergo");', "", 1)
    assert corrupted != source
    with pytest.raises(AssertionError, match="family registry differs"):
        _assert_rust_family_test_registry(corrupted)


def test_taxonomy_has_no_entry_without_a_corpus_case() -> None:
    """The other direction: a stale entry means a case was renamed or deleted and the map
    still claims a number for it, so the number is reserved against nothing."""
    scenarios = set(corpus_scenarios()) | taxonomy.RETIRED_SCENARIOS
    stale = sorted(s for s in UNIFIED_TAX if s not in scenarios)
    assert not stale, (
        f"{len(stale)} UNIFIED_TAX entr(ies) name a scenario the corpus does not emit: "
        f"{stale}. Remove them from {TAXONOMY_FILE} or restore the case in "
        f"conformance/utils/src/gen_unified_golden.py."
    )


def test_invoke_header_prefix_is_inner_and_unterminated() -> None:
    for family in GUIDED_NATIVE_FAMILIES:
        prefix = invoke_header_prefix(family)
        if family in {"glm47", "gpt_oss", "hermes", "solar_open2"}:
            # GLM, Hermes and Solar use their outer marker as the invoke opener;
            # Harmony routes the native call in the message header.
            assert prefix == ""
            continue
        assert prefix
        assert prefix == prefix.lstrip()
        if family != "deepseek_v41":
            assert not prefix.startswith(control_tokens(family)[2])
        assert prefix.rsplit(">", 1)[-1]
    assert invoke_header_prefix("gpt_oss") == ""


def _assert_dsml_recovery_input(family, scenario, case):
    assert family in {"deepseek_v4", "deepseek_v41"}
    gap = " " if family == "deepseek_v41" else ""
    invoke_end = f"</｜DSML｜{gap}invoke>"
    first, trailing = case["input"].split(invoke_end, 1)
    assert f'<｜DSML｜{gap}parameter' in first
    assert f'</｜DSML｜{gap}parameter>' not in first
    expected = [{"kind": "tool_call", "name": "f", "arguments": {}}] if scenario.endswith("empty_call") else [
        {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}},
    ]
    assert _native_input_calls(family, trailing) == expected
    assert case["golden"] == expected
    assert tax(scenario)[0] == 5


@pytest.mark.parametrize("scenario", [
    "invoke_close_inside_open_parameter_then_empty_call",
    "invoke_close_inside_open_parameter_then_call",
])
def test_dsml_recovery_cases_keep_a_complete_trailing_invoke(scenario):
    assert set(G.scenario_families(scenario)) == set(G.OPEN_PARAMETER_BOUNDARY_FAMILIES) | {"deepseek_v3_2", "minimax_m2", "nemotron_nano", "qwen3_coder"}
    for family in ["deepseek_v4", "deepseek_v41"]:
        case = build_cases(family)[f"UNIFIED.{scenario}.{family}"]
        _assert_dsml_recovery_input(family, scenario, case)


def test_native_header_prefixes_and_translated_schedules_keep_their_grammar():
    for family in FAMILIES:
        if G._MANIFEST[family].get("scenario_profile") != "native":
            continue
        if G._MANIFEST[family].get("input_mode") == "admitted_pieces":
            for case_id, case in build_cases(family).items():
                _assert_input_carries_events(family, _scenario_of(case_id, family), case)
            continue
        opener = control_tokens(family)[2]
        wire = G.r_tool(family, "NAMEX", "KEYX", "VALX", 0)
        if G._MANIFEST[family].get("reasoning_grammar") == "harmony":
            assert opener == control_tokens(family)[3] == "<|call|>"
        else:
            assert wire.startswith(opener), family
        for case in build_cases(family).values():
            if "input_chunks" in case:
                assert "".join(case["input_chunks"]) == case["input"], family
    assert invoke_header_prefix("inkling") == '{"name":"'
    for case in build_cases("minimax_m2").values():
        assert "<function=" not in case["input"]
        assert "<parameter=" not in case["input"]



def test_guided_marker_argument_contains_a_nonempty_native_control():
    for family in FAMILIES:
        case = build_cases(family).get(f"UNIFIED.guided_json_marker_inside_argument.{family}")
        if case is None:
            continue
        marker = case["golden"][0]["arguments"]["note"]
        assert marker and marker in control_tokens(family), family
        assert json.loads(case["input"].removeprefix(G.default_response_prefix(family)))[0]["arguments"]["note"] == marker


def test_three_call_boundary_holds_the_middle_call_before_the_partial_third_header():
    original = json.loads((SRC / "unified_parallel_boundary_cases.json").read_text())["three_calls_partial_header"]
    # A token-native opener is atomic; the declared text-header scenario scope
    # excludes it rather than inventing a partial printable CONTROL token.
    for family in set(G.scenario_families("three_calls_partial_header")) - set(original):
        case = G.PARALLEL_BOUNDARY_CASES["three_calls_partial_header"][family]
        first = G.r_tool(family, "f", "x", "1", 0)
        middle = G.r_tool(family, "g", "x", "2", 1)
        last = G.r_tool(family, "h", "x", "3", 2)
        held = next(chunk for chunk in case["input_chunks"] if chunk)
        assert held.startswith(first + middle), family
        assert not held.endswith(last), family
        assert "".join(case["input_chunks"]) == first + middle + last


def test_request_scoped_cases_never_claim_vllm_match() -> None:
    for family in FAMILIES:
        for case_id, case in build_cases(family).items():
            init = case["init"]
            request_scoped = init.get("starting_state") != "None" or init.get("tool_output_mode") != "Native"
            if request_scoped:
                assert case["expect"]["vllm"]["verdict"] == "diverge", case_id


def test_no_corpus_scenario_falls_back_to_group_9() -> None:
    """Belt and braces on the fallback itself: assert through `tax()`, the function the
    renderer calls, so this still fails if the fallback moves or changes shape."""
    fell_back = sorted(s for s in corpus_scenarios() if tax(s)[0] == 9)
    assert not fell_back, f"scenario(s) resolved to the group-9 fallback: {fell_back}"


def test_every_used_group_has_a_label() -> None:
    """An unlabelled group renders a numbered heading with no name."""
    used = {tax(s)[0] for s in corpus_scenarios()}
    missing = sorted(g for g in used if g not in UNIFIED_GROUP_LABEL)
    assert not missing, (
        f"group(s) {missing} are used by the corpus but absent from UNIFIED_GROUP_LABEL "
        f"in {TAXONOMY_FILE}."
    )


def test_case_labels_keep_gemma_specific_cases_out_of_the_generic_guided_series() -> None:
    """Gemma-only call-prefix cases use their own named numeric group."""
    assert tax("guided_json_quoted_bare_header_in_answer") == (35, "1")
    assert tax("guided_json_quoted_bare_tool_header_in_answer") == ("muse", "1")
    assert tax("guided_json_quoted_bare_header_after_payload") == (35, "2")
    assert tax("guided_json_bare_tool_header_recovers_inside_a_thought") == (34, "7")
    assert tax("gemma4_guided_json_visible_call_prose_before_reasoning") == ("gemma", "1")
    assert tax("gemma4_guided_json_malformed_call_prefix_before_reasoning") == ("gemma", "2")
    assert case_label("guided_json_quoted_bare_header_in_answer") == "35-guided_json_quoted_bare_header_in_answer"
    assert case_label("guided_json_quoted_bare_tool_header_in_answer") == "muse-guided_json_quoted_bare_tool_header_in_answer"
    assert case_label("guided_json_quoted_bare_header_after_payload") == "35-guided_json_quoted_bare_header_after_payload"
    assert case_label("guided_json_bare_tool_header_recovers_inside_a_thought") == "34-guided_json_bare_tool_header_recovers_inside_a_thought"
    assert case_label("gemma4_guided_json_visible_call_prose_before_reasoning") == "gemma-guided_json_visible_call_prose_before_reasoning"
    assert case_label("gemma4_guided_json_malformed_call_prefix_before_reasoning") == "gemma-guided_json_malformed_call_prefix_before_reasoning"
    assert numbered_id("guided_json_quoted_bare_header_in_answer") == "UNIFIED.35-guided_json_quoted_bare_header_in_answer"
    assert numbered_id("gemma4_guided_json_visible_call_prose_before_reasoning") == "UNIFIED.gemma-guided_json_visible_call_prose_before_reasoning"
    assert case_label("guided_json_invalid_call") == "31-guided_json_invalid_call"
    assert numbered_id("guided_json_invalid_call") == "UNIFIED.31-guided_json_invalid_call"
    guided = [sub for group, sub in UNIFIED_TAX.values() if isinstance(group, int) and 30 <= group <= 35]
    assert all(sub.isdecimal() for sub in guided)

    ordered = sorted(
        (
            "guided_json_quoted_bare_header_in_answer",
            "guided_json_quoted_bare_tool_header_in_answer",
            "guided_json_quoted_bare_header_after_payload",
            "guided_json_bare_tool_header_recovers_inside_a_thought",
        ),
        key=taxonomy_sort_key,
    )
    assert [case_label(scenario) for scenario in ordered] == ["34-guided_json_bare_tool_header_recovers_inside_a_thought", "35-guided_json_quoted_bare_header_in_answer", "35-guided_json_quoted_bare_header_after_payload", "muse-guided_json_quoted_bare_tool_header_in_answer"]


def test_kimi_k3_cases_use_model_specific_numeric_suffixes() -> None:
    k3 = [
        "kimi_k3_typed_argument_values",
        "kimi_k3_raw_json_arguments",
        "kimi_k3_spaced_xtml_markers",
        "kimi_k3_message_end_after_response",
        "kimi_k3_elided_think_close_to_response",
        "kimi_k3_malformed_call_then_valid",
        "kimi_k3_raw_json_eof",
        "kimi_k3_guided_native_wrapper",
    ]
    assert [case_label(scenario) for scenario in k3] == ["kimi-" + scenario.removeprefix("kimi_k3_") for scenario in k3]
    assert [numbered_id(scenario) for scenario in k3] == [
        "UNIFIED.kimi-" + scenario.removeprefix("kimi_k3_") for scenario in k3
    ]


# --- End-to-end test cases: the SAME mapping is written in two places -----------
# Case descriptions in gen_unified_golden.py carry `End-to-end: <case> (e2e case-NNNN)` tags, and
# UNIFIED_CASES.md repeats them in its artifact-index table. Two copies of one fact drift
# — that is the defect this whole surface keeps hitting — so pin them to each other.

CASES_MD = UTILS / "lib" / "parsers" / "UNIFIED_CASES.md"
_E2E_TAG = re.compile(r"\be2e case-(\d{4})-")
_MD_ROW = re.compile(r"^\|\s*`([\w]+(?:\.[a-z]|-[\w]+))`\s*\|\s*`([^`]+)`\s*\|\s*`end-to-end case-(\d{4})-", re.M)


def _e2e_ids_from_descriptions() -> dict[str, set[str]]:
    """numbered case id -> {'0047', ...} as declared in the generator's descriptions."""
    out: dict[str, set[str]] = {}
    for spec in (*CLEAN, *EDGE):
        scenario, desc = spec[0], spec[1]
        descriptions = desc.values() if isinstance(desc, dict) else (desc,)
        ids = {artifact for description in descriptions for artifact in _E2E_TAG.findall(description)}
        if ids:
            out.setdefault(numbered_id(scenario), set()).update(ids)
    return out


def _e2e_ids_from_markdown() -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for num, _live_case, artifact_id in _MD_ROW.findall(CASES_MD.read_text(encoding="utf-8")):
        out.setdefault(f"UNIFIED.{num}", set()).add(artifact_id)
    return out


def test_e2e_tags_agree_between_descriptions_and_markdown() -> None:
    from_desc, from_md = _e2e_ids_from_descriptions(), _e2e_ids_from_markdown()
    assert from_desc, "no `e2e case-NNNN-` citations found in generator descriptions — did the format change?"
    assert from_md, f"no artifact-index rows parsed out of {CASES_MD.name} — did the table change?"
    # A description may cite ONE representative for a bulk group (10.b stands for 32 e2e
    # cases), so the relation is subset, not equality: every filename a description names
    # must be a real row in the index. Equality would force 32 filenames into one popup.
    unindexed = {k: sorted(v - from_md.get(k, set())) for k, v in from_desc.items() if v - from_md.get(k, set())}
    assert not unindexed, (
        f"description(s) cite e2e artifacts absent from the index table in {CASES_MD.name}: {unindexed}. "
        "Add the row, or fix the filename."
    )
    untagged = sorted(set(from_md) - set(from_desc))
    assert not untagged, (
        f"index table has rows for {untagged} but no description cites them — the tag was dropped "
        "from gen_unified_golden.py."
    )


# --- Cross-suite case references resolve ---------------------------------------
# Descriptions and the docs cite sibling suites' cases ("streaming form of X"). Those
# citations were BARE and some were wrong: `REASONING.2.a` named nothing, because the real
# id carries a stage segment (`REASONING.batch.2.a`). A reader following it finds nothing
# and nothing complained. Require the full name AND require it to exist.

_SIBLING_DOCS = {
    "TOOLCALLING.streamv1": UTILS / "lib" / "parsers" / "TOOLCALLING_STREAMING_V1_CASES.md",
    "TOOLCALLING.batch": UTILS / "lib" / "parsers" / "TOOLCALLING_CASES.md",
    "REASONING.batch": UTILS / "lib" / "parsers" / "REASONING_CASES.md",
}
_QUALIFIED = re.compile(r"\b(?:TOOLCALLING|REASONING)\.(?:batch|streamv1)\.\d+(?:\.[a-z])?")
# a stage segment with no axis in front of it — the shape that named nothing
_BARE = re.compile(r"(?<![.\w])(?:batch|streamv1)\.\d+(?:\.[a-z])?")
_CITING = [UTILS / "lib" / "parsers" / "UNIFIED_CASES.md", SRC / "gen_unified_golden.py"]


def test_sibling_case_references_are_fully_qualified() -> None:
    offenders = {f.name: sorted(set(_BARE.findall(f.read_text(encoding="utf-8")))) for f in _CITING}
    offenders = {k: v for k, v in offenders.items() if v}
    assert not offenders, (
        f"unqualified case references (missing the axis prefix): {offenders}. "
        "Cite the full name, e.g. `TOOLCALLING.streamv1.2.a`, not `streamv1.2.a`."
    )


def test_sibling_case_references_exist() -> None:
    bodies = {k: p.read_text(encoding="utf-8") for k, p in _SIBLING_DOCS.items()}
    dangling: dict[str, list[str]] = {}
    for f in _CITING:
        bad = [
            ref
            for ref in sorted(set(_QUALIFIED.findall(f.read_text(encoding="utf-8"))))
            # group-level ids (`...streamv1.2`) have no entry of their own; a sub-case does
            if not any(ref.startswith(k) and ref in body for k, body in bodies.items())
        ]
        if bad:
            dangling[f.name] = bad
    assert not dangling, (
        f"case references that resolve to nothing: {dangling}. "
        f"Defined ids live in {', '.join(p.name for p in _SIBLING_DOCS.values())}."
    )


# --- e2e completeness: every end-to-end case has a home in the taxonomy ---------
# The report and its JSON artifacts live outside this repo, so `e2e_cases.json` is the
# committed snapshot CI can check. Completeness runs BOTH ways: no e2e case may be left
# unclassified, and no mapping may point at a UNIFIED case that does not exist.

E2E_MANIFEST = SRC / "e2e_cases.json"


def _e2e() -> dict:
    return json.loads(E2E_MANIFEST.read_text(encoding="utf-8"))


def test_every_e2e_case_is_classified() -> None:
    cases = _e2e()["cases"]
    unclassified = sorted(k for k, v in cases.items() if not v.get("unified"))
    assert not unclassified, (
        f"{len(unclassified)} end-to-end case(s) map to no UNIFIED case: {unclassified}. "
        "Give each one the UNIFIED case whose output SHAPE covers it (UNIFIED may be a "
        f"superset), or record why none can, in {E2E_MANIFEST.name}."
    )


def test_e2e_mappings_name_real_unified_cases() -> None:
    numbered = {numbered_id(s).removeprefix("UNIFIED.") for s in corpus_scenarios()}
    bad = sorted({u for v in _e2e()["cases"].values() for u in v.get("unified", []) if u not in numbered})
    assert not bad, (
        f"e2e mapping(s) name UNIFIED cases that do not exist: {bad}. "
        f"Valid ids come from UNIFIED_TAX in {TAXONOMY_FILE}."
    )


def test_e2e_manifest_totals_are_self_consistent() -> None:
    m = _e2e()
    assert m["distinct_cases"] == len(m["cases"]), "distinct_cases disagrees with the cases map"
    artifacts = sum(len(v["artifacts"]) for v in m["cases"].values())
    assert artifacts == m["logical_cases"], (
        f"{artifacts} artifacts across cases but logical_cases says {m['logical_cases']} — "
        "the snapshot is stale; regenerate it from the report."
    )


def test_every_e2e_artifact_appears_in_the_index_table() -> None:
    """The Artifact index in the docs must list every artifact the manifest knows about."""
    listed = set(re.findall(r"`end-to-end (case-[\w.-]+\.json)`", CASES_MD.read_text(encoding="utf-8")))
    known = {a for v in _e2e()["cases"].values() for a in v["artifacts"]}
    missing = sorted(known - listed)
    assert not missing, (
        f"{len(missing)} e2e artifact(s) are in {E2E_MANIFEST.name} but absent from the "
        f"Artifact index in {CASES_MD.name}: {missing[:5]}{' …' if len(missing) > 5 else ''}"
    )

def test_marker_inside_argument_golden_matches_the_input_marker() -> None:
    """The I7 fidelity case must assert the FAMILY'S OWN marker, not a placeholder.

    Authoring a stand-in like "MARKER" in the golden while feeding the real closer
    in the input validates nothing: the case would pass whatever the parser did to
    the argument. The golden argument and the input must carry the same bytes.
    """
    case = next(
        c for c in list(CLEAN) + list(EDGE) if c[0] == "guided_json_marker_inside_argument"
    )
    per_family = case[-1]
    for fam in G.GUIDED_FAMILIES:
        entry = per_family[fam]
        raw_input, fill = entry[0], entry[-1]
        expected = control_tokens(fam)[1]
        assert fill == expected, f"{fam}: golden fill {fill!r} is not the family marker"
        assert expected in raw_input, f"{fam}: input {raw_input!r} lacks {expected!r}"


def test_every_rendered_config_key_exists_in_the_emitted_init() -> None:
    """A producer/renderer rename must not silently render every case as "unset".

    `conformance_view.js` reads `init[spec.key]` for each `CONFIG_KEYS` entry. When
    `prefill` was renamed to `starting_state` the producers moved and the renderer
    did not, so every case's popup claimed the request setting was never chosen —
    and nothing failed, because a missing key just reads as the default. This pins
    the two sides together.
    """
    js = (UTILS / "src/assets/conformance_view.js").read_text()
    keys = set(re.findall(r"\{\s*key:\s*'([a-z_]+)'", js))
    assert keys, "CONFIG_KEYS not found in conformance_view.js"

    emitted = set()
    for family in FAMILIES:
        for case in build_cases(family).values():
            emitted |= set(case["init"])
    missing = sorted(keys - emitted)
    assert not missing, (
        f"conformance_view.js renders {missing}, which no case emits in `init` — "
        "every case would show that setting as unset"
    )

def test_no_two_scenarios_have_identical_behaviour() -> None:
    """Two names for one behaviour is worse than a gap.

    A generated crossing collided with a hand-authored scenario three times
    (`guided_json_valid_*` vs `guided_json_tool_*`), giving 3 x 3 families = 9 cases
    with byte-identical `(input, init, golden)`. They inflated the case count while
    testing nothing new, and the pair would drift apart on the next edit.

    Reads the SPEC (`CLEAN`/`EDGE` in the generator), not `conformance/unified/`:
    that tree is a gitignored build artifact, so a test that reads it passes locally
    and fails in CI — which is exactly what the first version of this did.
    """
    for fam in FAMILIES:
        assert_unique_behaviour(fam, build_cases(fam))


def test_semantic_inventory_rejects_duplicates_and_reused_ids():
    case = {"input": "<call>x</call>", "init": {"starting_state": "None", "tool_output_mode": "Native"},
            "tools": [{"name": "run", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}}}],
            "golden": [{"kind": "tool_call", "name": "run", "arguments": {"x": 1}}]}
    with pytest.raises(AssertionError, match="identical behaviour"):
        assert_unique_behaviour("sample", {"first": case, "duplicate": deepcopy(case)})
    changed = deepcopy(case)
    changed["golden"][0]["arguments"]["x"] = "1"
    with pytest.raises(AssertionError, match="reused authored case ID"):
        assert_unique_behaviour("sample", [("same", case), ("same", changed)])
    assert semantic_key(case) != semantic_key(changed)
    changed = deepcopy(case)
    changed["tools"][0]["parameters"]["properties"]["x"]["type"] = "string"
    assert semantic_key(case) != semantic_key(changed)
    changed = deepcopy(case)
    changed["input"] = "<other>x</other>"
    assert semantic_key(case) != semantic_key(changed)
    changed = deepcopy(case)
    changed["input_chunks"] = ["<call>", "x", "</call>"]
    assert semantic_key(case) != semantic_key(changed)
    binding = {"purpose": "Retain a source-bound regression", "input_source": "inputs.tar.gz:family/case", "capture_source": "capture.tar.gz:family/case", "version": "1.0.0"}
    inventory = assert_unique_behaviour("sample", {"first": case, "retained": deepcopy(case)}, retained_archives={"retained": binding})
    assert inventory["exact_duplicates"] == [["first", "retained"]]
    with pytest.raises(AssertionError, match="identical behaviour"):
        assert_unique_behaviour("sample", {"first": case, "duplicate": deepcopy(case), "retained": deepcopy(case)}, retained_archives={"retained": binding})
    retired = {"lifecycle": "retired", "request": None, "golden": None}
    assert assert_unique_behaviour("sample", {"old": retired})["retired_cases"] == ["old"]
    with pytest.raises(AssertionError, match="no active authored case"):
        assert_unique_behaviour("sample", {"old": retired}, retained_archives={"old": binding})
    with pytest.raises(AssertionError, match="requires source and version binding"):
        assert_unique_behaviour("sample", {"retained": case}, retained_archives={"retained": {"purpose": "overlap"}})


def test_deepseek_v41_follows_declared_scope_including_prefilled_cases() -> None:
    declared = {
        spec[0]
        for spec in (*CLEAN, *EDGE)
        if "deepseek_v41" in G.scenario_families(spec[0])
    }
    actual = {case_id.split(".", 2)[1] for case_id in build_cases("deepseek_v41")}
    assert actual == declared


def test_deepseek_v41_guided_narration_uses_an_unfinished_dsml_invoke() -> None:
    case = build_cases("deepseek_v41")[
        "UNIFIED.guided_json_narrated_invoke_in_reasoning.deepseek_v41"
    ]
    assert '<think>I\'ll use <｜DSML｜ invoke name=" next</think>' in case["input"]
    assert "<think>I'll use <｜DSML｜ calls>" not in case["input"]


@pytest.mark.parametrize("family,prefix", [
    ("deepseek_v4", '<｜DSML｜invoke name="'),
    ("deepseek_v41", '<｜DSML｜ invoke name="'),
    ("gemma4", "call:"),
    ("kimi_k2", "<|tool_call_begin|>functions."),
    ("kimi_k3", '<|open|>call tool="'),
    ("muse_glimmer", '<atem:invoke name="'),
    ("qwen3", "<function="),
])
def test_historical_bare_header_stimulus_keeps_30m(family, prefix):
    scenario = "guided_json_gt_in_argument_bare_opener"
    case = build_cases(family)[f"UNIFIED.{scenario}.{family}"]
    assert numbered_id(scenario) == "UNIFIED.30-guided_json_gt_in_argument_bare_opener"
    assert case["input"] == prefix + '[{"name": "get_weather", "arguments": {"city": "a > b"}}]'
    assert case["init"] == {
        "starting_state": "None", "tool_output_mode": "GuidedJson", "named_tool": None,
    }
    assert case["golden"] == [
        {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "a > b"}},
    ]


def test_deepseek_v41_empty_calls_envelope_keeps_4b():
    scenario = "tool_markup_only_emits_nothing"
    case = build_cases("deepseek_v41")[f"UNIFIED.{scenario}.deepseek_v41"]
    assert numbered_id(scenario) == "UNIFIED.4-tool_markup_only_emits_nothing"
    assert case["input"] == "<｜DSML｜ calls></｜DSML｜ calls>"
    assert case["golden"] == []
    assert case["init"] == {
        "starting_state": "None", "tool_output_mode": "Native", "named_tool": None,
    }


def test_gpt_oss_response_applicability_is_not_derived_from_the_denylist() -> None:
    scenarios = {
        "native_unmatched_quote_then_call",
        "native_quoted_complete_call_default",
        "guided_json_orphan_tool_close_before_payload",
        "guided_json_native_parameter_object_before_payload",
        "guided_json_native_parameter_array_before_payload",
        "guided_json_native_parameter_string_before_payload",
        "guided_json_noncall_before_native_array_before_payload",
    }
    cases = build_cases("gpt_oss")
    for scenario in scenarios:
        case = cases[f"UNIFIED.{scenario}.gpt_oss"]
        assert any(event["kind"] == "tool_call" for event in case["golden"]), scenario
        assert scenario not in G.HARMONY_INAPPLICABLE_EDGE_CASES


def test_response_state_uses_only_control_marker_contracts() -> None:
    response_scenarios = {
        "reason_markup_in_arg_empty_span_then_text",
        "reason_markup_in_arg_empty_span_then_text_with_path",
        "native_quoted_control_then_call_progress",
        "prefilled_response_reasoning_markers_literal",
        "guided_json_quoted_bare_header_in_answer",
        "guided_json_quoted_bare_header_after_payload",
        "native_quoted_control_in_response",
        "native_single_quoted_word_control",
        "native_single_quote_contraction_response",
        "native_quoted_incomplete_header",
        "native_quoted_control_then_call",
        "native_unmatched_quote_then_call",
        "native_quoted_complete_call_default",
        "guided_response_quoted_control_braces_named",
        "guided_response_quoted_control_braces_required",
        "guided_json_native_parameter_object_before_payload",
        "guided_json_native_parameter_array_before_payload",
        "guided_json_native_parameter_string_before_payload",
        "guided_json_noncall_before_native_array_before_payload",
        "guided_response_native_wrapper_whitespace_before_prose",
    }
    for family in NATIVE_FAMILIES:
        cases = build_cases(family)
        response_cases = {
            case_id.split(".", 2)[1]: case
            for case_id, case in cases.items()
            if case["init"]["starting_state"] == "Response"
        }
        extra = set()
        if family in {"muse_glimmer", "muse_spark"}:
            extra.update({
                "guided_json_quoted_bare_tool_header_in_answer",
                "muse_quoted_reserved_eom_argument",
                "muse_quoted_reserved_eot_argument",
                "muse_quoted_reserved_start_argument",
                "prefilled_response_guided_closer_inside_invoke_quote",
                "guided_json_native_parameter_object_before_payload",
                "guided_json_native_parameter_array_before_payload",
            })
        if family == "kimi_k3":
            extra.update({
                "kimi_k3_direct_typed_response_recovery",
                "kimi_k3_direct_json_response_recovery",
                "kimi_k3_repeated_think_to_response_handoff",
                "kimi_k3_repeated_think_to_response_handoff_split_markers",
                "kimi_k3_orphan_response_reasoning_markers",
            })
        if family == "deepseek_v4":
            extra.add("guided_response_rejected_header_quote_ownership")
        if family == "deepseek_v41":
            extra.add("prefilled_response_guided_pending_invoke_header")
        if family == "gemma4":
            extra.add("gemma4_guided_response_extra_body_opener")
        if family == "solar_open2":
            # The low-effort prompt closes the thought, so the request starts in Response.
            extra.add("solar_open2_low_effort_response")
        if G.unified_grammar_family(family) == "qwen3":
            extra.update({
                "guided_json_native_parameter_object_before_payload",
                "guided_json_native_parameter_array_before_payload",
            })
        expected = {scenario for scenario in response_scenarios | extra
                    if family in G.scenario_families(scenario)}
        if family == "ergo":
            # Ergo fixtures enter after a prompt-opened reasoning span has
            # closed, except these explicit prefill/default-reasoning requests.
            expected = {_scenario_of(case_id, family) for case_id in cases} - {
                "prefilled_reasoning_with_tool", "prefilled_reasoning_then_text",
                "prefilled_reasoning_then_text_then_tool", "prefilled_reasoning_redundant_opener",
                "default_reasoning_without_opener", "ergo_control_releases_prior_reasoning",
            }
        if family == "gpt_oss":
            expected -= G.HARMONY_INAPPLICABLE_EDGE_CASES
            expected |= {
                scenario + "_pr424"
                for scenario, active in taxonomy.GPT_OSS_PR424_REQUEST_VARIANTS.items()
                if active and scenario in expected
            }
        assert set(response_cases) == {
            scenario for scenario in expected
            if family in G.scenario_families(scenario.removesuffix("_pr424"))
        }
        native_scenarios = {
            "native_quoted_control_in_response",
            "native_single_quoted_word_control",
            "native_single_quote_contraction_response",
            "native_quoted_incomplete_header",
            "native_quoted_control_then_call",
            "native_unmatched_quote_then_call",
            "native_quoted_complete_call_default",
            "guided_response_quoted_control_braces_named",
            "guided_response_quoted_control_braces_required",
        }
        for scenario, case in response_cases.items():
            if family == "ergo":
                _assert_input_carries_events(family, scenario, case)
                continue
            if scenario.startswith("muse_quoted_reserved_"):
                marker = {
                    "muse_quoted_reserved_eom_argument": "<|eom|>",
                    "muse_quoted_reserved_eot_argument": "<|eot|>",
                    "muse_quoted_reserved_start_argument": "<|start|>",
                }[scenario]
            elif family == "gpt_oss" and scenario == "prefilled_response_reasoning_markers_literal":
                marker = "<think>"
            elif scenario in {
                "reason_markup_in_arg_empty_span_then_text",
                "reason_markup_in_arg_empty_span_then_text_with_path",
            }:
                marker = "<think></think>answer"
            elif scenario == "native_quoted_control_then_call_progress":
                marker = G._NATIVE_QUOTED_CONTROL.get(family, "<tool_call>")
            elif scenario in native_scenarios:
                marker = G._NATIVE_QUOTED_CONTROL.get(G.unified_grammar_family(family), control_tokens(family)[2])
            elif scenario in {"kimi_k3_repeated_think_to_response_handoff",
                              "kimi_k3_repeated_think_to_response_handoff_split_markers"}:
                marker = G.k3_close("think")
            elif scenario in {"kimi_k3_direct_typed_response_recovery", "kimi_k3_direct_json_response_recovery"}:
                marker = '<|open|>call tool="lookup"'
            elif scenario == "guided_response_rejected_header_quote_ownership":
                marker = '<｜DSML｜invoke'
            elif scenario == "gemma4_guided_response_extra_body_opener":
                marker = "call:get_weather{"
            elif scenario == "solar_open2_low_effort_response":
                marker = "<|tool_call:start|>"
            elif scenario == "guided_response_native_wrapper_whitespace_before_prose":
                if family in {"muse_glimmer", "muse_spark"}:
                    marker = "<atem:invoke"
                elif family == "beam":
                    # Beam's tool header carries its recipient; the template's NAMEX
                    # placeholder never appears verbatim, so assert the routed lead.
                    marker = "<|start|>assistant to=f<|channel|>analysis <|constrain|>xml<|message|>"
                else:
                    marker = control_tokens(family)[2]
            elif family in {"muse_glimmer", "muse_spark"}:
                marker = "<|message|>"
            else:
                marker = control_tokens(family)[0]
                if family == "gpt_oss":
                    marker = marker.removeprefix("<|start|>assistant")
            assert marker in case["input"]


# --- scenario scope must be DECLARED, never inferred from a gap -----------------

def test_an_undeclared_missing_family_fails_generation():
    """An accidentally omitted family breaks generation instead of reading as n/a.

    This is the invariant a blanket `if fam not in per_fam: continue` destroyed: a
    missing input silently became an accepted skip, so real missing coverage rendered
    as the same "not applicable" cell the corpus uses for a genuine structural gap. A
    reviewer cannot tell those apart, and the whole point of the table is telling them
    apart.
    """
    scenario = (
        "deliberately_incomplete_scenario",
        "authored for one family only, WITHOUT declaring that scope",
        [],
        [{"kind": "text", "text": "x"}],
        None,
        {"muse_glimmer": ("x", G.M, G.M)},
    )
    original = list(G.EDGE)
    G.EDGE.append(scenario)
    try:
        missing = sorted(set(G.FAMILIES) - {"muse_glimmer", "muse_spark"})
        assert missing, "fixture assumes more than one family exists"
        with pytest.raises(KeyError, match="deliberately_incomplete_scenario"):
            for fam in missing:
                G.build_cases(fam)
    finally:
        G.EDGE[:] = original


def test_request_state_boundary_scenarios_generate_for_every_family():
    """The shared request-state boundaries have a family-specific input.

    Muse exercises dynamic recipient headers, while marker-pair families exercise their
    own reasoning/tool boundaries under the same request initialization. A missing
    family here would be a coverage gap, not an unsupported grammar.
    """
    scoped = {
        "guided_json_quoted_bare_header_in_answer",
        "guided_json_quoted_bare_header_after_payload",
        "guided_json_bare_tool_header_recovers_inside_a_thought",
    }
    for fam in G.GUIDED_FAMILIES:
        names = {k.split(".", 2)[1] for k in build_cases(fam)}
        present = scoped & names
        assert present == scoped, f"{fam} is missing {scoped - present}"


def test_scenario_families_matches_declared_scope():
    scoped = {
        "structured_response_after_reasoning": set(MODEL_CONTRACTS["nativeReviewFamilies"]["structured"]),
        "structured_response_reasoning_closer_in_string_after_reasoning": set(MODEL_CONTRACTS["nativeReviewFamilies"]["structured"]),
        # Beam's turn grammar requires an analysis channel before the answer.
        "structured_response_reasoning_closer_in_string": set(MODEL_CONTRACTS["nativeReviewFamilies"]["structured"]) - {"beam"},
        **{scenario: set(MODEL_CONTRACTS["nativeReviewFamilies"]["dotted"]) for scenario in G.DOTTED_NAME_SCENARIOS},
        "guided_json_quoted_bare_header_in_answer": set(G.GUIDED_FAMILIES) | set(G.NATIVE_SCENARIO_PARENTS),
        "guided_json_quoted_bare_tool_header_in_answer": {"muse_glimmer", "muse_spark"},
        "gemma4_guided_json_visible_call_prose_before_reasoning": {"gemma4"},
        "gemma4_guided_json_malformed_call_prefix_before_reasoning": {"gemma4"},
        "arg_json_null_ref": set(FAMILIES) - {"gpt_oss"},
        "arg_string_null_ref": set(FAMILIES) - {"gpt_oss"},
        "arg_null_mixed_labels": set(FAMILIES),
        "glm_ref_object": set(FAMILIES),
        "glm_ref_encoded_targets": set(FAMILIES),
        "glm_ref_json_looking_strings": set(FAMILIES),
        "glm_ref_scalar_types": set(FAMILIES),
    }
    for scenario, families in scoped.items():
        assert G.scenario_families(scenario) == families
    assert G.scenario_families("arg_string_null") == set(FAMILIES)
    assert G.scenario_families("arg_json_null") == set(FAMILIES)
    assert G.scenario_families("deepseek_v41_mixed_control_text_in_string") == set(FAMILIES)
    assert G.scenario_families("tool_only") == set(FAMILIES)


def test_default_quote_cases_emit_every_declared_registered_family():
    for scenario in G.DEFAULT_STRUCTURAL_QUOTE_CASES:
        for family in G.scenario_families(scenario):
            case = build_cases(family)[f"UNIFIED.{scenario}.{family}"]
            assert case["init"]["tool_output_mode"] == "Native"
            if family not in G.UNIFIED_FAMILIES:
                assert case["expect"]["dynamo"]["verdict"] == "diverge"
                assert case["expect"]["dynamo"]["class"] == "UNSUPPORTED"


def test_only_families_rejects_an_empty_or_unknown_scope():
    """A scope that names nothing, or names a family that does not exist, is a typo."""
    with pytest.raises(ValueError, match="declares nothing"):
        OnlyFamilies({})
    with pytest.raises(ValueError, match="do not exist"):
        OnlyFamilies({"no_such_family": ("x",)})


def test_schema_null_cases_keep_their_native_inputs_and_history():
    qwen = build_cases("qwen3")
    string = qwen["UNIFIED.arg_string_null.qwen3"]
    nullable = qwen["UNIFIED.arg_json_null.qwen3"]
    assert string["input"] == nullable["input"]
    assert string["tools"][0]["parameters"]["properties"]["city"] == {"type": "string"}
    assert nullable["tools"][0]["parameters"]["properties"]["city"] == {"type": ["string", "null"]}
    glm = build_cases("glm47")["UNIFIED.arg_string_null.glm47"]
    assert "<arg_value>null</arg_value>" in glm["input"]
    assert glm["tools"] == string["tools"]
    assert glm["golden"] == string["golden"]
    assert numbered_id("arg_string_null") == "UNIFIED.7-tool-argument-nullability-arg_string_null"
    assert numbered_id("arg_json_null") == "UNIFIED.7-tool-argument-nullability-arg_json_null"
    assert historical_unified_case_key("qwen3", "UNIFIED.qwen-1") == "UNIFIED.7-tool-argument-nullability-arg_json_null"


@pytest.mark.parametrize("family", NATIVE_FAMILIES)
@pytest.mark.parametrize("scenario,value", [("arg_json_null", None), ("arg_string_null", "null")])
def test_null_variants_preserve_the_declared_json_type(family, scenario, value):
    case = build_cases(family)[f"UNIFIED.{scenario}.{family}"]
    expected_type = "string" if value is not None else ["string", "null"]
    assert case["tools"][0]["parameters"]["properties"]["city"] == {"type": expected_type}
    assert case["golden"] == [{"kind": "tool_call", "name": "get_weather", "arguments": {"city": value}}]
    _assert_input_carries_events(family, scenario, case)
    assert "schema" in case["description"]


@pytest.mark.parametrize("scenario,value", [("arg_json_null_ref", None), ("arg_string_null_ref", "null")])
@pytest.mark.parametrize("family", [family for family in NATIVE_FAMILIES if family != "gpt_oss"])
def test_reference_goldens_use_the_tool_parameters_root(family, scenario: str, value: object) -> None:
    case = build_cases(family)[f"UNIFIED.{scenario}.{family}"]
    case["tools"] = json.loads(json.dumps(case["tools"]))
    parameters = case["tools"][0]["parameters"]
    assert parameters["properties"]["city"] == {"$ref": "#/$defs/City"}
    assert case["golden"][0]["arguments"] == {"city": value}
    assert matches_schema({"city": value}, parameters)
    _assert_input_carries_events(family, scenario, case)
    parameters["$defs"]["City"] = {"type": "integer"}
    assert not matches_schema({"city": value}, parameters)


@pytest.mark.parametrize("family", NATIVE_FAMILIES)
def test_mixed_null_fields_keep_independent_schema_types(family):
    case = build_cases(family)[f"UNIFIED.arg_null_mixed_labels.{family}"]
    arguments = case["golden"][0]["arguments"]
    assert arguments == {"label": None, "note": None, "literal": "null"}
    parameters = case["tools"][0]["parameters"]
    assert matches_schema(arguments, parameters)
    assert not matches_schema({**arguments, "literal": None}, parameters)
    _assert_input_carries_events(family, "arg_null_mixed_labels", case)


def test_qwen_reference_string_null_uses_root_schema_and_native_input() -> None:
    case = build_cases("qwen3")["UNIFIED.arg_string_null_ref.qwen3"]
    parameters = case["tools"][0]["parameters"]
    assert parameters["properties"]["city"] == {"$ref": "#/$defs/City"}
    assert parameters["$defs"]["City"] == {"type": "string"}
    assert case["golden"][0]["arguments"] == {"city": "null"}
    assert matches_schema({"city": "null"}, parameters)
    _assert_input_carries_events("qwen3", "arg_string_null_ref", case)


@pytest.mark.parametrize("scenario,label,arguments,references", [
    ("glm_ref_object", "7-glm_ref_object", {"payload": {"x": 1}},
     {"payload": "#/$defs/Payload"}),
    ("glm_ref_encoded_targets", "7-glm_ref_encoded_targets", {"space": 42, "utf8_plus": 42, "pointer": 42},
     {"space": "#/$defs/postal%20code", "utf8_plus": "#/$defs/caf%c3%a9+",
      "pointer": "#/$defs/a%7E1b%7E0c"}),
    ("glm_ref_json_looking_strings", "7-glm_ref_json_looking_strings",
     {"object_text": '{"x":1}', "array_text": '[1,2]',
      "quoted_text": '"hello"', "inline_text": '{"x":1}'},
     {key: "#/$defs/Text" for key in ("object_text", "array_text", "quoted_text")}),
    ("glm_ref_scalar_types", "7-glm_ref_scalar_types", {"count": 42, "ratio": 3.5, "flag": True, "narrowed": 42},
     {"count": "#/$defs/Integer", "ratio": "#/$defs/Number",
      "flag": "#/$defs/Boolean", "narrowed": "#/$defs/Scalar"}),
])
def test_glm_type_reference_goldens_keep_raw_refs_and_schema_valid_arguments(
    scenario: str, label: str, arguments: dict, references: dict[str, str],
) -> None:
    case = build_cases("glm47")[f"UNIFIED.{scenario}.glm47"]
    parameters = case["tools"][0]["parameters"]
    assert numbered_id(scenario) == "UNIFIED." + historical_case_label(label)
    for key, reference in references.items():
        assert parameters["properties"][key] == (
            {"$ref": reference, "type": "integer"} if key == "narrowed" else {"$ref": reference}
        )
    assert case["golden"] == [{"kind": "tool_call", "name": "capture_payload", "arguments": arguments}]
    assert matches_schema(arguments, parameters)
    _assert_input_carries_events("glm47", scenario, case)


@pytest.mark.parametrize("family", NATIVE_FAMILIES)
@pytest.mark.parametrize("scenario,key,value", [
    ("glm_ref_object", "payload", '{"x":1}'),
    ("glm_ref_encoded_targets", "pointer", "42"),
    ("glm_ref_json_looking_strings", "quoted_text", "hello"),
    ("glm_ref_scalar_types", "narrowed", "42"),
    ("unused_reference_graph_parameter_types", "count", "42"),
    ("nullable_reference_alias_literals", "const_text", None),
    ("local_schema_id_preserves_type", "count", "42"),
])
def test_reference_input_oracle_rejects_changed_golden_values(
    family: str, scenario: str, key: str, value: object,
) -> None:
    case = json.loads(json.dumps(build_cases(family)[f"UNIFIED.{scenario}.{family}"]))
    _assert_input_carries_events(family, scenario, case)
    case["golden"][0]["arguments"][key] = value
    with pytest.raises(AssertionError, match="input call differs from golden"):
        _assert_input_carries_events(family, scenario, case)


def test_reference_oracle_preserves_chained_targets_and_sibling_constraints() -> None:
    parameters = {"$defs": {"City/Type": {"type": ["string", "null"]},
                            "Alias": {"$ref": "#/$defs/City~1Type"}},
                  "properties": {"city": {"$ref": "#/$defs/Alias", "type": "string"}}}
    assert matches_schema({"city": "null"}, parameters)
    assert not matches_schema({"city": None}, parameters)


@pytest.mark.parametrize("reference", ["https://example.com/schema", "#/$defs/missing", "#/$defs/Loop"])
def test_reference_oracle_rejects_unresolved_or_cyclic_targets(reference: str) -> None:
    parameters = {"$defs": {"Loop": {"$ref": "#/$defs/Loop"}},
                  "properties": {"city": {"$ref": reference}}}
    with pytest.raises(AssertionError):
        matches_schema({"city": None}, parameters)


@pytest.mark.parametrize("family", NATIVE_FAMILIES)
@pytest.mark.parametrize("scenario", ["arg_json_null", "arg_string_null"])
def test_null_variant_contract_rejects_a_changed_schema(family, scenario):
    corpus = {name: build_cases(name) for name in NATIVE_FAMILIES}
    case = corpus[family][f"UNIFIED.{scenario}.{family}"]
    if not case["tools"]:
        pytest.skip("the preserved GPT-OSS request has no offered tool schema")
    case["tools"] = json.loads(json.dumps(case["tools"]))
    case["tools"][0]["parameters"]["properties"]["city"]["type"] = "number"
    with pytest.raises(AssertionError):
        _assert_cross_family_contract(corpus)


def test_deepseek_mixed_control_string_preserves_the_historical_id():
    family = "deepseek_v41"
    case = build_cases(family)["UNIFIED.deepseek_v41_mixed_control_text_in_string." + family]
    value = case["golden"][0]["arguments"]["x"]
    assert value == G._DS41_MIXED_STRING
    assert "<think>quoted</think>" in value
    assert '&amp; "x"' + "\\" + "\n" in value
    assert numbered_id("deepseek_v41_mixed_control_text_in_string") == "UNIFIED.7-tool-argument-text-preservation-deepseek_v41_mixed_control_text_in_string"


@pytest.mark.parametrize("family", NATIVE_FAMILIES)
def test_mixed_control_string_uses_native_markers_and_exact_string(family):
    scenarios = ["deepseek_v41_mixed_control_text_in_string"]
    if family == "gpt_oss":
        scenarios.append("deepseek_v41_mixed_control_text_in_string_pr424")
    cases = build_cases(family)
    for scenario in scenarios:
        case = cases[f"UNIFIED.{scenario}.{family}"]
        value = case["golden"][0]["arguments"]["x"]
        expected = (G._MIXED_CONTROL_STRINGS[G.unified_grammar_family(family)] if scenario.endswith("_pr424")
                    else _family_value(scenario, family))
        assert value == expected
        assert value.startswith(" ") and value.endswith("\n ")
        # These are ordinary characters in a JSON argument, not control IDs.
        reason = "<ctrl1>quoted<ctrl2>" if family == "ergo" else G.r_reason(family, "quoted")
        if family == "gpt_oss" and not scenario.endswith("_pr424"):
            reason = reason.removeprefix("<|start|>assistant")
        assert reason in value
        assert '&amp; "x"' + "\\" in value
        assert case["input"] == G.default_response_prefix(family) + G.r_tool(family, "f", "x", value, 0)


# --- generated YAML must round-trip every authored byte -------------------------

def _emitted_spec(fam: str):
    """The generated golden spec, produced and reloaded IN MEMORY.

    Never read from `conformance/unified/golden_spec/`: that whole tree is gitignored
    (`.gitignore:32`) and does not exist in a clean checkout, so a gate that reads it
    passes locally on leftover state and errors out in CI — which is to say it guards
    nothing where it matters. `emit_yaml` is tracked source, so emitting and reloading
    here tests the same emitter with no workspace dependency.
    """
    import yaml

    return yaml.safe_load(G.emit_yaml(fam))["cases"]


def test_every_authored_case_survives_emission_and_reload():
    """What the generator CONSTRUCTS is what the corpus measures.

    `input: |-` lets YAML infer a block's indentation from its first non-empty line,
    so an input that legitimately BEGINS with a space loses that byte on reload — the
    reader cannot tell content-space from indent-space. `34-guided_json_bare_tool_header_recovers_inside_a_thought` is authored with a
    leading space (the bare-header form muse accepts when the prompt consumed the
    turn's framing) and was emitted at 110 bytes and reloaded at 109. The corpus was
    scoring the parser against an input nobody wrote.

    Asserted over EVERY case and all three authored fields, not just the one that
    bit us: any future field that grows a leading-whitespace value fails here rather
    than silently measuring something else.
    """
    for fam in FAMILIES:
        loaded_cases = _emitted_spec(fam)
        for cid, case in build_cases(fam).items():
            loaded = loaded_cases[cid]
            assert loaded["input"] == case["input"], (
                f"{cid}: input changed across emission/reload — "
                f"{len(case['input'])} bytes out, {len(loaded['input'])} back"
            )
            assert loaded["golden"] == case["golden"], f"{cid}: golden changed"
            assert loaded["init"] == case["init"], f"{cid}: init changed"
            assert loaded.get("tools") == case.get("tools"), f"{cid}: tools changed"
            assert loaded.get("input_chunks") == case.get("input_chunks"), f"{cid}: chunk schedule changed"


@pytest.mark.parametrize("family", [family for family in FAMILIES if G._MANIFEST[family].get("grammar")])
def test_inherited_family_preserves_published_chunk_schedules(family):
    path = UTILS.parent / "fixtures-unified-v2" / "families" / family / "inputs_and_golden.yaml"
    historical = unified_history.load_yaml(path)["cases"]
    cases = build_cases(family)
    for record in historical.values():
        if record["lifecycle"] != "active":
            continue
        request = _without_synthetic_finish_step(record["request"])
        case = cases[f"UNIFIED.{record['scenario']}.{family}"]
        assert case.get("input_chunks") == [chunk["delta_text"] for chunk in request["chunks"]], record["scenario"]


# --- counts live where they can be checked, not in registry prose ---------------

def test_unified_case_counts_match_the_generator(authored_unified_store):
    """Native and legacy historical families retain their authored generator owner."""
    assert set(authored_unified_store.families) == set(FAMILIES)
    for family in FAMILIES:
        expected = {case["scenario"] for case in authored_unified_store.families[family].cases.values()
                    if case["lifecycle"] == "active" and case["scenario"] not in V1_SPLIT_SCENARIOS}
        actual = {_scenario_of(case_id, family) for case_id in build_cases(family)}
        assert actual == expected, family


def test_deferred_case_ids_are_not_in_the_active_taxonomy():
    deferred = {"1-2", "5-5", "6-2", "32-6", "50-1", "50-2"} | {
        f"31-{number}" for number in range(31, 41)
    }
    assert numbered_id("kimi_k3_abandoned_argument_then_retry") == "UNIFIED.kimi-abandoned_argument_then_retry"
    assert {entry[0] for entry in G.SOLAR_CASES} <= set(UNIFIED_TAX)
    assert not {f"UNIFIED.{case_id}" for case_id in deferred} & {
        numbered_id(scenario) for scenario in UNIFIED_TAX
    }


def test_kimi_k3_corpus_uses_xtml_not_kimi_k2_wire_syntax():
    forbidden = ("<think>", "</think>", "<|tool_calls_section_begin|>",
                 "<|tool_call_begin|>", "<|tool_call_argument_begin|>")
    cases = build_cases("kimi_k3")
    assert cases
    for case_id, case in cases.items():
        wire = case["input"]
        if _scenario_of(case_id, "kimi_k3") in {
            "reason_markup_in_arg_empty_span_then_text",
            "reason_markup_in_arg_empty_span_then_text_with_path",
        }:
            assert case["golden"][0]["arguments"]["content"] == "<think></think>answer"
            wire = wire.replace("<think></think>answer", "")
        leaked = [marker for marker in forbidden if marker in wire]
        assert not leaked, f"{case_id} copied Kimi K2 wire syntax: {leaked}"


def test_kimi_k3_manifest_is_canonical_and_alias_free():
    manifest = yaml.safe_load((SRC / "parser_families.yaml").read_text())
    assert "kimi_k3" in manifest["families"]
    assert "kimi_k3" in manifest["markers"]
    assert "kimi_k3" in manifest["unified"]
    assert "kimi-k3" not in manifest["families"]
    assert "kimi-k3" not in manifest["markers"]
    assert "kimi-k3" not in manifest["unified"]


def test_kimi_k3_response_framing_covers_visible_text_after_tools_and_between_calls():
    cases = build_cases("kimi_k3")
    after = cases["UNIFIED.trailing_text_after_tool.kimi_k3"]
    between = cases["UNIFIED.text_between_calls.kimi_k3"]
    assert "<|close|>tools<|sep|><|open|>response<|sep|>" in after["input"]
    assert [event["kind"] for event in after["golden"]] == ["tool_call", "text"]
    assert "<|close|>tools<|sep|><|open|>response<|sep|>" in between["input"]
    assert [event["kind"] for event in between["golden"]] == [
        "tool_call", "text", "tool_call"
    ]


def test_registry_prose_states_no_unified_case_count():
    """`parser_families.yaml` must not carry a case count.

    A number there is unverifiable against anything and drifts the moment a scenario is
    added — it claimed "all 81" while the generator emitted 86 for muse and 332 overall.
    Counts belong in the test above, where they are computed.
    """
    import re

    registry = (SRC / "parser_families.yaml").read_text()
    stale = re.findall(r"\b\d+\s+unified scenarios\b", registry)
    assert not stale, f"parser_families.yaml states a unified case count: {stale}"


# --- the corpus must be identical at EVERY layer, not just the first two --------

def _scenario_of(cid: str, fam: str) -> str:
    """`UNIFIED.<scenario>.<family>` -> `<scenario>`; anything else is already one."""
    if cid.startswith("UNIFIED.") and cid.endswith(f".{fam}"):
        return cid[len("UNIFIED.") : -(len(fam) + 1)]
    return cid


def _packed_layer(root: Path, directory: str, fam: str, field_map, scenarios):
    """Case records from a PACKAGED shard, keyed by scenario.

    The shards are tracked LFS artifacts, so this layer exists in a clean checkout. They
    are the committed form of the exploded loose tree, which means comparing against them
    checks the bytes that actually ship.
    """
    import yaml

    out = {}
    for path in sorted((root / directory / fam).glob("*.yaml")):
        doc = yaml.safe_load(path.read_bytes()) or {}
        for cid, case in (doc.get("cases") or {}).items():
            scenario = case.get("scenario") or scenarios.get(cid)
            if scenario is None:
                continue
            out.setdefault(scenario, {}).update(
                {want: case[have] for want, have in field_map.items() if have in case}
            )
    return out


@pytest.fixture(scope="module")
def authored_unified_store():
    return unified_history.load_authored_store(UTILS.parent / "fixtures-unified-v2")


def _store_resource(row):
    prefix = "conformance/fixtures-unified-v2/"
    return {**row, "path": row["path"].removeprefix(prefix),
            **({"archive": {**row["archive"], "path": row["archive"]["path"].removeprefix(prefix)}}
               if "archive" in row else {})}


def retained_unified_snapshots(store, *, families=None, source_root=None, resources=None):
    """Yield complete views of selected sparse or complete retained captures."""
    root = source_root or store.root
    if resources is None:
        catalog = json.loads((UTILS.parent / "viewer-catalog.json").read_bytes())
        resources = catalog["sources"]["unified"]
    resources = ci_coverage.select_resources(
        [row for row in resources
         if row["kind"] == "history" and row["implementation"] == "dynamo_v2"
         and (families is None or row["family"] in families)], profile="exhaustive")
    selections = {}
    for row in resources:
        selections.setdefault((row["family"], row["implementation"]), set()).add(row["version"])
    owners = unified_history.original_stores(root.parent.parent, selections)
    grouped = {}
    for resource in resources:
        prefix, _, history, capture_id = unified_history.original_capture(
            owners, resource["family"], resource["implementation"], resource["version"])
        key = prefix, resource["family"], resource["implementation"]
        _, selected = grouped.setdefault(key, (history, {}))
        selected.setdefault(capture_id, []).append(resource)
    for history, selected in grouped.values():
        for capture_id, records in history.iter_resolved_snapshots(set(selected), include_members=True):
            snapshot = history.complete_snapshot(capture_id, records=records)
            for resource in selected[capture_id]:
                yield resource, snapshot


def _materialized_unified_root(tmp_path: Path, store) -> Path:
    root = tmp_path / "unified"
    # This comparison consumes only authored inputs and GOLDEN, never capture views.
    inputs = unified_history.Store(store.root, store.families, {})
    unified_history.materialize_store(UTILS.parent / "fixtures-unified-v2", root, store=inputs)
    return root


def _taxonomy_scenarios(fam: str, store):
    """Taxonomy id (`UNIFIED.34-guided_json_bare_tool_header_recovers_inside_a_thought`) -> scenario slug, from packaged input layers.

    The golden shard keys by taxonomy id and carries no scenario field, so the mapping
    comes from the one shard holding both. A key JOIN, not a value normalization.
    """
    out = {}
    for case in store.families[fam].cases.values():
        if case["scenario"] and case["display_id"]:
            out[case["display_id"]] = case["scenario"]
    return out


def test_every_case_triple_is_identical_at_every_layer(tmp_path, authored_unified_store):
    """One corpus, every tracked representation, zero drift, across all three fields.

    Compares `(input, init, golden)` for every case of every family across the generator's
    constructed cases, the emitted-and-reloaded golden spec, and the packaged
    canonical family YAML. Only key NAMES are normalized — `assembled`
    -> `golden`, taxonomy id -> scenario slug. No byte, missing field, value, ordering or
    type is normalized away; a missing field fails by name rather than being skipped.

    Every layer read here is tracked, so this runs identically in a clean checkout. The
    previous version read `conformance/unified/`, which `.gitignore:32` excludes entirely:
    it passed locally on leftover generated state and died with `FileNotFoundError` in
    0.16s on a fresh checkout, so the corpus it was written to protect shipped unguarded.

    Why this matters at all: the emitter once ate the leading space of `34-guided_json_bare_tool_header_recovers_inside_a_thought`, the spec
    and feed carried the fix, and the loose and packaged inputs kept the pre-fix bytes
    because they had been exploded first. Every gate was green and the shipped corpus was
    wrong.
    """
    checked = 0
    store = authored_unified_store
    materialized = _materialized_unified_root(tmp_path, store)
    for fam in FAMILIES:
        spec = _emitted_spec(fam)
        scenarios = _taxonomy_scenarios(fam, store)
        packed_in = _packed_layer(materialized, "inputs", fam, {"input": "input", "init": "init"}, scenarios)
        packed_gold = _packed_layer(materialized, "golden", fam, {"golden": "assembled"}, scenarios)

        for cid, case in build_cases(fam).items():
            scenario = _scenario_of(cid, fam)
            want = {k: case[k] for k in ("input", "init", "golden")}
            layers = {
                "emitted golden spec": {k: spec[cid][k] for k in want if k in spec[cid]},
                "packaged shard": {
                    **packed_in.get(scenario, {}),
                    **packed_gold.get(scenario, {}),
                },
            }
            for layer, got in layers.items():
                for field, expected in want.items():
                    assert field in got, f"{cid}: {field} missing from the {layer} layer"
                    assert got[field] == expected, (
                        f"{cid}: {field} differs at the {layer} layer\n"
                        f"  authored: {expected!r}\n"
                        f"  {layer}: {got[field]!r}"
                    )
            checked += 1
    assert checked == sum(len(build_cases(f)) for f in FAMILIES), (
        "the gate must cover every generated case with a retained authored family"
    )


def _assert_retained_capture_coverage(captured, expected):
    assert captured, "no retained Dynamo Unified captures in history"
    assert expected <= captured, f"missing retained captures {sorted(expected - captured)}"


def _assert_reference_backfill_record(record, document, request, version):
    bound = {**record, **document.get("record_metadata", {})}
    selected = capture_stimulus.select_peer_observation(
        bound, request, implementation="dynamo_v2", version=version,
    )
    receipt = selected.get("producer_origin") or bound.get("dynamo_v2_capture_provenance")
    assert isinstance(receipt, dict), "reference backfill has no execution receipt"
    assert receipt.get("implementation") == "dynamo_v2", "reference backfill producer differs"
    assert receipt.get("version") == version, "reference backfill version differs"
    for key in ("source_sha256", "adapter_sha256", "job_sha256", "results_sha256", "cargo_lock_sha256"):
        assert re.fullmatch(r"[0-9a-f]{64}", receipt.get(key, "")), f"reference backfill has invalid {key}"
    assert selected.get("capture_input") == request, "reference backfill request differs"


def test_reference_backfills_require_request_bound_version_receipts(authored_unified_store, historical_unified_sources):
    root, resources = historical_unified_sources
    snapshots = 0
    backfills = 0
    retained_absences = []
    for resource, document in retained_unified_snapshots(authored_unified_store, source_root=root, resources=resources):
        snapshots += 1
        family = authored_unified_store.families[resource["family"]]
        version = resource["version"]
        introduced = {numbered_id(name) for name in ("unused_reference_graph_parameter_types", "nullable_reference_alias_literals", "local_schema_id_preserves_type")}
        if family.name != "glm47":
            introduced |= {numbered_id(f"glm_ref_{suffix}") for suffix in ("object", "encoded_targets", "json_looking_strings", "scalar_types")}
        if family.name == "qwen3":
            introduced.add(numbered_id("arg_string_null_ref"))
        introduced_at = (0, 7, 29) if family.name == "beam" else (0, 7, 18)
        if unified_history._capture_release_sort_key(version)[0] >= introduced_at:
            measured = {family.cases[key]["display_id"] for key in document["records"]}
            missing = introduced - measured
            if missing:
                source = retained_source_bytes(root, resource)
                assert hashlib.sha256(source).hexdigest() == resource["sha256"]
                retained_absences.append({"family": family.name, "version": version, "missing": sorted(missing), "source_sha256": resource["sha256"]})
            continue
        for case_id, record in document["records"].items():
            case = family.cases[case_id]
            if case["display_id"] in introduced:
                value, metadata = unified_history.materialized_record(case, record["value"])
                _assert_reference_backfill_record(value, metadata, case["request"], version)
                backfills += 1
    assert snapshots > 0
    print(f"reference history qualification passed: {snapshots} Dynamo snapshots, {backfills} request-bound backfill records")
    print("retained reference absences (backfill deferred): " + json.dumps(retained_absences, sort_keys=True))

@pytest.mark.parametrize("corruption", [None, "receipt", "producer", "version", "request", "results"])
def test_reference_backfill_binding_rejects_unproven_older_results(corruption):
    request = capture_stimulus.capture_input(next(iter(build_cases("qwen3").values())))
    record = {"capture_input": deepcopy(request), "unavailable": "unsupported request mode"}
    receipt = {"implementation": "dynamo_v2", "version": "0.1.0",
               **{key: "a" * 64 for key in ("source_sha256", "adapter_sha256", "job_sha256", "results_sha256", "cargo_lock_sha256")}}
    document = {"record_metadata": {"dynamo_v2_capture_provenance": receipt}}
    if corruption == "receipt":
        document.clear()
    elif corruption == "producer":
        receipt["implementation"] = "dynamo_v1"
    elif corruption == "version":
        receipt["version"] = "0.1.1"
    elif corruption == "request":
        record["capture_input"]["input"] += "altered request"
    elif corruption == "results":
        receipt.pop("results_sha256")
    if corruption is None:
        _assert_reference_backfill_record(record, document, request, "0.1.0")
    else:
        with pytest.raises(AssertionError, match="reference backfill"):
            _assert_reference_backfill_record(record, document, request, "0.1.0")


def test_latest_unified_captures_cover_the_current_corpus(authored_unified_store):
    store = authored_unified_store
    captured = set()
    root = UTILS.parent / "fixtures-unified-v2"
    latest, _ = unified_history.selected_materialization_store(root, ["latest:dynamo_v2"])
    for family, records in latest.native_latest.items():
        for case_id in records:
            case = store.families[family].cases[case_id]
            case_key = case["display_id"] or case["historical_ids"][0]
            captured.add((family, historical_unified_case_key(family, case_key)))
    expected = {
        (family, numbered_id(_scenario_of(case_id, family)))
        for family in NATIVE_FAMILIES for case_id in build_cases(family)
    }
    _assert_retained_capture_coverage(captured, expected)


def test_retained_capture_coverage_rejects_one_missing_case():
    expected = {("qwen3", "UNIFIED.1-tool_only"), ("qwen3", "UNIFIED.32-guided_json_native_markup_only")}
    with pytest.raises(AssertionError, match="missing retained captures"):
        _assert_retained_capture_coverage(expected - {("qwen3", "UNIFIED.32-guided_json_native_markup_only")}, expected)


def _family_value(scenario, family):
    family = G.unified_grammar_family(family)
    if scenario == "gpt_oss_quoted_call_header_then_visible_prose":
        if family == "gpt_oss":
            return GPT_OSS_RECOVERY_ORACLES[scenario][1][0]["text"]
        return None
    if scenario == "guided_json_noncall_before_native_array_before_payload":
        return "{}" + _family_value("guided_json_native_parameter_array_before_payload", family)
    reason_open, reason_close, _, _ = control_tokens(family)
    marker = G._NATIVE_QUOTED_CONTROL.get(family, control_tokens(family)[2])
    if family == "beam":
        # Beam's markers are special tokens, so a quotation never keeps one literal
        # (UNIFIED_CASES.md P6): the prose before the quote stays and the quoted header
        # is framing. The authored beam goldens therefore end at the opening quote.
        beam_quoted = {
            "native_quoted_control_in_response": 'The literal "',
            "native_quoted_control_in_reasoning": 'The literal "',
            "native_quoted_control_then_call": 'The literal "',
            "native_single_quoted_word_control": "The literal 'example ",
            "native_single_quote_contraction_response": "The literal 'doesn't ",
            "native_single_quote_contraction_reasoning": "The literal 'doesn't ",
            "native_quoted_incomplete_header": "The literal `",
        }
        if scenario in beam_quoted:
            return beam_quoted[scenario]
    if scenario in {
        "native_quoted_control_in_response",
        "native_quoted_control_in_reasoning",
        "native_quoted_control_then_call",
    }:
        return 'The literal "'
    if scenario == "native_single_quoted_word_control":
        return "The literal 'example "
    if scenario in {
        "native_single_quote_contraction_response",
        "native_single_quote_contraction_reasoning",
    }:
        return "The literal 'doesn't "
    if scenario in {
        "guided_quoted_reasoning_closer_named",
        "guided_quoted_reasoning_closer_required",
    }:
        return "The literal 'doesn't "
    if scenario in {
        "quoted_name_backtick_nonpossessive_some",
        "quoted_name_backtick_nonpossessive_s_name",
        "quoted_name_double_quote_nonpossessive_some",
        "quoted_name_double_quote_nonpossessive_s_name",
    }:
        quote = "`" if scenario.startswith("quoted_name_backtick_") else '"'
        word = "some" if scenario.endswith("_some") else "s_name"
        return f"{quote}load_config{quote}'{word} "
    if scenario in {
        "guided_response_quoted_control_braces_named",
        "guided_response_quoted_control_braces_required",
    }:
        if family in {"beam", "gpt_oss", "kimi_k3"}:
            return 'The literal "'
        return ('The literal "assistant to=get_weather{ example }" stays visible. '
                if family in {"muse_glimmer", "muse_spark"}
                else 'The literal "{ example }" stays visible. ')
    if scenario == "native_quoted_incomplete_header":
        return "The literal `"
    if scenario == "deepseek_v41_mixed_control_text_in_string":
        if family == "gpt_oss":
            implicit = reason_open.removeprefix("<|start|>assistant")
            return f' {implicit}quoted{reason_close} <|start|> <|message|> <|call|> <|return|> &amp; "x"\\\n '
        return G._MIXED_CONTROL_STRINGS[G.unified_grammar_family(family)]
    if scenario == "arg_marker_in_string":
        close = {
            "beam": "<|call|>",
            "deepseek_v4": "</｜DSML｜invoke>",
            "deepseek_v41": "</｜DSML｜ invoke>",
            "ergo": "<ctrl4>",
            "gemma4": "}<tool_call|>",
            "glm47": "</tool_call>",
            "hermes": "</tool_call>",
            "kimi_k2": "<|tool_call_end|>",
            "kimi_k3": "<|close|>call<|sep|>",
            "mistral_4": "[TOOL_CALLS]",
            "solar_open2": "<|tool_call:end|>",
            "muse_glimmer": "</atem:function_calls>",
            "muse_spark": "</atem:function_calls>",
            "gpt_oss": "<|call|>",
            "qwen3": "</tool_call>",
            "minimax_m3": "]<]minimax[>[</tool_call>",
        }[family]
        return f"git log {close} --oneline"
    if scenario in {"reason_markup_in_arg", "reason_markup_in_arg_with_text"}:
        if family == "gpt_oss":
            return "<|start|>assistant<|channel|>analysis<|message|>secret<|end|>"
        return ("to=self<|message|>reconsider" if family in {"muse_glimmer", "muse_spark"}
                else f"{reason_open}reconsider{reason_close}")
    if scenario == "guided_json_marker_inside_argument":
        return reason_close
    if scenario == "gpt_oss_control_marker_inside_argument_string":
        return {
            "deepseek_v4": '<think></think><｜DSML｜tool_calls><｜DSML｜invoke name="lookup"><｜DSML｜parameter name="q" string="true"></｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls><｜DSML｜</｜DSML｜',
            "deepseek_v41": '<think></think><｜DSML｜ calls><｜DSML｜ invoke name="lookup"><｜DSML｜ parameter name="q" string="true"></｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls><｜DSML｜</｜DSML｜',
            "gpt_oss": "<|start|><|channel|><|constrain|><|message|><|end|><|return|><|call|>",
            "kimi_k2": "<think></think><|tool_calls_section_begin|><|tool_call_begin|><|tool_call_argument_begin|><|tool_call_end|><|tool_calls_section_end|>",
            "kimi_k3": "<|open|><|sep|><|close|><|end_of_msg|>",
            "mistral_4": "[TOOL_CALLS][ARGS][CALL_ID][THINK][/THINK]",
        }[family]
    if scenario == "gpt_oss_quoted_message_header_literal":
        return {
            "gpt_oss": "<|call|><|start|>assistant<|channel|>final<|message|>literal<|return|>",
            "muse_glimmer": "<|eom|><|start|>assistant to=user<|message|>literal<|eom|>",
            "muse_spark": "<|eom|><|start|>assistant to=user<|message|>literal<|eom|>",
            "kimi_k3": "<|close|>call<|sep|><|open|>response<|sep|>literal<|close|>response<|sep|>",
            "mistral_4": "[TOOL_CALLS]literal[ARGS]{}",
        }[family]
    quoted = {
        "guided_json_quoted_bare_header_in_answer": "self",
        "guided_json_quoted_bare_tool_header_in_answer": "get_weather",
        "guided_json_quoted_bare_header_after_payload": "self",
    }
    if scenario in quoted:
        recipient = quoted[scenario]
        if family == "gpt_oss":
            reason_open = reason_open.removeprefix("<|start|>assistant")
        if family == "kimi_k3":
            return f"I mean {recipient} literal"
        return (f"I mean to={recipient}literal" if family in {"muse_glimmer", "muse_spark"}
                else f"I mean {reason_open}{recipient} literal{reason_close}")
    if scenario == "guided_json_narrated_invoke_in_reasoning":
        # Beam: the narrated tool header is a framed `<|start|>` that ends the open
        # thought, so the words after it are not reasoning (class F divergence).
        return "I'll use " if family == "beam" else "I'll use  next"
    if scenario == "orphan_close_after_prose":
        return "I will check that. "
    if scenario in {
        "prefilled_response_reasoning_markers_literal",
        "guided_json_native_parameter_object_before_payload",
        "guided_json_native_parameter_array_before_payload",
        "guided_json_native_parameter_string_before_payload",
    }:
        if scenario.startswith("guided_json_native_parameter_") and family not in {"qwen3", "muse_glimmer", "muse_spark", "kimi_k3"}:
            return f"I mean {reason_open}self literal{reason_close}"
        suffix = " then a call" if scenario == "prefilled_response_reasoning_markers_literal" else ""
        if family == "gpt_oss" and scenario == "prefilled_response_reasoning_markers_literal":
            return "<think>literal</think> then a call"
        if family == "kimi_k3" and scenario.startswith("guided_json_native_parameter_"):
            return "I mean self literal"
        if family in {"beam", "kimi_k3"} and scenario == "prefilled_response_reasoning_markers_literal":
            # Both parsers consume native analysis controls under Response and
            # retain their body as visible text.
            return "literal then a call"
        return ("to=selfliteral" if family in {"muse_glimmer", "muse_spark"}
                else f"{reason_open}literal{reason_close}") + suffix
    return None


def _logical_events(scenario, family, events):
    """Replace only the authored family-marker value, never event kinds or keys."""
    family_value = _family_value(scenario, family)
    out = json.loads(json.dumps(events))
    if family_value is not None:
        matches = 0
        for event in out:
            if event.get("text") == family_value:
                event["text"] = "FAMILY_MARKER_VALUE"
                matches += 1
            for key, value in event.get("arguments", {}).items():
                if value == family_value:
                    event["arguments"][key] = "FAMILY_MARKER_VALUE"
                    matches += 1
        assert matches == 1, (scenario, family, "wrong marker role or payload", events)
    return out


def _json_values(raw, *, exact_numbers=False):
    decoder = json.JSONDecoder(parse_float=Decimal if exact_numbers else float)
    values = []
    for at, char in enumerate(raw):
        if char not in "[{":
            continue
        try:
            value, _ = decoder.raw_decode(raw[at:])
        except json.JSONDecodeError:
            continue
        values.append(value)
    return values


def _parse_gemma_value(raw, index=0, *, exact_numbers=False):
    while index < len(raw) and raw[index].isspace():
        index += 1
    if raw.startswith('<|"|>', index):
        start = index + len('<|"|>')
        end = raw.find('<|"|>', start)
        assert end >= 0, ("unterminated Gemma string", raw)
        return raw[start:end], end + len('<|"|>')
    if index < len(raw) and raw[index] in "{[":
        opener = raw[index]
        closer = "}" if opener == "{" else "]"
        index += 1
        values = {} if opener == "{" else []
        while True:
            while index < len(raw) and (raw[index].isspace() or raw[index] == ","):
                index += 1
            if index < len(raw) and raw[index] == closer:
                return values, index + 1
            if opener == "{":
                key = re.match(r"[A-Za-z0-9_.-]+", raw[index:])
                assert key is not None, ("invalid Gemma object key", raw[index:])
                index += key.end()
                assert index < len(raw) and raw[index] == ":", ("missing Gemma key separator", raw)
                value, index = _parse_gemma_value(raw, index + 1, exact_numbers=exact_numbers)
                values[key[0]] = value
            else:
                value, index = _parse_gemma_value(raw, index, exact_numbers=exact_numbers)
                values.append(value)
    token = re.match(r"(?:true|false|null|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", raw[index:])
    assert token is not None, ("unsupported Gemma value", raw[index:])
    return json.loads(token[0], parse_float=Decimal if exact_numbers else float), index + token.end()


def _fixture_property_schema(parameters, key, root=None, references=()):
    root = parameters if root is None else root
    if key in parameters.get("properties", {}):
        return parameters["properties"][key]
    if "$ref" in parameters:
        reference = parameters["$ref"]
        assert reference not in references, ("cyclic fixture root reference", reference)
        return _fixture_property_schema(
            _local_reference(root, reference), key, root, references + (reference,)
        )
    for keyword in ("allOf", "anyOf", "oneOf"):
        found = [_fixture_property_schema(branch, key, root, references) for branch in parameters.get(keyword, [])]
        found = [schema for schema in found if schema]
        if found:
            return found[0] if len(found) == 1 else {keyword: found}
    return {}


def _m3_input_calls(raw, tools, *, exact_numbers=False):
    """Read complete authored tags independently of the Rust recovery scanner.

    This intentionally handles fixture grammar only. A malformed or unfinished
    node is not treated as evidence for a complete expected call.
    """
    ns = "]<]minimax[>["
    header = re.compile(re.escape(ns) + r'<invoke name="([^"]+)">')
    opener = re.compile(re.escape(ns) + r'<([^<>/\s]+)>')

    def node(at, schema, root):
        match = opener.match(raw, at)
        if match is None:
            return None
        key = match[1]
        at = match.end()
        close = ns + f"</{key}>"
        declared = schema.get("type")
        string = declared == "string" or isinstance(declared, list) and "string" in declared
        if not string and opener.match(raw, at):
            values = {}
            items = []
            while not raw.startswith(close, at):
                child_match = opener.match(raw, at)
                if child_match is None:
                    return None
                child_schema = schema.get("items", {}) if declared == "array" else _fixture_property_schema(schema, child_match[1])
                child = node(at, child_schema, root)
                if child is None:
                    return None
                child_key, value, at = child
                values[child_key] = value
                items.append(value)
            value = items if declared == "array" else values
        else:
            end = raw.find(close, at)
            if end < 0:
                return None
            value = raw[at:end]
            at = end
            if declared == "array" and not value.startswith("["):
                schema = schema.get("items", {})
            if value == "null" and matches_schema(None, schema, root):
                value = None
            elif not matches_schema(value, schema, root):
                try:
                    decoded = json.loads(value, parse_float=Decimal if exact_numbers else float)
                except json.JSONDecodeError:
                    pass
                else:
                    if matches_schema(decoded, schema, root):
                        value = decoded
        return key, value, at + len(close)

    calls = []
    cursor = 0
    while match := header.search(raw, cursor):
        name = match[1]
        root = next((tool.get("parameters", {}) for tool in tools if tool["name"] == name), {})
        arguments = {}
        cursor = match.end()
        while parameter := opener.match(raw, cursor):
            parsed = node(cursor, _fixture_property_schema(root, parameter[1]), root)
            if parsed is None:
                break
            key, value, cursor = parsed
            if key in arguments:
                previous = arguments[key]
                arguments[key] = (previous if isinstance(previous, list) else [previous]) + [value]
            else:
                arguments[key] = value
        calls.append({"kind": "tool_call", "name": name, "arguments": arguments})
    return calls


def _atem_parameter_end(raw, value_start):
    # Independently decode a JSON value before looking for its XML closer;
    # otherwise this fixture validator repeats the parser's quoted-closer bug.
    minimum = value_start
    at = value_start + len(raw[value_start:]) - len(raw[value_start:].lstrip())
    if raw[at:at + 1] in {"{", "[", '"'}:
        try:
            _, minimum = json.JSONDecoder().raw_decode(raw, at)
        except json.JSONDecodeError:
            pass
    return raw.find("</atem:parameter>", minimum)


def _native_input_calls(family, raw, tools=(), *, exact_numbers=False):
    """Read authored complete argument fields, not runtime recovery decisions.

    This fixture-only projection ignores invoke EOF policy: a syntactically present
    body is not evidence that the parser must dispatch it. The caller keeps DSML's
    empty-output EOF contract separate.
    """
    assert family != "ergo", "Ergo calls require admitted token provenance, not bare JSON text"
    if family == "hermes":
        decoder = json.JSONDecoder(parse_float=Decimal if exact_numbers else float)
        calls = []
        cursor = 0
        while (start := raw.find("<tool_call>", cursor)) >= 0:
            at = start + len("<tool_call>")
            at += len(raw[at:]) - len(raw[at:].lstrip())
            if not raw.startswith("{", at):
                cursor = at
                continue
            try:
                envelope, end = decoder.raw_decode(raw, at)
            except json.JSONDecodeError:
                cursor = at
                continue
            cursor = end
            if isinstance(envelope, dict) and isinstance(envelope.get("name"), str):
                arguments = envelope.get("arguments", envelope.get("parameters", {}))
                if isinstance(arguments, dict):
                    calls.append({"kind": "tool_call", "name": envelope["name"], "arguments": arguments})
        return calls
    if family == "minimax_m3":
        return _m3_input_calls(raw, tools, exact_numbers=exact_numbers)
    if family == "glm47":
        calls = []
        cursor = 0
        while True:
            header = re.search(
                r'(?:<tool_call>|\A)([A-Za-z0-9_.-]+)(?=<arg_key>|</tool_call>)',
                raw[cursor:],
            )
            if header is None:
                return calls
            name = header[1]
            at = cursor + header.end()
            arguments = {}
            duplicate_key = False
            while raw.startswith("<arg_key>", at):
                key_end = raw.find("</arg_key>", at)
                assert key_end >= 0, (family, "unterminated argument key", raw)
                key = raw[at + len("<arg_key>"):key_end]
                value_start = key_end + len("</arg_key>")
                if raw.startswith("<arg_key>", value_start):
                    # A missing middle value does not consume the next pair.
                    at = value_start
                    continue
                assert raw.startswith("<arg_value>", value_start), (
                    family, "missing argument value", raw,
                )
                value_start += len("<arg_value>")
                value_end = raw.find("</arg_value>", value_start)
                if value_end < 0:
                    break
                duplicate_key |= key in arguments
                arguments[key] = raw[value_start:value_end]
                at = value_end + len("</arg_value>")
            if not duplicate_key:
                calls.append({"kind": "tool_call", "name": name, "arguments": arguments})
            outer_end = raw.find("</tool_call>", at)
            if outer_end < 0:
                return calls
            cursor = outer_end + len("</tool_call>")

    if family == "mistral_4":
        # A call is `[TOOL_CALLS]NAME[CALL_ID]ID[ARGS]{json}` with any run of `[CALL_ID]ID`
        # and `[ARGS]` separators; a missing or unparseable body is `{}`.
        header = re.compile(r"\[TOOL_CALLS\]([^\[{]*)(?:\[CALL_ID\][^\[{]*|\[ARGS\])*\s*")
        decoder = json.JSONDecoder(parse_float=Decimal if exact_numbers else float)
        calls = []
        cursor = 0
        while match := header.search(raw, cursor):
            cursor = match.end()
            try:
                arguments, cursor = decoder.raw_decode(raw, match.end())
            except json.JSONDecodeError:
                arguments = {}
            calls.append({"kind": "tool_call", "name": match[1].strip(), "arguments": arguments})
        return calls

    if family == "solar_open2":
        # Independent authoring-contract decoder for the Solar wire (not the parser):
        # `<|tool_call:start|>NAME\n` then `<|tool_arg:start|>KEY<|tool_arg:value|>VALUE<|tool_arg:end|>`
        # triples, each optionally followed by newlines. A value runs to its own
        # `<|tool_arg:end|>`, so call markers inside it are data. Values stay literal
        # text; the caller types them against the offered schema.
        opener, key_open, separator, value_end = (
            "<|tool_call:start|>", "<|tool_arg:start|>", "<|tool_arg:value|>", "<|tool_arg:end|>")
        calls = []
        cursor = 0
        while (start := raw.find(opener, cursor)) >= 0:
            line_end = raw.find("\n", start)
            if line_end < 0:
                return calls
            # An opener inside an unfinished header line starts a new call there.
            name = raw[start + len(opener):line_end].rsplit(opener, 1)[-1].strip()
            at = line_end + 1
            arguments = {}
            while raw.startswith(key_open, at):
                split = raw.find(separator, at)
                # A key ends at its separator; a triple missing one is not an argument.
                if split < 0 or 0 <= raw.find(value_end, at) < split:
                    break
                end = raw.find(value_end, split)
                if end < 0:
                    break
                arguments[raw[at + len(key_open):split]] = raw[split + len(separator):end]
                at = end + len(value_end)
                at += len(raw[at:]) - len(raw[at:].lstrip("\n"))
            calls.append({"kind": "tool_call", "name": name, "arguments": arguments})
            cursor = at
        return calls

    if family == "beam":
        # Independent authoring-contract decoder for the Beam wire (not the parser):
        # only a `to=NAME` header on the `analysis` channel is a tool call; its body
        # runs to the next framed header. Values keep their literal bytes, with the
        # one LF the renderer frames each edge with removed; no typing.
        header = re.compile(
            r'<\|start\|>assistant to=([A-Za-z_][A-Za-z0-9_.\-]*)<\|channel\|>analysis'
            r'(?: <\|constrain\|>[A-Za-z0-9]+)?<\|message\|>'
        )
        # The reference tag rule: a value runs to the FIRST `</rfl:parameter>`, so an
        # embedded header is value data. Parameters are read in sequence after the
        # header; anything else (a terminator, a new header, EOF) ends the body.
        parameter = re.compile(r'\s*<rfl:parameter name="([^"]+)">(.*?)</rfl:parameter>', re.S)
        calls = []
        for match in header.finditer(raw):
            at = match.end()
            arguments = {}
            while True:
                item = parameter.match(raw, at)
                if item is None:
                    break
                arguments[item[1]] = item[2].removeprefix("\n").removesuffix("\n")
                at = item.end()
            calls.append({"kind": "tool_call", "name": match[1], "arguments": arguments})
        return calls

    family = G.unified_grammar_family(family)
    if family == "gpt_oss":
        calls = []
        decoder = json.JSONDecoder(parse_float=Decimal if exact_numbers else float)
        endings = ("<|call|>", "<|end|>", "<|return|>")
        owned_until = 0
        headers = re.finditer(
            r"(?:<\|start\|>assistant|<\|channel\|>|\A(?=\s*to=functions\.))(?P<header>.*?)<\|message\|>",
            raw,
            re.S,
        )
        for header in headers:
            if header.start() < owned_until:
                continue
            recipient = re.search(r"\bto=functions\.([\w.-]+)", header["header"])
            if recipient is None:
                continue
            name = recipient[1]
            body_start = header.end()
            at = body_start + len(raw[body_start:]) - len(raw[body_start:].lstrip())
            if raw.startswith(endings, at):
                calls.append({"kind": "tool_call", "name": name, "arguments": {}})
                continue
            try:
                arguments, end = decoder.raw_decode(raw, at)
            except json.JSONDecodeError:
                continue
            owned_until = end
            if not isinstance(arguments, dict) or not raw[end:].lstrip().startswith(endings):
                continue
            calls.append({"kind": "tool_call", "name": name, "arguments": arguments})
        return calls

    headers = {
        "deepseek_v4": r'<｜DSML｜invoke name="([^"]+)">',
        "deepseek_v41": r'<｜DSML｜ invoke name="([^"]+)">',
        "qwen3": r'<function=([^>]+)>',
        "muse_glimmer": r'<atem:invoke name="([^"]+)">',
        "muse_spark": r'<atem:invoke name="([^"]+)">',
        "gemma4": r'call:([\w.-]+)\{',
        "kimi_k2": r'<\|tool_call_begin\|>(?:functions\.)?([\w.-]+):\d+<\|tool_call_argument_begin\|>',
        "kimi_k3": r'<\|open\|>\s*call tool="([^"]+)" index="\d+"\s*<\|sep\|>',
    }
    if family in {"deepseek_v4", "deepseek_v41"}:
        gap = " " if family == "deepseek_v41" else ""
        invocation_end = f"</｜DSML｜{gap}invoke>"
        parameter_pattern = re.compile(
            rf'<｜DSML｜{gap}parameter name="([^"]+)" string="(true|false)">(.*?)</｜DSML｜{gap}parameter>',
            re.S,
        )
        decoder = json.JSONDecoder(parse_float=Decimal if exact_numbers else float)
        calls = []
        cursor = 0
        while match := re.search(headers[family], raw[cursor:]):
            name = match[1]
            body_start = cursor + match.end()
            start = body_start + len(raw[body_start:]) - len(raw[body_start:].lstrip())
            try:
                value, end = decoder.raw_decode(raw, start)
            except json.JSONDecodeError:
                value = None
            else:
                suffix = raw[end:]
                closer_start = end + len(suffix) - len(suffix.lstrip())
                if isinstance(value, dict) and raw.startswith(invocation_end, closer_start):
                    cursor = closer_start + len(invocation_end)
                    calls.append({"kind": "tool_call", "name": name, "arguments": value})
                    continue

            arguments = {}
            body_cursor = body_start
            while True:
                body_end = raw.find(invocation_end, body_cursor)
                parameter = parameter_pattern.search(raw, body_cursor)
                if parameter and (body_end < 0 or parameter.start() < body_end):
                    key, is_string, value = parameter.groups()
                    arguments[key] = value if is_string == "true" else json.loads(
                        value, parse_float=Decimal if exact_numbers else float
                    )
                    body_cursor = parameter.end()
                    continue
                cursor = len(raw) if body_end < 0 else body_end + len(invocation_end)
                break
            calls.append({"kind": "tool_call", "name": name, "arguments": arguments})
        return calls

    found = list(re.finditer(headers[family], raw))
    calls = []
    for index, match in enumerate(found):
        body = raw[match.end():found[index + 1].start() if index + 1 < len(found) else len(raw)]
        # Muse parameters own nested invocation-shaped text. The independent
        # fixture projection must not clip an outer argument at an inner header.
        if family in {"muse_glimmer", "muse_spark"}:
            tail = raw[match.end():]
            cursor = 0
            while True:
                close = tail.find("</atem:invoke>", cursor)
                parameter = re.search(r'<atem:parameter name="[^"]+">', tail[cursor:])
                if parameter is None or (close >= 0 and close < cursor + parameter.end()):
                    body = tail[:close] if close >= 0 else tail
                    break
                value_start = cursor + parameter.end()
                end = _atem_parameter_end(tail, value_start)
                if end < 0:
                    body = tail
                    break
                cursor = end + len("</atem:parameter>")
        arguments = {}
        if G.unified_grammar_family(family) == "qwen3":
            # The generator frames values with one newline; payload whitespace is data.
            arguments = {key: value.removeprefix("\n").removesuffix("\n")
                         for key, value in re.findall(r'<parameter=([^>]+)>(.*?)</parameter>', body, re.S)}
        elif family in {"muse_glimmer", "muse_spark"}:
            cursor = 0
            while parameter := re.search(r'<atem:parameter name="([^"]+)">', body[cursor:]):
                key = parameter[1]
                value_start = cursor + parameter.end()
                end = _atem_parameter_end(body, value_start)
                if end < 0:
                    break
                value = body[value_start:end]
                cursor = end + len("</atem:parameter>")
                try:
                    arguments[key] = json.loads(
                        value, parse_float=Decimal if exact_numbers else float
                    )
                except json.JSONDecodeError:
                    arguments[key] = value
        elif family == "gemma4":
            arguments, _ = _parse_gemma_value("{" + body, exact_numbers=exact_numbers)
        elif family == "kimi_k2":
            start = len(body) - len(body.lstrip(" \t\r\n"))
            decoder = json.JSONDecoder(parse_float=Decimal if exact_numbers else float)
            try:
                arguments, _ = decoder.raw_decode(body, start)
            except json.JSONDecodeError:
                # Kimi K2 preserves a named malformed JSON call as empty arguments.
                arguments = {}
        else:
            pattern = (r'<\|open\|>\s*argument key="([^"]+)" type="([^"]+)"\s*<\|sep\|>(.*?)'
                       r'<\|close\|>\s*argument\s*<\|sep\|>'
                       r'(?=\s*(?:<\|open\|>\s*argument key="[^"]+" type="[^"]+"\s*<\|sep\|>|<\|close\|>\s*(?:call|tools)\s*<\|sep\|>|$))')
            for key, kind, value in re.findall(pattern, body, re.S):
                arguments[key] = value if kind == "string" else json.loads(
                    value, parse_float=Decimal if exact_numbers else float
                )
            if not arguments and not re.search(r'<\|close\|>\s*call\s*<\|sep\|>', body):
                response_terminated = (r'<\|open\|>\s*argument key="([^"]+)" type="([^"]+)"\s*<\|sep\|>(.*?)'
                                       r'<\|close\|>\s*argument\s*<\|sep\|>(?=\s*<\|open\|>\s*response\s*<\|sep\|>)')
                for key, kind, value in re.findall(response_terminated, body, re.S):
                    arguments[key] = value if kind == "string" else json.loads(value)
            if not arguments and re.match(r'<\|open\|>\s*json ', body):
                values = _json_values(body, exact_numbers=exact_numbers)
                if values:
                    arguments = values[0]
        calls.append({"kind": "tool_call", "name": match[1], "arguments": arguments})
    return calls


@pytest.mark.parametrize("header", [
    "<|start|>assistant to=functions.lookup<|channel|>commentary",
    "<|channel|>commentary to=functions.lookup",
    " to=functions.lookup<|channel|>commentary <|constrain|>json",
])
@pytest.mark.parametrize("end", ["<|call|>", "<|end|>", "<|return|>"])
def test_harmony_fixture_projection_keeps_header_and_boundary_variants(header, end):
    raw = header + '<|message|>{"q":"x"}' + end
    assert _native_input_calls("gpt_oss", raw) == [
        {"kind": "tool_call", "name": "lookup", "arguments": {"q": "x"}}
    ]


def test_harmony_fixture_projection_keeps_plaintext_and_quoted_headers_as_data():
    assert _native_input_calls("gpt_oss", "to=functions.lookup ordinary prose") == []
    quoted = '<|start|>assistant to=functions.fake<|message|>{}<|call|>'
    arguments = {"q": quoted}
    raw = '<|start|>assistant to=functions.lookup<|message|>' + json.dumps(arguments) + '<|call|>'
    assert _native_input_calls("gpt_oss", raw) == [
        {"kind": "tool_call", "name": "lookup", "arguments": arguments}
    ]


@pytest.mark.parametrize(("family", "invocation_start", "fake_invocation", "invocation_end"), [
    ("deepseek_v4", '<｜DSML｜invoke name="inspect">', '<｜DSML｜invoke name="fake">', "</｜DSML｜invoke>"),
    ("deepseek_v41", '<｜DSML｜ invoke name="inspect">', '<｜DSML｜ invoke name="fake">', "</｜DSML｜ invoke>"),
])
def test_deepseek_json_body_projection_keeps_marker_text_inside_json_data(
    family, invocation_start, fake_invocation, invocation_end
):
    marker_text = f"literal {fake_invocation} and {invocation_end}"
    valid = invocation_start + json.dumps({"value": marker_text}) + invocation_end
    malformed = invocation_start + '{"ok":true} trailing text' + invocation_end

    assert _native_input_calls(family, valid) == [{
        "kind": "tool_call",
        "name": "inspect",
        "arguments": {"value": marker_text},
    }]
    assert _native_input_calls(family, malformed) == [{
        "kind": "tool_call",
        "name": "inspect",
        "arguments": {},
    }]


@pytest.mark.parametrize("header,name", [
    ("functions.:17", "functions."), ("functions.functions.:17", "functions."),
    ("f:0", "f"), ("functions.f:0", "f"), ("functions..:0", "."),
])
def test_kimi_k2_fixture_projection_preserves_optional_prefix_names(header, name):
    raw = f"<|tool_call_begin|>{header}<|tool_call_argument_begin|>{{}}<|tool_call_end|>"
    assert _native_input_calls("kimi_k2", raw) == [{"kind": "tool_call", "name": name, "arguments": {}}]


def test_kimi_k2_fixture_projection_rejects_an_empty_name():
    raw = "<|tool_call_begin|>:17<|tool_call_argument_begin|>{}<|tool_call_end|>"
    assert _native_input_calls("kimi_k2", raw) == []


def test_kimi_k2_fixture_projection_skips_framing_whitespace_without_trimming_values():
    value = " \n\tinside \r\n"
    body = json.dumps({"q": value})
    raw = "<|tool_call_begin|>functions.lookup:0<|tool_call_argument_begin|> \n\t" + body + "<|tool_call_end|>"
    assert _native_input_calls("kimi_k2", raw) == [
        {"kind": "tool_call", "name": "lookup", "arguments": {"q": value}},
    ]


def _assert_malformed_recovery(family, case):
    family = G.unified_grammar_family(family)
    if family == "ergo":
        assert len(case["input_chunks"]) == 1, "retained Ergo recovery request uses one authored chunk"
        _assert_input_carries_events(family, "malformed_json_then_two_valid_calls", case)
        echoes = [{"kind": "tool_call", "name": "echo", "arguments": {"value": value}} for value in ("é", "Café")]
        assert case["golden"] == [
            {"kind": "tool_call", "name": "bad", "arguments": {"value": '{"x":"unfinished'}},
        ] + echoes
        return echoes
    raw = case["input"]
    assert case["input_chunks"] == [raw]
    assert case["init"] == {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None}
    openers = {
        "kimi_k2": "<|tool_call_begin|>functions.echo:",
        "kimi_k3": '<|open|>call tool="echo"',
        "qwen3": "<tool_call>\n<function=echo>",
        "glm47": "<tool_call>echo",
        "hermes": '<tool_call>{"name":"echo"',
        "deepseek_v4": '<｜DSML｜invoke name="echo">',
        "deepseek_v41": '<｜DSML｜ invoke name="echo">',
        "gemma4": "<|tool_call>call:echo{",
        "mistral_4": "[TOOL_CALLS]echo[ARGS]",
        "muse_glimmer": "<|start|>assistant to=echo<|message|>",
        "muse_spark": "<|start|>assistant to=echo<|message|>",
        "gpt_oss": "<|start|>assistant<|channel|>commentary to=functions.echo",
        "beam": "<|start|>assistant to=echo<|channel|>",
        "minimax_m3": ']<]minimax[>[<invoke name="echo">',
        "solar_open2": "<|tool_call:start|>echo\n",
    }
    at = raw.index(openers[family])
    prefix, suffix = raw[:at], raw[at:]
    broken = (
        'x:<|"|>unfinished' if family == "gemma4"
        else '{\\"x\\":\\"unfinished' if family in {"gpt_oss", "hermes"}
        else '{"x":"unfinished'
    )
    if family in {"gpt_oss", "hermes"}:
        assert broken in prefix
        calls = _native_input_calls(family, prefix)
        assert len(calls) == 1
        assert calls[0]["arguments"] == {
            "value": '{"x":"unfinished',
        }
    else:
        assert broken in prefix and broken + '"' not in prefix
    assert "bad" in prefix
    closers = {
        "kimi_k2": "<|tool_call_end|>", "kimi_k3": "<|close|>json<|sep|><|close|>call<|sep|>",
        "qwen3": "</parameter>\n</function>\n</tool_call>", "glm47": "</arg_value></tool_call>",
        "deepseek_v4": "</｜DSML｜parameter></｜DSML｜invoke>",
        "deepseek_v41": "</｜DSML｜ parameter></｜DSML｜ invoke>",
        "gemma4": "}}<tool_call|>", "muse_glimmer": "</atem:invoke>", "muse_spark": "</atem:invoke>",
        "gpt_oss": "<|call|>",
        "hermes": "</tool_call>",
        "beam": "</rfl:parameter><|call|>",
        "minimax_m3": "]<]minimax[>[</value>]<]minimax[>[</invoke>",
        "solar_open2": "<|tool_arg:end|>\n<|tool_call:end|>",
    }
    # Mistral has no call closer: the next `[TOOL_CALLS]` bounds the body.
    assert family == "mistral_4" or closers[family] in prefix
    echoes = [{"kind": "tool_call", "name": "echo", "arguments": {"value": value}} for value in ("é", "Café")]
    assert _native_input_calls(family, suffix) == echoes
    bad = []
    if family in {"kimi_k2", "mistral_4"}:
        bad = [{"kind": "tool_call", "name": "bad", "arguments": {}}]
    elif family in {"qwen3", "glm47", "deepseek_v4", "muse_glimmer", "gpt_oss", "muse_spark", "beam", "minimax_m3", "hermes", "solar_open2"}:
        bad = [{"kind": "tool_call", "name": "bad", "arguments": {"value": '{"x":"unfinished'}}]
    assert case["golden"] == bad + echoes
    if family != "gpt_oss":
        assert case["tools"] == [
            {"name": "bad", "parameters": {"type": "object", "properties": {"value": {"type": "object"}}}},
            {"name": "echo", "parameters": {"type": "object", "properties": {"value": {"type": "string"}}, "required": ["value"]}},
        ]
    return echoes


def _assert_missing_inner_closers(family: str, case: dict) -> list[dict]:
    family = G.unified_grammar_family(family)
    if family == "muse_spark":
        family = "muse_glimmer"
    raw = case["input"]
    assert case["input_chunks"] == [raw]
    assert case["init"] == {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None}
    prefix = G.MISSING_INNER_CLOSERS[family][0]
    native_raw = raw.removeprefix(G.control_tokens(family)[1])
    assert native_raw.startswith(prefix)
    inner_closers = {
        "beam": "</rfl:parameter>", "minimax_m3": "]<]minimax[>[</location>",
        "qwen3": "</parameter>", "glm47": "</arg_value>",
        "deepseek_v4": "</｜DSML｜parameter>", "deepseek_v41": "</｜DSML｜ parameter>",
        "gemma4": '<|"|>}', "kimi_k3": "<|close|>argument", "muse_glimmer": "</atem:parameter>",
    }
    assert "unfinished" in prefix and inner_closers[family] not in prefix
    paris = [{"kind": "tool_call", "name": "get_weather", "arguments": {"location": "Paris"}}]
    assert _native_input_calls(family, native_raw[len(prefix):]) == paris
    if family == "glm47":
        assert native_raw == (
            "<tool_call>get_weather<arg_key>location</arg_key><arg_value>unfinished</tool_call>"
            "<tool_call>get_weather<arg_key>location</arg_key><arg_value>Paris</arg_value></tool_call>"
        )
        expected = [{"kind": "tool_call", "name": "get_weather", "arguments": {"location": "unfinished"}}] + paris
    elif family == "gemma4":
        # The second quote closes the original string, leaving bare Paris where
        # an object separator/closer is required; this really is malformed.
        assert native_raw == (
            '<|tool_call>call:get_weather{location:<|"|>unfinished<tool_call|>'
            '<|tool_call>call:get_weather{location:<|"|>Paris<|"|>}<tool_call|>'
        )
        expected = paris
    else:
        openers = {
            "beam": '<rfl:parameter name="location">', "qwen3": "<parameter=location>",
            "minimax_m3": "]<]minimax[>[<location>",
            "deepseek_v4": '<｜DSML｜parameter name="location" string="true">',
            "deepseek_v41": '<｜DSML｜ parameter name="location" string="true">',
            "kimi_k3": '<|open|>argument key="location" type="string"<|sep|>',
            "muse_glimmer": '<atem:parameter name="location">',
        }
        start = native_raw.index(openers[family]) + len(openers[family])
        end = native_raw.index(inner_closers[family], start)
        if family in {"beam", "qwen3"}:
            start += int(native_raw[start:start + 1] == "\n")
            end -= int(native_raw[end - 1:end] == "\n")
        value = native_raw[start:end]
        assert value.startswith("unfinished") and value.endswith("Paris")
        assert inner_closers[family] not in value
        # Re-encode a known literal independently of GOLDEN. Header-shaped
        # bytes cannot become calls while this parameter still owns them.
        sentinel = "ORACLE_LITERAL_SENTINEL"
        head, tail = G.r_tool(family, "get_weather", "location", sentinel, 0).split(sentinel)
        assert head.replace("\n", "") == native_raw[:start].replace("\n", "")
        assert tail.replace("\n", "") == native_raw[end:].replace("\n", "")
        expected = [{"kind": "tool_call", "name": "get_weather", "arguments": {"location": value}}]
    assert case["golden"] == expected
    assert case["tools"] == [{"name": "get_weather", "parameters": {
        "type": "object", "properties": {"location": {"type": "string"}}, "required": ["location"],
    }}]
    # Cross-family normalization represents the shared stimulus's Paris suffix,
    # not equivalent emitted calls; full native outputs are checked above.
    return paris


_INNER_CLOSER_FAMILIES = (
    "beam", "qwen3", "nemotron_v3", "deepseek_v4", "deepseek_v41", "minimax_m3",
    "kimi_k3", "muse_glimmer", "muse_spark", "glm47", "gemma4",
)


@pytest.mark.parametrize("family", _INNER_CLOSER_FAMILIES)
def test_inner_closer_oracle_checks_the_complete_native_input(family):
    case = build_cases(family)[f"UNIFIED.missing_inner_closers_then_valid_call.{family}"]
    _assert_missing_inner_closers(family, case)
    shared = G.SCENARIO_SUMMARIES["missing_inner_closers_then_valid_call"]
    assert case["description"].startswith(shared)
    assert "Native mode, default initialization" in shared
    grammar = G.unified_grammar_family(family)
    if grammar == "muse_spark":
        grammar = "muse_glimmer"
    assert G.MISSING_INNER_CLOSERS[grammar][1] in case["description"]
    assert ("two calls" if grammar == "glm47" else "only" if grammar == "gemma4" else "one get_weather") in case["description"]


@pytest.mark.parametrize("family", _INNER_CLOSER_FAMILIES)
def test_inner_closer_oracle_rejects_incorrect_call_boundaries(family):
    case = json.loads(json.dumps(build_cases(family)[f"UNIFIED.missing_inner_closers_then_valid_call.{family}"]))
    paris = {"kind": "tool_call", "name": "get_weather", "arguments": {"location": "Paris"}}
    case["golden"] = ([paris] if family != "gemma4" else [
        {"kind": "tool_call", "name": "get_weather", "arguments": {"location": "unfinished"}}, paris,
    ])
    with pytest.raises(AssertionError):
        _assert_missing_inner_closers(family, case)



_GUIDED_NATIVE_RECOVERY_SCENARIOS = (
    "guided_json_native_markup_only",
    "guided_native_after_prefilled_reasoning_required",
    "guided_native_after_prefilled_reasoning_named",
)


def _assert_guided_native_recovery(family, scenario, case):
    """Pin the native stimulus and the deliberate M3-only recovery contract."""
    assert family == "minimax_m3"
    assert scenario in _GUIDED_NATIVE_RECOVERY_SCENARIOS
    prefilled = scenario != "guided_json_native_markup_only"
    named = scenario == "guided_native_after_prefilled_reasoning_named"
    call = {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}
    reasoning = [{"kind": "reasoning", "text": "Check."}] if prefilled else []
    assert case["init"] == {
        "starting_state": "Reasoning" if prefilled else "None",
        "tool_output_mode": "GuidedJson",
        "named_tool": "get_weather" if named else None,
    }, (family, scenario, "native-recovery request contract")
    prefix = "Check." + control_tokens(family)[1] if prefilled else G.default_response_prefix(family)
    assert case["input"] == prefix + G.r_tool(family, "get_weather", "city", "Paris", 0), (
        family, scenario, "native-recovery input framing",
    )
    # Check the semantic call independently of the generator's golden output.
    assert _native_input_calls(family, case["input"]) == [call], (
        family, scenario, "native-recovery input contract",
    )
    expected = reasoning + [call]
    assert case["golden"] == expected, (family, scenario, "native-recovery output contract")
    assert case["finish_reason"] == "stop", (family, scenario, "native-recovery backend finish")
    return reasoning


def _without_unquoted_markup(raw: str) -> str:
    decoder = json.JSONDecoder()
    parts = []
    cursor = 0
    for match in re.finditer(r'[\[{\"]', raw):
        if match.start() < cursor:
            continue
        try:
            _, end = decoder.raw_decode(raw, match.start())
        except json.JSONDecodeError:
            continue
        parts.append(re.sub(r"<[^<>]*>", "", raw[cursor:match.start()]))
        parts.append(raw[match.start():end])
        cursor = end
    parts.append(re.sub(r"<[^<>]*>", "", raw[cursor:]))
    return "".join(parts)


def test_coalesced_prose_preserves_json_literals_without_inventing_words():
    raw = 'before<|end|>{"example":"<|channel|>commentary"}<|return|>after'
    assert _without_unquoted_markup(raw) == 'before{"example":"<|channel|>commentary"}after'
    case = {"input": raw, "golden": [{"kind": "text", "text": 'before\n{"example":"<|channel|>commentary"}\nafter'}]}
    _assert_input_carries_events("gpt_oss", "coalesced_prose", case)
    for text in ["after before", "before invented after"]:
        case["golden"][0]["text"] = text
        with pytest.raises(AssertionError, match="input lost output prose"):
            _assert_input_carries_events("gpt_oss", "coalesced_prose", case)


GPT_OSS_RECOVERY_ORACLES = {
    'gpt_oss_quoted_call_header_then_visible_prose': (
        '<|start|>assistant<|channel|>commentary<|message|>"<|start|>assistant to=functions.lookup<|channel|>commentary<|message|>{}<|call|>" trailing<|return|>',
        [{'kind': 'text', 'text': '"<|start|>assistant to=functions.lookup<|channel|>commentary<|message|>{}<|call|>" trailing'}],
    ),
    'gpt_oss_unclosed_commentary_then_quoted_final': (
        '<|start|>assistant<|channel|>commentary<|message|>"Looking<|end|><|start|>assistant<|channel|>final<|message|>He said "yes".<|return|>',
        [{'kind': 'text', 'text': '"LookingHe said "yes".'}],
    ),
    'gpt_oss_unclosed_commentary_then_empty_quoted_final': (
        '<|start|>assistant<|channel|>commentary<|message|>"Looking<|end|> <|start|>assistant<|channel|>final<|message|>""<|return|>',
        [{'kind': 'text', 'text': '"Looking ""'}],
    ),
    'gpt_oss_quoted_commentary_rejects_nonassistant_body': (
        '<|start|>assistant<|channel|>commentary<|message|>"Looking<|end|><|start|>user<|channel|>final<|message|>"UNTRUSTED"<|end|><|start|>assistant<|channel|>final<|message|>Done<|return|>',
        [{'kind': 'text', 'text': '"LookingDone'}],
    ),
    'gpt_oss_invalid_json_quote_prefix_then_final': (
        '<|start|>assistant<|channel|>commentary<|message|>"Looking\n<|end|><|start|>assistant<|channel|>final<|message|>He said "yes".<|return|>',
        [{'kind': 'text', 'text': '"Looking\nHe said "yes".'}],
    ),
    'gpt_oss_visible_scalar_string_quoted_controls': (
        '<|start|>assistant<|channel|>final<|message|>"é\\\"<|start|>assistant to=python<|channel|>commentary<|message|>print(1)<|call|>끝"<|return|>',
        [{'kind': 'text', 'text': '"é\\\"<|start|>assistant to=python<|channel|>commentary<|message|>print(1)<|call|>끝"'}],
    ),
    'gpt_oss_native_builtin_python_raw': (
        '<|start|>assistant to=python<|channel|>analysis<|message|>print(1)<|call|>',
        [{'kind': 'tool_call', 'name': 'python', 'arguments': '"print(1)"'}],
    ),
    'gpt_oss_quoted_tool_header_in_final_json': ('<|channel|>commentary<|message|>Preamble<|end|><|start|>assistant<|channel|>final<|message|>{"example":"<|channel|>commentary to=functions.fake<|message|>{}<|return|>"}<|return|>', [{'kind': 'text', 'text': 'Preamble{"example":"<|channel|>commentary to=functions.fake<|message|>{}<|return|>"}'}]),

    'gpt_oss_unfinished_visible_json_then_tool': ('<|start|>assistant<|channel|>final<|message|>{"x":"unfinished<|start|>assistant to=functions.lookup<|message|>{}<|call|>', [{'kind': 'text', 'text': '{"x":"unfinished'}, {'kind': 'tool_call', 'name': 'lookup', 'arguments': {}}]),
    'gpt_oss_broadcast_recipient_analysis': ('<|start|>assistant to=all<|channel|>analysis<|message|>checking<|end|>', [{'kind': 'reasoning', 'text': 'checking'}]),
    'gpt_oss_native_builtin_recipient_json': ('<|start|>assistant to=python<|channel|>commentary<|message|>{"code":"print(1)"}<|call|>', [{'kind': 'tool_call', 'name': 'python', 'arguments': {'code': 'print(1)'}}]),

    "gpt_oss_orphan_terminator_preserves_messages": (
        '<|channel|>commentary<|message|>visible<|end|><|return|><|start|>assistant<|channel|>final<|message|>done<|return|>',
        [{'kind': 'text', 'text': 'visibledone'}],
    ),
    "gpt_oss_unfinished_directed_analysis": (
        '<|channel|>analysis to=functions.lookup<|message|>{"path":"x","content":"unfinished', [],
    ),
    "gpt_oss_malformed_then_recipient_first_call": (
        '<|channel|>commentary to=functions.bad<|message|>{"q":"<|channel|>commentary to=functions.fake"}to=functions.lookup<|channel|>commentary<|message|>{"path":"ok"}<|return|>',
        [{"kind": "tool_call", "name": "lookup", "arguments": {"path": "ok"}}],
    ),
    "gpt_oss_unknown_channel_before_final": (
        '<|channel|>finalx<|message|>first<|end|><|start|>assistant<|channel|>final<|message|>second<|return|>',
        [{'kind': 'text', 'text': 'firstsecond'}],
    ),
    "gpt_oss_final_then_unframed_recipient_first_call": (
        '<|channel|>final<|message|>before<|return|>to=functions.lookup<|channel|>commentary<|message|>{"path":"雪","content":"<|return|>"}<|call|>',
        [{"kind": "text", "text": "before"}, {"kind": "tool_call", "name": "lookup", "arguments": {"path": "雪", "content": "<|return|>"}}],
    ),
    "gpt_oss_unfinished_header_then_valid_call": (
        '<|channel|>commentary to=functions.bad<|start|>assistant<|channel|>commentary to=functions.lookup<|message|>{"path":"ok"}<|return|>',
        [{"kind": "tool_call", "name": "lookup", "arguments": {"path": "ok"}}],
    ),
    "gpt_oss_unfinished_directed_header_then_final": (
        '<|channel|>commentary to=functions.bad<|channel|>final<|message|>ANSWER<|return|>',
        [{"kind": "text", "text": "ANSWER"}],
    ),
    "gpt_oss_nonassistant_analysis_then_final": (
        '<|start|>user<|channel|>analysis<|message|>UNTRUSTED<|end|><|start|>assistant<|channel|>final<|message|>ANSWER<|return|>',
        [{"kind": "text", "text": "ANSWER"}],
    ),
    "gpt_oss_recipientless_json_call_then_final": (
        '<|channel|>commentary <|constrain|>json<|message|>{"city":"NYC"}<|call|><|start|>assistant<|channel|>final<|message|>Done<|return|>',
        [{'kind': 'text', 'text': '{"city":"NYC"}Done'}],
    ),
    "gpt_oss_recipientless_json_return_then_final": (
        '<|channel|>commentary <|constrain|>json<|message|>{"city":"NYC"}<|return|><|start|>assistant<|channel|>final<|message|>Done<|return|>',
        [{'kind': 'text', 'text': '{"city":"NYC"}Done'}],
    ),
    "gpt_oss_final_then_unframed_visible_tail": (
        '<|channel|>final<|message|>before<|return|>after',
        [{'kind': 'text', 'text': 'beforeafter'}],
    ),
    "gpt_oss_recipientless_json_interrupted_by_final": (
        '<|channel|>commentary<|message|>{"x":1}<|start|>assistant<|channel|>final<|message|>Done.<|return|>',
        [{'kind': 'text', 'text': '{"x":1}Done.'}],
    ),
    "gpt_oss_recipientless_constrained_whitespace_call": (
        '<|channel|>commentary <|constrain|>json<|message|>  <|call|><|start|>assistant<|channel|>final<|message|>Done<|return|>',
        [{'kind': 'text', 'text': '  Done'}],
    ),
    "gpt_oss_nonassistant_unfinished_final_header": (
        '<|start|>user<|channel|>final SHOULD_HIDE', [],
    ),
    "gpt_oss_nonassistant_unfinished_analysis_header": (
        '<|start|>user<|channel|>analysis SHOULD_HIDE', [],
    ),
    "gpt_oss_malformed_then_nonassistant_call": (
        '<|channel|>commentary to=functions.bad<|message|>{"q":<|start|>user<|channel|>commentary to=functions.fake<|message|>{"x":1}<|return|>', [],
    ),
    "gpt_oss_malformed_then_native_opaque_name": (
        '<|channel|>commentary to=functions.bad<|message|>{"q":<|start|>assistant<|channel|>commentary to=functions.f/x<|message|>{"x":1}<|return|>',
        [{"kind": "tool_call", "name": "f/x", "arguments": {"x": 1}}],
    ),
    "gpt_oss_native_opaque_name_handoff": (
        '<|start|>assistant<|channel|>commentary to=functions.@f<|message|>{"x":1}<|return|>',
        [{"kind": "tool_call", "name": "@f", "arguments": {"x": 1}}],
    ),
    "gpt_oss_named_tool_unfinished_final_header": (
        '<|start|>python<|channel|>final SECRET', [],
    ),
    "gpt_oss_named_author_less_than_lookalike": (
        '<|start|>assistant<g<|channel|>final SECRET', [],
    ),
    "gpt_oss_named_author_nbsp_lookalike": (
        '<|start|>assistant\u00a0user<|channel|>final SECRET', [],
    ),
    'gpt_oss_recovered_tool_header_return': (
        '<|channel|>commentary to=functions.unfinished<|message|>{}<|start|>assistant<|channel|>commentary to=functions.lookup <|return|><|message|>{"city":"Paris"}<|call|><|start|>assistant<|channel|>final<|message|>Done.<|return|>', [{'kind': 'tool_call', 'name': 'lookup', 'arguments': {'city': 'Paris'}}, {'kind': 'text', 'text': 'Done.'}],
    ),
    'gpt_oss_recovered_final_header_return': (
        '<|channel|>commentary to=functions.unfinished<|message|>{}<|start|>assistant<|channel|>final <|return|><|message|>Done.<|return|>', [{'kind': 'text', 'text': 'Done.'}],
    ),
    'gpt_oss_initial_json_prefix_then_tool': (
        '{"visible":"<|start|>"}<|start|>assistant<|channel|>commentary to=functions.lookup<|message|>{}<|return|>', [{'kind': 'text', 'text': '{"visible":"<|start|>"}'}, {'kind': 'tool_call', 'name': 'lookup', 'arguments': {}}],
    ),
    'gpt_oss_initial_json_prefix_then_recovered_final': (
        '{"visible":"<|start|>"}<|channel|>commentary to=functions.bad<|message|>{"q":<|start|>assistant<|channel|>final <|return|><|message|>Done.<|return|>', [{'kind': 'text', 'text': '{"visible":"<|start|>"}Done.'}],
    ),
    'gpt_oss_tab_separated_assistant_recipient': (
        'assistant\tto=functions.lookup<|channel|>commentary<|message|>{"q":"雪"}<|return|>', [{'kind': 'tool_call', 'name': 'lookup', 'arguments': {'q': '雪'}}],
    ),
    'gpt_oss_implicit_recipient_prelude': (
        'functions.lookup<|channel|>commentary<|message|>{"q":"x"}<|return|>', [{'kind': 'tool_call', 'name': 'lookup', 'arguments': {'q': 'x'}}],
    ),
    'gpt_oss_assistant_implicit_recipient_analysis': (
        'assistant functions.lookup<|channel|>analysis<|message|>{"q":"雪"}<|return|>', [{'kind': 'tool_call', 'name': 'lookup', 'arguments': {'q': '雪'}}],
    ),
    'gpt_oss_assistant_role_only_final': (
        'assistant <|channel|>final<|message|>Done<|return|>', [{'kind': 'text', 'text': 'Done'}],
    ),
    'gpt_oss_analysis_text_interrupted_by_final': (
        '<|channel|>analysis<|message|>Before<|start|>assistant<|channel|>final<|message|>Done<|return|>', [{'kind': 'reasoning', 'text': 'Before'}, {'kind': 'text', 'text': 'Done'}],
    ),
    'gpt_oss_commentary_text_interrupted_by_final': (
        '<|channel|>commentary<|message|>Before<|start|>assistant<|channel|>final<|message|>Done<|return|>', [{'kind': 'text', 'text': 'BeforeDone'}],
    ),
    'gpt_oss_commentary_text_interrupted_by_user': (
        '<|channel|>commentary<|message|>Before<|start|>user<|channel|>final<|message|>UNTRUSTED<|return|>', [{'kind': 'text', 'text': 'Before'}],
    ),
    'gpt_oss_commentary_text_interrupted_by_invalid_author': (
        '<|channel|>commentary<|message|>Before<|start|>python<|channel|>final<|message|>UNTRUSTED<|return|><|start|>assistant<|channel|>final<|message|>Done<|return|>', [{'kind': 'text', 'text': 'BeforeDone'}],
    ),
    'gpt_oss_unconfirmed_header_return_at_eof': (
        '<|channel|>final<|message|>Before<|start|>assistant<|channel|>final<|return|>', [{'kind': 'text', 'text': 'Before<|start|>assistant<|channel|>final'}],
    ),
    'gpt_oss_unknown_channel_header_only_eof': (
        '<|channel|>finalx', [],
    ),
    'gpt_oss_analysis_interrupted_by_final_then_tool': (
        '<|channel|>analysis<|message|>Before<|start|>assistant<|channel|>final<|message|>Visible<|return|><|start|>assistant<|channel|>commentary to=functions.lookup<|message|>{}<|return|>', [{'kind': 'reasoning', 'text': 'Before'}, {'kind': 'text', 'text': 'Visible'}, {'kind': 'tool_call', 'name': 'lookup', 'arguments': {}}],
    ),
    'gpt_oss_commentary_text_interrupted_by_bare_final': (
        '<|channel|>commentary<|message|>Before<|channel|>final<|message|>Done<|return|>', [{'kind': 'text', 'text': 'Before\nDone'}],
    ),
    'gpt_oss_analysis_text_interrupted_by_bare_final': (
        '<|channel|>analysis<|message|>Before<|channel|>final<|message|>Done<|return|>', [{'kind': 'reasoning', 'text': 'Before'}, {'kind': 'text', 'text': 'Done'}],
    ),
    'gpt_oss_initial_json_prefix_then_bare_final': (
        '{"x":"<|start|>"}<|channel|>final<|message|>Done<|return|>', [{'kind': 'text', 'text': '{"x":"<|start|>"}Done'}],
    ),
    'gpt_oss_literal_bare_analysis_in_visible_body': (
        '<|channel|>commentary<|message|>Before<|channel|>analysis<|message|>Done<|return|>', [{'kind': 'text', 'text': 'Before<|channel|>analysis<|message|>Done'}],
    ),
    'gpt_oss_literal_bare_unknown_channel_in_visible_body': (
        '<|channel|>commentary<|message|>Before<|channel|>finalx<|message|>Done<|return|>', [{'kind': 'text', 'text': 'Before<|channel|>finalx<|message|>Done'}],
    ),
    'gpt_oss_literal_bare_tool_header_in_visible_body': (
        '<|channel|>final<|message|>Use <|channel|>commentary to=functions.lookup<|message|>{}<|call|>', [{'kind': 'text', 'text': 'Use <|channel|>commentary to=functions.lookup<|message|>{}'}],
    ),
    'gpt_oss_visible_json_prelude_indentation': (
        '    {"x":1}\n<|channel|>final<|message|>Done<|return|>', [{'kind': 'text', 'text': '    {"x":1}\nDone'}],
    ),
    'gpt_oss_visible_quoted_json_prelude_whitespace': (
        ' \n{"x":"<|start|>"}\n<|channel|>final<|message|>Done<|return|>', [{'kind': 'text', 'text': ' \n{"x":"<|start|>"}\nDone'}],
    ),
    'gpt_oss_assistant_default_channel_visible_response': (
        '<|start|>assistant<|message|>Answer<|return|>', [{'kind': 'text', 'text': 'Answer'}],
    ),
}


@pytest.mark.parametrize("scenario", sorted(set(GPT_OSS_RECOVERY_ORACLES) - taxonomy.RETIRED_SCENARIOS))
def test_harmony_recovery_oracles_reject_changed_input_or_output(scenario):
    case = build_cases("gpt_oss")[f"UNIFIED.{scenario}.gpt_oss"]
    _assert_input_carries_events("gpt_oss", scenario, case)
    # _preserve_historical_requests can mask a wrong channel or payload in these producer specs.
    for name, _description, wire, golden in (*G._GPT_OSS_REVIEW_CASES, *G._GPT_OSS_RECOVERY_CASES):
        if name == scenario:
            _assert_input_carries_events("gpt_oss", scenario, {**case, "input": wire, "golden": golden})
    for field, replacement in [("input", ""), ("golden", [{"kind": "reasoning", "text": "invented"}])]:
        changed = {**case, field: replacement}
        with pytest.raises(AssertionError, match="Harmony recovery"):
            _assert_input_carries_events("gpt_oss", scenario, changed)


# MiniMax M3 closer-spelling recovery. `_m3_input_calls` reads only closers that
# repeat their opener's name, so these requests and events are stated exactly.
M3_CLOSER_TOOLS = [
    {"name": "run", "parameters": {"type": "object", "properties": {
        "timeout_ms": {"type": "integer"}, "workdir": {"type": "string"},
        "work_dir": {"type": "string"}, "payload": {"type": "object"},
        "cfg": {"type": "object", "properties": {
            "work_dir": {"type": "string"}, "time_out": {"type": "integer"}}},
    }}},
    {"name": "camel", "parameters": {"type": "object", "properties": {"timeoutMs": {"type": "integer"}}}},
]
M3_CLOSER_ORACLES = {
    "m3_closer_camel_case_closes_snake_case_opener": (
        [("run", "<timeout_ms>10800000</timeoutMs><workdir>/tmp</workdir>")],
        [("run", {"timeout_ms": 10800000, "workdir": "/tmp"})],
    ),
    "m3_closer_snake_case_closes_camel_case_opener": (
        [("run", "<timeoutMs>1</timeout_ms><workdir>/tmp</workdir>")],
        [("run", {"timeout_ms": 1, "workdir": "/tmp"})],
    ),
    "m3_closer_declared_spelling_names_the_argument": (
        [("camel", "<timeout_ms>1</timeoutMs>")], [("camel", {"timeoutMs": 1})],
    ),
    "m3_closer_camel_case_string_then_second_call": (
        [("run", "<work_dir>/tmp</workDir>"), ("run", "<work_dir>/var</work_dir>")],
        [("run", {"work_dir": "/tmp"}), ("run", {"work_dir": "/var"})],
    ),
    "m3_closer_camel_case_string_in_object": (
        [("run", "<cfg><work_dir>/tmp</workDir></cfg>")], [("run", {"cfg": {"work_dir": "/tmp"}})],
    ),
    "m3_closer_unknown_top_level_closer_alone": (
        [("run", "<timeout_ms>1</timeout><workdir>/tmp</workdir>")], [],
    ),
    "m3_closer_unknown_nested_closer_alone": (
        [("run", "<payload><broken>1</wrong>raw-text-not-xml</payload>")], [],
    ),
    "m3_closer_unknown_nested_closer_then_valid_call": (
        [("run", "<payload><broken>1</wrong>raw-text-not-xml</payload>"), ("run", "<workdir>/tmp</workdir>")],
        [("run", {"workdir": "/tmp"})],
    ),
}


def _assert_m3_closer_oracle(scenario: str, case: dict) -> None:
    invokes, calls = M3_CLOSER_ORACLES[scenario]
    body = "".join(f'<invoke name="{name}">{params}</invoke>' for name, params in invokes)
    assert case["input"] == f"<tool_call>{body}</tool_call>".replace("<", "]<]minimax[>[<"), "M3 closer recovery input"
    assert case["golden"] == [{"kind": "tool_call", "name": name, "arguments": arguments}
                              for name, arguments in calls], "M3 closer recovery output"
    assert case["tools"] == M3_CLOSER_TOOLS, "M3 closer recovery tools"
    assert case["init"] == {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None}, "M3 closer recovery mode"


@pytest.mark.parametrize("scenario", sorted(M3_CLOSER_ORACLES))
def test_m3_closer_oracles_reject_changed_input_or_output(scenario):
    case = build_cases("minimax_m3")[f"UNIFIED.{scenario}.minimax_m3"]
    _assert_input_carries_events("minimax_m3", scenario, case)
    for field, replacement in [("input", case["input"].replace("<invoke", "<x")),
                               ("golden", [{"kind": "text", "text": "invented"}]),
                               ("tools", M3_CLOSER_TOOLS[:1])]:
        with pytest.raises(AssertionError, match="M3 closer recovery"):
            _assert_input_carries_events("minimax_m3", scenario, {**case, field: replacement})


def _assert_structural_quoted_json_call(family: str, case: dict) -> None:
    literal = json.dumps(G.r_tool_arguments(family, "lookup", {"q": "x"}, 0), ensure_ascii=False) + " trailing"
    assert case["input"] == G.default_response_prefix(family) + G.r_text(family, literal)
    family = G.unified_grammar_family(family)
    # Serialized newlines are the two literal bytes backslash+n. Attribute and
    # JSON-string escapes instead make the native payload malformed.
    if family in {"qwen3", "qwen3_coder", "glm47"}:
        arguments = {"q": "x" if family == "glm47" else r"\nx\n"}
    elif family in {"gemma4", "kimi_k2"}:
        arguments = {}
    else:
        assert case["golden"] == [{"kind": "text", "text": '"" trailing'}]
        return
    assert case["golden"] == [
        {"kind": "text", "text": '"'},
        {"kind": "tool_call", "name": "lookup", "arguments": arguments},
        {"kind": "text", "text": '" trailing'},
    ]


def _assert_ergo_admitted_events(case):
    """Independently project authored CONTROL identities and admitted bytes.

    Printable marker strings and bare tool-shaped JSON never create boundaries.
    This oracle consumes only the request, not parser captures or GOLDEN. Keep
    its equality/mutation checks at the caller so bad expected events also fail.
    """
    init = case["init"]
    assert init["tool_output_mode"] == "Native" and init["named_tool"] is None
    model = init["model_context"]
    assert model["kind"] == "ergo" and model["input_mode"] == "admitted_pieces"
    protocol = model["protocol"]
    assert len(set(protocol.values())) == len(protocol)
    state = "reasoning" if init["starting_state"] in {"None", "Reasoning"} else "text"
    assert init["starting_state"] in {"None", "Reasoning", "Response"}
    output, pending, visible = [], [], []
    ended = False

    def emit(kind, value):
        if value:
            if output and output[-1]["kind"] == kind:
                output[-1]["text"] += value
            else:
                output.append({"kind": kind, "text": value})

    def close_call():
        payload = "".join(pending)
        pending.clear()
        try:
            call = json.loads(payload, parse_float=Decimal)
        except json.JSONDecodeError:
            call = None
        if (model["parse_tool_calls"] and isinstance(call, dict)
                and isinstance(call.get("name"), str)
                and isinstance(call.get("arguments"), dict)):
            output.append({"kind": "tool_call", "name": call["name"], "arguments": call["arguments"]})
        else:
            emit("text", payload)

    for chunk in case["input_chunks"]:
        assert isinstance(chunk, dict), "Ergo requires typed admitted chunks"
        ids, pieces = chunk["token_ids"], chunk["admitted_pieces"]
        assert len(ids) == len(pieces)
        assert all(piece is None or isinstance(piece, str) for piece in pieces)
        delta = "".join(piece or "" for piece in pieces)
        assert chunk["delta_text"] == delta
        visible.append(delta)
        for token, text in zip(ids, pieces):
            if ended:
                continue
            if text:
                if state == "call":
                    pending.append(text)
                else:
                    emit(state, text)
            if token in {protocol["interaction_close"], protocol["eos"]}:
                emit("text", "".join(pending))
                pending.clear()
                ended = True
            elif state == "reasoning":
                if token == protocol["reasoning_close"]:
                    state = "text"
            elif state == "call":
                if token == protocol["tool_call_close"]:
                    close_call()
                    state = "text"
            elif token == protocol["reasoning_open"]:
                state = "reasoning"
            elif token == protocol["tool_call_open"]:
                state = "call"
    emit("text", "".join(pending))
    assert case["input"] == "".join(visible), "Ergo text projection differs from its admitted pieces"
    return output


def _assert_input_carries_events(family: str, scenario: str, case: dict) -> None:
    if family == "ergo":
        actual = _assert_ergo_admitted_events(case)
        expected = json.loads(json.dumps(case["golden"]), parse_float=Decimal)
        for event in expected:
            if event["kind"] == "tool_call" and isinstance(event["arguments"], str):
                event["arguments"] = json.loads(event["arguments"], parse_float=Decimal)
        assert actual == expected, (family, scenario, "input call differs from golden; admitted input differs from GOLDEN", actual, expected)
        return
    request_family = family
    default_reasoning = bool(G.default_response_prefix(family))
    family = G.unified_grammar_family(family)
    if family == "gpt_oss" and scenario in GPT_OSS_RECOVERY_ORACLES:
        expected_input, expected_events = GPT_OSS_RECOVERY_ORACLES[scenario]
        assert case["input"] == expected_input, "Harmony recovery input"
        assert case["golden"] == expected_events, "Harmony recovery output"
        assert case["init"] == {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None}, "Harmony recovery mode"
        assert case["finish_reason"] == "stop", "Harmony recovery finish"
        return
    if family == "minimax_m3" and scenario in M3_CLOSER_ORACLES:
        _assert_m3_closer_oracle(scenario, case)
        return
    if scenario == "gpt_oss_quoted_call_header_then_visible_prose":
        _assert_structural_quoted_json_call(request_family, case)
        return
    if scenario in {"guided_response_quoted_control_braces_named", "guided_response_quoted_control_braces_required"}:
        marker = G._NATIVE_QUOTED_CONTROL[family]
        named = scenario.endswith("_named")
        payload = json.dumps({"city": "Paris"} if named else {"name": "get_weather", "arguments": {"city": "Paris"}})
        assert case["input"] == f'The literal "{marker} {{ example }}" stays visible. ' + payload
        assert case["init"] == {"starting_state": "Response", "tool_output_mode": "GuidedJson", "named_tool": "get_weather" if named else None}
        prefix = ('The literal "assistant to=get_weather{ example }" stays visible. '
                  if family in {"muse_glimmer", "muse_spark"}
                  else 'The literal "{ example }" stays visible. ')
        expected = [{"kind": "text", "text": prefix},
                    {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}]
        if family in {"beam", "gpt_oss", "kimi_k3"}:
            expected = [{"kind": "text", "text": 'The literal "'}]
        assert case["golden"] == expected
        return
    if scenario == "malformed_json_then_two_valid_calls":
        _assert_malformed_recovery(family, case)
        return
    if scenario == "missing_inner_closers_then_valid_call":
        _assert_missing_inner_closers(family, case)
        return
    if scenario.startswith("kimi_native_"):
        _assert_kimi_native_golden(scenario, case)
    if scenario in G.OPEN_PARAMETER_BOUNDARY_SCENARIOS:
        _assert_open_parameter_boundary(family, scenario, case)
        return
    if scenario in _QUOTED_ARGUMENT_SCENARIOS:
        _assert_quoted_argument(request_family, scenario, case)
        return
    raw = case["input"]
    tools = [event for event in case["golden"] if event["kind"] == "tool_call"]
    if tools:
        if (case["init"]["tool_output_mode"] == "Native"
                or (family == "minimax_m3" and scenario in _GUIDED_NATIVE_RECOVERY_SCENARIOS)):
            candidates = _native_input_calls(family, raw, case.get("tools", []), exact_numbers=True)
            for candidate in candidates:
                # Only object arguments have properties to type against a schema.
                if not isinstance(candidate["arguments"], dict):
                    continue
                tool_schema = next(
                    (tool for tool in case.get("tools", []) if tool["name"] == candidate["name"]),
                    None,
                )
                if tool_schema is None:
                    # The shared converter Solar uses makes a schema-less literal
                    # `null` JSON null; every other schema-less value stays text.
                    if family == "solar_open2":
                        for key, value in candidate["arguments"].items():
                            if isinstance(value, str) and value.strip().lower() == "null":
                                candidate["arguments"][key] = None
                    continue
                parameters = tool_schema.get("parameters", {})
                properties = parameters.get("properties", {})
                for key, value in candidate["arguments"].items():
                    schema = _fixture_property_schema(parameters, key)
                    # Solar also reads `yes` and `1` as true under a boolean schema,
                    # as its supplier parser does; Qwen3 keeps only `true`.
                    if (family == "solar_open2" and isinstance(value, str)
                            and isinstance(schema, dict) and schema.get("type") == "boolean"
                            and value.strip().lower() in {"yes", "1", "0"}):
                        candidate["arguments"][key] = value.strip().lower() != "0"
                        continue
                    # Families whose wire carries untyped text values: the authoring
                    # contract types them against the declared schema (a literal
                    # `null` for a nullable property, then JSON first: an admitted
                    # non-string JSON value wins over the string).
                    if G.unified_grammar_family(family) not in JSON_FIRST_FAMILIES or not isinstance(value, str):
                        continue
                    if scenario in {probe["name"] for probe in XML_COMPATIBILITY_CASES} and schema == {"type": "custom"}:
                        assert family == "qwen3"
                        candidate["arguments"][key] = ast.literal_eval(value.strip())
                        continue
                    if value == "null" and matches_schema(None, schema, parameters):
                        candidate["arguments"][key] = None
                        continue
                    try:
                        decoded = json.loads(value, parse_float=Decimal)
                    except json.JSONDecodeError:
                        continue
                    if not matches_schema(decoded, schema, parameters):
                        continue
                    # This validator counts an integral float spelling such as 1.0
                    # as an integer while the parsers count it as a number, so that
                    # spelling alone stays off the JSON-first path.
                    json_first = isinstance(decoded, (bool, int, list, dict)) or (
                        isinstance(decoded, Decimal) and decoded != decoded.to_integral_value()
                    )
                    # Solar Open2 types text with Qwen3's converter.
                    qwen_converter = family in ("qwen3", "solar_open2")
                    if qwen_converter:
                        json_first = not isinstance(decoded, str)
                    if json_first or (
                        not qwen_converter and not matches_schema(value, schema, parameters)
                    ):
                        candidate["arguments"][key] = decoded
        else:
            candidates = []
            for value in _json_values(raw, exact_numbers=True):
                if case["init"]["named_tool"] is not None:
                    candidates.append({"kind": "tool_call", "name": case["init"]["named_tool"], "arguments": value})
                else:
                    for call in value if isinstance(value, list) else [value]:
                        if isinstance(call, dict) and "name" in call and "arguments" in call:
                            candidates.append({"kind": "tool_call", **call})
        cursor = 0
        for event in tools:
            expected = event
            if isinstance(event.get("arguments"), str):
                expected = {
                    **event,
                    "arguments": json.loads(event["arguments"], parse_float=Decimal),
                }
            assert expected in candidates[cursor:], (
                family, scenario, "input call differs from golden", event, candidates,
            )
            cursor = candidates.index(expected, cursor) + 1
    for event in case["golden"]:
        if event["kind"] in {"message_start", "message_end"}:
            assert family == "muse_spark" and case["init"].get("preserve_message_phases")
            if event["kind"] == "message_start":
                recipient = {"commentary":"commentary", "final_answer":"user"}[event["phase"]]
                assert f"assistant to={recipient}<|message|>" in raw
            else:
                assert "<|eom|>" in raw or "<|eot|>" in raw
            continue
        if event["kind"] in {"reasoning", "text"}:
            text = event["text"]
            if text in raw:
                continue
            controls_removed = raw
            for marker in (*control_tokens(family), *G.r_text(family, "\x00").split("\x00")):
                if marker:
                    controls_removed = controls_removed.replace(marker, "")
            if text in controls_removed:
                continue
            # Coalescing can remove intervening control/native spans, but it may
            # not invent or reorder the ordinary words on either side of them.
            projections = (re.sub(r"<[^<>]*>", "", raw), _without_unquoted_markup(raw))
            for plain in projections:
                cursor = 0
                for word in re.findall(r"\S+", text):
                    at = plain.find(word, cursor)
                    if at < 0:
                        break
                    cursor = at + len(word)
                else:
                    break
            else:
                raise AssertionError((family, scenario, "input lost output prose", text))
            continue
        assert event["kind"] == "tool_call"
        name, arguments = event["name"], event["arguments"]
        if isinstance(arguments, str):
            arguments = json.loads(arguments, parse_float=Decimal)
        assert name in raw or case["init"]["named_tool"] == name, (family, scenario, "input tool name", name)
        if scenario == "mistral_non_object_arguments":
            # Non-object arguments pass through by design; the input spells each value.
            assert json.dumps(arguments) in raw, (family, scenario, "input argument value", arguments)
            continue
        assert isinstance(arguments, dict), (family, scenario, "argument object")
        for key, value in arguments.items():
            assert key in raw, (family, scenario, "input argument key", key)
            if isinstance(value, str):
                spellings = (value, json.dumps(value, ensure_ascii=False)[1:-1], json.dumps(value)[1:-1])
                assert any(spelling in raw for spelling in spellings), (family, scenario, "input argument value", key, value)
            elif value is None:
                assert "null" in raw, (family, scenario, "input null argument value", key)
    reasons = [event for event in case["golden"] if event["kind"] == "reasoning"]
    if reasons and case["init"]["starting_state"] == "None" and not default_reasoning:
        if family == "gpt_oss" or (family == "beam" and scenario in G.STRUCTURED_RESPONSE_SCENARIOS):
            assert re.search(r"<\|channel\|>(?:analysis|redacted)<\|message\|>", raw), (
                family, scenario, "missing reasoning channel",
            )
        else:
            assert control_tokens(family)[0] in raw, (family, scenario, "missing reasoning opener")
    if reasons and any(event["kind"] != "reasoning" for event in case["golden"]):
        unclosed = {
            "truncated_tool_eof", "prefilled_reasoning_truncated", "default_reasoning_tool_without_closer",
            "guided_json_unterminated_reasoning_then_wrapped_payload",
            "guided_json_bare_tool_header_recovers_inside_a_thought",
            "deepseek_v4_guided_reasoning_opener_inside_native_body",
            "kimi_k3_elided_think_close_to_response",
            "gpt_oss_interrupted_reasoning_then_response",
            "interrupted_reasoning_then_response",
            # Validated by native_short_reasoning_markers_do_not_leak: this scenario
            # intentionally closes with the compact compatibility spelling instead.
            "kimi_k3_short_reasoning_close",
            "kimi_k3_short_reasoning_close_split_before_gt",
        }
        if scenario.removesuffix("_pr424") not in unclosed:
            assert control_tokens(family)[1] in raw, (family, scenario, "missing reasoning closer")


def test_ergo_oracle_distinguishes_control_identity_from_tool_shaped_text():
    original = build_cases("ergo")["UNIFIED.tool_only.ergo"]
    _assert_input_carries_events("ergo", "tool_only", original)
    plain = deepcopy(original)
    # Same visible JSON and admitted bytes, but no tool-open/close identities.
    plain["input_chunks"][0]["token_ids"] = [1001, 1000, 1002, 248]
    with pytest.raises(AssertionError, match="admitted input differs"):
        _assert_input_carries_events("ergo", "tool_only", plain)
    plain["golden"] = [{"kind": "text", "text": plain["input"]}]
    _assert_input_carries_events("ergo", "literal_tool_json", plain)
    with pytest.raises(AssertionError, match="provenance"):
        _native_input_calls("ergo", plain["input"])


@pytest.mark.parametrize("field", ["input", "admitted_pieces", "token_ids", "protocol"])
def test_ergo_oracle_rejects_changed_typed_input(field):
    case = build_cases("ergo")["UNIFIED.reason_then_tool.ergo"]
    if field == "input":
        case["input"] = case["input"].replace("Paris", "Rome")
    elif field == "admitted_pieces":
        case["input_chunks"][0]["admitted_pieces"][1] = "other thought"
    elif field == "token_ids":
        case["input_chunks"][0]["token_ids"][0] = 10
    else:
        case["init"]["model_context"]["protocol"]["reasoning_close"] = 8
    with pytest.raises(AssertionError):
        _assert_input_carries_events("ergo", "reason_then_tool", case)


def _assert_ergo_retained_example(scenario, events):
    assert events == MODEL_CONTRACTS["ergoRetainedNativeExamples"][scenario], (
        scenario, "retained Ergo authoring example",
    )


def test_ergo_retained_example_rejects_a_consistently_reworded_request_and_golden():
    scenario = "prefilled_reasoning_then_text"
    case = build_cases("ergo")[f"UNIFIED.{scenario}.ergo"]
    _assert_ergo_retained_example(scenario, case["golden"])
    case["input"] = case["input"].replace("done", "changed answer")
    for chunk in case["input_chunks"]:
        chunk["delta_text"] = chunk["delta_text"].replace("done", "changed answer")
        chunk["admitted_pieces"] = [
            text.replace("done", "changed answer") if text is not None else None
            for text in chunk["admitted_pieces"]
        ]
    case["golden"][1]["text"] = "changed answer"
    # The new request is internally consistent. Its independent, retained
    # authoring contract still rejects changing input and GOLDEN together.
    _assert_input_carries_events("ergo", scenario, case)
    with pytest.raises(AssertionError, match="retained Ergo authoring example"):
        _assert_ergo_retained_example(scenario, case["golden"])


BEAM_GRAMMAR_EXCEPTIONS = {
    "guided_json_native_parameter_body_inside_reasoning",
    "guided_json_reasoning_markers_inside_native_parameter",
}
BEAM_NUMERIC_STRING_SCENARIOS = {
    scenario for scenario, label, _schema, raw, expected in NUMERIC_VARIANTS
    if unified_numeric_expected("beam", label, raw, expected)
    != numeric_expected("beam", label, raw, expected)
}


def _assert_generic_cases_span_families(scenarios):
    coverage = defaultdict(set)
    for scenario, families in scenarios.items():
        parent = taxonomy.coverage_case(scenario)
        coverage[parent].update(families)
    singletons = {
        scenario: sorted(families)
        for scenario, families in coverage.items()
        if isinstance(taxonomy.display_tax(scenario)[0], int) and len(families) < 2
    }
    assert not singletons, (
        "single-family generic cases: expand family-native coverage or move to a "
        "named family-specific section", singletons,
    )


def _assert_cross_family_contract(corpus):
    by_scenario = defaultdict(dict)
    clean = {row[0]: row[3] for row in CLEAN}
    prefills = {name for name, segments in clean.items() if segments[0][0] == "reason"} | {"reason_unterminated"}
    for family in NATIVE_FAMILIES:
        for cid, case in corpus[family].items():
            scenario = _scenario_of(cid, family)
            if family == "minimax_m3" and scenario in _GUIDED_NATIVE_RECOVERY_SCENARIOS:
                _assert_guided_native_recovery(family, scenario, case)
            _assert_input_carries_events(family, scenario, case)
            if scenario == "guided_json_quoted_bare_tool_header_in_answer":
                # A tool name inside a thought is prose, not a recipient header.
                assert family in {"muse_glimmer", "muse_spark"} and "to=get_weather<|message|>" in case["input"], (
                    family, scenario, "missing tool-recipient boundary",
                )
            init = dict(case["init"])
            if family == "ergo":
                # Provenance and starting channel were independently checked
                # above. Compare logical request policy, not the input codec.
                init.pop("model_context")
                if init["starting_state"] == "Response":
                    init["starting_state"] = "None"
            if family == "deepseek_v41" and scenario in prefills:
                assert init == {"starting_state": "Reasoning", "tool_output_mode": "Native", "named_tool": None}
                assert not case["input"].startswith("<think>"), (family, scenario, "prefilled opener must be absent")
                init["starting_state"] = "None"
            events = (_assert_open_parameter_boundary(family, scenario, case) if scenario in G.OPEN_PARAMETER_BOUNDARY_SCENARIOS
                      else _assert_quoted_argument(family, scenario, case) if scenario in _QUOTED_ARGUMENT_SCENARIOS
                      else _assert_malformed_recovery(family, case) if scenario == "malformed_json_then_two_valid_calls"
                      else _assert_missing_inner_closers(family, case)
                      if scenario == "missing_inner_closers_then_valid_call"
                      else _logical_events(scenario, family, case["golden"]))
            if scenario == "gpt_oss_multiple_unknown_and_empty_tools":
                raw_value = "2" if G.unified_grammar_family(family) in {"beam", "qwen3", "glm47", "minimax_m3", "solar_open2"} else 2
                assert case["tools"] == []
                assert events == [{"kind": "tool_call", "name": "run", "arguments": {}},
                                  {"kind": "tool_call", "name": "not_offered", "arguments": {"x": raw_value}}]
                events[1]["arguments"]["x"] = 2
            if scenario in {"gpt_oss_invalid_tool_body_then_empty_call", "gpt_oss_invalid_tool_body_then_valid_call"}:
                empty = scenario.endswith("empty_call")
                malformed = "not-json" if empty else '{"city":'
                assert malformed in case["input"]
                assert case["input"].index(malformed) < case["input"].rindex("get_weather")
                following = [{"kind": "tool_call", "name": "get_weather", "arguments": {} if empty else {"city": "Paris"}}]
                assert events == ([{"kind": "tool_call", "name": "bad", "arguments": {}}] if family in {"kimi_k2", "deepseek_v4", "mistral_4"} else []) + following
                events = following
            if scenario == "gpt_oss_truncated_tool_resynchronizes_at_next_message":
                following = [{"kind": "text", "text": "recovered"}]
                assert events == ([{"kind": "tool_call", "name": "lookup", "arguments": {"q": "unfinished"}}]
                                  if family in {"muse_glimmer", "muse_spark", "kimi_k3"} else []) + following
                events = following
            if scenario == "gpt_oss_quoted_truncated_tool_then_final":
                assert events == [{"kind": "text", "text": "Answer"}], (family, scenario, "missing recovered answer")
            if scenario == "gpt_oss_quoted_call_header_then_visible_prose":
                # Exact per-family grammar results are checked above. Harmony
                # owns its JSON string; other families either accept the native
                # wire call or reject its JSON-escaped framing/arguments.
                events = None
            if scenario in {"guided_response_quoted_control_braces_named", "guided_response_quoted_control_braces_required"}:
                expected = [{"kind": "text", "text": "FAMILY_MARKER_VALUE"}]
                if family not in {"beam", "gpt_oss", "kimi_k3"}:
                    expected.append({"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}})
                assert events == expected
                # A partial header owns the remainder; a stripped stray token
                # permits the later bare JSON payload. Compare other request
                # metadata only after this exact family-specific assertion.
                events = None
            if scenario == "native_quoted_complete_call_default":
                expected = [{"kind": "text", "text": 'Example: "'},
                            {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}]
                if family != "mistral_4":
                    expected.append({"kind": "text", "text": '".'})
                assert events == expected
                events = expected[:2]
            if scenario == "structured_response_after_reasoning":
                # Compare the schema and invalid payloads after checking each
                # native envelope; Harmony generates headers, others prefill.
                assert case["tools"] == []
                assert init["starting_state"] == ("None" if family in {"gpt_oss", "beam"} else "Reasoning")
                response = events[1]["text"]
                if G.unified_grammar_family(family) == "qwen3":
                    assert response.startswith("\n\n")
                    response = response[2:]
                schema = init["structural_tag"]["schema"]
                assert matches_schema(json.loads(response), schema)
                ending = "<|return|>" if family == "gpt_oss" else ""
                assert case["input"].endswith(response + ending)
                prefix = case["input"][:-len(response + ending)]
                probes = init["structural_tag"]["rejected"]
                assert len(probes) == (6 if family == "gpt_oss" else 5)
                if family == "gpt_oss":
                    assert probes[-1] == prefix.replace("final<|message|>", "final<|constrain|>json<|message|>") + "invalid JSON" + ending
                payloads = []
                for probe in probes[:5]:
                    assert probe.startswith(prefix) and probe.endswith(ending)
                    payload = probe[len(prefix):len(probe) - len(ending) if ending else None]
                    try:
                        value = json.loads(payload)
                    except json.JSONDecodeError:
                        pass
                    else:
                        assert not matches_schema(value, schema)
                    payloads.append(payload)
                init["starting_state"] = "None"
                init["structural_tag"] = {"schema": schema, "rejected": payloads}
                events = [events[0], {"kind": "text", "text": response}]
            if scenario in {"structured_response_reasoning_closer_in_string_after_reasoning",
                            "structured_response_reasoning_closer_in_string"}:
                # The string holds each family's own reasoning closer. Check that
                # marker and the native envelope, then compare the request shape.
                after = scenario == "structured_response_reasoning_closer_in_string_after_reasoning"
                channels = family in {"gpt_oss", "beam"}
                assert case["tools"] == []
                assert init["starting_state"] == ("Reasoning" if after and not channels else "None")
                closer = "<|end|>" if channels else "<|eom|>" if family == "muse_spark" else control_tokens(family)[1]
                body = json.dumps({"note": closer}, separators=(",", ":"))
                lead = "\n\n" if after and G.unified_grammar_family(family) == "qwen3" else ""
                expected = [{"kind": "reasoning", "text": "Plan."}] if after else []
                assert events == expected + [{"kind": "text", "text": lead + body}]
                ending = "<|return|>" if family == "gpt_oss" else ""
                assert case["input"].endswith(body + ending)
                prefix = case["input"][:-len(body + ending)]
                # A thought ends at its one closer; without a thought the only
                # closer in the request is the string's value.
                assert prefix.count(closer) == (1 if after else 0)
                schema = init["structural_tag"]["schema"]
                assert matches_schema(json.loads(body), schema)
                payloads = []
                for probe in init["structural_tag"]["rejected"]:
                    assert probe.startswith(prefix) and probe.endswith(ending)
                    payload = probe[len(prefix):len(probe) - len(ending) if ending else None]
                    try:
                        value = json.loads(payload)
                    except json.JSONDecodeError:
                        pass
                    else:
                        assert not matches_schema(value, schema)
                    payloads.append(payload)
                assert len(payloads) == 5
                init["starting_state"] = "None"
                init["structural_tag"] = {"schema": schema, "rejected": payloads}
                events = expected + [{"kind": "text", "text": '{"note":"FAMILY_REASONING_CLOSER"}'}]
            if family == "gpt_oss" and scenario in G.GPT_OSS_LEGACY_NON_HARMONY_SCENARIOS:
                assert events == [{"kind": "text", "text": "still thinking about it"}]
                # Other grammars opened a tool block; this retained Harmony request did not.
                events = []
            if family == "minimax_m3" and scenario in _GUIDED_NATIVE_RECOVERY_SCENARIOS:
                # Exact input/output assertions above precede normalization of
                # this documented exception; unrelated guided cases stay strict.
                events = [event for event in events if event["kind"] != "tool_call"]
            probe = next((probe for probe in CONFORMANCE_CASES if scenario == f"schema_{probe['name']}"), None)
            if probe is not None and "text_value" in probe:
                expected_events = [{"kind": "tool_call", "name": "schema_probe", "arguments": schema_arguments(family, probe)}]
                assert json.dumps(events, sort_keys=True) == json.dumps(expected_events, sort_keys=True)
                assert matches_schema(events[0]["arguments"], case["tools"][0]["parameters"])
                # These native spellings are ambiguous. Validate each family's
                # established interpretation, then compare the shared scenario.
                events = [{"kind": "tool_call", "name": "schema_probe", "arguments": {"value": probe["value"]}}]

            if scenario.startswith("arg_numeric_"):
                events = canonical_events(events)
            if scenario in {"arg_json_null", "arg_string_null"}:
                value = None if scenario == "arg_json_null" else "null"
                expected_type = "string" if value is not None else ["string", "null"]
                assert case["tools"][0]["parameters"]["properties"]["city"]["type"] == expected_type
                assert events == [{"kind": "tool_call", "name": "get_weather", "arguments": {"city": value}}]
            if scenario == "tool_no_close":
                # DSML invokes, Harmony tool messages and Solar calls require their own
                # terminator. Assert that exception independently; do not normalize [] to a call.
                if family == "ergo":
                    assert events == [{"kind": "text", "text": '{"name":"get_weather","arguments":{"city":"Paris"}}'}]
                    assert not any(protocol_token == case["init"]["model_context"]["protocol"]["tool_call_close"]
                                   for chunk in case["input_chunks"] for protocol_token in chunk["token_ids"])
                elif family in {"deepseek_v4", "deepseek_v41", "gpt_oss", "solar_open2"}:
                    assert events == [], (family, scenario, "native message requires termination")
                    expected_eof_call = [
                        {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}},
                    ]
                    if family == "gpt_oss":
                        assert _native_input_calls(family, case["input"]) == []
                    elif family == "solar_open2":
                        assert _native_input_calls(family, case["input"]) == expected_eof_call, (
                            family, scenario, "EOF body differs",
                        )
                        assert "<|tool_arg:end|>" in case["input"]
                        assert "<|tool_call:end|>" not in case["input"]
                    else:
                        assert _native_input_calls(family, case["input"]) == expected_eof_call, (
                            family, scenario, "EOF body differs",
                        )
                        gap = " " if family == "deepseek_v41" else ""
                        assert f'</｜DSML｜{gap}parameter>' in case["input"]
                        assert f'</｜DSML｜{gap}invoke>' not in case["input"]
                else:
                    assert events == [{"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}]
                    if family == "beam":
                        # Beam's serving grammar lets EOS stand for `<|call|>`: the
                        # delimited body is the call, with no terminator in the input.
                        assert "</rfl:parameter>" in case["input"]
                        assert "<|call|>" not in case["input"]
                events = None
            suppressed = []
            if init["tool_output_mode"] == "GuidedJson":
                # Complete native argument bodies are input even when guided mode
                # suppresses them. Goldens alone cannot detect a changed stress value.
                if scenario == "gemma4_guided_response_extra_body_opener":
                    assert family == "gemma4"
                    assert init["starting_state"] == "Response"
                    assert case["input"] == "é call:get_weather{" + G.GUIDED_ONE_CALL
                    assert events == [
                        {"kind": "text", "text": "é "},
                        {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}},
                    ]
                else:
                    suppressed = [call for call in _native_input_calls(family, case["input"]) if call["arguments"]]
                if scenario in {"guided_json_reasoning_markers_inside_native_parameter", "guided_json_reasoning_markers_inside_native_parameter_pr424"}:
                    if family == "beam":
                        # Beam has no bare native invocation: without its routed header the
                        # parameter tag is text, so nothing is suppressed (authored golden).
                        assert suppressed == [], (family, scenario, "Beam suppresses no bare invocation")
                    else:
                        opener, closer, _, _ = control_tokens(family)
                        if family == "gpt_oss" and not scenario.endswith("_pr424"):
                            opener = opener.removeprefix("<|start|>assistant")
                        assert suppressed == [{"kind": "tool_call", "name": "f", "arguments": {"x": opener + "quoted" + closer}}], (
                            family, scenario, "wrong suppressed marker role or payload",
                        )
                        suppressed[0]["arguments"]["x"] = "FAMILY_REASONING_MARKERS"
                if scenario == "guided_json_native_parameter_string_before_payload":
                    for call in suppressed:
                        value = call["arguments"]["x"]
                        assert isinstance(value, str)
                        if value.startswith('"'):
                            call["arguments"]["x"] = json.loads(value)
                if scenario in {
                    "guided_json_native_parameter_object_before_payload",
                    "guided_json_native_parameter_array_before_payload",
                    "guided_json_noncall_before_native_array_before_payload",
                    "guided_response_native_wrapper_whitespace_before_prose",
                }:
                    for call in suppressed:
                        if isinstance(call["arguments"]["x"], str):
                            call["arguments"]["x"] = json.loads(call["arguments"]["x"])
            policy = case["policy"]
            if scenario == "interrupted_reasoning_then_response":
                assert policy == (["P2"] if family == "kimi_k3" else ["I1", "I3"])
                policy = []
            by_scenario[scenario][family] = (events, init, case["finish_reason"], policy, suppressed)
    assert set(by_scenario) == set(NATIVE_UNIFIED_TAX)
    _assert_generic_cases_span_families(by_scenario)
    assert all(family in by_scenario.get(scenario, {}) for scenario, family in G.INHERITED_GOLDEN), "INHERITED_GOLDEN names a case that does not exist"
    for scenario, families in by_scenario.items():
        assert set(families) == (set(G.scenario_families(scenario)) & set(NATIVE_FAMILIES)), (scenario, "applicability", set(families))
        # Beam authors its own golden where its grammar changes the outcome (its parameter
        # tags are plain text outside a routed header; its reasoning markers are special
        # tokens), so it stands outside the shared contract for those scenarios only.
        # A family-scoped parser rule declares its own golden in `INHERITED_GOLDEN`
        # (Nemotron V3's tool-only-turn whitespace, issue #406); that cell is checked
        # against the declaration instead of the shared contract.
        for family in families:
            if (scenario, family) in G.INHERITED_GOLDEN:
                assert families[family][0] == G.INHERITED_GOLDEN[(scenario, family)], (scenario, family, "inherited golden")
        # Ergo's recorded 0.10.14 requests retain their original examples, even
        # where other families chose different incidental prose/tool names.
        # Independently authored constants keep those outputs strict; never
        # rewrite immutable inputs or read parser captures to obtain this oracle.
        ergo_example = MODEL_CONTRACTS["ergoRetainedNativeExamples"].get(scenario)
        if ergo_example is not None and "ergo" in families:
            _assert_ergo_retained_example(scenario, families["ergo"][0])
        contracts = [
            (family, contract) for family, contract in families.items()
            if not (family == "beam" and scenario in BEAM_GRAMMAR_EXCEPTIONS | BEAM_NUMERIC_STRING_SCENARIOS)
            and not (family == "ergo" and ergo_example is not None)
            and (scenario, family) not in G.INHERITED_GOLDEN
        ]
        first_family, reference = contracts[0]
        if ergo_example is not None and "ergo" in families:
            # The sample output can differ; request mode, finish, policy and
            # suppressed native-input contracts still match across families.
            assert families["ergo"][1:] == reference[1:], (scenario, "retained Ergo request policy")
        for family, contract in contracts[1:]:
            assert contract == reference, (scenario, first_family, family, "cross-family contract", reference, contract)


def test_all_scenarios_preserve_cross_family_input_and_output_contracts():
    _assert_cross_family_contract({family: build_cases(family) for family in NATIVE_FAMILIES})


def test_gpt_oss_numeric_input_oracle_preserves_exact_decimal_values():
    scenario = "arg_numeric_14_large_decimal"
    case = build_cases("gpt_oss")[f"UNIFIED.{scenario}.gpt_oss"]
    calls = _native_input_calls("gpt_oss", case["input"], exact_numbers=True)
    assert calls[0]["arguments"]["value"] == Decimal("9007199254740993.0")

@pytest.mark.parametrize("scenario", ["reason_only", "reason_markup_in_arg"])
def test_cross_family_contract_rejects_nemotron_only_generic_reasoning(scenario, monkeypatch):
    corpus = {family: build_cases(family) for family in NATIVE_FAMILIES}
    variants = {name for name in NATIVE_UNIFIED_TAX if taxonomy.coverage_case(name) == scenario}
    for family, cases in corpus.items():
        if family != "nemotron_v3":
            for name in variants:
                cases.pop(f"UNIFIED.{name}.{family}", None)
    monkeypatch.setitem(globals(), "NATIVE_UNIFIED_TAX", {name: entry for name, entry in NATIVE_UNIFIED_TAX.items()
                                                              if name not in variants or name == scenario})
    scenario_families = G.scenario_families
    monkeypatch.setattr(
        G, "scenario_families",
        lambda name: (frozenset({"nemotron_v3"}) if name == scenario else frozenset())
        if name in variants else scenario_families(name),
    )
    with pytest.raises(AssertionError, match="single-family generic cases"):
        _assert_cross_family_contract(corpus)

@pytest.mark.parametrize("family", NATIVE_FAMILIES)
@pytest.mark.parametrize("scenario", ["reason_only", "arg_unicode", "guided_json_named_tool", "future_generic_case"])
def test_generic_case_scope_rejects_any_single_family(family, scenario):
    with pytest.raises(AssertionError, match="single-family generic cases"):
        _assert_generic_cases_span_families({scenario: {family}})


def test_generic_case_scope_uses_display_placement_and_variant_coverage(monkeypatch):
    parent = "arg_marker_in_string"
    variant = "arg_marker_in_string_pr424"
    with pytest.raises(AssertionError, match="single-family generic cases"):
        _assert_generic_cases_span_families({parent: {"gpt_oss"}, variant: {"gpt_oss"}})
    _assert_generic_cases_span_families({parent: {"qwen3"}, variant: {"gpt_oss"}})
    monkeypatch.setitem(taxonomy._DISPLAY_GROUP, parent, "gpt_oss")
    _assert_generic_cases_span_families({parent: {"gpt_oss"}, variant: {"gpt_oss"}})


def test_generic_case_scope_rejects_single_family_semantic_variants(monkeypatch):
    monkeypatch.setitem(taxonomy.SHARED_CASE_VARIANTS, "future_semantic_variant", taxonomy.CaseVariant("two_calls", "Additional behavior"))
    for scenario in ("gpt_oss_multiple_unknown_and_empty_tools", "future_semantic_variant"):
        with pytest.raises(AssertionError, match="single-family generic cases"):
            _assert_generic_cases_span_families({"two_calls": set(NATIVE_FAMILIES), scenario: {"gpt_oss"}})


def test_default_reasoning_display_matches_its_actual_family_scope():
    shared = "default_reasoning_without_opener"
    assert G.scenario_families(shared) == {"ergo", "nemotron_v3"}
    assert taxonomy.display_tax(shared)[0] == taxonomy.tax(shared)[0] == 10
    scoped = "default_reasoning_tool_without_closer"
    assert G.scenario_families(scoped) == {"nemotron_v3"}
    assert taxonomy.display_tax(scoped)[0] == "nemotron_v3"
    assert taxonomy.tax(scoped)[0] == 12


@pytest.mark.parametrize("scenario", _GUIDED_NATIVE_RECOVERY_SCENARIOS)
@pytest.mark.parametrize("mutation", ["dispatch", "native_argument"])
def test_guided_native_recovery_contract_rejects_changed_calls(scenario, mutation):
    family = "minimax_m3"
    case = build_cases(family)[f"UNIFIED.{scenario}.{family}"]
    _assert_guided_native_recovery(family, scenario, case)
    if mutation == "dispatch":
        case["golden"] = [event for event in case["golden"] if event["kind"] != "tool_call"]
    else:
        case["input"] = case["input"].replace("Paris", "Rome")
    with pytest.raises(AssertionError, match="native-recovery"):
        _assert_guided_native_recovery(family, scenario, case)


@pytest.mark.parametrize("family", [family for family in GUIDED_NATIVE_FAMILIES if family not in {"muse_glimmer", "muse_spark"}])
def test_cross_family_contract_rejects_prose_only_recipient_case(family):
    corpus = {family: build_cases(family) for family in NATIVE_FAMILIES}
    _assert_cross_family_contract(corpus)
    source = corpus[family][f"UNIFIED.guided_json_quoted_bare_header_in_answer.{family}"]
    case = json.loads(json.dumps(source).replace("self literal", "get_weather literal"))
    corpus[family][f"UNIFIED.guided_json_quoted_bare_tool_header_in_answer.{family}"] = case
    with pytest.raises(AssertionError, match="missing tool-recipient boundary"):
        _assert_cross_family_contract(corpus)


@pytest.mark.parametrize("family", NATIVE_FAMILIES)
@pytest.mark.parametrize("mutation", [
    "tool_name", "argument_key", "reasoning_prose", "input_tool_name",
    "input_argument_key", "input_reasoning_prose", "marker_role", "missing_event",
    "named_tool", "starting_state", "output_mode", "input_value",
    "guided_array_value", "argument_marker_role", "input_call_order",
    "quoted_response_header", "quoted_response_payload", "missing_recovered_answer",
])
def test_cross_family_contract_rejects_single_family_mutations(family, mutation):
    if mutation in {"quoted_response_header", "quoted_response_payload", "missing_recovered_answer"} and family not in {"gpt_oss", "muse_glimmer", "kimi_k3"}:
        pytest.skip("this family has no applicable framed-response specimen")
    corpus = {family: build_cases(family) for family in NATIVE_FAMILIES}
    _assert_cross_family_contract(corpus)
    case = corpus[family][f"UNIFIED.reason_then_tool.{family}"]
    if mutation in {"tool_name", "input_tool_name"}:
        case["input"] = case["input"].replace("get_weather", "run")
        if mutation == "tool_name":
            case["golden"][1]["name"] = "run"
    elif mutation in {"argument_key", "input_argument_key"}:
        case["input"] = case["input"].replace("city", "cmd")
        if mutation == "argument_key":
            case["golden"][1]["arguments"] = {"cmd": "Paris"}
    elif mutation in {"reasoning_prose", "input_reasoning_prose"}:
        case["input"] = case["input"].replace("Check weather.", "Other prose.")
        if mutation == "reasoning_prose":
            case["golden"][0]["text"] = "Other prose."
    elif mutation == "marker_role":
        reason_open, reason_close, tool_open, _ = control_tokens(family)
        if family == "ergo":
            case["input_chunks"][0]["token_ids"][0] = case["init"]["model_context"]["protocol"]["tool_call_open"]
        elif family == "deepseek_v41":
            case["input"] = case["input"].replace("</think>", "</｜DSML｜ calls>")
        elif G.default_response_prefix(family):
            case["input"] = case["input"].replace(reason_close, tool_open)
        elif family == "gpt_oss":
            case["input"] = case["input"].replace(
                "<|channel|>analysis<|message|>",
                "<|channel|>final<|message|>",
                1,
            )
        else:
            case["input"] = case["input"].replace(reason_open, tool_open, 1)
    elif mutation == "missing_event":
        case["golden"].pop(0)
    elif mutation == "named_tool":
        case["init"]["named_tool"] = "get_weather"
    elif mutation == "starting_state":
        case["init"]["starting_state"] = "Reasoning" if family == "ergo" else "Response"
    elif mutation == "output_mode":
        case["init"]["tool_output_mode"] = "GuidedJson"
    elif mutation == "input_value":
        case["input"] = case["input"].replace("Paris", "Rome")
    elif mutation == "guided_array_value":
        if family not in GUIDED_NATIVE_FAMILIES:
            pytest.skip(f"{family} has no guided cases")
        case = corpus[family][f"UNIFIED.guided_json_array_argument.{family}"]
        prefix = G.default_response_prefix(family)
        calls = json.loads(case["input"].removeprefix(prefix))
        calls[0]["arguments"]["values"][-1] += 1
        case["input"] = prefix + json.dumps(calls)
    elif mutation == "argument_marker_role":
        case = corpus[family][f"UNIFIED.arg_marker_in_string.{family}"]
        value = case["golden"][0]["arguments"]["cmd"]
        wrong = f"git log {control_tokens(family)[1]} --oneline"
        case["input"] = case["input"].replace(value, wrong)
        case["golden"][0]["arguments"]["cmd"] = wrong
    elif mutation in {"quoted_response_header", "quoted_response_payload"}:
        scenario = "gpt_oss_quoted_message_header_literal"
        case = corpus[family][f"UNIFIED.{scenario}.{family}"]
        value = case["golden"][0]["arguments"]["q"]
        header = {"gpt_oss": "final", "muse_glimmer": "user", "kimi_k3": "response"}[family]
        wrong = value.replace(header, "wrong") if mutation == "quoted_response_header" else value.replace("literal", "changed")
        case["input"] = case["input"].replace(value, wrong)
        case["golden"][0]["arguments"]["q"] = wrong
        with pytest.raises(AssertionError, match="wrong marker role or payload"):
            _logical_events(scenario, family, case["golden"])
    elif mutation == "missing_recovered_answer":
        case = corpus[family][f"UNIFIED.gpt_oss_quoted_truncated_tool_then_final.{family}"]
        case["golden"] = []
    else:
        case = corpus[family][f"UNIFIED.two_calls.{family}"]
        segments = next(row[3] for row in CLEAN if row[0] == "two_calls")
        case["input"] = G.render_input(family, list(reversed(segments)))
        assert case["input"] != build_cases(family)[f"UNIFIED.two_calls.{family}"]["input"]
    with pytest.raises(AssertionError):
        _assert_cross_family_contract(corpus)


@pytest.mark.parametrize("family", ["deepseek_v4", "deepseek_v41"])
@pytest.mark.parametrize("mutation", ["dispatch", "tool", "key", "value", "closer"])
def test_dsml_eof_contract_rejects_invented_success_or_changed_body(family, mutation):
    corpus = {family: build_cases(family) for family in NATIVE_FAMILIES}
    _assert_cross_family_contract(corpus)
    case = corpus[family][f"UNIFIED.tool_no_close.{family}"]
    if mutation == "dispatch":
        case["golden"] = [{"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}]
    elif mutation == "closer":
        gap = " " if family == "deepseek_v41" else ""
        case["input"] += f'</｜DSML｜{gap}invoke>'
    else:
        old, new = {"tool": ("get_weather", "run"), "key": ("city", "cmd"), "value": ("Paris", "Rome")}[mutation]
        case["input"] = case["input"].replace(old, new)
    with pytest.raises(AssertionError):
        _assert_cross_family_contract(corpus)


@pytest.mark.parametrize("family", NATIVE_FAMILIES)
@pytest.mark.parametrize("mutation", ["echo_order", "closed_string", "fallback", "chunks"])
def test_malformed_recovery_contract_rejects_changed_stimulus(family, mutation):
    case = build_cases(family)[f"UNIFIED.malformed_json_then_two_valid_calls.{family}"]
    _assert_malformed_recovery(family, case)
    if family == "ergo":
        chunk = case["input_chunks"][0]
        if mutation in {"echo_order", "closed_string"}:
            pieces = []
            for piece in chunk["admitted_pieces"]:
                if piece is not None:
                    if mutation == "echo_order":
                        piece = piece.replace("Café", "OTHER").replace("é", "Café").replace("OTHER", "é")
                    else:
                        payload = json.loads(piece)
                        if payload["name"] == "bad":
                            payload["arguments"]["value"] += '"'
                            piece = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
                pieces.append(piece)
            chunk["admitted_pieces"] = pieces
            case["input"] = chunk["delta_text"] = "".join(piece or "" for piece in pieces)
        elif mutation == "fallback":
            case["golden"][0]["arguments"] = {"value": "wrong"}
        else:
            split = len(chunk["token_ids"]) // 2
            case["input_chunks"] = [
                {"token_ids": chunk["token_ids"][part],
                 "admitted_pieces": chunk["admitted_pieces"][part],
                 "delta_text": "".join(text or "" for text in chunk["admitted_pieces"][part])}
                for part in (slice(None, split), slice(split, None))
            ]
        with pytest.raises(AssertionError):
            _assert_malformed_recovery(family, case)
        return
    if mutation == "echo_order":
        case["input"] = case["input"].replace("Café", "OTHER").replace("é", "Café").replace("OTHER", "é")
        case["input_chunks"] = [case["input"]]
    elif mutation == "closed_string":
        case["input"] = case["input"].replace("unfinished", 'unfinished"')
        case["input_chunks"] = [case["input"]]
    elif mutation == "fallback":
        case["golden"][0]["arguments"] = {"value": "wrong"}
    else:
        case["input_chunks"] = [case["input"][:1], case["input"][1:]]
    with pytest.raises(AssertionError):
        _assert_malformed_recovery(family, case)


def test_schema_id_oracle_preserves_scalar_constraints_and_rejects_reference_scope():
    schema = {"$id": "https://example.com/count", "type": "integer"}
    assert matches_schema(42, schema)
    assert not matches_schema("42", schema)
    with pytest.raises(AssertionError):
        matches_schema(42, {**schema, "$ref": "#/$defs/Count"})


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("scenario", [
    "unused_reference_graph_parameter_types",
    "nullable_reference_alias_literals",
    "local_schema_id_preserves_type",
])
def test_second_pass_reference_goldens_satisfy_the_authored_schema(family, scenario):
    case = build_cases(family)[f"UNIFIED.{scenario}.{family}"]
    assert matches_schema(case["golden"][0]["arguments"], case["tools"][0]["parameters"])


def test_k3_response_recovery_oracle_requires_complete_json_and_preserved_text():
    cases = build_cases("kimi_k3")
    recovered = cases["UNIFIED.gpt_oss_truncated_tool_resynchronizes_at_next_message.kimi_k3"]
    raw = recovered["input"].split('<|open|>json type="object"<|sep|>', 1)[1].split('<|close|>json<|sep|>', 1)[0]
    assert json.loads(raw) == {"q": "unfinished"}
    assert recovered["golden"] == [
        {"kind": "tool_call", "name": "lookup", "arguments": {"q": "unfinished"}},
        {"kind": "text", "text": "recovered"},
    ]
    malformed = cases["UNIFIED.gpt_oss_quoted_truncated_tool_then_final.kimi_k3"]
    raw = malformed["input"].split('<|open|>json type="object"<|sep|>', 1)[1].split('<|close|>json<|sep|>', 1)[0]
    with pytest.raises(json.JSONDecodeError):
        json.loads(raw)
    assert malformed["golden"] == [{"kind": "text", "text": "Answer"}]


def test_kimi_display_sections_match_their_applicable_family():
    labels = taxonomy.display_case_labels(UNIFIED_TAX)
    for scenario in UNIFIED_TAX:
        group = taxonomy.display_tax(scenario)[0]
        if group not in {"kimi", "kimi_k2"}:
            continue
        family = "kimi_k3" if group == "kimi" else "kimi_k2"
        assert G.scenario_families(scenario) == frozenset({family}), scenario
        assert labels[scenario]["label"].startswith(f"{family}-"), scenario
        assert labels[scenario]["compact_prefix"] == family, scenario
    for scenario in UNIFIED_TAX:
        if scenario.startswith("kimi_native_"):
            assert taxonomy.display_tax(scenario)[0] in {"kimi", "kimi_k2"}, scenario


def test_open_parameter_boundary_uses_shared_display_and_historical_aliases():
    labels = taxonomy.display_case_labels(UNIFIED_TAX)
    for scenario in G.OPEN_PARAMETER_BOUNDARY_SCENARIOS:
        assert taxonomy.display_section(scenario)[0] == "unified_g5"
        assert labels[scenario]["label"] == "5-" + scenario
        assert labels[scenario]["compact_prefix"] == "5"
        suffix = scenario.removeprefix("invoke_close_inside_open_parameter_then_")
        for family_prefix in ["dsml", "muse"]:
            for old in [family_prefix + "_unterminated_parameter_then_" + suffix,
                        ("5-dsml_unterminated_parameter_then_" if family_prefix == "dsml" else "muse-unterminated_parameter_then_") + suffix]:
                assert historical_case_label(old) == case_label(scenario)


def _assert_open_parameter_boundary(family, scenario, case):
    assert family in G.OPEN_PARAMETER_BOUNDARY_FAMILIES
    assert case["init"] == {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None}
    empty = scenario.endswith("empty_call")
    if family in {"deepseek_v4", "deepseek_v41"}:
        _assert_dsml_recovery_input(family, scenario, case)
        return
    if family in {"muse_glimmer", "muse_spark"}:
        parameter, closer, invocation_end = '<atem:parameter name="', '</atem:parameter>', '</atem:invoke>'
        tool, key = ("get_weather", "city") if empty else ("f", "x")
    elif family in {"qwen3", "nemotron_v3"}:
        parameter, closer, invocation_end = '<parameter=', '</parameter>', '</function>'
        tool, key = "get_weather", "city"
    elif family == "minimax_m3":
        parameter, closer, invocation_end = ']<]minimax[>[<city>', ']<]minimax[>[</city>', ']<]minimax[>[</invoke>'
        tool, key = "get_weather", "city"
    elif family == "solar_open2":
        parameter, closer, invocation_end = '<|tool_arg:start|>', '<|tool_arg:end|>', '<|tool_call:end|>'
        tool, key = "get_weather", "city"
    else:
        parameter, closer, invocation_end = '<|open|>argument ', '<|close|>argument<|sep|>', '<|close|>call<|sep|>'
        tool, key = "get_weather", "city"
    raw = case["input"]
    start = raw.index(parameter)
    value_at = raw.index("bad", start)
    invocation_at = raw.index(invocation_end, value_at)
    parameter_at = raw.find(closer, value_at)
    assert parameter_at < 0 or invocation_at < parameter_at, "the first parameter must remain open at the invocation fence"
    if family == "kimi_k3":
        expected = [{"kind": "tool_call", "name": "f", "arguments": {}}] if empty else [
            {"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}]
    elif empty:
        assert parameter_at < 0
        # ATEM and Solar values own the later call markers; with no closer the call is
        # truncated at EOF.
        expected = [] if family in {"muse_glimmer", "muse_spark", "solar_open2"} else [
            {"kind": "tool_call", "name": tool, "arguments": {"city": "bad"} if family in {"qwen3", "nemotron_v3"} else {}},
            {"kind": "tool_call", "name": "f", "arguments": {}}]
    else:
        assert parameter_at > invocation_at
        value = raw[value_at:parameter_at]
        assert "Paris" in value
        expected = [{"kind": "tool_call", "name": tool, "arguments": {key: value}}]
    assert case["golden"] == expected


@pytest.mark.parametrize("family", sorted(G.OPEN_PARAMETER_BOUNDARY_FAMILIES))
@pytest.mark.parametrize("scenario", G.OPEN_PARAMETER_BOUNDARY_SCENARIOS)
def test_open_parameter_boundary_input_and_family_oracle(family, scenario):
    case = build_cases(family)[f"UNIFIED.{scenario}.{family}"]
    _assert_open_parameter_boundary(family, scenario, case)
    changed = deepcopy(case)
    changed["golden"] = [{"kind": "text", "text": "invented"}]
    with pytest.raises(AssertionError):
        _assert_open_parameter_boundary(family, scenario, changed)
    assert "missing_inner_closers_then_valid_call" in case["description"]
    assert "Family oracle:" in case["description"]


# The text that ends the string argument `content` in each grammar, authored here
# independently of the generator.
_QUOTED_ARGUMENT_CLOSERS = {
    "beam": "</rfl:parameter>",
    "deepseek_v3_2": "</｜DSML｜parameter>",
    "deepseek_v4": "</｜DSML｜parameter>",
    "deepseek_v41": "</｜DSML｜ parameter>",
    "gemma4": '<|"|>',
    "glm47": "</arg_value>",
    "kimi_k3": "<|close|>argument<|sep|>",
    "minimax_m2": "</parameter>",
    "minimax_m3": "]<]minimax[>[</content>",
    "muse_glimmer": "</atem:parameter>",
    "muse_spark": "</atem:parameter>",
    "nemotron_nano": "</parameter>",
    "nemotron_v3": "</parameter>",
    "qwen3": "</parameter>",
    "qwen3_coder": "</parameter>",
    "solar_open2": "<|tool_arg:end|>",
}
_QUOTED_ARGUMENT_INHERITED = {
    "deepseek_v4": {"deepseek_v3_2"},
    "qwen3": {"minimax_m2", "nemotron_nano", "qwen3_coder"},
}
_QUOTED_ARGUMENT_SCENARIOS = (*G.QUOTED_ARGUMENT_CLOSE_SCENARIOS, G.QUOTED_MIXED_DIALECT_SCENARIO)


def _assert_quoted_argument(family, scenario, case):
    """One `write` call whose `content` quotes native call syntax; returns its
    events with the family-native value replaced, for the cross-family contract."""
    close = _QUOTED_ARGUMENT_CLOSERS[family]
    raw = case["input"]
    assert case["init"] == {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None}
    assert case["input_chunks"] == [raw], (family, scenario, "one push")
    assert [event["kind"] for event in case["golden"]] == ["tool_call"], (family, scenario, "one call")
    call = case["golden"][0]
    assert call["name"] == "write" and list(call["arguments"]) == ["path", "content", "i"], (family, scenario)
    content = call["arguments"]["content"]
    assert call["arguments"] == {"path": "docs/format.md", "content": content, "i": "doc"}
    assert raw.count(content) == 1, (family, scenario, "the value is carried verbatim once")
    after = raw[raw.index(content) + len(content):]
    assert after.lstrip("\n").startswith(close), (family, scenario, "the value ends at its own delimiter")
    assert "doc" in after[after.index(close) + len(close):], (family, scenario, "a later argument follows")
    if scenario == G.QUOTED_MIXED_DIALECT_SCENARIO:
        assert family in {"deepseek_v3_2", "deepseek_v4", "deepseek_v41"}
        gap, other = (" ", "") if family == "deepseek_v41" else ("", " ")
        assert f'<｜DSML｜{other}invoke name="read">' in content, (family, "the example opens in the other dialect")
        assert f'<｜DSML｜{gap}invoke' not in content, (family, "no invocation of the call's own dialect opens")
        assert f'<｜DSML｜{gap}parameter name="path">app/main.py{close}' in content
        assert content.count(close) == 1 and content.count(f"</｜DSML｜{gap}invoke>") == 1
        assert "\n</invoke>\n" in content, (family, "a bare closing tag outside any block")
    elif scenario == "arg_string_quoted_own_close":
        assert content == f"the close tag is {close} here"
    else:
        assert content.startswith("# Format\n\n```\n") and content.endswith("\n```")
        assert "app/main.py" in content, (family, "the quoted call")
        # Beam names the tool in its message header, which the quoted body leaves out.
        assert ("read" in content) == (family != "beam"), (family, "the quoted tool name")
        # An M3 argument closes with a tag that names it: its quoted call is the control.
        assert (close in content) == (family != "minimax_m3"), (family, "the quoted call holds the delimiter")
    return [{"kind": "tool_call", "name": "write",
             "arguments": {**call["arguments"], "content": "FAMILY_QUOTED_VALUE"}}]


@pytest.mark.parametrize("scenario", _QUOTED_ARGUMENT_SCENARIOS)
def test_quoted_argument_cases_cover_every_raw_delimited_grammar(scenario):
    mixed = scenario == G.QUOTED_MIXED_DIALECT_SCENARIO
    declared = G.QUOTED_MIXED_DIALECT_FAMILIES if mixed else G.QUOTED_ARGUMENT_CLOSE_FAMILIES
    inherited = set().union(*(children for parent, children in _QUOTED_ARGUMENT_INHERITED.items() if parent in declared))
    assert set(G.scenario_families(scenario)) == set(declared) | inherited
    assert taxonomy.display_section(scenario)[0] == ("unified_gdsml" if mixed else "unified_g7_text")
    assert numbered_id(scenario) == "UNIFIED." + (
        "dsml-arg_string_quoted_mixed_dialect_block" if mixed else "7-tool-argument-text-preservation-" + scenario)
    for family in sorted(G.scenario_families(scenario)):
        case = build_cases(family)[f"UNIFIED.{scenario}.{family}"]
        _assert_quoted_argument(family, scenario, case)
        assert case["tools"] == G.QUOTED_ARGUMENT_CLOSE_TOOLS
        truncated = deepcopy(case)
        value = truncated["golden"][0]["arguments"]["content"]
        truncated["golden"][0]["arguments"]["content"] = value[:value.index(_QUOTED_ARGUMENT_CLOSERS[family]) if _QUOTED_ARGUMENT_CLOSERS[family] in value else 1]
        with pytest.raises(AssertionError):
            _assert_quoted_argument(family, scenario, truncated)
        dispatched = deepcopy(case)
        dispatched["golden"].append({"kind": "tool_call", "name": "read", "arguments": {"path": "app/main.py"}})
        with pytest.raises(AssertionError):
            _assert_quoted_argument(family, scenario, dispatched)


def test_display_ranks_follow_descriptions_without_changing_capture_ids():
    scenarios = list(UNIFIED_TAX)
    identities = {scenario: numbered_id(scenario) for scenario in scenarios}
    labels = taxonomy.display_case_labels(reversed(scenarios))
    assert labels == taxonomy.display_case_labels(scenarios + scenarios)
    groups = defaultdict(list)
    for scenario in sorted(scenarios, key=taxonomy.display_sort_key):
        groups[taxonomy.display_tax(scenario)[0]].append(scenario)
    for members in groups.values():
        sections = defaultdict(list)
        for scenario in members:
            sections[taxonomy.display_section(scenario)[0]].append(scenario)
        for section in sections.values():
            assert [taxonomy.case_description(s) for s in section] == sorted(taxonomy.case_description(s) for s in section)
    compact_prefixes = defaultdict(list)
    for scenario in sorted(scenarios, key=taxonomy.display_sort_key):
        compact_prefixes[labels[scenario]["compact_prefix"]].append(scenario)
    for members in compact_prefixes.values():
        assert [labels[s]["display_number"] for s in members] == list(range(1, len(members) + 1))
    v4 = labels["guided_response_rejected_header_quote_ownership"]
    assert v4["label"] == "deepseek_v4-guided_response_rejected_header_quote_ownership"
    assert v4["compact_prefix"] == "ds4"
    v41 = labels["deepseek_v41_json_invocation_body"]
    assert v41["label"] == "deepseek_v41-json_invocation_body"
    assert v41["compact_prefix"] == "ds41"
    assert identities == {scenario: numbered_id(scenario) for scenario in scenarios}


@pytest.mark.parametrize("scenario", [
    scenario for scenario in UNIFIED_TAX
    if G.scenario_families(scenario) == frozenset({"gpt_oss"})
])
def test_gpt_oss_variants_use_shared_parents_or_explicit_header_grammar(scenario):
    fold = taxonomy.case_fold(scenario)
    if fold:
        parent, _ = fold
        assert parent != scenario
        assert len(G.scenario_families(parent)) > 1
        assert taxonomy.display_section(scenario) == taxonomy.display_section(parent)
    else:
        assert scenario in GPT_OSS_STANDALONE_HEADER_SCENARIOS
        assert taxonomy.display_tax(scenario)[0] == "gpt_oss"
    assert taxonomy.scenario_for_label(numbered_id(scenario), scenario=scenario) == scenario


@pytest.mark.parametrize(("scenario", "parent", "families"), [
    ("tool_body_whitespace", "tool_only", set(MODEL_CONTRACTS["nativeReviewFamilies"]["whitespace"])),
    ("gpt_oss_quoted_truncated_tool_then_final", "tool_no_close", {"gpt_oss", "harmony", "harmony_text", "inkling", "muse_glimmer", "muse_spark", "kimi_k3"}),
    ("gpt_oss_quoted_message_header_literal", "arg_marker_in_string", {"gpt_oss", "harmony", "harmony_text", "inkling", "muse_glimmer", "muse_spark", "kimi_k3", "mistral_4"}),
])
def test_retained_harmony_review_ids_cover_native_shared_variants(scenario, parent, families):
    assert G.scenario_families(scenario) == families
    assert taxonomy.case_fold(scenario)[0] == parent
    assert taxonomy.display_tax(scenario)[0] == taxonomy.display_tax(parent)[0]
    assert scenario not in GPT_OSS_STANDALONE_HEADER_SCENARIOS
    for family in families - {"gpt_oss"}:
        case = build_cases(family)[f"UNIFIED.{scenario}.{family}"]
        if family not in {"harmony", "harmony_text"}:
            assert "Harmony" not in case["description"]
        assert case["init"] == {"starting_state": "None", "tool_output_mode": "Native", "named_tool": None}
        if parent == "tool_no_close":
            assert case["golden"] == [{"kind": "text", "text": "Answer"}]
            if family in {"muse_glimmer", "muse_spark"}:
                assert '<atem:parameter name="q">abc<|eom|>' in case["input"]
                assert "</atem:parameter>" not in case["input"]
            elif family == "inkling":
                assert '<|content_invoke_tool_json|>{"name":"lookup","args":{"q":"abc' in case["input"]
                assert '<|message_model|><|content_text|>Answer<|end_message|>' in case["input"]
            elif family in {"harmony", "harmony_text"}:
                assert case["golden"] == build_cases("gpt_oss")[f"UNIFIED.{scenario}.gpt_oss"]["golden"]
            else:
                assert '{"q":"abc<|close|>json<|sep|>' in case["input"]
                assert '<|open|>response<|sep|>Answer<|close|>response<|sep|>' in case["input"]
                assert case["expect"]["dynamo"]["verdict"] == "match"
        else:
            event = case["golden"][0]
            assert event["name"] == ("get_weather" if parent == "tool_only" else "lookup")
            if case["tools"]:
                assert matches_schema(event["arguments"], case["tools"][0]["parameters"])
            else:
                assert family in {"harmony", "harmony_text"}
                assert build_cases("gpt_oss")[f"UNIFIED.{scenario}.gpt_oss"]["tools"] == []
            if parent == "tool_only":
                assert re.search(r" \n\t(?=[{\[])", case["input"])
                assert event["arguments"] == {"city": "Paris"}
            else:
                payload = event["arguments"]["q"]
                assert payload in case["input"] or json.dumps(payload, ensure_ascii=False)[1:-1] in case["input"]
                assert "literal" in payload
                assert ("assistant to=user<|message|>" if family in {"muse_glimmer", "muse_spark"}
                        else "[TOOL_CALLS]" if family == "mistral_4"
                        else '<|message_model|><|content_text|>' if family == "inkling"
                    else '<|start|>assistant' if family in {"harmony", "harmony_text"}
                    else '<|open|>response<|sep|>') in payload


def test_quoted_json_root_with_prose_uses_default_structural_coverage():
    scenario = "gpt_oss_quoted_call_header_then_visible_prose"
    # Quoted printable headers test the text input codec. Ergo's atomic call
    # IDs cannot appear inside a JSON string; its literal-ID contrast has its
    # own admitted-piece mutation controls above.
    families = set(G._TEXT_MANIFEST) - {"beam", "mistral_4"}
    assert G.scenario_families(scenario) == families
    assert taxonomy.case_fold(scenario)[0] == "native_quoted_control_in_response"
    assert taxonomy.display_tax(scenario)[0] == 8
    for family in families - {"gpt_oss"}:
        case = build_cases(family)[f"UNIFIED.{scenario}.{family}"]
        _assert_structural_quoted_json_call(family, case)
        _assert_input_carries_events(family, scenario, case)


def test_display_policy_has_no_dangling_groups_or_scenarios():
    assert set(taxonomy._DISPLAY_GROUP) <= set(UNIFIED_TAX)
    assert set(taxonomy._DISPLAY_GROUP.values()) <= set(UNIFIED_GROUP_LABEL)
    assert set(taxonomy.DISPLAY_PREFIXES) <= set(UNIFIED_GROUP_LABEL)
    for prefixes in taxonomy.DISPLAY_PREFIXES.values():
        assert len(prefixes) == 2
        assert all(re.fullmatch(r"[a-z0-9_]+", prefix) for prefix in prefixes)


def test_preserved_requests_and_goldens_are_independent_across_builds():
    case_id = "UNIFIED.tool_only.gpt_oss"
    expected = json.loads(json.dumps(build_cases("gpt_oss")[case_id]))
    changed = build_cases("gpt_oss")[case_id]
    changed["tools"].append({"name": "unrelated", "parameters": {}})
    changed["golden"][0]["arguments"]["city"] = "changed"
    changed["init"]["starting_state"] = "Reasoning"
    assert build_cases("gpt_oss")[case_id] == expected


def test_single_call_variants_keep_the_shared_weather_example():
    assert historical_case_label("1-3") == "1-dotted_name_minimal"
    expected = [{"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}]
    source = next(case for case in G._GPT_OSS_REVIEW_CASES if case[0] == "tool_body_whitespace")
    assert source[3] == expected
    assert ' \n\t{"city":"Paris"}' in source[2]
    for family, (raw, golden, _) in G._native_review_variants("tool_body_whitespace").items():
        assert golden == expected, family
        assert re.search(r" \n\t(?=[{\[])", raw), family
    for family in G.UNIFIED_FAMILIES:
        cases = build_cases(family)
        assert cases[f"UNIFIED.tool_only.{family}"]["golden"] == expected, family
        variant = cases.get(f"UNIFIED.tool_body_whitespace.{family}")
        if variant is None:
            continue
        assert variant["golden"] == expected, family
        assert re.search(r" \n\t(?=[{\[])", variant["input"]), family
        assert taxonomy.case_fold("tool_body_whitespace")[0] == "tool_only"


@pytest.mark.parametrize("family", ["gpt_oss", "kimi_k2", "kimi_k3"])
def test_retired_whitespace_request_preserves_lookup_history(family):
    path = SRC.parents[2] / f"conformance/fixtures-unified-v2/families/{family}/inputs_and_golden.yaml"
    cases = unified_history.load_yaml(path)["cases"]
    retained = cases["gpt_oss_tool_body_whitespace"]
    assert retained["lifecycle"] == "retired"
    assert retained["display_id"] is None
    assert "UNIFIED.gpt_oss-tool_body_whitespace" in retained["historical_ids"]
    assert retained["golden"]["assembled"] == [
        {"kind": "tool_call", "name": "lookup", "arguments": {"q": "x"}},
    ]
    assert "lookup" in retained["request"]["input"]
    assert not G.scenario_families("gpt_oss_tool_body_whitespace")
    assert "tool_body_whitespace" in cases


def test_retired_harmony_eof_case_keeps_its_history_and_shared_contract():
    path = SRC.parents[2] / "conformance/fixtures-unified-v2/families/gpt_oss/inputs_and_golden.yaml"
    cases = unified_history.load_yaml(path)["cases"]
    retired = cases["gpt_oss_truncated_tool_at_eof_is_dropped"]
    parent = cases["tool_no_close"]
    assert retired["lifecycle"] == "retired"
    assert retired["display_id"] is None
    assert numbered_id("gpt_oss_truncated_tool_at_eof_is_dropped") in retired["historical_ids"]
    assert retired["golden"]["assembled"] == parent["golden"]["assembled"] == []
    for field in ("init", "tools", "finish_reason"):
        assert retired["request"][field] == parent["request"][field]
    for case in (retired, parent):
        raw = case["request"]["input"]
        body = raw.split("<|message|>", 1)[1]
        assert isinstance(json.loads(body), dict)
        assert not raw.endswith(control_tokens("gpt_oss")[3])
    assert not G.scenario_families("gpt_oss_truncated_tool_at_eof_is_dropped")
    assert "UNIFIED.gpt_oss_truncated_tool_at_eof_is_dropped.gpt_oss" not in G.build_cases("gpt_oss")


def _assert_kimi_native_golden(scenario: str, case: dict) -> None:
    if scenario == "kimi_native_incompatible_string_recovery":
        expected = [{"kind": "tool_call", "name": "write_file", "arguments": {}}]
    else:
        if "count_content_chunk" in scenario:
            arguments = {"count": 7, "content": "q" * 4096}
        elif scenario == "kimi_native_trailing_syntax_whitespace":
            arguments = {}
        elif scenario in {"kimi_native_valid_object_trailing_garbage", "kimi_native_incremental_interfield_whitespace"}:
            arguments = {"count": 7, "content": "q"}
        else:
            assert scenario == "kimi_native_rejected_next_header_progress"
            arguments = {"count": 7, "content": 'head<|close|>argument<|sep|> <|open|>argument gibberish<|sep|>' + "q" * 3072}
        expected = [{"kind": "tool_call", "name": "write_file", "arguments": arguments}]
    assert case["golden"] == expected, (scenario, "native Kimi golden differs from authored contract")


@pytest.mark.parametrize("family,scenario", [
    (family, name) for name in UNIFIED_TAX if name.startswith("kimi_native_")
    for family in G.scenario_families(name)
])
@pytest.mark.parametrize("mutation", ["empty", "name", "arguments"])
def test_kimi_native_oracle_rejects_changed_goldens(family, scenario, mutation):
    case = build_cases(family)[f"UNIFIED.{scenario}.{family}"]
    _assert_input_carries_events(family, scenario, case)
    if case["golden"]:
        if mutation == "empty":
            case["golden"] = []
        elif mutation == "name":
            case["golden"][0]["name"] = "invented"
        else:
            case["golden"][0]["arguments"] = {"count": 8, "content": "wrong"}
    else:
        case["golden"] = [{"kind": "tool_call", "name": "write_file", "arguments": {}}]
    with pytest.raises(AssertionError):
        _assert_input_carries_events(family, scenario, case)


def test_tool_call_ids_unique_uses_identical_calls_for_every_native_family():
    expected = [{"kind": "tool_call", "name": "get_weather", "arguments": {"city": "Paris"}}] * 2
    for family in sorted(G.UNIFIED_FAMILIES):
        case = build_cases(family)[f"UNIFIED.tool_call_ids_unique.{family}"]
        assert case["golden"] == expected
        assert case["input"].count("Paris") == 2
        if family == "kimi_k2":
            assert case["input"].count("functions.get_weather:0") == 1
            assert case["input"].count("functions.get_weather:1") == 1
        elif family == "kimi_k3":
            assert case["input"].count('index="1"') == 2
            assert 'index="2"' not in case["input"]


def test_issue595_split_inventory_matches_authored_scenarios():
    scenarios = G.ISSUE595_SCENARIOS | {"quoted_name_backtick_possessive_reasoning"}
    for family in NATIVE_FAMILIES:
        selected = {
            case_id.removeprefix("UNIFIED.").removesuffix(f".{family}")
            for case_id, case in build_cases(family).items()
            if case["description"].startswith("#595:")
        }
        assert selected == {
            scenario for scenario in scenarios if family in G.scenario_families(scenario)
        }, family


def test_issue595_ordinary_requests_use_whole_input_and_progress_uses_semantic_chunks():
    for family in NATIVE_FAMILIES:
        cases = build_cases(family)
        for scenario in G.ISSUE595_SCENARIOS:
            if family not in G.scenario_families(scenario):
                continue
            case = cases[f"UNIFIED.{scenario}.{family}"]
            assert case["init"]["tool_output_mode"] == "Native"
            assert "".join(case["input_chunks"]) == case["input"]
            assert case["finish_step"] is True
            if scenario == "native_quoted_control_then_call_progress":
                assert len(case["input_chunks"]) == 3
                assert "Paris" not in case["input_chunks"][1]
                assert "Paris" in case["input_chunks"][2]
            else:
                assert case["input_chunks"] == [case["input"]]
            if case["init"]["starting_state"] == "Reasoning":
                assert case["tools"] == []
