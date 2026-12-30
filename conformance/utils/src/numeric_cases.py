# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Authored decimal tokens; never construct the oracle through binary floats."""

import json
import re
from decimal import Decimal, DecimalException


class NumericLiteral(str):
    """Native numeric token, distinct from a quoted string argument."""



def json_with_numeric_literals(value):
    if isinstance(value, NumericLiteral):
        return str(value)
    if isinstance(value, dict):
        return "{" + ",".join(
            json.dumps(key, ensure_ascii=False) + ":" + json_with_numeric_literals(item)
            for key, item in value.items()
        ) + "}"
    if isinstance(value, list):
        return "[" + ",".join(json_with_numeric_literals(item) for item in value) + "]"
    return json.dumps(value, ensure_ascii=False)


class _JsonNumberToken(str):
    """Valid JSON number whose exponent is outside Decimal's supported range."""


NUMERIC_DESCRIPTIONS = {
    "7-14": "Integer-valued decimal/exponent fidelity: preserve mathematically integral numeric values, including large integers, negative exponents, and zero. Schema-directed grammars must permit an integer; already-typed grammars preserve native numbers. See numeric-failures.md.",
    "7-14.string": "Schema-directed fractional string fallback: Qwen3, Qwen3-Coder, MiniMax M2, GLM-4.7, MiniMax M3, Beam, and Nemotron v3 preserve fractional text as a string under an integer/string schema. JSON-native grammars do not apply this coercion. See numeric-failures.md.",
    "7-15": "Fractional numeric preservation: native number syntax preserves ordinary fractions, upward/downward rounding boundaries, negative values, and exponent notation. See numeric-failures.md.",
}

# These report-only aliases keep aggregate headings distinct from the existing
# Unified cases named 7-14 and 7-15. The captured leaf IDs remain unchanged.
NUMERIC_DISPLAY_LABELS = {"7-14": "7-17", "7-14.string": "7-19", "7-15": "7-18"}

OVERFLOW_SIBLING_VARIANTS = (
    ("finite", "1.5"),
    ("positive", "1e400"),
    ("negative", "-1E+400"),
)

# (variant, schema, input token, expected JSON token). Expectations are decimal
# arithmetic, independent of parser output; the spelling also drives unit tests.
INTEGRAL_VARIANTS = [
    (f"{keyword}_{form}", {"type": ["integer", "null"], keyword: 42 if keyword == "const" else [42]}, raw, "42")
    for keyword in ("const", "enum")
    for form, raw in (("decimal", "42.0"), ("exponent", "4.2e1"))
] + [
    (name, {"type": ["integer", "string"]}, raw, expected)
    for name, raw, expected in (
        ("large_decimal", "9007199254740993.0", "9007199254740993"),
        ("large_exponent", "9.007199254740993e15", "9007199254740993"),
        ("negative", "-4.2E+1", "-42"),
        ("negative_exponent", "4200e-2", "42"),
        ("zero_underflow", "0.0e-400", "0"),
        ("fraction_near_integer", "42.0000000000000001", '\"42.0000000000000001\"'),
        ("fraction_underflow", "1e-400", '\"1e-400\"'),
        ("fraction_fallback", "42.5", '\"42.5\"'),
    )
]
FRACTIONAL_VARIANTS = [
    (name, {"type": "number"}, raw, raw)
    for name, raw in (
        ("ordinary", "42.5"),
        ("round_down", "9007199254740992.5"),
        ("round_up", "9007199254740993.1"),
        ("quarter", "9007199254740993.25"),
        ("exponent", "9.0071992547409925e15"),
        ("small", "0.10000000000000000001"),
        ("negative", "-9007199254740992.5"),
    )
]
NUMERIC_VARIANTS = [
    (f"arg_numeric_{group}_{name}", f"7-{group}.{name}", schema, raw, expected)
    for group, variants in ((14, INTEGRAL_VARIANTS), (15, FRACTIONAL_VARIANTS))
    for name, schema, raw, expected in variants
]


# Bare IDs are independent schema cases; only authored leaves belong here.
_STRING_FALLBACK_LABELS = {label for _, label, _, _, expected in NUMERIC_VARIANTS
                         if expected.startswith('"')}
_NUMERIC_GROUPS = {label: "7-14.string" if label in _STRING_FALLBACK_LABELS
                  else label.split(".", 1)[0] for _, label, *_ in NUMERIC_VARIANTS}
SCHEMA_DIRECTED_FAMILIES = {"qwen3", "qwen3_coder", "minimax_m2", "glm47", "minimax_m3"}
# Solar Open2 types literal values with the Qwen converter, not the supplier's first-type rule, so it keeps the
# integer/string union (like Qwen3) rather than narrowing it.
NUMERIC_SCHEMA_DIRECTED_FAMILIES = SCHEMA_DIRECTED_FAMILIES | {"beam", "nemotron_v3", "solar_open2"}


def numeric_group(label):
    return _NUMERIC_GROUPS.get(label)


def applicable(family, label):
    group = numeric_group(label)
    return group is not None and (group != "7-14.string" or family in NUMERIC_SCHEMA_DIRECTED_FAMILIES)


def numeric_schema(family, label, schema):
    # The original Qwen/M2 union probes are immutable. GLM, M3, Beam, and
    # Nemotron prefer strings in that union, so numeric-fidelity probes require
    # an integer alone for those families.
    if numeric_group(label) == "7-14" and family in {"glm47", "minimax_m3", "beam", "nemotron_v3"} and schema.get("type") == ["integer", "string"]:
        return {"type": "integer"}
    return schema


def numeric_description(label):
    return NUMERIC_DESCRIPTIONS[numeric_group(label)]


def numeric_expected(family, label, raw, expected):
    # These schema-directed parsers normalize integral tokens; the independent
    # decimal oracle still checks their exact value.
    if numeric_group(label) == "7-14" and family in {"qwen3", "qwen3_coder", "minimax_m2", "glm47"}:
        return expected
    if numeric_group(label) == "7-14":
        return raw
    return expected


def unified_numeric_expected(family, label, raw, expected):
    """Keep schema coercion separate from JSON-native numeric preservation."""
    # Beam and INTELLECT-4 type a value by its JSON literal: a decimal is a number,
    # which an integer/string union does not admit, so the text stays a string.
    if (family in ("beam", "intellect4") and numeric_group(label) == "7-14"
            and not label.split(".", 1)[1].startswith(("const_", "enum_"))):
        return json.dumps(raw)
    if numeric_group(label) == "7-14" and family in NUMERIC_SCHEMA_DIRECTED_FAMILIES:
        return expected
    return numeric_expected(family, label, raw, expected)


def arguments_json(token):
    return '{"value":' + token + '}'


def _reject_json_constant(value):
    raise ValueError(f"non-JSON numeric constant: {value}")


def _decimal_or_token(token):
    try:
        return Decimal(token)
    except DecimalException:
        return _JsonNumberToken(token)


def _signed_integer(value):
    sign = -1 if value.startswith("-") else 1
    digits = value.lstrip("+-").lstrip("0") or "0"
    return (0 if digits == "0" else sign), digits


def _add_magnitudes(left, right):
    result = []
    carry = 0
    for offset in range(1, max(len(left), len(right)) + 1):
        total = carry
        if offset <= len(left):
            total += ord(left[-offset]) - ord("0")
        if offset <= len(right):
            total += ord(right[-offset]) - ord("0")
        result.append(chr(ord("0") + total % 10))
        carry = total // 10
    if carry:
        result.append(chr(ord("0") + carry))
    return "".join(reversed(result))


def _subtract_magnitudes(larger, smaller):
    result = []
    borrow = 0
    for offset in range(1, len(larger) + 1):
        digit = ord(larger[-offset]) - ord("0") - borrow
        if offset <= len(smaller):
            digit -= ord(smaller[-offset]) - ord("0")
        borrow = digit < 0
        result.append(chr(ord("0") + digit + (10 if borrow else 0)))
    return "".join(reversed(result)).lstrip("0") or "0"


def _add_signed_integers(left, right):
    left_sign, left_digits = _signed_integer(left)
    right_sign, right_digits = _signed_integer(right)
    if left_sign == 0:
        return ("-" if right_sign < 0 else "") + right_digits
    if right_sign == 0:
        return ("-" if left_sign < 0 else "") + left_digits
    if left_sign == right_sign:
        digits = _add_magnitudes(left_digits, right_digits)
        return ("-" if left_sign < 0 else "") + digits
    if len(left_digits) == len(right_digits) and left_digits == right_digits:
        return "0"
    left_larger = (len(left_digits), left_digits) > (len(right_digits), right_digits)
    larger, smaller = (left_digits, right_digits) if left_larger else (right_digits, left_digits)
    sign = left_sign if left_larger else right_sign
    digits = _subtract_magnitudes(larger, smaller)
    return ("-" if sign < 0 else "") + digits


def _canonical_json_number(token):
    match = re.fullmatch(r"(-?)(0|[1-9][0-9]*)(?:\.([0-9]+))?(?:[eE]([+-]?[0-9]+))?", token)
    if match is None:
        raise ValueError(f"invalid JSON number token: {token}")
    sign, integer, fraction, exponent = match.groups()
    fraction = fraction or ""
    digits = (integer + fraction).lstrip("0")
    if not digits:
        return ["number", 0, [], 0]
    trailing_zeroes = len(digits) - len(digits.rstrip("0"))
    if trailing_zeroes:
        digits = digits[:-trailing_zeroes]
    exponent = _add_signed_integers(exponent or "0", str(trailing_zeroes - len(fraction)))
    exponent_digits = exponent.lstrip("-")
    if len(exponent_digits) <= 18:
        exponent = int(exponent)
    return ["number", 1 if sign else 0, [int(digit) for digit in digits], exponent]


def canonical_arguments(arguments):
    """Typed decimal comparison without conflating JSON strings and numbers."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments, parse_float=_decimal_or_token, parse_int=_decimal_or_token,
                                   parse_constant=_reject_json_constant)
        except ValueError:
            return ["invalid_json", arguments]
    return canonical_value(arguments)


def canonical_value(value):
    if isinstance(value, dict):
        return ["object", [[key, canonical_value(item)] for key, item in sorted(value.items())]]
    if isinstance(value, list):
        return ["array", [canonical_value(item) for item in value]]
    if isinstance(value, _JsonNumberToken):
        return _canonical_json_number(value)
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return [type(value).__name__, value]
    number = Decimal(str(value))
    if not number.is_finite():
        return ["invalid_number", str(number)]
    # Decimal.normalize() uses the current precision and can itself round.
    sign, digits, exponent = number.as_tuple()
    digits = list(digits)
    while digits and digits[-1] == 0:
        digits.pop()
        exponent += 1
    return ["number", sign if digits else 0, digits, exponent if digits else 0]


def canonical_events(events):
    return [dict(event, arguments=canonical_arguments(event["arguments"]))
            if event.get("kind") == "tool_call" else event for event in events]
