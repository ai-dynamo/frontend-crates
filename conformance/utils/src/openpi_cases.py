#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Author the OpenPI request-frame conformance inputs.

Writes ``conformance/fixtures-openpi/inputs.jsonl``: one binary WebSocket frame
per line, as ``{"id", "frame"}`` (hex) or ``{"id", "frame_spec"}`` for frames
too large to store. The file holds inputs only. What a server does with each
frame is recorded separately by ``capture_openpi_vllm_omni.py``.

    python3 conformance/utils/src/openpi_cases.py            # rewrite inputs.jsonl
    python3 conformance/utils/src/openpi_cases.py --check    # fail if it is stale

Standard library only. Frames are assembled from raw MessagePack pieces so they
can hold shapes a normal encoder refuses to produce.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

OUTPUT = Path(__file__).resolve().parents[2] / "fixtures-openpi" / "inputs.jsonl"
MAX_PAYLOAD = 64 * 1024 * 1024

# ---------------------------------------------------------------------------
# Raw MessagePack pieces. Each helper returns encoded bytes.
# ---------------------------------------------------------------------------

NIL = b"\xc0"
TRUE = b"\xc3"
FALSE = b"\xc2"


def i(value: int) -> bytes:
    """Shortest integer encoding."""
    if 0 <= value < 128:
        return bytes([value])
    if -32 <= value < 0:
        return struct.pack("b", value)
    if value >= 0:
        for limit, head, fmt in ((1 << 8, 0xCC, ">B"), (1 << 16, 0xCD, ">H"), (1 << 32, 0xCE, ">I"), (1 << 64, 0xCF, ">Q")):
            if value < limit:
                return bytes([head]) + struct.pack(fmt, value)
    else:
        for limit, head, fmt in ((1 << 7, 0xD0, ">b"), (1 << 15, 0xD1, ">h"), (1 << 31, 0xD2, ">i"), (1 << 63, 0xD3, ">q")):
            if value >= -limit:
                return bytes([head]) + struct.pack(fmt, value)
    raise ValueError(value)


def f64(value: float) -> bytes:
    return b"\xcb" + struct.pack(">d", value)


def f32(value: float) -> bytes:
    return b"\xca" + struct.pack(">f", value)


def raw_str(data: bytes) -> bytes:
    n = len(data)
    if n < 32:
        head = bytes([0xA0 | n])
    elif n < 256:
        head = b"\xd9" + bytes([n])
    elif n < 65536:
        head = b"\xda" + struct.pack(">H", n)
    else:
        head = b"\xdb" + struct.pack(">I", n)
    return head + data


def s(text: str) -> bytes:
    return raw_str(text.encode("utf-8"))


def b(data: bytes) -> bytes:
    n = len(data)
    if n < 256:
        head = b"\xc4" + bytes([n])
    elif n < 65536:
        head = b"\xc5" + struct.pack(">H", n)
    else:
        head = b"\xc6" + struct.pack(">I", n)
    return head + bytes(data)


def a(*items: bytes) -> bytes:
    n = len(items)
    head = bytes([0x90 | n]) if n < 16 else b"\xdc" + struct.pack(">H", n)
    return head + b"".join(items)


def m(*pairs: tuple[bytes, bytes]) -> bytes:
    n = len(pairs)
    head = bytes([0x80 | n]) if n < 16 else b"\xde" + struct.pack(">H", n)
    return head + b"".join(k + v for k, v in pairs)


def ext(code: int, data: bytes) -> bytes:
    fixed = {1: 0xD4, 2: 0xD5, 4: 0xD6, 8: 0xD7, 16: 0xD8}
    if len(data) in fixed:
        return bytes([fixed[len(data)]]) + struct.pack("b", code) + data
    return b"\xc7" + bytes([len(data)]) + struct.pack("b", code) + data


def timestamp(seconds: int = 1_700_000_000) -> bytes:
    return b"\xd6\xff" + struct.pack(">I", seconds)


def nest(depth: int, opener: bytes = b"\x91", leaf: bytes = NIL) -> bytes:
    return opener * depth + leaf


def bk(name: str) -> bytes:
    """A marker key the way the reference encoder writes it: as ``bin``."""
    return b(name.encode())


def nd(dtype: bytes = s("<f4"), shape: bytes | None = a(i(1)), data: bytes | None = b(bytes(4)),
       flag: bytes = TRUE, key=bk, extra: tuple = ()) -> bytes:
    """openpi-client ndarray marker."""
    pairs = [(key("__ndarray__"), flag)]
    for name, value in (("data", data), ("dtype", dtype), ("shape", shape)):
        if value is not None:
            pairs.append((key(name), value))
    return m(*pairs, *extra)


def gen(dtype: bytes, data: bytes, flag: bytes = TRUE, key=bk) -> bytes:
    """openpi-client scalar marker."""
    return m((key("__npgeneric__"), flag), (key("data"), data), (key("dtype"), dtype))


def leg(dtype: bytes = s("<f4"), kind: bytes | None = b(b"f"), shape: bytes | None = a(i(1)),
        data: bytes | None = b(bytes(4)), flag: bytes | None = TRUE, key=bk) -> bytes:
    """Legacy vLLM marker; a falsy ``flag`` makes it a scalar."""
    pairs = []
    for name, value in (("nd", flag), ("type", dtype), ("kind", kind), ("shape", shape), ("data", data)):
        if value is not None:
            pairs.append((key(name), value))
    return m(*pairs)


def leg_scalar(dtype: str, data: bytes) -> bytes:
    kind = dtype.lstrip("<>|=")[0]
    return leg(dtype=s(dtype), kind=b(kind.encode()), shape=None, data=b(data), flag=FALSE)


def arr(dtype: str, shape: tuple[int, ...], data: bytes, legacy: bool = False) -> bytes:
    dims = a(*[i(d) for d in shape])
    if legacy:
        kind = dtype.lstrip("<>|=")[0]
        return leg(dtype=s(dtype), kind=b(kind.encode()), shape=dims, data=b(data))
    return nd(dtype=s(dtype), shape=dims, data=b(data))


def utf32(text: str) -> bytes:
    return text.encode("utf-32-le")


# x87 extended precision, as NumPy stores ``longdouble`` on x86-64 Linux.
LONGDOUBLE_1P5 = bytes(7) + b"\xc0\xff\x3f" + bytes(6)
LONGDOUBLE_0 = bytes(16)
I64_MIN = struct.pack("<q", -(2**63))

# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------

CASES: list[dict[str, Any]] = []
_IDS: set[str] = set()


def case(case_id: str, frame: bytes | None = None, *, spec: dict | None = None, note: str = "") -> None:
    assert case_id not in _IDS, case_id
    _IDS.add(case_id)
    entry: dict[str, Any] = {"id": case_id}
    if spec is not None:
        entry["frame_spec"] = spec
    else:
        assert frame is not None
        entry["frame"] = frame.hex()
    if note:
        entry["note"] = note
    CASES.append(entry)


def deep(case_id: str, prefix: bytes, unit: bytes, count: int, suffix: bytes) -> None:
    """A frame of ``prefix + unit * count + suffix``, stored unexpanded when it is large."""
    if count <= 1000:
        case(case_id, prefix + unit * count + suffix)
    else:
        case(case_id, spec={"kind": "repeat", "prefix": prefix.hex(), "unit": unit.hex(), "count": count, "suffix": suffix.hex()})


def field(name: str, value: bytes) -> bytes:
    return m((s(name), value))


def values_of_every_type() -> list[tuple[str, bytes]]:
    return [
        ("nil", NIL), ("false", FALSE), ("true", TRUE),
        ("int_0", i(0)), ("int_1", i(1)), ("int_neg1", i(-1)), ("int_5", i(5)),
        ("int_i64_min", i(-(2**63))), ("int_u64_max", i(2**64 - 1)), ("int_2p63", i(2**63)),
        ("float_0", f64(0.0)), ("float_neg0", f64(-0.0)), ("float_1", f64(1.0)), ("float_1p5", f64(1.5)),
        ("float_nan", f64(math.nan)), ("float_inf", f64(math.inf)), ("float_neginf", f64(-math.inf)),
        ("float_1e16", f64(1e16)), ("float_1e15", f64(123456789012345.0)), ("float_1em5", f64(1e-5)),
        ("float_1em4", f64(1e-4)), ("float_0p1", f64(0.1)), ("float_1e22", f64(1e22)),
        ("float_1e300", f64(1e300)), ("float_big_exact", f64(9007199254740993.0)),
        ("float_neg_frac", f64(-2.75)), ("float32_0p1", f32(0.1)), ("float32_1p5", f32(1.5)),
        ("float_5em324", f64(5e-324)), ("float_max", f64(1.7976931348623157e308)),
        ("str_empty", s("")), ("str_a", s("a")), ("str_reset", s("reset")), ("str_unicode", s("résumé 世界")),
        ("str_quotes", s("it's \"q\"")), ("str_ctrl", s("a\nb\t\x00\x7f")), ("str_space", s(" ")),
        ("bin_empty", b(b"")), ("bin_ab", b(b"ab")), ("bin_mixed", b(b"a'\"\\\n\r\t\x00\x7f\xff")), ("bin_reset", b(b"reset")),
        ("bin_single_quote", b(b"it's")), ("bin_both_quotes", b(b"'\"")),
        ("array_empty", a()), ("array_1", a(i(1))), ("array_mixed", a(i(1), s("a"), a(f64(2.5), NIL, TRUE))),
        ("array_falsy_item", a(i(0))),
        ("map_empty", m()), ("map_a1", m((s("a"), i(1)))), ("map_int_key", m((i(1), s("b")))),
        ("ext_5", ext(5, b"\x01\x02")), ("ext_empty", ext(7, b"")), ("timestamp", timestamp()),
    ]


def numpy_values() -> list[tuple[str, bytes]]:
    out: list[tuple[str, bytes]] = []
    scalars = [
        ("i64_5", "<i8", 5, "<q"), ("i64_0", "<i8", 0, "<q"), ("i64_neg", "<i8", -7, "<q"), ("i8_3", "|i1", 3, "b"),
        ("u8_1", "|u1", 1, "B"), ("u64_max", "<u8", 2**64 - 1, "<Q"), ("u16_0", "<u2", 0, "<H"),
        ("be_i4_258", ">i4", 258, ">i"), ("f32_1p5", "<f4", 1.5, "<f"), ("f32_0p1", "<f4", 0.1, "<f"),
        ("f64_0p1", "<f8", 0.1, "<d"), ("f64_0", "<f8", 0.0, "<d"), ("f64_neg0", "<f8", -0.0, "<d"),
        ("f64_nan", "<f8", math.nan, "<d"), ("f64_inf", "<f8", math.inf, "<d"), ("f64_1e16", "<f8", 1e16, "<d"),
        ("f32_1e16", "<f4", 1e16, "<f"), ("f32_1em5", "<f4", 1e-5, "<f"), ("f64_big", "<f8", 1e300, "<d"),
        ("f64_neg_2p9", "<f8", -2.9, "<d"), ("be_f8_3", ">f8", 3.0, ">d"), ("f16_1p5", "<f2", 1.5, "<e"),
        ("f16_0p1", "<f2", 0.1, "<e"), ("f64_3", "<f8", 3.0, "<d"),
        ("bool_true", "|b1", True, "?"), ("bool_false", "|b1", False, "?"),
    ]
    for name, dtype, value, fmt in scalars:
        packed = struct.pack(fmt, value)
        encoded = (TRUE if value else FALSE) if isinstance(value, bool) else (i(value) if isinstance(value, int) else f64(value))
        out.append((f"gen_{name}", gen(s(dtype), encoded)))
        out.append((f"legscalar_{name}", leg_scalar(dtype, packed)))
    out += [
        ("gen_str_abc", gen(s("<U3"), s("abc"))), ("gen_str_empty", gen(s("U"), s(""))),
        ("gen_str_42", gen(s("str"), s("42"))), ("gen_str_reset", gen(s("U"), s("reset"))),
        ("gen_str_space", gen(s("U"), s(" "))), ("gen_str_from_int", gen(s("U"), i(42))),
        ("gen_str_from_list", gen(s("U"), a(i(1)))), ("gen_str_from_empty_list", gen(s("U"), a())),
        ("gen_str_from_nil", gen(s("U"), NIL)), ("gen_str_from_bin", gen(s("U"), b(b"42"))),
        ("gen_bytes_42", gen(s("S"), b(b"42"))), ("gen_bytes_empty", gen(s("S"), b(b""))),
        ("gen_bytes_from_str", gen(s("S"), s("42"))), ("gen_bytes_from_int", gen(s("S"), i(42))),
        ("gen_bytes_from_nil", gen(s("S"), NIL)), ("gen_bytes_from_map", gen(s("S"), m())),
        ("gen_timedelta_5", gen(s("m8"), i(5))), ("gen_timedelta_0", gen(s("m8"), i(0))),
        ("gen_timedelta_neg", gen(s("m8"), i(-3))), ("gen_timedelta_nat", gen(s("m8"), s("NaT"))),
        ("gen_datetime", gen(s("M8[s]"), s("2024-01-02"))), ("gen_datetime_nat", gen(s("M8"), s("NaT"))),
        ("gen_int_from_list_one", gen(s("<i8"), a(i(7)))), ("gen_int_from_list_two", gen(s("<i8"), a(i(7), i(8)))),
        ("gen_int_from_list_empty", gen(s("<i8"), a())), ("gen_int_from_nested_one", gen(s("<i8"), a(a(i(0))))),
        ("gen_float_from_list_one", gen(s("<f8"), a(f64(2.5)))), ("gen_bool_from_list_one", gen(s("?"), a(TRUE))),
        ("gen_longdouble_1p5", gen(s("<f16"), f64(1.5))), ("gen_longdouble_0", gen(s("g"), i(0))),
        ("legscalar_str_reset", leg_scalar("<U5", utf32("reset"))), ("legscalar_str_42", leg_scalar("<U2", utf32("42"))),
        ("legscalar_str_padded", leg_scalar("<U4", utf32("42\0\0"))), ("legscalar_str_empty", leg_scalar("<U2", bytes(8))),
        ("legscalar_str_space", leg_scalar("<U1", utf32(" "))), ("legscalar_str_be", leg_scalar(">U2", "42".encode("utf-32-be"))),
        ("legscalar_str_bad_codepoint", leg_scalar("<U1", struct.pack("<I", 0x110000))),
        ("legscalar_str_surrogate", leg_scalar("<U1", struct.pack("<I", 0xD800))),
        ("legscalar_str_inner_nul", leg_scalar("<U3", utf32("4\x002"))),
        ("legscalar_bytes_42", leg_scalar("S2", b"42")), ("legscalar_bytes_padded", leg_scalar("S4", b"42\0\0")),
        ("legscalar_bytes_empty", leg_scalar("S2", b"\0\0")), ("legscalar_bytes_inner_nul", leg_scalar("S3", b"4\x002")),
        ("legscalar_bytes_high", leg_scalar("S2", b"\xff'")),
        ("legscalar_timedelta", leg_scalar("<m8", struct.pack("<q", 5))), ("legscalar_timedelta_0", leg_scalar("<m8[s]", bytes(8))),
        ("legscalar_timedelta_nat", leg_scalar("<m8", I64_MIN)), ("legscalar_timedelta_neg", leg_scalar("<m8[ns]", struct.pack("<q", -4))),
        ("legscalar_datetime", leg_scalar("<M8[s]", struct.pack("<q", 5))), ("legscalar_datetime_0", leg_scalar("<M8[s]", bytes(8))),
        ("legscalar_datetime_nat", leg_scalar("<M8[D]", I64_MIN)),
        ("legscalar_longdouble_1p5", leg_scalar("<f16", LONGDOUBLE_1P5)), ("legscalar_longdouble_0", leg_scalar("<f16", LONGDOUBLE_0)),
        ("legscalar_f16_inf", leg_scalar("<f2", struct.pack("<e", math.inf))),
        ("legscalar_f16_subnormal", leg_scalar("<f2", b"\x01\x00")),
        ("legscalar_bool_2", leg_scalar("|b1", b"\x02")),
    ]
    q = lambda *values: struct.pack(f"<{len(values)}q", *values)
    arrays = [
        ("empty_f4", "<f4", (0,), b""), ("one_i8_7", "<i8", (1,), q(7)), ("one_i8_0", "<i8", (1,), q(0)),
        ("zero_d_i8_9", "<i8", (), q(9)), ("zero_d_i8_0", "<i8", (), q(0)), ("one_f4_2p5", "<f4", (1,), struct.pack("<f", 2.5)),
        ("two_i8", "<i8", (2,), q(1, 2)), ("one_bool_true", "|b1", (1,), b"\x01"), ("one_u1_0", "|u1", (1,), b"\x00"),
        ("nested_one", "<i4", (1, 1), struct.pack("<i", 3)), ("one_str_reset", "<U5", (1,), utf32("reset")),
        ("zero_d_str_reset", "<U5", (), utf32("reset")), ("one_str_42", "<U2", (1,), utf32("42")),
        ("one_str_empty", "<U2", (1,), bytes(8)), ("one_str_space", "<U1", (1,), utf32(" ")),
        ("zero_d_f8", "<f8", (), struct.pack("<d", 1.25)), ("zero_d_f4_0p1", "<f4", (), struct.pack("<f", 0.1)),
        ("one_bytes_42", "S2", (1,), b"42"), ("one_bytes_reset", "S5", (1,), b"reset"), ("one_bytes_empty", "S2", (1,), b"\0\0"),
        ("zero_d_bytes", "S2", (), b"42"), ("two_str", "<U5", (2,), utf32("resetreset")), ("empty_2d", "|u1", (0, 3), b""),
        ("one_f8_nan", "<f8", (1,), struct.pack("<d", math.nan)), ("one_f8_inf", "<f8", (1,), struct.pack("<d", math.inf)),
        ("one_datetime", "<M8[s]", (1,), q(5)), ("one_timedelta_5", "<m8", (1,), q(5)), ("one_timedelta_0", "<m8", (1,), q(0)),
        ("zero_d_bool_false", "|b1", (), b"\x00"), ("one_be_u2", ">u2", (1,), b"\x01\x02"),
        ("one_longdouble", "<f16", (1,), LONGDOUBLE_1P5), ("one_f2", "<f2", (1,), struct.pack("<e", 2.5)),
    ]
    for name, dtype, shape, data in arrays:
        out.append((f"nd_{name}", arr(dtype, shape, data)))
        out.append((f"legnd_{name}", arr(dtype, shape, data, legacy=True)))
    return out


def typical_observation(legacy: bool = False) -> list[tuple[bytes, bytes]]:
    """A DROID-shaped observation with 8x8 images, as the Cosmos3 policy takes."""
    state = 0x12345678
    def noise(count: int) -> bytes:
        nonlocal state
        out = bytearray()
        for _ in range(count):
            state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
            out.append(state >> 24)
        return bytes(out)

    obs = [(s("prompt"), s("pick up the banana and place it in the bowl"))]
    for key in ("observation/wrist_image_left", "observation/exterior_image_1_left", "observation/exterior_image_2_left"):
        obs.append((s(key), arr("|u1", (8, 8, 3), noise(192), legacy)))
    joints = struct.pack("<7f", 0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7)
    obs.append((s("observation/joint_position"), arr("<f4", (7,), joints, legacy)))
    obs.append((s("observation/gripper_position"), arr("<f4", (1,), struct.pack("<f", 0.25), legacy)))
    return obs


def build_policy() -> None:
    """Frames the serving layer accepts; the deployed policy decides what happens next."""
    obs = typical_observation()
    seed = (s("seed"), i(1234))
    case("policy/valid_observation", m(*obs, seed))
    case("policy/valid_observation_legacy", m(*typical_observation(legacy=True), seed))
    case("policy/n_2", m(*obs, seed, (s("sampling_params"), m((s("n"), i(2))))))
    case("policy/num_inference_steps_2", m(*obs, seed, (s("sampling_params"), m((s("num_inference_steps"), i(2))))))
    case("policy/missing_prompt", m(*obs[1:], seed))
    case("policy/no_observation", m((s("endpoint"), s("infer"))))
    case("policy/missing_images", m(obs[0], *obs[4:], seed))
    case("policy/unknown_endpoint", m(*obs, seed, (s("endpoint"), s("something-else"))))
    case("policy/seed_beyond_64_bits", m(*obs, (s("seed"), s("123456789012345678901234567890"))))


def build_top_level() -> None:
    case("top/empty_frame", b"", note="the server ignores empty binary frames")
    for name, value in values_of_every_type():
        case(f"top/{name}", value)
    case("top/empty_map_trailing_nil", m() + NIL)
    case("top/empty_map_trailing_map", m() + m())
    case("top/reserved_c1", b"\xc1")
    case("top/garbage", b"\xc1\xff\x00garbage")
    case("top/map_with_reserved_value", field("x", b"\xc1"))
    case("top/ndarray", nd())
    case("top/legacy_ndarray", leg())
    case("top/scalar", gen(s("<i8"), i(1)))
    obs = m(*typical_observation(), (s("endpoint"), s("infer")), (s("session_id"), s("robot-7")), (s("seed"), i(1234)))
    case("top/typical_openpi", obs)
    for cut in sorted({1, 2, 8, len(obs) // 2, len(obs) - 5, len(obs) - 1}):
        case(f"top/typical_truncated_{cut}", obs[:cut])
    case("top/typical_legacy", m(*typical_observation(legacy=True), (s("session_id"), s("robot-7")), (s("seed"), i(1234))))
    case("top/typical_no_routing_keys", m(*typical_observation()))
    for name, head in [("map16", b"\xde\x00\x01"), ("map32", b"\xdf\x00\x00\x00\x01"),
                       ("map16_short", b"\xde\x00\x02"), ("map32_huge", b"\xdf\xff\xff\xff\xff")]:
        case(f"top/{name}", head + s("x") + NIL)
    for name, value in [("array32_huge", b"\xdd\xff\xff\xff\xff"), ("bin32_huge", b"\xc6\xff\xff\xff\xff"),
                        ("str32_huge", b"\xdb\xff\xff\xff\xff"), ("ext32_huge", b"\xc9\xff\xff\xff\xff\x01"),
                        ("array16_short", b"\xdc\x00\x02\xc0"), ("bin8_short", b"\xc4\x05ab"), ("str8_short", b"\xd9\x05ab"),
                        ("float64_short", b"\xcb\x00\x00"), ("uint64_short", b"\xcf\x00")]:
        case(f"top/value_{name}", field("x", value))
    case("top/payload_at_limit", spec={"kind": "padded_map", "len": MAX_PAYLOAD})
    case("top/payload_over_limit", spec={"kind": "padded_map", "len": MAX_PAYLOAD + 1})
    case("top/zeros_over_limit", spec={"kind": "zeros", "len": MAX_PAYLOAD + 1024})


def build_keys() -> None:
    keys = [
        ("nil", NIL), ("true", TRUE), ("false", FALSE), ("int", i(7)), ("neg_int", i(-7)), ("u64", i(2**64 - 1)),
        ("float", f64(1.5)), ("nan", f64(math.nan)), ("str_empty", s("")), ("bin", b(b"k")), ("bin_empty", b(b"")),
        ("array_empty", a()), ("array", a(i(1), s("a"))), ("array_nested", a(a(i(1)))), ("array_of_map", a(m())),
        ("array_of_bin", a(b(b"x"))), ("map_empty", m()), ("map", m((s("a"), i(1)))), ("ext", ext(3, b"x")),
        ("timestamp", timestamp()), ("float32", f32(1.5)), ("array_of_ext", a(ext(3, b"x"))),
        ("array_of_float", a(f64(1.0))), ("array_of_nil", a(NIL)), ("array_of_timestamp", a(timestamp())),
        ("array_deep_map", a(a(a(m())))), ("bad_timestamp", b"\xd4\xff\x00"),
    ]
    for name, key in keys:
        case(f"keys/top_{name}", m((key, i(1))))
        case(f"keys/nested_{name}", field("x", m((key, i(1)))))
        case(f"keys/in_array_{name}", field("x", a(m((key, i(1))))))
    case("keys/bin_endpoint_is_not_endpoint", m((b(b"endpoint"), s("reset"))))
    case("keys/bin_seed_is_not_seed", m((b(b"seed"), s("nope"))))
    case("keys/bin_session_is_not_session", m((b(b"session_id"), s("x"))))
    case("keys/bin_sampling_is_not_sampling", m((b(b"sampling_params"), i(5))))
    case("keys/duplicate_endpoint_last_wins_infer", m((s("endpoint"), s("reset")), (s("endpoint"), s("infer"))))
    case("keys/duplicate_endpoint_last_wins_reset", m((s("endpoint"), s("infer")), (s("endpoint"), s("reset"))))
    case("keys/duplicate_seed_last_wins", m((s("seed"), s("bad")), (s("seed"), i(3))))
    case("keys/duplicate_seed_last_bad", m((s("seed"), i(3)), (s("seed"), s("bad"))))
    case("keys/duplicate_session", m((s("session_id"), s("a")), (s("session_id"), s("b"))))
    case("keys/duplicate_bad_marker_then_good", m((s("x"), nd(dtype=s("<c8"))), (s("x"), i(1))))
    case("keys/duplicate_good_then_bad_marker", m((s("x"), i(1)), (s("x"), nd(dtype=s("<c8")))))
    case("keys/int_and_true_collide", m((i(1), s("a")), (TRUE, s("b"))))
    # Two keys Python treats as equal fold into one entry holding the later
    # value, so the malformed marker under the first key is never looked at.
    # Keys that only look alike stay apart, and the marker fails the request.
    bad = nd(dtype=s("<c8"))
    ts32 = timestamp(1_700_000_000)
    ts64 = lambda nanos: b"\xd7\xff" + struct.pack(">Q", (nanos << 34) | 1_700_000_000)
    ts96 = lambda nanos: b"\xc7\x0c\xff" + struct.pack(">Iq", nanos, 1_700_000_000)
    one_wide = b"\xcc\x01"
    pairs = [
        ("tuple_fixarray_vs_array16", a(i(1)), b"\xdc\x00\x01" + i(1)),
        ("tuple_fixint_vs_uint8", a(i(1)), a(one_wide)),
        ("tuple_fixint_vs_int64", a(i(1)), a(b"\xd3" + struct.pack(">q", 1))),
        ("tuple_array32_and_uint64", a(i(1)), b"\xdd\x00\x00\x00\x01\xcf" + struct.pack(">Q", 1)),
        ("tuple_int_vs_float", a(i(1)), a(f64(1.0))),
        ("tuple_int_vs_float32", a(i(1)), a(f32(1.0))),
        ("tuple_int_vs_true", a(i(1)), a(TRUE)),
        ("tuple_zero_vs_false", a(i(0)), a(FALSE)),
        ("tuple_zero_vs_negative_zero", a(i(0)), a(f64(-0.0))),
        ("tuple_float32_vs_float64", a(f32(1.5)), a(f64(1.5))),
        ("tuple_float32_vs_float64_inexact", a(f32(0.1)), a(f64(0.1))),
        ("tuple_nan_vs_nan", a(f64(math.nan)), a(f64(math.nan))),
        ("tuple_inf_vs_inf", a(f64(math.inf)), a(f32(math.inf))),
        ("tuple_big_int_vs_float", a(i(2**63)), a(f64(2.0**63))),
        ("tuple_big_int_vs_inexact_float", a(i(2**63 + 1)), a(f64(2.0**63))),
        ("tuple_neg_int_vs_float", a(i(-5)), a(f64(-5.0))),
        ("tuple_str_vs_bin", a(s("a")), a(b(b"a"))),
        ("tuple_str_vs_str8", a(s("a")), a(b"\xd9\x01a")),
        ("tuple_bin8_vs_bin16", a(b(b"a")), a(b"\xc5\x00\x01a")),
        ("tuple_nil_vs_false", a(NIL), a(FALSE)),
        ("tuple_nil_vs_nil", a(NIL), a(NIL)),
        ("tuple_empty_vs_empty16", a(), b"\xdc\x00\x00"),
        ("tuple_empty_vs_nil", a(), NIL),
        ("tuple_one_vs_scalar_one", a(i(1)), i(1)),
        ("tuple_nested", a(a(i(1)), s("x")), a(b"\xdc\x00\x01" + one_wide, b"\xd9\x01x")),
        ("tuple_nested_vs_flat", a(a(i(1))), a(i(1))),
        ("tuple_nested_float_vs_int", a(a(a(f64(2.0)))), a(a(a(i(2))))),
        ("tuple_order_matters", a(i(1), i(2)), a(i(2), i(1))),
        ("tuple_prefix", a(i(1)), a(i(1), i(1))),
        ("tuple_nested_nan", a(a(f64(math.nan))), a(a(f64(math.nan)))),
        ("tuple_timestamp32_vs_64", a(ts32), a(ts64(0))),
        ("tuple_timestamp32_vs_96", a(ts32), a(ts96(0))),
        ("tuple_timestamp_sub_microsecond", a(ts32), a(ts64(499))),
        ("tuple_timestamp_half_microsecond", a(ts32), a(ts64(500))),
        ("tuple_timestamp_one_microsecond", a(ts32), a(ts64(1000))),
        ("tuple_timestamp_vs_int", a(ts32), a(i(1_700_000_000))),
        ("timestamp32_vs_64", ts32, ts64(0)),
        ("timestamp32_vs_96", ts32, ts96(0)),
        ("timestamp64_vs_96_nanos", ts64(5000), ts96(5000)),
        ("timestamp_sub_microsecond", ts32, ts96(499)),
        ("timestamp_half_microsecond", ts32, ts96(500)),
        ("timestamp_999_nanos", ts32, ts64(999)),
        ("timestamp_1499_vs_1000_nanos", ts64(1000), ts64(1499)),
        ("timestamp_1500_vs_1000_nanos", ts64(1000), ts64(1500)),
        ("timestamp_1500_vs_2000_nanos", ts64(2000), ts64(1500)),
        ("timestamp_2500_vs_2000_nanos", ts64(2000), ts64(2500)),
        ("timestamp_2500_vs_3000_nanos", ts64(3000), ts64(2500)),
        ("timestamp_one_microsecond", ts32, ts64(1000)),
        ("timestamp_next_second", timestamp(1_700_000_001), ts64(999_999_999)),
        ("int_vs_uint8", i(1), one_wide),
        ("int_vs_float", i(1), f64(1.0)),
        ("float_vs_float32", f64(1.5), f32(1.5)),
        ("nan_vs_nan", f64(math.nan), f64(math.nan)),
        ("zero_vs_false", i(0), FALSE),
        ("str_vs_bin", s("a"), b(b"a")),
        ("str_vs_str16", s("a"), b"\xda\x00\x01a"),
        ("bin_vs_bin32", b(b"a"), b"\xc6\x00\x00\x00\x01a"),
        ("nil_vs_nil", NIL, NIL),
        ("big_int_vs_float", i(2**63), f64(2.0**63)),
        ("u64_max_vs_float", i(2**64 - 1), f64(2.0**64)),
    ]
    for name, first, second in pairs:
        case(f"keys/equal_{name}", m((first, bad), (second, i(1))))
        case(f"keys/equal_{name}_nested", field("x", m((first, bad), (second, i(1)))))
    case("keys/equal_three_encodings", m((a(i(1)), bad), (a(one_wide), bad), (a(f64(1.0)), i(1))))
    case("keys/equal_last_is_bad", m((a(i(1)), i(1)), (a(one_wide), bad)))
    case("keys/equal_tuple_in_marker_is_ignored", field("x", nd(extra=((a(i(1)), bad), (a(one_wide), bad)))))
    case("keys/many", m(*[(s(f"k{n}"), i(n)) for n in range(40)]))
    case("keys/endpoint_prefix_is_not_endpoint", m((raw_str(b"endpoint".ljust(40, b"x")), s("reset"))))
    case("keys/endpoint_noncanonical_str8", m((b"\xd9\x08endpoint", s("reset"))))
    case("keys/endpoint_noncanonical_str16", m((b"\xda\x00\x08endpoint", s("reset"))))
    case("keys/endpoint_noncanonical_str32", m((b"\xdb\x00\x00\x00\x08endpoint", s("reset"))))


def build_msgpack() -> None:
    bad = [("lone_ff", b"\xff"), ("truncated_seq", b"\xc3"), ("surrogate", b"\xed\xa0\x80"),
           ("overlong", b"\xc0\xaf"), ("above_max", b"\xf4\x90\x80\x80"), ("ok_4byte", "\U0001f600".encode()),
           ("ok_nul", b"a\x00b")]
    for name, data in bad:
        case(f"msgpack/utf8_value_{name}", field("x", raw_str(data)))
        case(f"msgpack/utf8_key_{name}", m((raw_str(data), i(1))))
        case(f"msgpack/utf8_nested_{name}", field("x", a(m((s("k"), raw_str(data))))))
        case(f"msgpack/utf8_session_{name}", field("session_id", raw_str(data)))
        case(f"msgpack/utf8_marker_dtype_{name}", field("x", nd(dtype=raw_str(data))))
        case(f"msgpack/utf8_marker_dtype_bin_{name}", field("x", nd(dtype=b(data))))
        case(f"msgpack/utf8_marker_extra_{name}", field("x", nd(extra=((s("extra"), raw_str(data)),))))
        case(f"msgpack/utf8_reset_extra_{name}", m((s("endpoint"), s("reset")), (s("x"), raw_str(data))))
    exts = [("fixext1", b"\xd4\x05\x00"), ("fixext2", b"\xd5\x05\x00\x00"), ("fixext4", b"\xd6\x05" + bytes(4)),
            ("fixext8", b"\xd7\x05" + bytes(8)), ("fixext16", b"\xd8\x05" + bytes(16)),
            ("ext8", b"\xc7\x03\x05abc"), ("ext8_empty", b"\xc7\x00\x05"), ("ext16", b"\xc8\x00\x03\x05abc"),
            ("ext32", b"\xc9\x00\x00\x00\x03\x05abc"), ("ext_neg_code", b"\xd4\x80\x00"),
            ("timestamp32", timestamp()), ("timestamp64", b"\xd7\xff" + struct.pack(">Q", (500 << 34) | 1_700_000_000)),
            ("timestamp64_nanos_max", b"\xd7\xff" + struct.pack(">Q", (999_999_999 << 34) | 1)),
            ("timestamp64_nanos_over", b"\xd7\xff" + struct.pack(">Q", (1_000_000_000 << 34) | 1)),
            ("timestamp64_seconds_max", b"\xd7\xff" + struct.pack(">Q", (1 << 34) - 1)),
            ("timestamp96", b"\xc7\x0c\xff" + struct.pack(">Iq", 5, 1_700_000_000)),
            ("timestamp96_negative", b"\xc7\x0c\xff" + struct.pack(">Iq", 5, -1_700_000_000)),
            ("timestamp96_nanos_over", b"\xc7\x0c\xff" + struct.pack(">Iq", 1_000_000_000, 1)),
            ("timestamp96_nanos_max", b"\xc7\x0c\xff" + struct.pack(">Iq", 999_999_999, 1)),
            ("timestamp96_far_future", b"\xc7\x0c\xff" + struct.pack(">Iq", 0, 2**62)),
            ("timestamp96_far_past", b"\xc7\x0c\xff" + struct.pack(">Iq", 0, -(2**62))),
            ("timestamp96_year_10000", b"\xc7\x0c\xff" + struct.pack(">Iq", 0, 253402300800)),
            ("timestamp96_year_9999", b"\xc7\x0c\xff" + struct.pack(">Iq", 0, 253402300799)),
            ("timestamp96_year_9999_nanos", b"\xc7\x0c\xff" + struct.pack(">Iq", 999_999_999, 253402300799)),
            ("timestamp96_year_9999_nanos_499", b"\xc7\x0c\xff" + struct.pack(">Iq", 999_999_499, 253402300799)),
            ("timestamp96_year_9999_nanos_500", b"\xc7\x0c\xff" + struct.pack(">Iq", 999_999_500, 253402300799)),
            ("timestamp96_year_1", b"\xc7\x0c\xff" + struct.pack(">Iq", 0, -62135596800)),
            ("timestamp96_year_0", b"\xc7\x0c\xff" + struct.pack(">Iq", 0, -62135596801)),
            ("timestamp96_year_0_nanos", b"\xc7\x0c\xff" + struct.pack(">Iq", 999_999_999, -62135596801)),
            ("timestamp_len1", b"\xd4\xff\x00"), ("timestamp_len2", b"\xd5\xff\x00\x00"),
            ("timestamp_len16", b"\xd8\xff" + bytes(16)), ("timestamp_len0", b"\xc7\x00\xff"),
            ("timestamp_len5", b"\xc7\x05\xff" + bytes(5)), ("timestamp32_max", b"\xd6\xff\xff\xff\xff\xff"),
            ("timestamp_ext8_len4", b"\xc7\x04\xff" + bytes(4)), ("timestamp_ext16_len8", b"\xc8\x00\x08\xff" + bytes(8))]
    for name, value in exts:
        case(f"msgpack/{name}_value", field("x", value))
        case(f"msgpack/{name}_in_array", field("x", a(value)))
    ints = [("u8", b"\xcc\x05"), ("u16", b"\xcd\x00\x05"), ("u32", b"\xce\x00\x00\x00\x05"),
            ("u64", b"\xcf" + struct.pack(">Q", 5)), ("i8", b"\xd0\x05"), ("i16", b"\xd1\x00\x05"),
            ("i32", b"\xd2\x00\x00\x00\x05"), ("i64", b"\xd3" + struct.pack(">q", 5)),
            ("i64_neg", b"\xd3" + struct.pack(">q", -5)), ("fixneg", b"\xfb"), ("u64_max", b"\xcf" + b"\xff" * 8)]
    for name, value in ints:
        case(f"msgpack/noncanonical_seed_{name}", field("seed", value))
        case(f"msgpack/noncanonical_session_{name}", field("session_id", value))
    # Values nest as far as the reference interpreter's stack allows. That
    # limit moves with the server's call depth, so these stay clear of it.
    # The `depth_reset_*_975` and `*_9993` cases sit at the limits a live
    # server showed, and are recorded differences where a capture disagrees.
    for depth in (1, 8, 31, 32, 33, 64, 100, 400, 900, 960, 990, 1000, 1100, 2000):
        deep(f"msgpack/depth_array_{depth}", b"\x81\xa1x", b"\x91", depth, NIL)
        deep(f"msgpack/depth_map_{depth}", b"\x81\xa1x", b"\x81\xa1k", depth, NIL)
    reset = b"\x82\xa8endpoint\xa5reset"
    for depth in (968, 969, 975):
        deep(f"msgpack/depth_reset_array_{depth}", reset + s("x"), b"\x91", depth, NIL)
    for depth in (967, 968, 975):
        deep(f"msgpack/depth_reset_map_{depth}", reset + s("x"), b"\x81\xa1k", depth, NIL)
    for depth in (9993, 9994):
        deep(f"msgpack/depth_reset_key_array_{depth}", reset, b"\x91", depth, NIL + i(1))
    for depth in (400, 2000, 9000, 11000, 100000):
        # Under a reset the rest of the map is still decoded.
        deep(f"msgpack/depth_reset_array_{depth}", reset + s("x"), b"\x91", depth, NIL)
        deep(f"msgpack/depth_top_array_{depth}", b"", b"\x91", depth, NIL)
        # Array keys become tuples and marker extras are never visited, so
        # only the MessagePack decoder's own nesting limit applies to them.
        deep(f"msgpack/depth_key_array_{depth}", b"\x81", b"\x91", depth, NIL + i(1))
        deep(f"msgpack/depth_reset_key_array_{depth}", reset, b"\x91", depth, NIL + i(1))
        extra = nd(extra=((s("extra"), b""),))
        deep(f"msgpack/depth_marker_extra_{depth}", b"\x81\xa1x" + extra, b"\x91", depth, NIL)


def build_endpoint() -> None:
    for name, value in values_of_every_type() + numpy_values():
        case(f"endpoint/{name}", field("endpoint", value))
    for name, value in [("Reset", s("Reset")), ("reset_space", s("reset ")), ("infer", s("infer")),
                        ("other", s("something-else")), ("reset_nul", s("reset\x00"))]:
        case(f"endpoint/str_{name}", field("endpoint", value))
    case("endpoint/reset_ignores_bad_seed", m((s("endpoint"), s("reset")), (s("seed"), s("bad"))))
    case("endpoint/reset_ignores_bad_sampling", m((s("endpoint"), s("reset")), (s("sampling_params"), i(5))))
    case("endpoint/reset_ignores_bad_n", m((s("endpoint"), s("reset")), (s("sampling_params"), m((s("n"), i(0))))))
    case("endpoint/reset_ignores_session", m((s("endpoint"), s("reset")), (s("session_id"), a(i(1), i(2)))))
    case("endpoint/reset_ignores_ambiguous_session",
         m((s("endpoint"), s("reset")), (s("session_id"), arr("<i8", (2,), bytes(16)))))
    case("endpoint/reset_still_needs_valid_markers",
         m((s("endpoint"), s("reset")), (s("x"), nd(dtype=s("<c8"), data=b(bytes(8))))))
    case("endpoint/ambiguous_endpoint_beats_bad_seed",
         m((s("endpoint"), arr("<i8", (2,), bytes(16))), (s("seed"), s("bad"))))


def build_session_id() -> None:
    for name, value in values_of_every_type() + numpy_values():
        case(f"session_id/{name}", field("session_id", value))
    extra = [
        ("int_big_neg", i(-123456789012)), ("float_1e21", f64(1e21)), ("float_123456789p125", f64(123456789.125)),
        ("float_neg_1em7", f64(-1e-7)), ("float_1p0e100", f64(1e100)), ("float_third", f64(1 / 3)),
        ("float_2p5e_15", f64(2.5e-15)), ("float_9999999999999998", f64(9999999999999998.0)),
        ("float_99999999999999990", f64(99999999999999990.0)), ("float_0p00012345", f64(0.00012345)),
        ("float_0p0000999", f64(0.0000999)), ("float_1234567890123456", f64(1234567890123456.0)),
        ("float32_16777216", f32(16777216.0)), ("float32_third", f32(1 / 3)), ("float32_1e10", f32(1e10)),
        ("float32_tiny", f32(1e-40)), ("float_1e_310", f64(1e-310)), ("float_neg_1e16", f64(-1e16)),
        ("str_default", s("default")), ("str_long", s("x" * 300)), ("str_astral", s("\U0001f600")),
        ("str_nonprintable", s("­͸")), ("bin_all_bytes", b(bytes(range(256)))),
        ("array_strs", a(s("a'b"), s('a"b'), s("\\"))), ("map_two", m((s("a"), i(1)), (s("b"), f64(0.5)))),
        ("array_ext", a(ext(5, b"x"))), ("array_timestamp", a(timestamp())),
    ]
    for name, value in extra:
        case(f"session_id/{name}", field("session_id", value))
    # Ids that have to be rendered are rendered up to 256 bytes or characters
    # of input; a plain string of any length is used as it is.
    for size in (255, 256, 257, 2000):
        case(f"session_id/bin_{size}_bytes", field("session_id", b(bytes([0xFF]) * size)))
        case(f"session_id/legscalar_bytes_{size}", field("session_id", leg_scalar(f"S{size}", b"x" * size)))
        case(f"session_id/legscalar_str_{size}", field("session_id", leg_scalar(f"<U{size}", utf32("x" * size))))
        case(f"session_id/gen_str_from_bin_{size}", field("session_id", gen(s("U"), b(b"x" * size))))
        case(f"session_id/gen_bytes_{size}", field("session_id", gen(s("S"), b(b"x" * size))))
        case(f"session_id/str_{size}", field("session_id", s("x" * size)))
    case("session_id/falsy_then_seed_error", m((s("session_id"), i(0)), (s("seed"), s("bad"))))
    case("session_id/ambiguous_beats_bad_seed", m((s("session_id"), arr("<i8", (2,), bytes(16))), (s("seed"), s("bad"))))


def build_seed() -> None:
    for name, value in values_of_every_type() + numpy_values():
        case(f"seed/{name}", field("seed", value))
    strings = [
        "12", " 12 ", "+12", "-12", "1_000", "_1", "1__0", "1_", "0x10", "0b1", "0o7", "1.5", "1e3", "\t12\n",
        "12\x00", "\x0012", "1 2", "007", "0", "-0", "+-1", "+ 1", "- 1", "+", "-", "++1", "٣٤",
        "１２", " 12", "12 ", "\x1c12", "\x1f12\x1e", "12\x0b\x0c", "​12", "﻿12",
        "1٣", "-٣_٤", "٣_", "\U0001d7ce\U0001d7cf", "²", "①", "௰", "৴",
        "inf", "nan", "True", "None", "1,000", "1L", "0_0", "00_1", "9223372036854775807", "9223372036854775808",
        "-9223372036854775808", "-9223372036854775809", "18446744073709551616",
        "123456789012345678901234567890", "ࡐ12", "12 ", "᠎12", "12 ", " 12 　",
        "\x8512", "1 2", "۳", "०", "\U0001d7d8", "᠐", "꘠", "\U0001e950",
        "\U00011066\U00011067", "༠", "၀", "០", "᧐", "᪀", "᭐", "꣐", "꯰",
        "\U000104a0", "\U00011136", "\U0001fbf0", "\U00016a60", "〇", "一", "½", "⁰", "₀",
        "٠0०", "-_1", "1_-", " _1", "  1 ", "1 _ 2", "　1　",
    ]
    for index, text in enumerate(strings):
        case(f"seed/str_{index:03d}", field("seed", s(text)), note=ascii(text))
        case(f"seed/genstr_{index:03d}", field("seed", gen(s("U"), s(text))), note=ascii(text))
    case("seed/str_4300_digits", field("seed", s("9" * 4300)))
    case("seed/str_4301_digits", field("seed", s("9" * 4301)))
    case("seed/str_4300_digits_signed_padded", field("seed", s(" -" + "9" * 4300 + " ")))
    case("seed/str_4300_digits_with_underscores", field("seed", s("_".join(["9"] * 4300))))
    case("seed/str_4301_digits_with_underscores", field("seed", s("_".join(["9"] * 4301))))
    case("seed/str_leading_zeros_4301", field("seed", s("0" * 4301)))
    case("seed/str_leading_zeros_4300", field("seed", s("0" * 4300)))
    case("seed/str_leading_zeros_then_digit", field("seed", s("0" * 4300 + "1")))
    case("seed/str_4300_arabic_digits", field("seed", s("٩" * 4300)))
    case("seed/str_4301_arabic_digits", field("seed", s("٩" * 4301)))
    case("seed/bin_4300_digits", field("seed", b(b"9" * 4300)))
    case("seed/bin_4301_digits", field("seed", b(b"9" * 4301)))
    for index, data in enumerate([b"12", b" 12 ", b"1_0", b"\xd9\xa3", b"", b"12\x00", b"\x0c12\x0b", b"-7", b"+7",
                                  b"\x1c12", b"\x8512", b"\xa012", b"1.5", b"0x1", b"12\r\n", b"_1", b"1_", b"\x0012"]):
        case(f"seed/bin_{index:02d}", field("seed", b(data)), note=repr(data))
        case(f"seed/genbytes_{index:02d}", field("seed", gen(s("S"), b(data))), note=repr(data))
    floats = [1.9, -1.9, 0.5, -0.5, 2.0**53, 2.0**63, -(2.0**63), 2.0**64, 1e19, 1.5e19, -1e19, 1e22, 1e23, 1e100,
              1.7976931348623157e308, 5e-324, 4.9, 123456789.99, 2.0**70 + 2.0**18, -(2.0**100), 2.0**1023]
    for index, value in enumerate(floats):
        case(f"seed/float_{index:02d}", field("seed", f64(value)), note=repr(value))
    # Long text: whitespace and zeros are free, and a string scalar too long
    # to copy is still an integer if it reads as one.
    case("seed/str_padded_5000", field("seed", s(" " * 2500 + "42" + "\n" * 2500)))
    case("seed/str_zeros_4000_then_digits", field("seed", s("0" * 4000 + "123")))
    case("seed/legscalar_str_wide_digits", field("seed", leg_scalar("<U300", utf32("7" * 300))))
    case("seed/legscalar_str_wide_padded", field("seed", leg_scalar("<U600", utf32(" " * 300 + "-15" + " " * 297))))
    case("seed/legscalar_str_wide_not_int", field("seed", leg_scalar("<U300", utf32("7" * 299 + "x"))))
    case("seed/legscalar_str_wide_surrogate", field("seed", leg_scalar("<U300", utf32("7" * 299) + struct.pack("<I", 0xD800))))
    case("seed/legscalar_str_wide_bad_codepoint", field("seed", leg_scalar("<U300", utf32("7" * 299) + struct.pack("<I", 0x110000))))
    case("seed/nd_one_str_wide_digits", field("seed", arr("<U300", (1,), utf32("9" * 300))))
    out_of_range = struct.pack("<I", 0x110000)
    for name, data in [("two_units", utf32("7") + out_of_range), ("padded", out_of_range + bytes(4)),
                       ("twice", out_of_range * 2), ("first_of_two", out_of_range + utf32("7"))]:
        for key in ("seed", "session_id", "endpoint"):
            case(f"{key}/legscalar_str_out_of_range_{name}", field(key, leg_scalar("<U2", data)))
    # Float text of any length reads as Python's float() reads it; `int()` of
    # the result shows every digit of the double it became.
    long_floats = [
        "1" + "_0" * 149 + "." + "0_0" * 700 + "1",
        "0." + "0" * 1500 + "1" + "2" * 1500 + "e1520",
        "1" + "0" * 2000 + "e-1985",
        "9007199254740993" + "0" * 1200 + "e-1200",
        "9007199254740992." + "5" + "0" * 1200,
        "9007199254740992." + "5" + "0" * 1200 + "1",
        "9007199254740993." + "5" + "0" * 1200,
        "4.9" + "9" * 1100,
        "\u0661" * 30 + "." + "\u0665" * 1100,
        " " * 2000 + "1_0e1_0" + " " * 2000,
        "1" * 400,
        "1e" + "0" * 1500 + "5",
        "1_", "1e", "1e_5", "1_e5", "._5", "1._5", "1.5_", "e5", ".", "+.5e+2", "- 1", "1 .5", "infinity_", "in f",
        "INFINITY", "-Inf", "NaN", "nan ", " +nan", "1.e2", "0e0", "-0.0", "00_1.5", "1__0", "\u00a01.5\u2003", "1.5\x00",
    ]
    for index, text in enumerate(long_floats):
        case(f"seed/genfloat_{index:02d}", field("seed", gen(s("<f8"), s(text))), note=ascii(text)[:60])
        case(f"seed/genfloat32_{index:02d}", field("seed", gen(s("<f4"), s(text))), note=ascii(text)[:60])
    for index, data in enumerate([b"1_0.5", b" 2.5e3 ", b"1" * 1500 + b"e-1490", b"1_" * 600 + b"1e-1190", b"\xd9\xa1", b"1.5\x00", b"inf"]):
        case(f"seed/genfloat_bytes_{index:02d}", field("seed", gen(s("<f8"), b(data))), note=repr(data)[:60])
    case("seed/float32_big", field("seed", f32(3.4028234663852886e38)))
    case("seed/float32_frac", field("seed", f32(7.75)))
    case("seed/legscalar_f16_max", field("seed", leg_scalar("<f2", struct.pack("<e", 65504.0))))
    case("seed/legscalar_be_f4", field("seed", leg_scalar(">f4", struct.pack(">f", 1e10))))
    case("seed/nd_one_f8_big", field("seed", arr("<f8", (1,), struct.pack("<d", 1e30))))


def build_sampling_params() -> None:
    for name, value in values_of_every_type() + numpy_values():
        case(f"sampling/whole_{name}", field("sampling_params", value))
        case(f"sampling/n_{name}", field("sampling_params", m((s("n"), value))))
        case(f"sampling/steps_{name}", field("sampling_params", m((s("num_inference_steps"), value))))
    sp = lambda *pairs: field("sampling_params", m(*pairs))
    case("sampling/n_2", sp((s("n"), i(2))), note="accepted here; single-stage deployments reject n > 1")
    case("sampling/n_3_and_steps", sp((s("n"), i(3)), (s("num_inference_steps"), i(2))))
    case("sampling/n_big", sp((s("n"), i(2**40))))
    case("sampling/unknown_keys", sp((s("temperature"), f64(0.5)), (i(1), i(2))))
    case("sampling/bin_key_n", sp((b(b"n"), i(0))))
    case("sampling/bin_key_steps", sp((b(b"num_inference_steps"), i(9))))
    case("sampling/duplicate_n_last_good", sp((s("n"), i(0)), (s("n"), i(1))))
    case("sampling/duplicate_n_last_bad", sp((s("n"), i(1)), (s("n"), i(0))))
    case("sampling/duplicate_steps", sp((s("num_inference_steps"), i(1)), (s("num_inference_steps"), i(2))))
    case("sampling/only_unknown", sp((s("x"), NIL)))
    case("sampling/with_seed_and_session", m(
        (s("sampling_params"), m((s("n"), i(1)), (s("num_inference_steps"), i(4)))),
        (s("seed"), i(99)), (s("session_id"), s("robot-1"))))
    case("sampling/bad_n_and_bad_seed", m((s("sampling_params"), m((s("n"), i(0)))), (s("seed"), s("bad"))))
    case("sampling/bad_seed_only", m((s("sampling_params"), m((s("n"), i(1)))), (s("seed"), s("bad"))))
    case("sampling/duplicate_whole", m((s("sampling_params"), i(5)), (s("sampling_params"), m((s("n"), i(1))))))
    case("sampling/n_legscalar_timedelta_units", sp((s("n"), leg_scalar("<m8[s]", struct.pack("<q", 4)))))
    case("sampling/n_legscalar_be_u2", sp((s("n"), leg_scalar(">u2", b"\x00\x03"))))
    case("sampling/map_is_marker_scalar_zero", field("sampling_params", gen(s("<i8"), i(0))))


def build_markers() -> None:
    x = lambda value: field("x", value)
    flags = [("true", TRUE), ("false", FALSE), ("nil", NIL), ("int_1", i(1)), ("int_0", i(0)), ("int_2", i(2)),
             ("int_neg1", i(-1)), ("u8_1", b"\xcc\x01"), ("i64_1", b"\xd3" + struct.pack(">q", 1)),
             ("float_1", f64(1.0)), ("float32_1", f32(1.0)), ("float_0p5", f64(0.5)), ("float_nan", f64(math.nan)),
             ("float_neg0", f64(-0.0)), ("str_true", s("true")), ("str_1", s("1")), ("str_empty", s("")),
             ("bin_1", b(b"\x01")), ("bin_empty", b(b"")), ("array_1", a(i(1))), ("array_empty", a()),
             ("map_empty", m()), ("map_a", m((s("a"), i(1)))), ("ext", ext(1, b"x")), ("timestamp", timestamp()),
             ("nd", nd()), ("gen_1", gen(s("<i8"), i(1)))]
    for name, flag in flags:
        case(f"marker/openpi_flag_{name}", x(nd(flag=flag)))
        case(f"marker/openpi_flag_{name}_incomplete", x(nd(flag=flag, data=None)))
        case(f"marker/generic_flag_{name}", x(gen(s("<i8"), i(1), flag=flag)))
        case(f"marker/generic_flag_{name}_incomplete", x(m((bk("__npgeneric__"), flag), (bk("dtype"), s("<i8")))))
        case(f"marker/legacy_nd_{name}", x(leg(flag=flag)))
        case(f"marker/legacy_nd_{name}_no_shape", x(leg(flag=flag, shape=None)))
        case(f"marker/legacy_nd_{name}_two_elements", x(leg(flag=flag, shape=None, data=b(bytes(8)))))
        case(f"marker/legacy_nd_{name}_no_elements", x(leg(flag=flag, shape=None, data=b(b""))))
    good = [(bk("data"), b(bytes(4))), (bk("dtype"), s("<f4")), (bk("shape"), a(i(1)))]
    case("marker/openpi_str_keys", x(nd(key=s)))
    case("marker/generic_str_keys", x(gen(s("<i8"), i(1), key=s)))
    case("marker/legacy_str_keys", x(leg(key=s)))
    case("marker/openpi_str_false_bin_true", x(m((s("__ndarray__"), FALSE), (bk("__ndarray__"), TRUE), *good)))
    case("marker/openpi_str_false_bin_true_incomplete", x(m((s("__ndarray__"), FALSE), (bk("__ndarray__"), TRUE))))
    case("marker/openpi_str_true_bin_false", x(m((s("__ndarray__"), TRUE), (bk("__ndarray__"), FALSE), *good)))
    case("marker/openpi_str_nil_bin_true_incomplete", x(m((s("__ndarray__"), NIL), (bk("__ndarray__"), TRUE))))
    case("marker/openpi_data_str_bad_bin_good", x(m((bk("__ndarray__"), TRUE), (s("data"), s("xxxx")), *good)))
    case("marker/openpi_data_str_nil_bin_good", x(m((bk("__ndarray__"), TRUE), (s("data"), NIL), *good)))
    case("marker/openpi_duplicate_dtype_last_wins", x(m((bk("__ndarray__"), TRUE), (bk("data"), b(bytes(4))),
                                                         (bk("dtype"), s("<c8")), (bk("dtype"), s("<f4")), (bk("shape"), a(i(1))))))
    case("marker/openpi_duplicate_dtype_last_bad", x(m((bk("__ndarray__"), TRUE), (bk("data"), b(bytes(4))),
                                                        (bk("dtype"), s("<f4")), (bk("dtype"), s("<c8")), (bk("shape"), a(i(1))))))
    case("marker/openpi_and_generic", x(m((bk("__ndarray__"), TRUE), (bk("__npgeneric__"), TRUE), *good)))
    case("marker/generic_with_false_ndarray", x(m((bk("__ndarray__"), FALSE), (bk("__npgeneric__"), TRUE),
                                                   (bk("data"), i(1)), (bk("dtype"), s("<i8")))))
    case("marker/legacy_wins_over_openpi", x(m((bk("nd"), TRUE), (bk("type"), s("<c8")), (bk("kind"), b(b"c")),
                                                (bk("shape"), a(i(1))), (bk("data"), b(bytes(8))),
                                                (bk("__ndarray__"), TRUE), (bk("dtype"), s("<f8")))))
    case("marker/legacy_incomplete_falls_to_openpi", x(m((bk("nd"), TRUE), (bk("type"), s("<c8")),
                                                          (bk("shape"), a(i(1))), (bk("data"), b(bytes(8))),
                                                          (bk("__ndarray__"), TRUE), (bk("dtype"), s("<f8")))))
    case("marker/legacy_mixed_key_types", x(m((s("nd"), TRUE), (bk("type"), s("<f4")), (s("kind"), b(b"f")),
                                               (bk("shape"), a(i(1))), (s("data"), b(bytes(4))))))
    case("marker/legacy_missing_kind_is_plain_map", x(leg(kind=None)))
    case("marker/legacy_missing_type_is_plain_map", x(m((bk("nd"), TRUE), (bk("kind"), b(b"f")), (bk("data"), b(b"zz")))))
    case("marker/legacy_missing_data_is_plain_map", x(leg(data=None)))
    case("marker/legacy_missing_nd_is_plain_map", x(leg(flag=None)))
    case("marker/legacy_nil_fields_are_present", x(leg(dtype=NIL, kind=NIL, data=NIL, flag=NIL)))
    case("marker/extra_key_with_bad_marker_ignored", x(nd(extra=((s("extra"), nd(dtype=s("<c8"))),))))
    case("marker/plain_map_with_bad_marker_child", x(m((s("a"), nd(dtype=s("<c8"))))))
    case("marker/array_with_bad_marker_child", x(a(i(1), nd(dtype=s("<c8")))))
    case("marker/nested_in_arrays", x(a(a(a(nd())))))
    case("marker/marker_as_shape", x(nd(shape=arr("<i8", (1,), struct.pack("<q", 1)))))
    case("marker/marker_as_data", x(nd(data=arr("|u1", (4,), bytes(4)))))
    case("marker/marker_as_dtype", x(nd(dtype=gen(s("U"), s("<f4")))))
    case("marker/marker_as_map_value_under_array_key", x(m((a(i(1)), nd()))))
    case("marker/bad_marker_under_array_key", x(m((a(i(1)), nd(dtype=s("<c8"))))))
    for name, kind in [("bin_empty", b(b"")), ("bin_f", b(b"f")), ("str_f", s("f")), ("str_empty", s("")),
                       ("bin_i", b(b"i")), ("bin_V", b(b"V")), ("str_V", s("V")), ("nil", NIL), ("int", i(5)),
                       ("true", TRUE), ("bin_bad_utf8", b(b"\xff")), ("bin_ff", b(b"ff")), ("bin_F", b(b"F")),
                       ("array", a()), ("float", f64(1.0)), ("bin_space", b(b" ")), ("map", m()),
                       ("ext", ext(1, b"f")), ("array_f", a(s("f")))]:
        case(f"marker/legacy_kind_{name}", x(leg(kind=kind)))
        case(f"marker/legacy_kind_{name}_scalar", x(leg(kind=kind, flag=FALSE, shape=None)))
    case("marker/legacy_kind_V_with_bad_type", x(leg(dtype=s("nope"), kind=b(b"V"))))
    case("marker/legacy_kind_u_for_uint", x(leg(dtype=s("|u1"), kind=b(b"u"), data=b(b"\x01"))))
    case("marker/legacy_kind_b_for_bool", x(leg(dtype=s("|b1"), kind=b(b"b"), data=b(b"\x01"))))
    case("marker/legacy_kind_b_for_int8", x(leg(dtype=s("b"), kind=b(b"b"), data=b(b"\x01"))))
    case("marker/legacy_kind_i_for_int8", x(leg(dtype=s("b"), kind=b(b"i"), data=b(b"\x01"))))
    for name, kind, dtype in [("S", b"S", "S4"), ("U", b"U", "<U1"), ("M", b"M", "<M8[ns]"), ("m", b"m", "<m8"),
                              ("c", b"c", "<c8"), ("O", b"O", "|O"), ("V_void", b"V", "|V4"), ("empty_void", b"", "|V4"),
                              ("empty_object", b"", "|O"), ("empty_complex", b"", "<c8"), ("e", b"f", "<f2"),
                              ("g", b"f", "<f16")]:
        case(f"marker/legacy_dtype_{name}", x(leg(dtype=s(dtype), kind=b(kind), data=b(bytes(16)), shape=a(i(-1)))))
    datas = [("bin_4", b(bytes(4))), ("bin_empty", b(b"")), ("bin_3", b(bytes(3))), ("bin_8", b(bytes(8))),
             ("str_4", s("abcd")), ("str_empty", s("")), ("nil", NIL), ("int", i(5)), ("array", a(i(0), i(0), i(0), i(0))),
             ("array_empty", a()), ("map", m()), ("true", TRUE), ("float", f64(1.0)), ("ext", ext(1, bytes(4))),
             ("timestamp", timestamp())]
    for name, data in datas:
        case(f"marker/openpi_data_{name}", x(nd(data=data, shape=a(i(-1)))))
        case(f"marker/legacy_data_{name}", x(leg(data=data, shape=a(i(-1)))))
        case(f"marker/legacy_scalar_data_{name}", x(leg(data=data, flag=FALSE, shape=None)))
    eight = b(bytes(8))
    four = b(bytes(4))
    shapes = [
        ("empty", a()), ("1", a(i(1))), ("2", a(i(2))), ("8", a(i(8))), ("3", a(i(3))), ("2_1", a(i(2), i(1))),
        ("1_2_1", a(i(1), i(2), i(1))), ("neg1", a(i(-1))), ("neg1_2", a(i(-1), i(2))), ("2_neg1", a(i(2), i(-1))),
        ("neg1_neg1", a(i(-1), i(-1))), ("neg1_3", a(i(-1), i(3))), ("0_neg1", a(i(0), i(-1))), ("neg2", a(i(-2))),
        ("neg2_neg1", a(i(-2), i(-1))), ("0", a(i(0))), ("0_2", a(i(0), i(2))), ("true_2", a(TRUE, i(2))),
        ("false_neg1", a(FALSE, i(-1))), ("float_2", a(f64(2.0))), ("float32_2", a(f32(2.0))), ("str_2", a(s("2"))),
        ("nil", a(NIL)), ("nested", a(a(i(2)))), ("bin_item", a(b(b"\x02"))), ("as_int", i(2)), ("as_nil", NIL),
        ("as_true", TRUE), ("as_float", f64(2.0)), ("as_str_2", s("2")), ("as_str_empty", s("")),
        ("as_bin_2", b(b"\x02")), ("as_bin_2_1", b(b"\x02\x01")), ("as_bin_empty", b(b"")),
        ("as_bin_1_1_2", b(b"\x01\x01\x02")), ("as_map_empty", m()), ("as_map_int_keys", m((i(2), NIL))),
        ("as_map_two_keys", m((i(2), NIL), (i(1), NIL))), ("as_map_str_key", m((s("2"), NIL))),
        ("as_map_neg1_key", m((i(-1), NIL))), ("as_map_dup_keys", m((i(2), NIL), (i(2), NIL))),
        ("as_map_int_then_true", m((i(1), NIL), (TRUE, NIL), (i(2), NIL))),
        ("as_map_true_then_int", m((TRUE, NIL), (i(1), NIL), (i(2), NIL))),
        ("as_map_int_then_float", m((i(2), NIL), (f64(2.0), NIL))), ("as_map_float_then_int", m((f64(2.0), NIL), (i(2), NIL))),
        ("as_map_bin_key", m((b(b"\x02"), NIL))), ("as_ext", ext(1, b"\x02")), ("as_timestamp", timestamp()),
        ("u64_max", a(i(2**64 - 1))), ("2p63", a(i(2**63))), ("2p62_2p62", a(i(2**62), i(2**62))),
        ("i64_min", a(i(-(2**63)))), ("2p31_2p31_0", a(i(2**31), i(2**31), i(0))), ("2p62_2p62_0", a(i(2**62), i(2**62), i(0))),
        ("0_2p60", a(i(0), i(2**60))), ("0_2p61", a(i(0), i(2**61))), ("0_2p62", a(i(0), i(2**62))),
        ("1x32", a(*[i(1)] * 31, i(2))), ("1x64", a(*[i(1)] * 63, i(2))), ("1x65", a(*[i(1)] * 64, i(2))),
        ("neg1_huge", a(i(-1), i(2**62))), ("neg1_2p60", a(i(-1), i(2**60))), ("neg1_0", a(i(-1), i(0))),
        ("2p32_neg1", a(i(2**32), i(-1))), ("int8_item", a(b"\xd0\x02")), ("u64_item", a(b"\xcf" + struct.pack(">Q", 2))),
        ("as_bin_255", b(b"\xff")), ("as_bin_0", b(b"\x00")), ("nd_marker_item", a(gen(s("<i8"), i(2)))),
        ("ext_item", a(ext(1, b"\x02"))), ("as_array_of_true", a(TRUE, TRUE, i(2))),
    ]
    for name, shape in shapes:
        case(f"marker/openpi_shape_{name}", x(nd(data=eight, shape=shape)))
        case(f"marker/legacy_shape_{name}", x(leg(data=eight, shape=shape)))
        case(f"marker/openpi_shape_{name}_empty_data", x(nd(data=b(b""), shape=shape)))
        case(f"marker/openpi_shape_{name}_one_element", x(nd(data=four, shape=shape)))
    case("marker/openpi_u1_shape_as_bin", x(nd(dtype=s("|u1"), data=b(bytes(6)), shape=b(b"\x02\x03"))))
    case("marker/openpi_u1_shape_as_str", x(nd(dtype=s("|u1"), data=b(bytes(6)), shape=s("23"))))
    case("marker/openpi_u1_shape_huge_with_zero", x(nd(dtype=s("|u1"), data=b(b""), shape=a(i(0), i(2**62)))))
    case("marker/openpi_u1_shape_overflow_with_zero", x(nd(dtype=s("|u1"), data=b(b""), shape=a(i(0), i(2**62), i(4)))))
    case("marker/openpi_u1_shape_max_with_zero", x(nd(dtype=s("|u1"), data=b(b""), shape=a(i(0), i(2**63 - 1)))))
    case("marker/scalar_ignores_shape", x(leg(flag=FALSE, shape=s("nonsense"))))


GENERIC_DTYPES = ["?", "b", "<i2", "<i4", "<i8", ">i8", "|u1", "<u2", "<u4", "<u8", "<f2", "<f4", "<f8", "<f16",
                  "S", "S3", "U", "M8", "M8[s]", "m8", "<c8", "O", "V4", "nope"]


def generic_data() -> list[tuple[str, bytes]]:
    return [
        ("nil", NIL), ("true", TRUE), ("false", FALSE), ("zero", i(0)), ("one", i(1)), ("neg1", i(-1)), ("127", i(127)),
        ("128", i(128)), ("neg128", i(-128)), ("neg129", i(-129)), ("255", i(255)), ("256", i(256)),
        ("32767", i(32767)), ("32768", i(32768)), ("65535", i(65535)), ("65536", i(65536)), ("2p31", i(2**31)),
        ("neg2p31", i(-(2**31))), ("2p32", i(2**32)), ("2p63m1", i(2**63 - 1)), ("2p63", i(2**63)),
        ("u64max", i(2**64 - 1)), ("i64min", i(-(2**63))),
        ("f_0", f64(0.0)), ("f_1p5", f64(1.5)), ("f_neg1p5", f64(-1.5)), ("f_255p9", f64(255.9)), ("f_256", f64(256.0)),
        ("f_nan", f64(math.nan)), ("f_inf", f64(math.inf)), ("f_1e300", f64(1e300)),
        ("f_1e19", f64(1e19)), ("f_2p63", f64(2.0**63)), ("f_neg2p63", f64(-(2.0**63))), ("f_2p64", f64(2.0**64)),
        ("f_70000", f64(70000.0)), ("f_neg0p5", f64(-0.5)), ("f_neg1", f64(-1.0)), ("f_neg128p9", f64(-128.9)),
        ("s_12", s("12")), ("s_12_spaces", s(" 12 ")), ("s_1p5", s("1.5")), ("s_abc", s("abc")), ("s_empty", s("")),
        ("s_1e3", s("1e3")), ("s_inf", s("inf")), ("s_nan", s("nan")), ("s_neg", s("-5")), ("s_1_000", s("1_000")),
        ("s_300", s("300")), ("s_date", s("2024-01-02")), ("s_datetime", s("2024-01-02T03:04:05")),
        ("s_nat", s("NaT")), ("s_0x10", s("0x10")), ("s_unicode", s("é")), ("s_nul", s("a\x00b")),
        ("s_arabic", s("٣")), ("s_infinity", s("-Infinity")), ("s_dot5", s(".5")), ("s_1_dot", s("1.")),
        ("s_1e", s("1e")), ("s_1_0p5", s("1_0.5")), ("s_1p_5", s("1._5")), ("s_plus_nan", s("+nan")),
        ("s_1e400", s("1e400")), ("s_hex_float", s("0x1p3")), ("s_tab_1p5", s("\t1.5\n")),
        ("b_12", b(b"12")), ("b_empty", b(b"")), ("b_abc", b(b"abc")), ("b_high", b(b"\xff\x00")), ("b_1p5", b(b"1.5")),
        ("b_12_spaces", b(b" 12 ")),
        ("a_empty", a()), ("a_1_2", a(i(1), i(2))), ("a_1", a(i(1))), ("a_str", a(s("a"))), ("a_nested", a(a(i(1)))),
        ("a_mixed", a(i(1), s("a"))), ("a_floats", a(f64(1.5), f64(2.5))), ("a_ragged", a(a(i(1)), a(i(1), i(2)))),
        ("a_300", a(i(300))), ("a_neg1", a(i(-1))), ("a_str_12", a(s("12"))), ("a_nan", a(f64(math.nan))),
        ("a_nil", a(NIL)), ("a_true", a(TRUE)), ("a_bin_12", a(b(b"12"))), ("a_int_float", a(i(1), f64(2.5))),
        ("a_empty_nested", a(a())), ("a_two_empty", a(a(), a())), ("a_map", a(m())), ("a_ext", a(ext(1, b"x"))),
        ("a_1e300", a(f64(1e300))), ("a_2p63", a(i(2**63))), ("a_str_1p5", a(s("1.5"))), ("a_deep", nest(40, leaf=i(1))),
        ("m_empty", m()), ("m_a", m((s("a"), i(1)))), ("ext", ext(1, b"x")), ("timestamp", timestamp()),
    ]


# Integer data kept away from the byte-string scalar types, whose constructor
# sizes its result from the integer.
LARGE_INTEGERS = {"65536", "2p31", "2p32", "2p63m1"}


def build_generic() -> None:
    for dtype in GENERIC_DTYPES:
        for name, data in generic_data():
            if dtype.startswith("S") and name in LARGE_INTEGERS:
                continue
            case(f"generic/{dtype}/{name}", field("x", gen(s(dtype), data)))
    for name, dtype in [("nil", NIL), ("int", i(4)), ("true", TRUE), ("bin_i8", b(b"<i8")), ("bin_bad", b(b"\xff")),
                        ("array", a(s("<i8"))), ("map", m()), ("float", f64(4.0)), ("empty", s("")), ("ext", ext(1, b"x"))]:
        case(f"generic/dtype_value_{name}", field("x", gen(dtype, i(1))))


# Dtype spellings probed at every data length, with every legacy `kind`.
DTYPES_FULL = [
    "?", "b", "B", "h", "H", "i", "I", "l", "L", "q", "Q", "p", "P", "n", "N", "e", "f", "d", "g", "c", "M", "m",
    "|b1", "|i1", "<i2", "<i4", "<i8", ">i8", "|u1", "<u2", "<u4", "<u8", ">u4", "<f2", "<f4", "<f8", "<f16", ">f4",
    ">f8", "S1", "S3", "S16", "<U1", "<U2", ">U1", "a2", "M8", "<M8[ns]", "m8", ">m8[s]", "bool", "int8", "int16",
    "int32", "int64", "uint8", "uint16", "uint32", "uint64", "float16", "float32", "float64", "float128",
    "longdouble", "half", "single", "double", "int", "float", "uint", "intp", "long", "longlong", "short", "byte",
    "ubyte", "datetime64", "timedelta64[s]",
]

# NumPy scalar-type names and aliases, including retired ones.
DTYPE_NAMES = [
    "bool_", "bytes", "bytes_", "cdouble", "clongdouble", "complex", "complex128", "complex256", "complex64",
    "csingle", "int_", "intc", "object", "object_", "str", "str_", "uintc", "uintp", "ulong", "ulonglong",
    "unicode", "ushort", "void", "timedelta64", "FLOAT32", "INT8", "BOOL", "Float32", "Int64", "Bool", "Str",
    "float96", "float80", "int128", "uint128", "int0", "uint0", "float_", "complex_", "unicode_", "string_",
    "bool8", "str0", "bytes0", "void0", "void32", "datetime", "timedelta", "Datetime64", "a", "a5", "T", "T16",
    "object0", "longfloat", "singlecomplex", "longcomplex", "clongfloat", "uint64 ", " uint64", "numpy.float32",
    "np.float32", "f8 ", "StringDType", "U", "S", "V", "O", "D", "F", "G", "Zf",
]

DTYPE_DATETIMES = [
    "M8[Y]", "M8[M]", "M8[W]", "M8[D]", "M8[h]", "M8[m]", "M8[s]", "M8[ms]", "M8[us]", "M8[μs]", "M8[ns]",
    "M8[ps]", "M8[fs]", "M8[as]", "M8[generic]", "M8[x]", "M8[]", "M8[B]", "m8[Y]", "m8[ns]", "m8[generic]", "m8[x]",
    "datetime64[ns]", "timedelta64[s]", "<M8[ns]", ">m8[D]", "|M8[s]", "=m8[s]", "M8[10s]", "M8[0s]", "M8[-1s]",
    "M8[+5s]", "M8[ 5s]", "M8[5 s]", "M8[05s]", "M8[5]", "M8[s5]", "M[ns]", "M8[s]]", "M8[[s]", "M8[ns", "M8ns]",
    "M8[ns]x", "M8[ ns ]", "M4[ns]", "M16", "m4", "M8x", "m8 ", "datetime64[D]", "datetime64[", "M8[7D]",
    "M8[1000000000ns]", "M8[2147483647s]", "M8[2147483648s]", "M8[4294967297s]", "M8[99999999999999999999s]",
    "<datetime64[s]", "datetime64[S]", "M8[NS]", "datetime64[25s]", "timedelta64[2D]", "<<M8", "M8[s/2]",
    "M8[2s/4]", "M8[D/3]", "M8[W/7]", "M8[Y/12]", "M8[D/24]", "M8[h/60]", "m8[s/2]", "M8[generic/2]", "M8[as/2]",
    "M8[fs/1000]", "M8[fs/3]", "M8[ps/1000]", "M8[ps/1000000]", "M8[Y/5]", "M8[Y/52]", "M8[Y/365]", "M8[Y/2]",
    "M8[M/4]", "M8[M/3]", "M8[M/30]", "M8[M/720]", "M8[W/168]", "M8[W/10080]", "M8[W/2]", "M8[D/7]", "M8[D/1440]",
    "M8[D/86400]", "M8[h/7]", "M8[h/3600]", "M8[m/60]", "M8[m/60000]", "M8[m/7]", "M8[s/1000]", "M8[s/1000000]",
    "M8[ms/1000]", "M8[us/1000]", "M8[ns/1000]", "M8[s/3]", "M8[3s/2]", "M8[s/-2]", "M8[s/2x]", "M8[s/]", "M8[/2]",
    "M8[s/1]", "M8[s/ 2]", "M8[s /2]", "M8[s/+2]", "M8[s/2147483648]", "M8[2147483647s/2]",
]

DTYPE_ODDITIES = [
    "", " ", " f4", "f4 ", "f 4", "f+4", "f-4", "f04", "f004", "f4.0", "f4x", "ff", "f4f4", "f4,i4", "f4,", ",f4",
    "2f4", "1f4", "0f4", "(2,)f4", "(2,3)<f4", "()f4", "( )f4", "() f4", "()()f4", "()<f4", "<()f4", "()", "()S5",
    "()M8[s]", "()float32", "()c8", "()i3", "(1)f4", "(2)f4", "(1,)i4", "3", "0", "4.0", "None", "True", "nan",
    "<", ">", "|", "=", "<<f4", "<>f4", "<|f4", "=<f4", "f4<", "S 5", "U+5", "S-1", "U-1", "S+0", "S00", "S0", "U0",
    "S100", "U100", "S1000000", "U1000000", "S2147483647", "S2147483648", "U536870911", "U536870912",
    "S99999999999999999999", "f99999999999999999999", "U2147483647", "S4294967297", "i-0", "i+0", "f\t4", "f\n4",
    "\tf4", "f4\x00", "f\x004", "é", "f٤", "ｆ４", "F4", "S5,", "O8", "O4", "|O8", "V0", "V1", "|V",
    "[('a','<f4')]", "{'names':['a'],'formats':['f4']}", "i4, f4", "i4,(2,3)f8", "1i4", "1 i4", " 1i4", "u1,u1",
    "=u1", "|u2", "|f4", "|i8", "i16", "u16", "f1", "f3", "i3", "b2", "b0", "?1", "?0", "b1", "u0", "i0", "f0", "c0",
    "c8", "c16", "c32", "M0", "m0", "O0", "e2", "d8", "g16", "e0", "d0", "g0", "d4", "e4", "q8", "l8", "h2", "B1",
    "H2", "I4", "L8", "Q8", "p8", "P8", "i 8", "<i 8", "< i8", "<\ti8", "u", "<u", "j", "E", "s", "t", "x", "X", "k",
    "w", "W", "r", "R", "y", "Y", "z", "Z", "o", "v", "A", "C", "J", "K", "0x4", "i0x8", "i8.", "i8e0", "i\u0661",
]


def dtype_candidates() -> list[str]:
    out: list[str] = []
    for order in ("<", ">", "|", "="):
        for code in "?bBhHiIlLqQpPnNefdgcMmSUVOa":
            out.append(order + code)
    for order in ("", "<"):
        for kind in "biufcSUVOMma?":
            for size in ("0", "1", "2", "3", "4", "8", "16", "32"):
                out.append(f"{order}{kind}{size}")
    for order in (">", "|", "="):
        for kind in "biufSUMm":
            for size in ("1", "4", "8"):
                out.append(f"{order}{kind}{size}")
    out += DTYPE_NAMES + DTYPE_DATETIMES + DTYPE_ODDITIES
    seen = set(DTYPES_FULL)
    unique = []
    for text in out:
        if text not in seen:
            seen.add(text)
            unique.append(text)
    return unique


def build_dtypes() -> None:
    wide = bytes(48)
    for index, text in enumerate(DTYPES_FULL):
        label = f"dtype/full_{index:03d}"
        note = ascii(text)
        for length in (0, 1, 2, 3, 4, 8, 16):
            shape = a(i(0)) if length == 0 else a(i(-1))
            case(f"{label}/array_{length}", field("x", nd(dtype=s(text), data=b(bytes(length)), shape=shape)), note=note)
        for kind in ("", "b", "i", "u", "f", "S", "U", "M", "m"):
            case(f"{label}/legacy_kind_{kind or 'empty'}",
                 field("x", leg(dtype=s(text), kind=b(kind.encode()), data=b(wide), shape=a(i(-1)))), note=note)
        case(f"{label}/legacy_scalar", field("x", leg(dtype=s(text), kind=b(b""), data=b(wide), flag=FALSE, shape=None)), note=note)
    for index, text in enumerate(dtype_candidates()):
        label = f"dtype/{index:04d}"
        note = ascii(text)
        case(f"{label}/array_empty", field("x", nd(dtype=s(text), data=b(b""), shape=a(i(0)))), note=note)
        case(f"{label}/array_48", field("x", nd(dtype=s(text), data=b(wide), shape=a(i(-1)))), note=note)
    for name, value in [("nil", NIL), ("int_4", i(4)), ("int_1", i(1)), ("int_0", i(0)), ("true", TRUE), ("float", f64(4.0)),
                        ("array", a(s("<f4"))), ("array_pair", a(a(s("a"), s("<f4")))), ("map", m()), ("bin_f4", b(b"<f4")),
                        ("bin_bad_utf8", b(b"\xff")), ("bin_float32", b(b"float32")), ("ext", ext(1, b"<f4")),
                        ("timestamp", timestamp()), ("bin_empty", b(b"")), ("array_empty", a())]:
        case(f"dtype/value_{name}/openpi", field("x", nd(dtype=value, data=b(bytes(16)), shape=a(i(-1)))))
        case(f"dtype/value_{name}/legacy", field("x", leg(dtype=value, kind=b(b""), data=b(bytes(16)), shape=a(i(-1)))))


def build_all() -> list[dict[str, Any]]:
    CASES.clear()
    _IDS.clear()
    build_policy()
    build_top_level()
    build_keys()
    build_msgpack()
    build_endpoint()
    build_session_id()
    build_seed()
    build_sampling_params()
    build_markers()
    build_generic()
    build_dtypes()
    return list(CASES)


def render(cases: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(entry, sort_keys=True, ensure_ascii=True) + "\n" for entry in cases)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--check", action="store_true", help="fail when the output file differs from the authored cases")
    args = parser.parse_args()
    text = render(build_all())
    if args.check:
        if not args.output.exists() or args.output.read_text(encoding="utf-8") != text:
            sys.exit(f"{args.output} is stale; run {Path(__file__).name} to regenerate it")
        return
    args.output.write_text(text, encoding="utf-8")
    print(f"{len(CASES)} cases -> {args.output}")


if __name__ == "__main__":
    main()
