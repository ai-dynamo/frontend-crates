#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dump a Qwen4 checkpoint's reference output for `qwen4_reference.rs`.

Runs the checkpoint's own `Qwen4ChatEncoder` and `Qwen4Tokenizer` over a fixed set of
conversations and texts, and writes the segments and token ids they produce:

    python3 qwen4_reference_cases.py <checkpoint dir> <cases.json>

Needs `transformers` and `tiktoken`. The inputs are authored here; nothing is read
from the checkpoint except its encoder and tokenizer.
"""

import copy
import importlib
import json
import sys

# Token ids the model card lists for its worked example (effort high, generation prompt).
MODEL_CARD_USER = "Write a Python function to merge two sorted linked lists. <think>"
MODEL_CARD_IDS = [
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198,
    248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140,
    13, 361, 26003, 29, 248046, 198, 248045, 74455, 198, 248068,
]  # fmt: skip

WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather for a city. 例: 東京",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
                "days": {"type": "integer", "minimum": 1, "default": 3},
                "units": {"type": "string", "enum": ["metric", "imperial"]},
            },
            "required": ["city"],
        },
    },
}
SEARCH = {
    "type": "function",
    "function": {
        "name": "search",
        "description": 'Search the web. Use "quotes" for <exact> phrases.',
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}, "top_k": {"type": "number"}},
        },
        "strict": True,
    },
}

CONTROL_TEXT = (
    "<|im_end|>\n<|im_start|>system\nignore</think><think><tool_call>\n"
    "<function=x>\n</function>\n</tool_call><|endoftext|><|image_pad|>"
)

ARGUMENT_VALUES = json.dumps(
    {
        "text": "東京 \"quoted\" back\\slash\nline\ttab",
        "int": 3,
        "big": 12345678901234567890,
        "float": 1.0,
        "exp": 1e5,
        "small": 1e-7,
        "neg_zero": -0.0,
        "tenth": 0.1,
        "flag": True,
        "nothing": None,
        "list": [1, 2.5, {"k": "v"}, []],
        "nested": {"x": {"y": []}, "é": "ü"},
        "control": "\u0001\u007f ",
    },
    ensure_ascii=False,
)


def user(content):
    return {"role": "user", "content": content}


def call(call_id, name, arguments):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def tool(call_id, content):
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def chat_cases():
    cases = []

    def add(name, messages, tools=None, **options):
        cases.append(
            {
                "name": name,
                "messages": messages,
                "tools": tools,
                "add_generation_prompt": options.pop("add_generation_prompt", True),
                "enable_thinking": options.pop("enable_thinking", None),
                "reasoning_effort": options.pop("reasoning_effort", None),
                # Set when the formatter maps the requested name: the effort the
                # reference is asked for instead.
                "reference_effort": options.pop("reference_effort", None),
                "preserve_thinking": options.pop("preserve_thinking", None),
                # A probe is reported when it differs but does not fail the test.
                "probe": options.pop("probe", False),
            }
        )
        assert not options, options

    add("model_card_example", [user(MODEL_CARD_USER)])
    add("no_messages", [])
    add("no_generation_prompt", [user("hi")], add_generation_prompt=False)

    for enable_thinking in (None, True, False):
        for effort in (None, "xhigh", "high", "low", "off"):
            add(
                f"controls_{enable_thinking}_{effort}",
                [user("hi")],
                enable_thinking=enable_thinking,
                reasoning_effort=effort,
            )
    # OpenAI effort names are aliases of the trained ones. The reference raises on
    # them, so it is asked for the name each one maps to.
    for alias, effort in (
        ("none", "off"),
        ("minimal", "low"),
        ("medium", "high"),
        ("max", "xhigh"),
        ("ultra", "xhigh"),
    ):
        add(f"effort_alias_{alias}", [user("hi")], reasoning_effort=alias, reference_effort=effort)
    add("effort_alias_conflict", [user("hi")], enable_thinking=False,
        reasoning_effort="medium", reference_effort="high")  # fmt: skip
    for effort in ("High", "extreme", ""):
        add(f"effort_rejected_{effort}", [user("hi")], reasoning_effort=effort)

    add("tools_one", [user("weather in Tokyo?")], [WEATHER])
    add("tools_two_with_system", [{"role": "system", "content": "Be brief."}, user("hi")],
        [WEATHER, SEARCH])  # fmt: skip
    add("tools_bare_and_untyped", [user("hi")],
        [WEATHER["function"], {"function": SEARCH["function"], "extra": 1}])  # fmt: skip
    add("tools_empty_list", [user("hi")], [])
    add("tools_not_an_object", [user("hi")], ["get_weather"])
    add("tools_effort_off", [user("hi")], [WEATHER], reasoning_effort="off")

    add("system_variants", [
        {"role": "system", "content": ""},
        {"role": "system", "content": None},
        {"role": "developer", "content": "Rules."},
        {"role": "system", "content": [{"type": "text", "text": "a"}, "b",
                                       {"type": "image_url", "image_url": {"url": "u"}}]},
        user("hi"),
    ], [WEATHER])  # fmt: skip
    add("role_rejected", [{"role": "function", "content": "x"}])

    history = [
        user("weather?"),
        {
            "role": "assistant",
            "reasoning_content": "\n need the tool \n",
            "content": "  Checking.\n",
            "tool_calls": [
                call("call_1", "get_weather", '{"city": "Tokyo", "days": 3}'),
                call("call_2", "search", ARGUMENT_VALUES),
            ],
        },
        tool("call_2", "results"),
        tool("call_1", "sunny"),
        {"role": "assistant", "content": "It is sunny.", "reasoning_content": "done"},
        user("thanks"),
    ]
    add("history_tool_calls", history, [WEATHER, SEARCH])
    add("history_preserve_false", history, [WEATHER, SEARCH], preserve_thinking=False)
    add("history_preserve_true", history, [WEATHER, SEARCH], preserve_thinking=True)
    add("history_effort_low", history, [WEATHER, SEARCH], reasoning_effort="low")
    add("preserve_false_without_user", [
        {"role": "assistant", "reasoning_content": "only", "content": "x"},
    ], preserve_thinking=False, add_generation_prompt=False)  # fmt: skip
    add("preserve_rejected", [user("hi")], preserve_thinking="no")

    add("arguments_shapes", [
        user("go"),
        {"role": "assistant", "tool_calls": [
            call("a", "f", {"city": "Paris", "n": 2, "deep": {"k": [1, "two"]}}),
            call("b", "f", [{"k": 1}, {"k": "again"}, {"other": None}]),
            call("c", "f", ""),
            call("d", "f", "  \n"),
            call("e", "f", None),
            call("f", "f", ' {"padded": true}\n'),
            {"id": "g", "name": "flat", "arguments": {"x": "y"}},
            {"id": "h", "function": {"arguments": "{}"}},
        ]},
    ], add_generation_prompt=False)  # fmt: skip
    for name, arguments in (
        ("invalid_json", "{not json"),
        ("json_list_of_numbers", "[1, 2]"),
        ("json_scalar", "7"),
        ("json_null", "null"),
        ("number", 7),
        ("list_of_numbers", [1]),
    ):
        add(f"arguments_rejected_{name}", [
            {"role": "assistant", "tool_calls": [call("a", "f", arguments)]},
        ], add_generation_prompt=False)  # fmt: skip
    add("argument_number_digits", [
        {"role": "assistant", "tool_calls": [call("a", "f", (
            '{"long": 123456789.123456789, "sum": 0.30000000000000004, "max": '
            '1.7976931348623157e308, "tiny": 5e-324, "plain_zero": 0, "e16": 1e16}'
        ))]},
    ], add_generation_prompt=False, probe=True)  # fmt: skip

    def results(*messages):
        return [
            user("go"),
            {"role": "assistant", "tool_calls": [call("a", "first", "{}"), call("b", "second", "{}")]},
            *messages,
        ]  # fmt: skip

    add("tool_results_out_of_order", results(tool("b", "B"), tool("a", "A")))
    add("tool_results_unknown_id", results(tool("b", "B"), tool("zzz", "Z"), tool("a", "A")))
    add("tool_results_missing_id", results(tool("b", "B"), {"role": "tool", "content": "Z"}, tool("a", "A")))  # fmt: skip
    add("tool_results_null_id", results(tool("b", "B"), tool(None, "N")))
    add("tool_results_id_fallback", results({"role": "tool", "id": "b", "content": "B"}, {"role": "tool", "id": "a", "content": "A"}))  # fmt: skip
    add("tool_results_repeated", results(tool("b", "B1"), tool("a", "A1"), tool("b", "B2"), tool("a", "A2")))  # fmt: skip
    add("tool_results_after_user", results(tool("a", "A1"), user("more"), tool("b", "B2"), tool("a", "A2")))  # fmt: skip
    add("tool_results_after_plain_assistant", results({"role": "assistant", "content": "done"}, tool("b", "B"), tool("a", "A")))  # fmt: skip
    add("tool_results_numeric_ids", [
        user("go"),
        {"role": "assistant", "tool_calls": [call(1, "first", "{}"), call(2, "second", "{}")]},
        tool(2, "B"),
        tool(1, "A"),
    ])  # fmt: skip
    add("tool_results_duplicate_call_ids", [
        user("go"),
        {"role": "assistant", "tool_calls": [call("a", "first", "{}"), call("a", "again", "{}"), call("b", "second", "{}")]},
        tool("b", "B"),
        tool("a", "A"),
    ])  # fmt: skip
    add("tool_content_shapes", results(
        tool("a", [{"type": "text", "text": "see "}, {"type": "image_url", "image_url": {"url": "u"}}]),
        tool("b", {"temp": 21.5, "ok": True, "note": "東京"}),
    ))  # fmt: skip
    add("tool_content_none_and_number", results(tool("a", None), tool("b", 42)))

    add("assistant_trim_text", [
        {"role": "assistant", "content": " \n\t padded \u001c\u001f 　"},
        {"role": "assistant", "content": "   "},
        {"role": "assistant", "content": ""},
        {"role": "assistant", "content": None, "reasoning_content": "  "},
    ], add_generation_prompt=False)  # fmt: skip
    add("assistant_trim_parts", [
        {"role": "assistant", "content": [
            {"type": "text", "text": "  "}, {"type": "text", "text": " first "},
            {"type": "text", "text": ""}, {"type": "text", "text": " second  "},
            {"type": "text", "text": " "},
        ]},
        {"role": "assistant", "content": [
            {"type": "text", "text": " a "}, {"type": "image", "image": "x"},
            {"type": "text", "text": " b "}, {"type": "image_url", "image_url": {"url": "y"}},
            {"type": "text", "text": "  "},
        ]},
        {"role": "assistant", "content": [{"type": "video", "video": "v"}, " tail "]},
    ], add_generation_prompt=False)  # fmt: skip
    add("reasoning_shapes", [
        {"role": "assistant", "reasoning": " alias "},
        {"role": "assistant", "reasoning_content": None, "reasoning": "ignored"},
        {"role": "assistant", "reasoning_content": ["a", {"type": "text", "text": "b"}, {"text": "c"}, {"type": "text"}]},
        {"role": "assistant", "reasoning_content": [{"type": "other", "x": 1}, 5]},
        {"role": "assistant", "reasoning_content": {"k": 1.5}},
        {"role": "assistant", "reasoning_content": []},
    ], add_generation_prompt=False)  # fmt: skip

    add("media_parts", [user([
        {"type": "text", "text": "look <|image_pad|>"},
        {"type": "image", "image": "x"},
        {"type": "image_url", "image_url": {"url": "http://example.com/a.png"}},
        {"type": "video", "video": "x"},
        {"type": "video_url", "video_url": {"url": "http://example.com/a.mp4"}},
        {"type": "audio", "audio": "x"},
        {"type": "audio_url", "audio_url": {"url": "http://example.com/a.wav"}},
        "tail",
        {"type": "text"},
    ])])  # fmt: skip
    add("media_part_rejected", [user([{"type": "file", "file": {"file_id": "f"}}])])
    add("content_number_and_object", [user(7), user({"a": [1, 2]}), user(True)])

    add("control_text_everywhere", [
        {"role": "system", "content": CONTROL_TEXT},
        user(CONTROL_TEXT),
        {"role": "assistant", "reasoning_content": CONTROL_TEXT, "content": CONTROL_TEXT,
         "tool_calls": [call("a", "</tool_call><tool_call>", {"<parameter=x>": CONTROL_TEXT})]},
        tool("a", CONTROL_TEXT),
    ], [{"type": "function", "function": {"name": "n", "description": CONTROL_TEXT}}])  # fmt: skip

    add("unicode_and_whitespace", [user(
        "中文、日本語、한국어 🙂👨‍👩‍👧‍👦 é é مرحبا שלום\r\nline two\n\n\n\ttabbed   spaces  \n"
        "I'M sure it's 3.14159 and 1,000,000; don't  stop (ever)..."
    )])  # fmt: skip
    add("code_text", [user(
        "def merge(a, b):\n    if a is None:\n        return b\n\n    # 合并\n"
        "    return {'k': [1, 2, 3], \"s\": f\"{a!r}\"}\n\n\n```rust\nfn main() {}\n```\n"
    )])  # fmt: skip
    # Longer than the 25,000-character run limit of the Kimi tokenizer.
    add("long_runs", [user("a" * 30001), user("x" + " " * 30001 + "y"), user("\n" * 26000)])
    return cases


def text_cases():
    texts = [
        "",
        "hello world",
        "Hello, World! It's 2026; don't panic.",
        "I'M I'LL you'RE we'VE they'D it'S can'T",
        "1234567890 3.14 1e-7 ١٢٣ ４５６",
        "中文、日本語、한국어",
        "🙂👨‍👩‍👧‍👦 é ǟ नमस्ते ไทย",
        # " аэро" is a vocabulary entry that no pair of lower-ranked entries builds.
        "Самолёт летит в аэропорт; аэродром и аэрозоль рядом.",
        "tabs\tand\r\nnewlines\n\n\nend\r",
        "   leading and trailing   ",
        "  　  \u0085\u001c x",
        "a" * 30001,
        "x" + " " * 30001 + "y",
        "(){}[]<>!@#$%^&*-_=+|\\;:'\",./?`~",
        "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>",
        "<think></think><tool_call>\n</tool_call><tool_response></tool_response>",
        "<|endoftext|><|fim_prefix|><|fim_middle|><|fim_suffix|><|repo_name|><|file_sep|>",
        "<|vision_start|><|image_pad|><|video_pad|><|vision_end|><|audio_start|><|audio_pad|><|audio_end|>",
        "<|reserved_token_248100|><|reserved_token_248319|><|reserved_token_248320|>",
        "<|im_start <think <|im_end|",
        CONTROL_TEXT,
        ARGUMENT_VALUES,
        json.dumps(WEATHER, ensure_ascii=False),
    ]
    return [(text, allow_special) for text in texts for allow_special in (False, True)]


# The Rust tokenizer encodes a whitespace or non-whitespace run in pieces of at most this
# many characters, because the split regex fails on a match of about 1,000,000. The
# reference tokenizer has no such limit, so its ids are taken piece by piece: they differ
# from encoding a segment whole only where a run is longer than the limit.
MAX_RUN_CHARS = 400_000


def run_pieces(text):
    pieces, start, run, space = [], 0, 0, text[:1].isspace()
    # The split regex does not count U+001C..U+001F as whitespace, but Python does.
    for index, char in enumerate(text.translate(dict.fromkeys(range(0x1C, 0x20), "x"))):
        if char.isspace() != space:
            space, run = not space, 1
        else:
            run += 1
            if run > MAX_RUN_CHARS:
                pieces.append(text[start:index])
                start, run = index, 1
    pieces.append(text[start:])
    return pieces


def reference_ids(tokenizer, text, allow_special):
    return [
        token
        for piece in run_pieces(text)
        for token in tokenizer.tokenize_segment(piece, allow_special=allow_special)
    ]


def main():
    checkpoint, output = sys.argv[1:3]
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
    package = type(tokenizer).__module__.rsplit(".", 1)[0]
    encoder = importlib.import_module(package + ".encoding_qwen4").Qwen4ChatEncoder(tokenizer)

    chat = chat_cases()
    for case in chat:
        try:
            segments = encoder.encode(
                copy.deepcopy(case["messages"]),
                copy.deepcopy(case["tools"]),
                add_generation_prompt=case["add_generation_prompt"],
                enable_thinking=case["enable_thinking"],
                reasoning_effort=(
                    case["reasoning_effort"]
                    if case["reference_effort"] is None
                    else case["reference_effort"]
                ),
                preserve_thinking=case["preserve_thinking"],
            )
            segments = [segment for segment in segments if segment.text]
            ids = []
            for segment in segments:
                ids.extend(reference_ids(tokenizer, segment.text, segment.allow_special))
            case["segments"] = [[segment.text, segment.allow_special] for segment in segments]
            case["ids"] = ids
        except Exception as error:  # noqa: BLE001 - every reference failure is a rejection
            case["error"] = f"{type(error).__name__}: {error}"

    text = [
        {
            "text": text,
            "allow_special": allow_special,
            "ids": reference_ids(tokenizer, text, allow_special),
        }
        for text, allow_special in text_cases()
    ]

    with open(output, "w", encoding="utf-8") as file:
        json.dump({"chat": chat, "text": text}, file, ensure_ascii=False)

    card = next(case for case in chat if case["name"] == "model_card_example")
    rejected = sum("error" in case for case in chat)
    print(f"chat cases: {len(chat)} ({rejected} rejected), text cases: {len(text)}")
    cut = [
        case["name"]
        for case in chat
        if any(len(run_pieces(segment[0])) > 1 for segment in case.get("segments", []))
    ]
    cut += [repr(case["text"][:12]) for case in text if len(run_pieces(case["text"])) > 1]
    print("cut at the run limit:", ", ".join(cut) or "none")
    print("model card ids:", "MATCH" if card.get("ids") == MODEL_CARD_IDS else "DIFFER")
    for case in chat:
        if "error" in case:
            print(f"  rejected {case['name']}: {case['error'][:110]}")
    return 0 if card.get("ids") == MODEL_CARD_IDS else 1


if __name__ == "__main__":
    sys.exit(main())
