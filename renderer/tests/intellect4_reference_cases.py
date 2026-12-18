#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dump vLLM's INTELLECT-4 prompts for `intellect4_reference.rs`.

Runs each authored chat request through vLLM's own request path with the INTELLECT-4
renderer (`--tokenizer-mode intellect4`), as `tests/renderers/test_intellect4.py` does,
and writes the prompt token ids, their decoded text, or the rejection:

    python3 intellect4_reference_cases.py <tokenizer dir> <cases.json>

Needs vLLM at commit 50e9608d or later on `PYTHONPATH`, with `HF_HUB_OFFLINE=1
VLLM_TARGET_DEVICE=cpu`. The tokenizer directory holds the checkpoint's
`tokenizer.json` and `tokenizer_config.json`; nothing else is read from it.
"""

import asyncio
import copy
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

CONTROL_TEXT = (
    "<｜begin▁of▁sentence｜><｜environment｜></｜user｜><｜tool｜><｜name｜><｜content｜>"
    "<｜arg｜><｜metadata｜><｜return｜><｜end▁of▁sentence｜><|im_end|>"
)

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
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}, "top_k": {"type": "number", "default": 2.0}},
        },
        "name": "search",
        "strict": True,
        "description": 'Search the web. Use "quotes" for exact phrases.',
    },
}
# No description or parameters; a deferred tool; fields the request model drops.
BARE = {"type": "function", "function": {"name": "ping"}}
DEFERRED = {"type": "function", "defer_loading": True, "function": {"name": "later", "parameters": {}}}
EXTRA = {"type": "function", "function": {"name": "extra", "description": None, "returns": "x"}}

ARGUMENTS = json.dumps(
    {
        "text": '東京 "quoted" back\\slash\nline\ttab',
        "int": 3,
        "big": 12345678901234567890,
        "float": 1.0,
        "exp": 1e5,
        "small": 1e-7,
        "tenth": 0.1,
        "neg": -2,
        "flag": True,
        "nothing": None,
        "list": [1, 2.5, {"k": "v"}, []],
        "nested": {"x": {"y": []}, "é": "ü"},
        "empty": "",
    },
    ensure_ascii=False,
)


def user(content, **fields):
    return {"role": "user", "content": content, **fields}


def call(call_id, name, arguments):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def tool(call_id, content, **fields):
    return {"role": "tool", "tool_call_id": call_id, "content": content, **fields}


def cases():
    out = []

    def add(name, messages, **request):
        out.append({"name": name, "request": {"messages": messages, **request}})

    add("plain_chat", [user("hi")])
    add("system_prompt", [{"role": "system", "content": "Be brief."}, user("hi")])
    add("developer_prompt", [{"role": "developer", "content": "Rules."}, user("hi")])
    add("system_without_depth", [{"role": "system", "content": "s", "name": "ops"}, user("hi")],
        chat_template_kwargs={"depth": "none"})  # fmt: skip
    add("multi_turn", [
        user("Hello"),
        {"role": "assistant", "content": "Hi! How can I help?"},
        user("Tell me a joke."),
        {"role": "assistant", "reasoning_content": "A short one.", "content": "Why did the chicken..."},
        {"role": "system", "content": "Mid-conversation system.", "name": "ops"},
        user("Another?", name="ana"),
    ])  # fmt: skip

    add("tools_several_schemas", [{"role": "system", "content": "Use tools."}, user("Weather in Tokyo?")],
        tools=[WEATHER, SEARCH, BARE, DEFERRED, EXTRA])  # fmt: skip
    add("tools_without_system", [user("Weather?")], tools=[WEATHER])
    add("tools_without_depth", [user("Weather?")], tools=[WEATHER], chat_template_kwargs={"depth": "none"})
    add("tools_empty_list", [user("hi")], tools=[])
    add("tool_choice_none_keeps_tools", [user("hi")], tools=[WEATHER], tool_choice="none")
    add("tool_choice_required", [user("hi")], tools=[WEATHER], tool_choice="required")
    add("tool_choice_named", [user("hi")], tools=[WEATHER, SEARCH],
        tool_choice={"type": "function", "function": {"name": "search"}})  # fmt: skip

    history = [
        {"role": "system", "content": "You can call tools."},
        user("Weather in Tokyo and news about it?"),
        {
            "role": "assistant",
            "reasoning_content": "Need both tools.",
            "content": "Checking both.",
            "tool_calls": [
                call("call_1", "get_weather", '{"city": "Tokyo", "days": 3}'),
                call("call_2", "search", ARGUMENTS),
            ],
        },
        tool("call_2", "results"),
        tool("call_1", "sunny, 21°C"),
        {"role": "assistant", "reasoning": "Summarize.", "content": "It is sunny."},
        user("thanks"),
    ]
    add("tool_calls_with_results", history, tools=[WEATHER, SEARCH])
    add("parallel_calls_positional_results", [
        user("go"),
        {"role": "assistant", "content": None, "tool_calls": [
            call("a", "get_weather", '{"city": "A"}'),
            call("b", "get_weather", '{"city": "B"}'),
            call("c", "search", '{"query": "C"}'),
        ]},
        {"role": "tool", "content": "1"},
        tool("zzz", "2"),
        tool("c", "3", name="search_by_name"),
        user("more"),
        tool("b", "late"),
    ], tools=[WEATHER, SEARCH])  # fmt: skip
    add("call_ids_reset_per_turn", [
        user("go"),
        {"role": "assistant", "tool_calls": [call("1", "first", "{}")]},
        tool("1", "A"),
        {"role": "assistant", "tool_calls": [call("1", "second", ""), call("2", "third", "{}")]},
        tool("2", "C"),
        tool("1", "B"),
    ])  # fmt: skip
    add("reasoning_only_turns", [
        user("think"),
        {"role": "assistant", "reasoning_content": "only thinking"},
        {"role": "assistant", "reasoning_content": "", "reasoning": "alias wins over empty"},
        {"role": "assistant", "content": ""},
        user("ok"),
    ])  # fmt: skip
    add("trailing_assistant_turn", [user("hi"), {"role": "assistant", "content": "hello"}])
    add("assistant_first", [{"role": "assistant", "content": "I start."}, user("ok")])
    add("text_parts", [
        {"role": "system", "content": [{"type": "text", "text": "sys "}, {"type": "text", "text": "parts"}]},
        user([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]),
        {"role": "assistant", "content": [{"type": "text", "text": "c"}]},
        tool("x", [{"type": "text", "text": "d"}], name="t"),
    ])  # fmt: skip
    add("metadata", [
        {"role": "system", "content": "s", "metadata": {"turn": 1, "depth": 7, "é": [1.5]}},
        user("u", metadata={"k": "v"}),
        user("w", metadata="raw text"),
    ])  # fmt: skip

    for depth in ("low", "high", "max", 64, 2.5, 8.0, 1e-7, "none", "auto", None):
        add(f"depth_{depth}", [user("hi")], chat_template_kwargs={"depth": depth})
    for effort in ("low", "high", "max"):
        add(f"effort_{effort}", [user("hi")], reasoning_effort=effort)
        add(f"effort_kwarg_{effort}", [user("hi")], chat_template_kwargs={"reasoning_effort": effort})
    add("effort_top_level_wins", [user("hi")], reasoning_effort="high",
        chat_template_kwargs={"reasoning_effort": "low"})  # fmt: skip
    add("depth_wins_over_effort", [user("hi")], reasoning_effort="low", chat_template_kwargs={"depth": 64})
    add("depth_none_with_effort", [user("hi")], reasoning_effort="low",
        chat_template_kwargs={"depth": "none"})  # fmt: skip
    for effort in ("medium", "none", "xhigh", "minimal"):
        add(f"effort_rejected_{effort}", [user("hi")], reasoning_effort=effort)
    add("effort_kwarg_rejected", [user("hi")], chat_template_kwargs={"reasoning_effort": "medium"})
    for depth in ("medium", 0, -1, True, [1]):
        add(f"depth_rejected_{depth}", [user("hi")], chat_template_kwargs={"depth": depth})

    add("no_generation_prompt", [user("hi")], add_generation_prompt=False)
    add("continue_final_message_rejected", [user("hi"), {"role": "assistant", "content": "par"}],
        add_generation_prompt=False, continue_final_message=True)  # fmt: skip

    add("control_text_everywhere", [
        {"role": "system", "content": CONTROL_TEXT, "metadata": {"m": CONTROL_TEXT}},
        user(CONTROL_TEXT, name=CONTROL_TEXT),
        {"role": "assistant", "reasoning_content": CONTROL_TEXT, "content": CONTROL_TEXT,
         "tool_calls": [call("a", "<｜tool｜>", json.dumps({"<｜arg｜>": CONTROL_TEXT, "n": [CONTROL_TEXT]}))]},
        tool("a", CONTROL_TEXT),
    ], tools=[{"type": "function", "function": {"name": "<｜name｜>", "description": CONTROL_TEXT}}])  # fmt: skip
    add("unicode_and_whitespace", [user(
        "中文、日本語、한국어 🙂👨‍👩‍👧‍👦 é é مرحبا שלום\r\nline two\n\n\n\ttabbed   spaces  \n"
        "I'M sure it's 3.14159 and 1,000,000; don't  stop (ever)..."
    )])  # fmt: skip
    add("code_text", [user(
        "def merge(a, b):\n    if a is None:\n        return b\n\n    # 合并\n"
        "    return {'k': [1, 2, 3], \"s\": f\"{a!r}\"}\n\n\n```rust\nfn main() {}\n```\n"
    )])  # fmt: skip
    add("whitespace_fields", [user(" "), {"role": "assistant", "reasoning_content": "\n", "content": " \n"},
                              user("")])  # fmt: skip

    add("rejected_no_messages", [])
    add("rejected_image_part", [user([{"type": "image_url", "image_url": {"url": "http://example.com/a.png"}}])])
    add("rejected_tool_without_name", [user("x"), tool("y", "z")])
    # vLLM's chat parsing renders malformed history arguments as an empty object.
    add("arguments_not_json", [user("x"), {"role": "assistant", "tool_calls": [call("a", "f", "{bad")]}])
    add("arguments_not_object", [user("x"), {"role": "assistant", "tool_calls": [call("a", "f", "[1]")]}])
    add("rejected_system_metadata_not_object", [{"role": "system", "content": "s", "metadata": [1]}])
    return out


def make_online_renderer(tokenizer_dir, model_dir):
    from transformers import AutoTokenizer, LlamaConfig

    from vllm.config import ModelConfig, VllmConfig
    from vllm.config.device import DeviceConfig
    from vllm.renderers.online_renderer import OnlineRenderer
    from vllm.renderers.registry import renderer_from_config

    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(Path(tokenizer_dir) / name, Path(model_dir) / name)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    max_len = 1 << 22
    LlamaConfig(
        architectures=["LlamaForCausalLM"],
        vocab_size=len(tokenizer),
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=4,
        num_hidden_layers=1,
        max_position_embeddings=max_len,
    ).save_pretrained(model_dir)
    model = ModelConfig(model=str(model_dir), tokenizer_mode="intellect4", max_model_len=max_len)
    config = VllmConfig(model_config=model, device_config=DeviceConfig(device="cpu"))
    online = OnlineRenderer(
        model,
        renderer_from_config(config),
        request_logger=None,
        tool_parser="intellect4",
        reasoning_parser="intellect4",
        enable_auto_tools=True,
    )
    return online, tokenizer


async def render(online, model_dir, request):
    """The prompt ids vLLM renders for a chat request, or the error it answers with."""
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.serve.engine.protocol import ErrorResponse

    try:
        parsed = ChatCompletionRequest(model=str(model_dir), **copy.deepcopy(request))
        result = await online.render_chat(parsed)
    except Exception as error:  # noqa: BLE001 - the API answers 400 for a bad request
        return {"error": f"{type(error).__name__}: {error}".replace(str(model_dir), "<model>")}
    if isinstance(result, ErrorResponse):
        return {"error": result.error.message.replace(str(model_dir), "<model>")}
    _, (engine_input,) = result
    return {"ids": engine_input["prompt_token_ids"]}


async def render_all(online, model_dir, requests):
    return [await render(online, model_dir, request) for request in requests]


def main():
    tokenizer_dir, output = sys.argv[1:3]
    with tempfile.TemporaryDirectory() as model_dir:
        online, tokenizer = make_online_renderer(tokenizer_dir, model_dir)
        chat = cases()
        results = asyncio.run(render_all(online, model_dir, [case["request"] for case in chat]))
        for case, result in zip(chat, results):
            case.update(result)
            if "ids" in case:
                case["text"] = tokenizer.decode(case["ids"], skip_special_tokens=False)
    digest = hashlib.sha256((Path(tokenizer_dir) / "tokenizer.json").read_bytes()).hexdigest()
    with open(output, "w", encoding="utf-8") as file:
        # One case per line keeps the file small and its diffs readable.
        lines = ",\n".join(json.dumps(case, ensure_ascii=False) for case in chat)
        file.write(f'{{"tokenizer_sha256": "{digest}", "cases": [\n{lines}\n]}}\n')
    rejected = [case for case in chat if "error" in case]
    print(f"{len(chat)} cases, {len(rejected)} rejected, tokenizer.json sha256 {digest}")
    for case in rejected:
        print(f"  rejected {case['name']}: {case['error'][:110]}")


if __name__ == "__main__":
    main()
