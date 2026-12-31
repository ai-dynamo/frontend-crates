// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use chrono::NaiveDate;
use dynamo_renderer::{
    ChatTemplate, ChatTemplateValue, ContextMixins, HfJinjaRenderer, PromptContextMixin,
    PromptRenderError,
};
use serde_json::{Value, json};

fn renderer(source: &str, mixins: &[PromptContextMixin]) -> HfJinjaRenderer {
    let template: ChatTemplateValue = serde_json::from_value(json!(source)).unwrap();
    HfJinjaRenderer::from_template(&template, ContextMixins::new(mixins)).unwrap()
}

#[test]
fn renderer_is_shareable() {
    fn assert_clone_send_sync_static<T: Clone + Send + Sync + 'static>() {}
    assert_clone_send_sync_static::<HfJinjaRenderer>();
}

#[test]
fn raw_context_preserves_messages_and_request_fields() {
    let renderer = renderer(
        "{{ dict(messages=messages, tools=tools, documents=documents, date_string=date_string, add_generation_prompt=add_generation_prompt) | tojson }}",
        &[PromptContextMixin::OaiChat],
    );
    let context = json!({
        "messages": [
            {"role": "root", "content": "root instruction"},
            {"role": "developer", "content": "developer instruction", "tools": [{"name": "lookup"}]},
            {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
            {"role": "user", "content": "c"},
            {"role": "system", "content": "late system turn"},
            {"role": "latest_reminder", "content": "remember"},
            {"role": "assistant", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "search", "arguments": r#"{"q":"rust"}"#}}]},
            {"role": "assistant", "partial": true, "content": "prefix", "reasoning_content": ["before", "after"]}
        ],
        "add_generation_prompt": true,
        "tools": [{"type": "function", "function": {"name": "search"}}],
        "documents": [{"title": "first document", "text": "body"}],
        "date_string": "09 May 2030"
    });
    let rendered = renderer.render_raw_context("default", &context).unwrap();
    assert_eq!(serde_json::from_str::<Value>(&rendered).unwrap(), context);
}

#[test]
fn special_tokens_are_caller_owned() {
    let config: ChatTemplate = serde_json::from_value(json!({
        "bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>",
        "chat_template": concat!(
            "{% macro show(v) %}{% if v is undefined %}undefined{% elif v is none %}none{% else %}{{ v }}{% endif %}{% endmacro %}",
            "{{ show(bos_token) }}|{{ show(eos_token) }}|{{ show(unk_token) }}"
        )
    })).unwrap();
    let renderer = HfJinjaRenderer::new(&config, ContextMixins::default()).unwrap();
    for (context, expected) in [
        (json!({}), "undefined|undefined|undefined"),
        (
            json!({"bos_token": null, "eos_token": "", "unk_token": "custom"}),
            "none||custom",
        ),
    ] {
        assert_eq!(
            renderer.render_raw_context("default", &context).unwrap(),
            expected
        );
    }
}

#[test]
fn hf_jinja_env_filters_formatting_whitespace_and_helpers() {
    let compiled = renderer(
        concat!(
            "{{ obj|tojson }}|{{ obj|tojson(sort_keys=true, separators=(',', ':')) }}|",
            "{{ (encoded|fromjson).value }}|{{ (encoded|from_json).value }}|",
            "{{ padded|trim }}|{{ padded.strip() }}|{{ none|length }}|{{ missing|length }}|",
            "{{ integral_float }}|{{ small_float }}|{{ small_float|string }}|",
            "{{ container }}|{{ container|string }}|{{ '%s'|format(container) }}"
        ),
        &[],
    );
    let context = json!({
        "obj": {"z": 1, "a": 2, "m": 3},
        "encoded": r#"{"value":"decoded"}"#,
        "padded": "\u{001c}\u{001d}word\u{001e}\u{001f}",
        "integral_float": 1.0,
        "small_float": 1e-6,
        "container": {"k": ["x", true, null]},
    });
    assert_eq!(
        compiled.render_raw_context("default", &context).unwrap(),
        concat!(
            r#"{"z": 1, "a": 2, "m": 3}|{"a":2,"m":3,"z":1}|"#,
            "decoded|decoded|word|word|0|0|1.0|1e-06|1e-06|",
            "{'k': ['x', True, None]}|{'k': ['x', True, None]}|{'k': ['x', True, None]}"
        )
    );

    // Matches JinjaEnvironment::default() (lstrip_blocks + trim_blocks).
    let ws = renderer("  {% if true %}\nhello\n  {% endif %}\n", &[]);
    assert_eq!(
        ws.render_raw_context("default", &json!({})).unwrap(),
        "hello\n"
    );

    let helpers = renderer(
        "{% if fail %}{{ raise_exception('missing document') }}{% else %}{{ strftime_now('%Y-%m-%d') }}{% endif %}",
        &[],
    );
    let date = helpers.render_raw_context("default", &json!({})).unwrap();
    NaiveDate::parse_from_str(&date, "%Y-%m-%d").unwrap();
    let error = helpers
        .render_raw_context("default", &json!({"fail": true}))
        .unwrap_err();
    let error = error.downcast_ref::<minijinja::Error>().unwrap();
    assert_eq!(error.kind(), minijinja::ErrorKind::InvalidOperation);
    assert_eq!(error.detail(), Some("missing document"));
}

#[test]
fn syntax_normalization_respects_literals_and_generation_scope() {
    let renderer = renderer(
        concat!(
            "{% set label = 'outer' %}{% generation %}{% set label = 'inner' %}{{ label }}|",
            "{% for k, v in obj.items() %}{{ k }}={{ v }}|{% endfor %}{% endgeneration %}{{ label }}|",
            "{# {{ obj.items() }} {% generation %} #}",
            "{{ '.items()' }}|{% raw %}{{ obj.items() }}{% generation %}{% endraw %}"
        ),
        &[],
    );
    let context = json!({"obj": {"items": 1, "other": 2}});
    assert_eq!(
        renderer.render_raw_context("default", &context).unwrap(),
        "inner|items=1|other=2|outer|.items()|{{ obj.items() }}{% generation %}"
    );
}

#[test]
fn context_mixins_fallback_and_raw_passthrough() {
    let raw_control = json!({"text": "<|start|>assistant<|message|>"});
    for mixins in [&[][..], &[PromptContextMixin::OaiChat][..]] {
        let compiled = renderer("{{ datetime is undefined }}|{{ text }}", mixins);
        assert_eq!(
            compiled
                .render_raw_context("default", &raw_control)
                .unwrap(),
            "True|<|start|>assistant<|message|>"
        );
    }

    let with_date = renderer(
        "{% if datetime is none %}none{% else %}{{ datetime }}{% endif %}",
        &[PromptContextMixin::Llama3DateTime],
    );
    let date = with_date.render_raw_context("default", &json!({})).unwrap();
    NaiveDate::parse_from_str(&date, "%d, %B, %Y").unwrap();
    for (value, expected) in [
        (json!("custom date"), "custom date"),
        (Value::Null, "none"),
        (json!(""), ""),
    ] {
        assert_eq!(
            with_date
                .render_raw_context("default", &json!({"datetime": value}))
                .unwrap(),
            expected
        );
    }
}

#[test]
fn template_registration_and_no_autoescape() {
    // Single template registers under both standard names.
    let single = renderer("{{ name }}", &[]);
    assert!(single.has_template("default") && single.has_template("tool_use"));
    assert!(!single.has_template("other"));
    for name in ["default", "tool_use"] {
        assert_eq!(
            single
                .render_raw_context(name, &json!({"name": name}))
                .unwrap(),
            name
        );
    }

    // Named list registers only declared names, normalizes syntax, disables
    // extension-based auto-escaping (HTML and JSON), and treats maps with >2 keys
    // as name-to-template entries rather than {"name", "template"} pairs.
    let config: ChatTemplate = serde_json::from_value(json!({"chat_template": [
        {"name": "zeta", "template": "{% generation %}Z{% endgeneration %}"},
        {"default": "D", "a.html": "{{ text }}", "pre.xml.jinja": "{{ text }}", "a.json": "{{ text }}"},
        {"name": "N", "template": "T", "third": "3"}
    ]}))
    .unwrap();
    let named = HfJinjaRenderer::new(&config, ContextMixins::default()).unwrap();
    let text = "<s>&\"'";
    let ctx = json!({"text": text});
    for (name, expected) in [
        ("zeta", "Z"),
        ("default", "D"),
        ("a.html", text),
        ("pre.xml.jinja", text),
        ("a.json", text),
        ("name", "N"),
        ("template", "T"),
        ("third", "3"),
    ] {
        assert!(named.has_template(name), "{name}");
        assert_eq!(
            named.render_raw_context(name, &ctx).unwrap(),
            expected,
            "{name}"
        );
    }
    assert!(!named.has_template("tool_use") && !named.has_template("N"));
    let error = named
        .render_raw_context("tool_use", &json!({}))
        .unwrap_err();
    assert_eq!(
        error.downcast_ref::<minijinja::Error>().unwrap().kind(),
        minijinja::ErrorKind::TemplateNotFound
    );
}

#[test]
fn empty_missing_and_invalid_templates_fail_at_construction() {
    for entries in [json!([]), json!([{}])] {
        let template = serde_json::from_value(entries).unwrap();
        let error =
            HfJinjaRenderer::from_template(&template, ContextMixins::default()).unwrap_err();
        assert_eq!(
            error.to_string(),
            "chat_template contains no named templates"
        );
    }
    let error =
        HfJinjaRenderer::new(&ChatTemplate::default(), ContextMixins::default()).unwrap_err();
    let message = "chat_template field is required in the tokenizer_config.json file";
    assert_eq!(error.to_string(), message);

    let template = serde_json::from_value(json!([{"custom": "{% if %}"}])).unwrap();
    let error = HfJinjaRenderer::from_template(&template, ContextMixins::default()).unwrap_err();
    assert_eq!(
        error.downcast_ref::<minijinja::Error>().unwrap().kind(),
        minijinja::ErrorKind::SyntaxError
    );
}

#[test]
fn non_object_contexts_are_invalid_requests() {
    let renderer = renderer("unused", &[]);
    for value in [
        json!([]),
        json!("str"),
        json!(123),
        json!(true),
        json!(null),
    ] {
        let error = renderer.render_raw_context("default", &value).unwrap_err();
        assert!(matches!(error.downcast_ref::<PromptRenderError>(),
            Some(PromptRenderError::InvalidRequest(message)) if message == "raw template context must be a JSON object"));
    }
}

#[test]
fn skips_oai_semantic_template_patches() {
    // Keep detector-matching stock shapes for GPT-OSS (EffortTemplate), Gemma4
    // (reasoning vs reasoning_content), and MiniMax-M2 (open <think> block).
    let gemma4 = r"{%- set ns_turn = namespace(last_user_idx=-1) -%}
{%- for message in messages -%}
    {%- if message.get('reasoning') and loop.index0 > ns_turn.last_user_idx and message.get('tool_calls') -%}
        {{- '<|channel>thought\n' + message['reasoning'] + '\n<channel|>'}}
    {%- endif -%}
                {%- for tool_call in message['tool_calls'] -%}
                    {%- set function = tool_call['function'] -%}
                    {{- '<|tool_call>call:' + function['name'] + '{' -}}
                    {{- '}<tool_call|>' -}}
                {%- endfor -%}
{%- endfor -%}";

    for (name, tmpl, template_name, context, expected) in [
        (
            "gpt_oss",
            r#"{%- macro build_system_message() -%}
        {%- if reasoning_effort is not defined %}{%- set reasoning_effort = "medium" %}{%- endif %}
        {{- "Reasoning: " + reasoning_effort + "\n\n" }}
        {%- endmacro -%}{{ build_system_message() }}"#,
            "default",
            json!({"emit_default_thinking_effort": false, "reasoning_effort": "high"}),
            "Reasoning: high\n\n",
        ),
        (
            "gemma4_ignores_reasoning_content",
            gemma4,
            "tool_use",
            json!({"messages": [{"role": "assistant", "reasoning_content": ["a", "b"], "tool_calls": [{"function": {"name": "search"}}]}]}),
            "<|tool_call>call:search{}<tool_call|>",
        ),
        (
            "gemma4_reads_stock_reasoning",
            gemma4,
            "tool_use",
            json!({"messages": [{"role": "assistant", "reasoning": "stock thought", "tool_calls": [{"function": {"name": "search"}}]}]}),
            "<|channel>thought\nstock thought\n<channel|><|tool_call>call:search{}<tool_call|>",
        ),
        (
            "minimax_m2",
            r"{%- if tool_calls -%}<minimax:tool_call>{{ tool_calls }}</minimax:tool_call>{%- endif -%}
{%- if add_generation_prompt -%}
{{- ']~b]ai' ~ '\n' ~ '<think>' ~ '\n' }}
{%- endif -%}",
            "default",
            json!({"add_generation_prompt": true, "enable_thinking": false}),
            "]~b]ai\n<think>\n",
        ),
    ] {
        let compiled = renderer(tmpl, &[]);
        assert_eq!(
            compiled
                .render_raw_context(template_name, &context)
                .unwrap(),
            expected,
            "{name}"
        );
    }
}

#[test]
fn raw_context_integers_round_trip_and_reject_out_of_range() {
    let compiled = renderer(
        "{{ args | tojson }}|{{ args.id }}|{{ args | tojson(sort_keys=true, separators=(',', ':')) }}",
        &[],
    );
    let context =
        json!({"args": {"id": u64::MAX, "min": i64::MIN, "max": i64::MAX, "ratio": 1e-7}});
    assert_eq!(
        compiled.render_raw_context("default", &context).unwrap(),
        format!(
            r#"{{"id": {u}, "min": {mn}, "max": {mx}, "ratio": 1e-07}}|{u}|{{"id":{u},"max":{mx},"min":{mn},"ratio":1e-07}}"#,
            u = u64::MAX,
            mn = i64::MIN,
            mx = i64::MAX,
        )
    );

    if serde_json::Number::from_i128(i128::MAX).is_some() {
        let big: Value = serde_json::from_str(
            r#"{"args": {"id": 18446744073709551617, "max_u128": 340282366920938463463374607431768211455, "min_i128": -170141183460469231731687303715884105728}}"#,
        )
        .unwrap();
        assert_eq!(
            compiled.render_raw_context("default", &big).unwrap(),
            concat!(
                r#"{"id": 18446744073709551617, "max_u128": 340282366920938463463374607431768211455, "min_i128": -170141183460469231731687303715884105728}"#,
                "|18446744073709551617|",
                r#"{"id":18446744073709551617,"max_u128":340282366920938463463374607431768211455,"min_i128":-170141183460469231731687303715884105728}"#,
            )
        );
        for (repr, needle) in [
            ("340282366920938463463374607431768211456", "i128..=u128"),
            ("1e+400", "finite f64"),
        ] {
            let bad: Value =
                serde_json::from_str(&format!(r#"{{"args": {{"id": {repr}}}}}"#)).unwrap();
            let err = compiled.render_raw_context("default", &bad).unwrap_err();
            assert!(
                matches!(
                    err.downcast_ref::<PromptRenderError>(),
                    Some(PromptRenderError::InvalidRequest(msg))
                        if msg.contains(needle) && msg.contains(repr)
                ),
                "unexpected error for {repr}: {err:?}"
            );
        }
    } else {
        // In a default build, serde_json rounds integers outside i64..=u64 to
        // f64 when the caller parses the context, so they render as floats.
        let rounded: Value =
            serde_json::from_str(r#"{"args": {"id": 340282366920938463463374607431768211456}}"#)
                .unwrap();
        assert_eq!(
            compiled.render_raw_context("default", &rounded).unwrap(),
            r#"{"id": 3.402823669209385e+38}|3.402823669209385e+38|{"id":3.402823669209385e+38}"#
        );
    }
}
