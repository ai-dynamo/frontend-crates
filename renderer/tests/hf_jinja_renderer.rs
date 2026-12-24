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
            json!({"bos_token": null, "eos_token": null, "unk_token": null}),
            "none|none|none",
        ),
        (
            json!({"bos_token": "", "eos_token": "", "unk_token": ""}),
            "||",
        ),
        (
            json!({"bos_token": "begin", "eos_token": "end", "unk_token": "unknown"}),
            "begin|end|unknown",
        ),
    ] {
        assert_eq!(
            renderer.render_raw_context("default", &context).unwrap(),
            expected
        );
    }
}

#[test]
fn tojson_preserves_key_order_unless_sorting_is_requested() {
    let renderer = renderer(
        "{{ obj|tojson }}|{{ obj|tojson(sort_keys=true, separators=(',', ':')) }}",
        &[],
    );
    let context = json!({"obj": {"z": 1, "a": 2, "m": 3}});
    assert_eq!(
        renderer.render_raw_context("default", &context).unwrap(),
        r#"{"z": 1, "a": 2, "m": 3}|{"a":2,"m":3,"z":1}"#
    );
}

#[test]
fn python_filters_methods_and_str_formatting() {
    let renderer = renderer(
        concat!(
            "{{ (encoded|fromjson).value }}|{{ (encoded|from_json).value }}|",
            "{{ padded|trim }}|{{ padded.strip() }}|{{ none|length }}|{{ missing|length }}|",
            "{{ integral_float }}|{{ small_float }}|{{ small_float|string }}|",
            "{{ container }}|{{ container|string }}|{{ '%s'|format(container) }}"
        ),
        &[],
    );
    let context = json!({
        "encoded": r#"{"value":"decoded"}"#,
        "padded": "\u{001c}\u{001d}word\u{001e}\u{001f}",
        "integral_float": 1.0,
        "small_float": 1e-6,
        "container": {"k": ["x", true, null]},
    });
    assert_eq!(
        renderer.render_raw_context("default", &context).unwrap(),
        concat!(
            "decoded|decoded|word|word|0|0|1.0|1e-06|1e-06|",
            "{'k': ['x', True, None]}|{'k': ['x', True, None]}|{'k': ['x', True, None]}"
        )
    );
}

#[test]
fn time_and_exception_helpers() {
    let renderer = renderer(
        "{% if fail %}{{ raise_exception('missing document') }}{% else %}{{ strftime_now('%Y-%m-%d') }}{% endif %}",
        &[],
    );
    let date = renderer.render_raw_context("default", &json!({})).unwrap();
    NaiveDate::parse_from_str(&date, "%Y-%m-%d").unwrap();
    let error = renderer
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
fn empty_and_oai_only_mixins_render_the_raw_context() {
    let context = json!({"text": "<|start|>assistant<|message|>"});
    for mixins in [&[][..], &[PromptContextMixin::OaiChat][..]] {
        let renderer = renderer("{{ datetime is undefined }}|{{ text }}", mixins);
        assert_eq!(
            renderer.render_raw_context("default", &context).unwrap(),
            "True|<|start|>assistant<|message|>"
        );
    }
}

#[test]
fn datetime_mixin_only_fills_an_absent_key() {
    let renderer = renderer(
        "{% if datetime is none %}none{% else %}{{ datetime }}{% endif %}",
        &[PromptContextMixin::Llama3DateTime],
    );
    let date = renderer.render_raw_context("default", &json!({})).unwrap();
    NaiveDate::parse_from_str(&date, "%d, %B, %Y").unwrap();
    for (value, expected) in [
        (json!("custom date"), "custom date"),
        (Value::Null, "none"),
        (json!(""), ""),
        (json!(false), "False"),
        (json!(0), "0"),
    ] {
        assert_eq!(
            renderer
                .render_raw_context("default", &json!({"datetime": value}))
                .unwrap(),
            expected
        );
    }
}

#[test]
fn datetime_mixin_is_defined_and_visible_in_debug_context() {
    let renderer = renderer(
        "{{ datetime is defined }}|{{ debug() }}",
        &[PromptContextMixin::Llama3DateTime],
    );
    for context in [json!({}), json!({"z": 1, "a": 2})] {
        let rendered = renderer.render_raw_context("default", &context).unwrap();
        let (defined, debug) = rendered.split_once('|').unwrap();
        assert_eq!(defined, "True");
        assert!(debug.contains(r#""datetime": "#), "{debug}");
        for (key, value) in context.as_object().unwrap() {
            assert!(debug.contains(&format!(r#""{key}": {value}"#)), "{debug}");
        }
    }
}

#[test]
fn single_source_is_available_under_both_standard_names() {
    let renderer = renderer("{{ name }}", &[]);
    assert!(renderer.has_template("default"));
    assert!(renderer.has_template("tool_use"));
    assert!(!renderer.has_template("other"));
    for name in ["default", "tool_use"] {
        assert_eq!(
            renderer
                .render_raw_context(name, &json!({"name": name}))
                .unwrap(),
            name
        );
    }
}

#[test]
fn named_templates_register_only_the_declared_names() {
    let config: ChatTemplate = serde_json::from_value(json!({"chat_template": [
        {"name": "zeta", "template": "{% generation %}Z{% endgeneration %}"},
        {"default": "D"}, {"alpha": "A"}
    ]}))
    .unwrap();
    let renderer = HfJinjaRenderer::new(&config, ContextMixins::default()).unwrap();
    for (name, expected) in [("alpha", "A"), ("default", "D"), ("zeta", "Z")] {
        assert!(renderer.has_template(name));
        assert_eq!(
            renderer.render_raw_context(name, &json!({})).unwrap(),
            expected
        );
    }
    assert!(!renderer.has_template("tool_use"));
    assert!(!renderer.has_template("other"));
    let error = renderer
        .render_raw_context("tool_use", &json!({}))
        .unwrap_err();
    assert_eq!(
        error.downcast_ref::<minijinja::Error>().unwrap().kind(),
        minijinja::ErrorKind::TemplateNotFound
    );
}

#[test]
fn named_templates_render_raw_text_regardless_of_extension() {
    let template = serde_json::from_value(json!([{
        "a": "{{ text }}",
        "html": "{{ text }}",
        "pre.xml.jinja": "{{ text }}"
    }]))
    .unwrap();
    let renderer = HfJinjaRenderer::from_template(&template, ContextMixins::default()).unwrap();
    let text = "<s>&\"'";
    let context = json!({"text": text});
    for name in ["a", "html", "pre.xml.jinja"] {
        assert_eq!(
            renderer.render_raw_context(name, &context).unwrap(),
            text,
            "{name}"
        );
    }
}

#[test]
fn only_exact_name_template_pairs_receive_special_handling() {
    let template = serde_json::from_value(json!([
        {"name": "N", "template": "T", "third": "3"}
    ]))
    .unwrap();
    let renderer = HfJinjaRenderer::from_template(&template, ContextMixins::default()).unwrap();
    for (name, expected) in [("name", "N"), ("template", "T"), ("third", "3")] {
        assert!(renderer.has_template(name));
        assert_eq!(
            renderer.render_raw_context(name, &json!({})).unwrap(),
            expected
        );
    }
    for name in ["N", "default", "tool_use"] {
        assert!(!renderer.has_template(name));
    }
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
fn gpt_oss_keeps_the_stock_reasoning_effort_line() {
    let renderer = renderer(
        r#"{%- macro build_system_message() -%}
        {%- if reasoning_effort is not defined %}{%- set reasoning_effort = "medium" %}{%- endif %}
        {{- "Reasoning: " + reasoning_effort + "\n\n" }}
        {%- endmacro -%}{{ build_system_message() }}"#,
        &[],
    );
    let context = json!({"emit_default_thinking_effort": false, "reasoning_effort": "high"});
    assert_eq!(
        renderer.render_raw_context("default", &context).unwrap(),
        "Reasoning: high\n\n"
    );
}

#[test]
fn gemma4_reads_only_its_stock_reasoning_field() {
    // Keep the stock reasoning block and both ends of the tool loop byte-for-byte:
    // the OAI adaptation requires all three before it enables interleaved segments.
    let renderer = renderer(
        r"{%- set ns_turn = namespace(last_user_idx=-1) -%}
{%- for message in messages -%}
    {%- if message.get('reasoning') and loop.index0 > ns_turn.last_user_idx and message.get('tool_calls') -%}
        {{- '<|channel>thought\n' + message['reasoning'] + '\n<channel|>'}}
    {%- endif -%}
                {%- for tool_call in message['tool_calls'] -%}
                    {%- set function = tool_call['function'] -%}
                    {{- '<|tool_call>call:' + function['name'] + '{' -}}
                    {{- '}<tool_call|>' -}}
                {%- endfor -%}
{%- endfor -%}",
        &[],
    );
    let mut context = json!({"messages": [{
        "role": "assistant",
        "reasoning_content": ["before", "after"],
        "tool_calls": [{"function": {"name": "search"}}]
    }]});
    assert_eq!(
        renderer.render_raw_context("tool_use", &context).unwrap(),
        "<|tool_call>call:search{}<tool_call|>"
    );
    context["messages"][0]["reasoning"] = json!("stock thought");
    assert_eq!(
        renderer.render_raw_context("tool_use", &context).unwrap(),
        "<|channel>thought\nstock thought\n<channel|><|tool_call>call:search{}<tool_call|>"
    );
}

#[test]
fn minimax_m2_keeps_the_stock_open_thinking_block() {
    let renderer = renderer(
        r"{%- if tool_calls -%}<minimax:tool_call>{{ tool_calls }}</minimax:tool_call>{%- endif -%}
{%- if add_generation_prompt -%}
{{- ']~b]ai' ~ '\n' ~ '<think>' ~ '\n' }}
{%- endif -%}",
        &[],
    );
    let context = json!({"add_generation_prompt": true, "enable_thinking": false});
    assert_eq!(
        renderer.render_raw_context("default", &context).unwrap(),
        "]~b]ai\n<think>\n"
    );
}

#[test]
fn strftime_now_malformed_format_returns_minijinja_error() {
    for bad in ["%", "%Y-%", "%Q"] {
        let compiled = renderer(&format!("{{{{ strftime_now('{bad}') }}}}"), &[]);
        let error = compiled
            .render_raw_context("default", &json!({}))
            .unwrap_err();
        let jinja_error = error
            .downcast_ref::<minijinja::Error>()
            .expect("expected minijinja::Error");
        assert_eq!(
            jinja_error.kind(),
            minijinja::ErrorKind::InvalidOperation,
            "{bad:?}"
        );
    }
}

#[test]
fn raw_context_integers_round_trip_and_reject_out_of_range() {
    let compiled = renderer(
        "{{ args | tojson }}|{{ args.id }}|{{ args | tojson(sort_keys=true, separators=(',', ':')) }}",
        &[],
    );
    let context = json!({
        "args": {
            "id": u64::MAX,
            "min": i64::MIN,
            "max": i64::MAX,
            "ratio": 1e-7
        }
    });
    assert_eq!(
        compiled.render_raw_context("default", &context).unwrap(),
        format!(
            r#"{{"id": {u64_max}, "min": {i64_min}, "max": {i64_max}, "ratio": 1e-07}}|{u64_max}|{{"id":{u64_max},"max":{i64_max},"min":{i64_min},"ratio":1e-07}}"#,
            u64_max = u64::MAX,
            i64_min = i64::MIN,
            i64_max = i64::MAX,
        )
    );

    // Exercised when serde_json/arbitrary_precision is active (e.g. via
    // `dynamo-parsers-v2/arbitrary-precision` feature unification).
    if serde_json::Number::from_i128(i128::MAX).is_some() {
        let big_context: Value = serde_json::from_str(
            r#"{"args": {"id": 18446744073709551617, "max_u128": 340282366920938463463374607431768211455, "min_i128": -170141183460469231731687303715884105728}}"#,
        )
        .unwrap();
        assert_eq!(
            compiled
                .render_raw_context("default", &big_context)
                .unwrap(),
            concat!(
                r#"{"id": 18446744073709551617, "max_u128": 340282366920938463463374607431768211455, "min_i128": -170141183460469231731687303715884105728}"#,
                "|18446744073709551617|",
                r#"{"id":18446744073709551617,"max_u128":340282366920938463463374607431768211455,"min_i128":-170141183460469231731687303715884105728}"#,
            )
        );

        for repr in [
            "340282366920938463463374607431768211456",
            "-170141183460469231731687303715884105729",
        ] {
            let overflow_context: Value =
                serde_json::from_str(&format!(r#"{{"args": {{"id": {repr}}}}}"#)).unwrap();
            let error = compiled
                .render_raw_context("default", &overflow_context)
                .unwrap_err();
            assert!(
                matches!(
                    error.downcast_ref::<PromptRenderError>(),
                    Some(PromptRenderError::InvalidRequest(message)) if message.contains(repr)
                ),
                "unexpected error for {repr}: {error:?}"
            );
        }

        for repr in ["1e400", "-1e400"] {
            let overflow_float: Value =
                serde_json::from_str(&format!(r#"{{"args": {{"id": {repr}}}}}"#)).unwrap();
            let error = compiled
                .render_raw_context("default", &overflow_float)
                .unwrap_err();
            assert!(
                matches!(
                    error.downcast_ref::<PromptRenderError>(),
                    Some(PromptRenderError::InvalidRequest(message))
                        if message.contains("finite f64")
                ),
                "unexpected error for {repr}: {error:?}"
            );
        }
    }
}

#[test]
fn fromjson_tojson_round_trips_128_bit_integers_and_rejects_out_of_range() {
    let fromjson_renderer = renderer(
        "{% set a = raw | fromjson %}{{ a | tojson }}|{{ a.id }}|{{ a | tojson(sort_keys=true, separators=(',', ':')) }}",
        &[],
    );
    let raw = r#"{"id": 18446744073709551617, "max_u128": 340282366920938463463374607431768211455, "min_i128": -170141183460469231731687303715884105728, "neg_zero": -0, "float_neg_zero": -0.0}"#;
    assert_eq!(
        fromjson_renderer
            .render_raw_context("default", &json!({"raw": raw}))
            .unwrap(),
        concat!(
            r#"{"id": 18446744073709551617, "max_u128": 340282366920938463463374607431768211455, "min_i128": -170141183460469231731687303715884105728, "neg_zero": 0, "float_neg_zero": -0.0}"#,
            "|18446744073709551617|",
            r#"{"float_neg_zero":-0.0,"id":18446744073709551617,"max_u128":340282366920938463463374607431768211455,"min_i128":-170141183460469231731687303715884105728,"neg_zero":0}"#,
        )
    );

    // Duplicate key with shadowed out-of-range integer keeps the surviving value and first key position.
    assert_eq!(
        fromjson_renderer
            .render_raw_context(
                "default",
                &json!({"raw": r#"{"id": 340282366920938463463374607431768211456, "keep": 1, "id": 7}"#})
            )
            .unwrap(),
        r#"{"id": 7, "keep": 1}|7|{"id":7,"keep":1}"#
    );

    // Mixed int/str keys colliding after JSON stringification match across both feature builds,
    // and caller-owned objects resembling serde_json's reserved number token survive verbatim
    // through render_raw_context, fromjson, and template literals in both builds.
    let colliding_renderer = renderer(
        "{{ {2: 'int', '2': 'str'} | tojson }}|{{ {'x': 0, 2: 'int', 'y': 1, '2': 'str'} | tojson }}|{{ {2: {'$serde_json::private::Number': 'bad'}, '2': 'ok'} | tojson }}|{{ raw_num | tojson }}|{{ raw_bad | tojson }}|{{ json_num | fromjson | tojson }}|{{ json_bad | fromjson | tojson }}",
        &[],
    );
    assert_eq!(
        colliding_renderer
            .render_raw_context(
                "default",
                &json!({
                    "raw_num": {"$serde_json::private::Number": "42"},
                    "raw_bad": {"$serde_json::private::Number": "bad"},
                    "json_num": r#"{"$serde_json::private::Number": "42"}"#,
                    "json_bad": r#"{"$serde_json::private::Number": "bad"}"#,
                })
            )
            .unwrap(),
        concat!(
            r#"{"2": "str"}|{"x": 0, "2": "str", "y": 1}|{"2": "ok"}"#,
            r#"|{"$serde_json::private::Number": "42"}|{"$serde_json::private::Number": "bad"}"#,
            r#"|{"$serde_json::private::Number": "42"}|{"$serde_json::private::Number": "bad"}"#,
        )
    );

    for (repr, expected_detail) in [
        (
            "340282366920938463463374607431768211456",
            "340282366920938463463374607431768211456",
        ),
        (
            "-170141183460469231731687303715884105729",
            "-170141183460469231731687303715884105729",
        ),
        ("1e400", "finite f64"),
        ("-1e400", "finite f64"),
    ] {
        let error = fromjson_renderer
            .render_raw_context("default", &json!({"raw": format!(r#"{{"id": {repr}}}"#)}))
            .unwrap_err();
        let jinja_error = error
            .downcast_ref::<minijinja::Error>()
            .expect("expected minijinja::Error from fromjson");
        assert_eq!(jinja_error.kind(), minijinja::ErrorKind::InvalidOperation);
        assert!(
            jinja_error
                .detail()
                .is_some_and(|detail| detail.contains(repr) && detail.contains(expected_detail)),
            "unexpected error for {repr}: {jinja_error:?}"
        );
    }
}
