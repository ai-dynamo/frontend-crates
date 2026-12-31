// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_parsers_v2::structural_tag::ergo::build_ergo_structural_tag;
use dynamo_parsers_v2::structural_tag::{
    PromptChannel, StructuralTagContext, StructuralTagSchemaMode, StructuralTagToolChoice,
};
use dynamo_parsers_v2::unified::ergo::ErgoProtocol;
use dynamo_parsers_v2::{Tool, structural_tag_builder_for_family};
use dynamo_structural_tag::format::{ConstStringFormat, Format};
use dynamo_structural_tag::{kimi_k2, kimi_k3};
use serde_json::{Value, json};

mod xgrammar_runner;
use xgrammar_runner::run_xgrammar;

const GLM_CALL: &str =
    "<tool_call>record<arg_key>labels</arg_key><arg_value>$ARRAY</arg_value></tool_call>";
const KIMI_K3_CALL: &str = "<|open|>tools<|sep|><|open|>call tool=\"record\" index=\"1\"<|sep|>\
    <|open|>argument key=\"labels\" type=\"array\"<|sep|>$ARRAY<|close|>argument<|sep|>\
    <|close|>call<|sep|><|close|>tools<|sep|>";
const M3_EMPTY_ARRAY: &str = "]<]minimax[>[<tool_call>\n\
    ]<]minimax[>[<invoke name=\"record\">]<]minimax[>[<labels>]<]minimax[>[</labels>]<]minimax[>[</invoke>\n\
    ]<]minimax[>[</tool_call>";
const ERGO_OPEN: u32 = 260;
const ERGO_CLOSE: u32 = 261;

fn array_schema() -> Value {
    json!({"type": "array", "maxItems": 2})
}

fn tool(labels: Value) -> Tool {
    Tool {
        name: "record".into(),
        description: None,
        strict: Some(true),
        parameters: json!({"type":"object", "properties":{"labels":labels},
                           "required":["labels"], "additionalProperties":false}),
    }
}

fn context<'a>(tools: &'a [Tool], output: Option<&'a Value>) -> StructuralTagContext<'a> {
    StructuralTagContext {
        tool_choice: if tools.is_empty() {
            StructuralTagToolChoice::None
        } else {
            StructuralTagToolChoice::Named("record")
        },
        tools,
        parallel_tool_calls: Some(false),
        schema_mode: StructuralTagSchemaMode::Auto,
        structured_output_schema: output,
        starts_in_reasoning: false,
    }
}

fn v2_tag(family: &str, context: &StructuralTagContext<'_>, channel: PromptChannel) -> Value {
    structural_tag_builder_for_family(family)
        .unwrap()
        .build_turn(context, channel)
        .unwrap_or_else(|err| panic!("{family}: {err:#}"))
        .unwrap_or_else(|| panic!("{family} did not build a structural tag"))
}

fn ergo(context: &StructuralTagContext<'_>) -> Value {
    build_ergo_structural_tag(
        &ErgoProtocol {
            interaction_open: 256,
            interaction_close: 257,
            reasoning_open: 258,
            reasoning_close: 259,
            tool_call_open: ERGO_OPEN,
            tool_call_close: ERGO_CLOSE,
            eos: 262,
        },
        &[256, 257, 258, 259, ERGO_OPEN, ERGO_CLOSE, 262],
        context,
    )
    .unwrap()
    .unwrap()
}

fn enforced_array_grammars() -> Vec<(&'static str, Value, &'static str)> {
    let tools = [tool(array_schema())];
    let tool_context = context(&tools, None);
    let mut grammars = vec![(
        "ergo",
        ergo(&tool_context),
        r#"{"name":"record","arguments":{"labels":$ARRAY}}"#,
    )];
    for (family, input) in [
        ("glm47", GLM_CALL),
        (
            "qwen3_coder",
            "<tool_call>\n<function=record>\n<parameter=labels>\n$ARRAY\n</parameter>\n</function>\n</tool_call>",
        ),
        (
            "deepseek_v41",
            "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"record\">\n\
            <｜DSML｜ parameter name=\"labels\" string=\"false\">$ARRAY</｜DSML｜ parameter>\n\
            </｜DSML｜ invoke>\n</｜DSML｜ calls>",
        ),
        ("kimi_k3", KIMI_K3_CALL),
        (
            "beam",
            "<|channel|>analysis<|message|>record<|end|><|start|>assistant to=record<|channel|>analysis <|constrain|>xml<|message|>\n\
            <rfl:parameter name=\"labels\">\n$ARRAY\n</rfl:parameter><|call|>",
        ),
    ] {
        grammars.push((
            family,
            v2_tag(family, &tool_context, PromptChannel::MessageStart),
            input,
        ));
    }
    let shared_tools = [dynamo_structural_tag::Tool {
        name: &tools[0].name,
        parameters: &tools[0].parameters,
    }];
    grammars.extend([
        (
            "kimi_k2-direct",
            serde_json::to_value(kimi_k2::build(&shared_tools, false, true, true).unwrap())
                .unwrap(),
            concat!(
                "<|tool_calls_section_begin|><|tool_call_begin|>functions.record:0",
                r#"<|tool_call_argument_begin|>{"labels":$ARRAY}"#,
                "<|tool_call_end|><|tool_calls_section_end|>",
            ),
        ),
        (
            "kimi_k3-direct",
            serde_json::to_value(
                kimi_k3::build(
                    &shared_tools,
                    true,
                    true,
                    Format::ConstString(ConstStringFormat {
                        value: String::new(),
                    }),
                    false,
                )
                .unwrap(),
            )
            .unwrap(),
            KIMI_K3_CALL,
        ),
    ]);
    let answer = array_schema();
    let answer_context = context(&[], Some(&answer));
    for (id, family, channel, input) in [
        (
            "glm47-response",
            "glm47",
            PromptChannel::MessageStart,
            "$ARRAY",
        ),
        (
            "m3-response",
            "minimax_m3",
            PromptChannel::MessageStart,
            "$ARRAY",
        ),
        (
            "beam-open-answer",
            "beam",
            PromptChannel::OpenAnswer,
            "$ARRAY",
        ),
        (
            "beam-response",
            "beam",
            PromptChannel::MessageStart,
            "<|channel|>analysis<|message|>record<|end|><|start|>assistant<|channel|>final<|message|>$ARRAY",
        ),
    ] {
        grammars.push((id, v2_tag(family, &answer_context, channel), input));
    }
    grammars
}

fn m3_native_grammar(tool: &Tool) -> Value {
    v2_tag(
        "minimax_m3",
        &context(std::slice::from_ref(tool), None),
        PromptChannel::MessageStart,
    )
}

fn schema_leaf(node: &Value) -> Option<&Value> {
    match node {
        Value::Object(_) if node["type"] == "json_schema" => Some(node),
        Value::Object(fields) => fields.values().find_map(schema_leaf),
        Value::Array(children) => children.iter().find_map(schema_leaf),
        _ => None,
    }
}

#[test]
fn builders_open_only_arrays_forwarded_to_json_schema_grammars() {
    for (id, grammar, _) in enforced_array_grammars() {
        let schema = &schema_leaf(&grammar).expect(id)["json_schema"];
        let array = schema.pointer("/properties/labels").unwrap_or(schema);
        assert_eq!(
            array,
            &json!({"type":"array", "maxItems":2, "items":{}}),
            "{id}"
        );
    }

    let tool = tool(json!({"type":"array"}));
    let grammar = m3_native_grammar(&tool);
    let leaf = schema_leaf(&grammar).unwrap();
    assert_eq!(leaf["style"], "minimax_m3_xml");
    assert_eq!(leaf["json_schema"], tool.parameters);
}

#[test]
#[ignore = "requires lean Python verifier; see tests/check_structural_tag_xgrammar.py"]
fn open_arrays_xgrammar() {
    let mut cases = Vec::new();
    for (id, grammar, input) in enforced_array_grammars() {
        for (sample, array, valid) in [
            ("empty", "[]", true),
            ("nonempty", r#"["urgent"]"#, true),
            ("over-limit", "[1,2,3]", false),
            ("wrong-type", "42", false),
        ] {
            let input = input.replace("$ARRAY", array);
            let id = format!("{id}/{sample}");
            let request = if id.starts_with("ergo/") {
                let ids: Vec<_> = [ERGO_OPEN]
                    .into_iter()
                    .chain(input.bytes().map(u32::from))
                    .chain([ERGO_CLOSE])
                    .collect();
                json!({"id":id, "grammar":grammar, "token_ids":ids, "tokens":[
                    "<interaction-open>", "<interaction-close>", "<reasoning-open>", "<reasoning-close>",
                    "<tool-open>", "<tool-close>", "<eos>"
                ]})
            } else {
                json!({"id":id, "grammar":grammar, "input":input})
            };
            cases.push((request, valid));
        }
    }
    let grammar = m3_native_grammar(&tool(json!({"type":"array"})));
    cases.push((
        json!({"id":"m3-native/empty", "grammar":grammar, "input": M3_EMPTY_ARRAY}),
        true,
    ));

    let (expected, requests): (Vec<_>, Vec<_>) = cases
        .into_iter()
        .map(|(request, valid)| ((request["id"].clone(), valid), request))
        .unzip();
    let results = run_xgrammar(requests);
    let mut failures = Vec::new();
    for ((id, valid), result) in expected.into_iter().zip(&results) {
        assert_eq!(id, result["id"]);
        if result["accepted"] != valid || result["complete"] != valid {
            failures.push(result.to_string());
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    eprintln!("{} array grammar cases passed", results.len());
}
