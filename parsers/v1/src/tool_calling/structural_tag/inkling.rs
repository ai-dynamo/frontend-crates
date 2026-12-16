// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Inkling's `<|message_model|>` primer and redundant name header precede tool JSON.
//! Trigger on `<|content_invoke_tool_json|>`; constrain its authoritative `name` and `args`.
//! After a prompt that ends before that header, a forced call's first tag also writes it.

use std::sync::LazyLock;

use super::builder::{ToolCallFormatBuildContext, resolve_tool_schema, resolve_tools_to_include};
use super::format::{
    ConstStringFormat, Format, JsonSchemaFormat, JsonSchemaStyle, OrFormat, RegexFormat,
    SequenceFormat, StructuralTag, TagFormat, TriggeredTagsFormat,
};
use crate::tool_calling::inkling::MESSAGE_MODEL;

const INVOKE: &str = "<|content_invoke_tool_json|>";
const WS: &str = r"[ \t\r\n]*";
pub(crate) static BAN_TOKENS: LazyLock<Vec<String>> = LazyLock::new(|| vec![INVOKE.to_string()]);

pub(crate) fn build_inkling(
    ctx: &ToolCallFormatBuildContext<'_>,
    prompt: Option<&str>,
) -> anyhow::Result<Option<StructuralTag>> {
    let (tools, at_least_one) = resolve_tools_to_include(ctx)?;
    if tools.is_empty() {
        return Ok(None);
    }
    let elements: Vec<Format> = tools
        .iter()
        .map(|tool| {
            Format::Sequence(SequenceFormat {
                elements: vec![
                    Format::Regex(RegexFormat {
                        pattern: format!(r#"{WS}\{{{WS}"name"{WS}:{WS}"#),
                    }),
                    Format::ConstString(ConstStringFormat {
                        value: serde_json::Value::String(tool.name.clone()).to_string(),
                    }),
                    Format::Regex(RegexFormat {
                        pattern: format!(r#"{WS},{WS}"args"{WS}:{WS}"#),
                    }),
                    // Keep argument schemas standalone so local references retain their root.
                    Format::JsonSchema(JsonSchemaFormat {
                        json_schema: resolve_tool_schema(tool, ctx.strict_schema()),
                        style: JsonSchemaStyle::Json,
                    }),
                    Format::Regex(RegexFormat {
                        pattern: format!(r"{WS}\}}{WS}"),
                    }),
                ],
            })
        })
        .collect();
    let triggered = |elements, at_least_one| {
        Format::TriggeredTags(TriggeredTagsFormat {
            triggers: vec![INVOKE.to_string()],
            tags: vec![TagFormat {
                begin: INVOKE.to_string(),
                content: Box::new(Format::Or(OrFormat { elements })),
                end: "<|end_message|>".to_string(),
            }],
            at_least_one,
            stop_after_first: ctx.stop_after_first(),
        })
    };
    // Without a prompt, assume the renderer ended it with the header.
    let opens_turn = prompt.is_some_and(|prompt| !prompt.ends_with(MESSAGE_MODEL));
    if !(at_least_one && opens_turn) {
        return Ok(Some(StructuralTag {
            format: triggered(elements, at_least_one),
        }));
    }
    let later = (!ctx.stop_after_first()).then(|| triggered(elements.clone(), false));
    let elements = tools
        .iter()
        .zip(elements)
        .map(|(tool, call)| {
            Format::Sequence(SequenceFormat {
                elements: vec![
                    Format::ConstString(ConstStringFormat {
                        value: format!("{}{INVOKE}", tool.name),
                    }),
                    call,
                ],
            })
        })
        .collect();
    let first = Format::Tag(TagFormat {
        begin: MESSAGE_MODEL.to_string(),
        content: Box::new(Format::Or(OrFormat { elements })),
        end: "<|end_message|>".to_string(),
    });
    let format = match later {
        Some(later) => Format::Sequence(SequenceFormat {
            elements: vec![first, later],
        }),
        None => first,
    };
    Ok(Some(StructuralTag { format }))
}

#[cfg(test)]
mod tests {
    use crate::tool_calling::{
        StructuralTagSchemaMode, ToolCallConfig, ToolCallFormatBuildContext, ToolChoice,
        ToolDefinition,
    };
    use serde_json::json;

    const WITH_HEADER: &str = "<|message_user|><|content_text|>hi<|end_message|><|message_model|>";
    const WITHOUT_HEADER: &str = "<|message_user|><|content_text|>hi<|end_message|>";

    fn tools() -> Vec<ToolDefinition> {
        vec![
            ToolDefinition {
                name: "add_numbers".into(),
                parameters: Some(json!({"type": "object", "properties": {
                    "a": {"type": "integer"}, "b": {"type": "integer"}
                }, "required": ["a", "b"]})),
                strict: None,
            },
            ToolDefinition {
                name: "get_weather".into(),
                parameters: Some(json!({
                    "type": "object", "properties": {"location": {"$ref": "#/$defs/city"}},
                    "required": ["location"], "$defs": {"city": {"type": "string"}}
                })),
                strict: None,
            },
        ]
    }

    #[test]
    fn inkling_config_builds_tool_call() {
        let tools = tools();
        let config = ToolCallConfig::inkling();
        let builder = config
            .structural_tag_builder
            .as_ref()
            .expect("inkling should provide a structural tag builder");
        let tool_choice = ToolChoice::Named("get_weather".to_string());
        let c = ToolCallFormatBuildContext {
            tool_choice: &tool_choice,
            tools: &tools,
            parallel_tool_calls: None,
            schema_mode: StructuralTagSchemaMode::Auto,
            starts_in_reasoning: false,
        };
        let parsed = builder
            .build_tool_call_format_for_prompt(&c, WITHOUT_HEADER)
            .expect("build should not error")
            .expect("build should return Some");

        let fmt = &parsed["format"];
        assert_eq!(fmt["type"], "sequence");
        let [first, fmt] = fmt["elements"].as_array().unwrap().as_slice() else {
            panic!("expected a forced first call, then triggered calls: {fmt}");
        };
        assert_eq!(first["begin"], "<|message_model|>");
        assert_eq!(first["end"], "<|end_message|>");
        let headed = &first["content"]["elements"][0]["elements"];
        assert_eq!(
            headed[0]["value"],
            "get_weather<|content_invoke_tool_json|>"
        );
        assert_eq!(fmt["type"], "triggered_tags");
        assert_eq!(fmt["triggers"][0], "<|content_invoke_tool_json|>");
        assert_eq!(fmt["at_least_one"], false);

        // Named tool_choice constrains to exactly the one requested tool.
        let tags = fmt["tags"].as_array().unwrap();
        assert_eq!(tags.len(), 1);
        let tag = &tags[0];
        assert_eq!(tag["type"], "tag");
        assert_eq!(tag["begin"], "<|content_invoke_tool_json|>");
        assert_eq!(tag["end"], "<|end_message|>");
        let alternatives = tag["content"]["elements"].as_array().unwrap();
        assert_eq!(alternatives.len(), 1);
        assert_eq!(alternatives[0]["elements"][1]["type"], "const_string");
        assert_eq!(alternatives[0]["elements"][1]["value"], r#""get_weather""#);
        for (index, samples) in [
            (0, [r#"{"name":"#, r#"{ "name" : "#, "\n{\t\"name\"\r:\n"]),
            (2, [r#","args":"#, r#" , "args" : "#, "\t,\n\"args\"\r:\t"]),
            (4, ["}", " } ", "\t}\r\n"]),
        ] {
            let pattern = alternatives[0]["elements"][index]["pattern"]
                .as_str()
                .unwrap();
            let matcher = regex::Regex::new(&format!(r"\A(?:{pattern})\z")).unwrap();
            for sample in samples {
                assert!(matcher.is_match(sample), "{pattern:?} rejects {sample:?}");
            }
        }
        assert_eq!(
            alternatives[0]["elements"][3]["json_schema"],
            tools[1].parameters.clone().unwrap()
        );
        assert_eq!(headed[1], alternatives[0]);
        assert_eq!(builder.ban_tokens(), &["<|content_invoke_tool_json|>"]);
    }

    #[test]
    fn forced_call_writes_the_header_only_after_a_prompt_without_it() {
        let tools = tools();
        let builder = ToolCallConfig::inkling().structural_tag_builder.unwrap();
        for choice in [
            ToolChoice::Auto,
            ToolChoice::Required,
            ToolChoice::Named("get_weather".to_string()),
        ] {
            let c = ToolCallFormatBuildContext {
                tool_choice: &choice,
                tools: &tools,
                parallel_tool_calls: None,
                schema_mode: StructuralTagSchemaMode::Auto,
                starts_in_reasoning: false,
            };
            let for_prompt = |prompt| {
                builder
                    .build_tool_call_format_for_prompt(&c, prompt)
                    .unwrap()
                    .unwrap()
            };
            let existing = builder.build_tool_call_format(&c).unwrap().unwrap();
            assert_eq!(existing["format"]["type"], "triggered_tags");
            assert_eq!(
                existing["format"]["at_least_one"],
                choice != ToolChoice::Auto
            );
            assert_eq!(for_prompt(WITH_HEADER), existing);
            let headed = for_prompt(WITHOUT_HEADER);
            if choice == ToolChoice::Auto {
                assert_eq!(headed, existing);
            } else {
                assert_eq!(
                    headed["format"]["elements"][0]["begin"],
                    "<|message_model|>"
                );
            }
        }
    }

    #[test]
    #[ignore = "requires lean CPU XGrammar; uses the shared v2 verifier"]
    fn inkling_json_whitespace_xgrammar() {
        use serde_json::Value;
        use std::{
            io::Write,
            process::{Command, Stdio},
        };

        let mut requests = Vec::new();
        let mut expected = Vec::new();
        for name in ["get_weather", "get-weather"] {
            let tools = [
                ToolDefinition {
                    name: name.into(),
                    parameters: Some(json!({
                        "type": "object", "properties": {"location": {"$ref": "#/$defs/city"}},
                        "required": ["location"], "$defs": {"city": {"type": "string"}}
                    })),
                    strict: None,
                },
                ToolDefinition {
                    name: "other".into(),
                    parameters: Some(
                        json!({"type": "object", "properties": {"count": {"type": "integer"}}, "required": ["count"]}),
                    ),
                    strict: None,
                },
            ];
            let builder = ToolCallConfig::inkling().structural_tag_builder.unwrap();
            for choice in [
                ToolChoice::Auto,
                ToolChoice::Required,
                ToolChoice::Named(name.into()),
            ] {
                for reasoning in [false, true] {
                    for (parallel, prompt) in [false, true].into_iter().flat_map(|parallel| {
                        [None, Some(WITH_HEADER), Some(WITHOUT_HEADER)]
                            .map(|prompt| (parallel, prompt))
                    }) {
                        let ctx = ToolCallFormatBuildContext {
                            tool_choice: &choice,
                            tools: &tools,
                            parallel_tool_calls: Some(parallel),
                            schema_mode: StructuralTagSchemaMode::Auto,
                            starts_in_reasoning: reasoning,
                        };
                        let grammar = match prompt {
                            None => builder.build_tool_call_format(&ctx),
                            Some(prompt) => builder.build_tool_call_format_for_prompt(&ctx, prompt),
                        }
                        .unwrap()
                        .unwrap();
                        let prefix = if reasoning && choice != ToolChoice::Auto {
                            "thinking<|end_message|>"
                        } else {
                            ""
                        };
                        let opens_turn =
                            choice != ToolChoice::Auto && prompt == Some(WITHOUT_HEADER);
                        let headed = |call: &str| {
                            format!("<|message_model|>{call}<|content_invoke_tool_json|>")
                        };
                        let opener = |call: &str| {
                            if opens_turn {
                                headed(call)
                            } else {
                                "<|content_invoke_tool_json|>".to_string()
                            }
                        };
                        let compact =
                            format!(r#"{{"name":"{name}","args":{{"location":"Paris"}}}}"#);
                        for (body, accepted) in [
                            (compact.clone(), true),
                            (
                                format!(r#"{{"name": "{name}", "args": {{"location": "Paris"}}}}"#),
                                true,
                            ),
                            (
                                format!(
                                    " \t\r\n{{\n\t\"name\" : \"{name}\",\n\"args\" : {{\"location\":\"Paris\"}}\n}} \n"
                                ),
                                true,
                            ),
                            (
                                format!(r#"{{"name":"{name}","args":{{"location":7}}}}"#),
                                false,
                            ),
                            (format!(r#"{{"name":"{name}","args":{{}}}}"#), false),
                            (
                                r#"{"name":"unknown","args":{"location":"Paris"}}"#.into(),
                                false,
                            ),
                            (
                                format!(r#"{{"name":"{name}" "args":{{"location":"Paris"}}}}"#),
                                false,
                            ),
                            (
                                format!(
                                    r#"{{"name":"{name}","arguments":{{"location":"Paris"}}}}"#
                                ),
                                false,
                            ),
                            (
                                r#"{"name":"other","args":{"count":2}}"#.into(),
                                choice != ToolChoice::Named(name.into()),
                            ),
                            (
                                format!("{compact}<|end_message|>{}{compact}", opener(name)),
                                parallel,
                            ),
                            (
                                format!(
                                    r#"{compact}<|end_message|><|content_invoke_tool_json|>{{"name":"other","args":{{"count":2}}}}"#
                                ),
                                parallel && choice != ToolChoice::Named(name.into()),
                            ),
                            (
                                format!(
                                    "{compact}<|end_message|><|message_model|><|content_thinking|>next<|end_message|>{}{compact}",
                                    opener(name)
                                ),
                                parallel,
                            ),
                        ] {
                            let id = format!(
                                "inkling/{name}/{choice:?}/{reasoning}/{parallel}/{prompt:?}/{body}"
                            );
                            let call = if body.starts_with(r#"{"name":"other""#) {
                                "other"
                            } else {
                                name
                            };
                            let opener = opener(call);
                            requests.push(json!({"id": id, "grammar": grammar, "input": format!("{prefix}{opener}{body}<|end_message|>")}));
                            expected.push((id, accepted));
                        }
                        // A forced first call cannot repeat or omit the turn header.
                        let other = if opens_turn {
                            "<|content_invoke_tool_json|>".to_string()
                        } else {
                            headed(name)
                        };
                        let id = format!(
                            "inkling/{name}/{choice:?}/{reasoning}/{parallel}/{prompt:?}/other"
                        );
                        requests.push(json!({"id": id, "grammar": grammar, "input": format!("{prefix}{other}{compact}<|end_message|>")}));
                        expected.push((id, choice == ToolChoice::Auto));
                    }
                }
            }
        }
        let mut child = Command::new(
            std::env::var_os("CONFORMANCE_GRAMMAR_PYTHON").unwrap_or_else(|| "python3".into()),
        )
        .arg(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../v2/tests/check_structural_tag_xgrammar.py"
        ))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("start XGrammar verifier");
        let mut stdin = child.stdin.take().unwrap();
        let writer = std::thread::spawn(move || {
            stdin
                .write_all(&serde_json::to_vec(&requests).unwrap())
                .unwrap();
        });
        let output = child.wait_with_output().unwrap();
        writer.join().unwrap();
        assert!(output.status.success(), "XGrammar verifier failed");
        let results: Vec<Value> = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(results.len(), expected.len(), "verifier skipped cases");
        for ((id, accepted), result) in expected.iter().zip(results) {
            assert_eq!(result["id"], *id);
            assert_eq!(
                result["accepted"] == true && result["complete"] == true,
                *accepted,
                "{result}"
            );
        }
        eprintln!("{} Inkling grammar cases passed", expected.len());
    }
}
