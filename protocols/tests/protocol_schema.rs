// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "protocol-schema")]

use dynamo_protocols::types::*;
use serde::{Serialize, de::DeserializeOwned};
use serde_json::{Value, json};
use utoipa::{OpenApi, ToSchema};

#[derive(OpenApi)]
#[openapi(components(schemas(
    CreateChatCompletionInput,
    CreateChatCompletionRequest,
    CreateCompletionRequest,
    CreateChatCompletionResponse,
    CreateChatCompletionStreamResponse,
    CreateCompletionResponse
)))]
struct Contract;

fn document() -> Value {
    serde_json::to_value(Contract::openapi()).unwrap()
}

fn validator<T: ToSchema>() -> jsonschema::Validator {
    let mut doc = document();
    doc["$ref"] = json!(format!("#/components/schemas/{}", T::name()));
    jsonschema::validator_for(&doc).unwrap()
}

fn canonical<T: ToSchema + DeserializeOwned + Serialize>(input: Value) {
    let parsed: T = serde_json::from_value(input).unwrap();
    let output = serde_json::to_value(parsed).unwrap();
    let schema = validator::<T>();
    let errors: Vec<_> = schema.iter_errors(&output).map(|e| e.to_string()).collect();
    assert!(errors.is_empty(), "{output}: {errors:?}");
}

#[test]
fn request_roots_are_distinct_from_upstream_and_have_real_fields() {
    let doc = document();
    let schemas = &doc["components"]["schemas"];
    assert_eq!(
        CreateChatCompletionRequest::name(),
        "dynamo_protocols.chat.CreateChatCompletionRequest"
    );
    let own = &schemas[CreateChatCompletionRequest::name().as_ref()];
    assert!(own["properties"].get("messages").is_some());
    assert!(own["properties"].get("mm_processor_kwargs").is_some());
    assert_eq!(own["required"], json!(["messages", "model"]));
    let completion = &schemas[CreateCompletionRequest::name().as_ref()];
    assert!(completion["properties"].get("prompt_embeds").is_some());
    assert!(completion["properties"].get("prompt").is_some());
}

#[test]
fn completion_response_schema_exposes_both_token_id_fields() {
    let doc = document();
    let schemas = &doc["components"]["schemas"];
    assert_eq!(
        CreateCompletionResponse::name(),
        "dynamo_protocols.completion.CreateCompletionResponse"
    );
    // The owned Choice is reachable through `choices`, so the token-id fields
    // reach the generated document rather than stopping at an import slot.
    let choice = &schemas[Choice::name().as_ref()];
    assert!(choice["properties"].get("token_ids").is_some());
    assert!(choice["properties"].get("prompt_token_ids").is_some());
    canonical::<CreateCompletionResponse>(json!({
        "id": "cmpl-1",
        "object": "text_completion",
        "created": 0,
        "model": "test",
        "choices": [{"text": "hi", "index": 0, "token_ids": [1, 2], "prompt_token_ids": [3]}],
    }));
}

#[test]
fn embeds_only_completion_requests_match_the_generated_schema() {
    let input = json!({"model":"test","prompt_embeds":"synthetic"});
    let schema = validator::<CreateCompletionRequest>();
    let errors: Vec<_> = schema.iter_errors(&input).map(|e| e.to_string()).collect();
    assert!(errors.is_empty(), "{input}: {errors:?}");
    canonical::<CreateCompletionRequest>(input);
}

#[test]
fn component_graph_resolves_every_reference() {
    fn walk(value: &Value, root: &Value) {
        match value {
            Value::Object(fields) => {
                if let Some(reference) = fields.get("$ref").and_then(Value::as_str) {
                    assert!(reference.starts_with("#/components/schemas/"));
                    assert!(root.pointer(&reference[1..]).is_some(), "{reference}");
                }
                for child in fields.values() {
                    walk(child, root);
                }
            }
            Value::Array(values) => {
                for child in values {
                    walk(child, root);
                }
            }
            _ => {}
        }
    }
    let doc = document();
    walk(&doc, &doc);
    for name in doc["components"]["schemas"].as_object().unwrap().keys() {
        assert!(
            name.starts_with("dynamo_protocols.") || name.starts_with("async_openai."),
            "{name}"
        );
    }
}

#[test]
fn unannotated_dependency_types_are_explicit_import_slots() {
    let doc = document();
    let schemas = doc["components"]["schemas"].as_object().unwrap();
    for (name, schema) in schemas {
        if let Some(short) = name.strip_prefix("async_openai.") {
            assert_eq!(schema["x-dynamo-schema-import"]["crate"], "async-openai");
            assert_eq!(schema["x-dynamo-schema-import"]["type"], short);
            let kinds = schema["type"].as_array().unwrap();
            assert!(
                !kinds.contains(&json!("null")),
                "Option<T> owns nullability"
            );
            assert!(
                kinds.len() > 1,
                "must not fabricate an object-only contract"
            );
        }
    }
    assert!(schemas.contains_key("async_openai.Prompt"));
    let function = &schemas[FunctionObject::name().as_ref()];
    assert!(function["properties"].get("defer_loading").is_some());
}

#[test]
fn named_and_string_tool_choices_have_no_variant_wrapper() {
    let schema = validator::<ChatCompletionToolChoiceOption>();
    let input_schema = validator::<CreateChatCompletionInput>();
    for value in [
        json!("none"),
        json!("auto"),
        json!("required"),
        json!({"type":"function","function":{"name":"lookup"}}),
        json!({"type":"custom","custom":{"name":"run_python"}}),
    ] {
        assert!(schema.is_valid(&value), "{value}");
        let input = json!({"model":"test","messages":[],"tool_choice":&value});
        assert!(input_schema.is_valid(&input), "{input}");
        canonical::<ChatCompletionToolChoiceOption>(value);
    }
    assert!(!schema.is_valid(&json!({"Named":{"type":"function","function":{"name":"lookup"}}})));
    assert!(!schema.is_valid(&json!("invalid")));
}

#[test]
fn chat_input_schema_accepts_allowed_tools_with_supported_modes_and_function_refs() {
    let schema = validator::<CreateChatCompletionInput>();
    for mode in ["auto", "required", "none"] {
        let input = json!({
            "model":"test","messages":[],
            "tool_choice":{"type":"allowed_tools","allowed_tools":{
                "mode":mode,"tools":[{"type":"function","function":{"name":"lookup"}}]
            }}
        });
        assert_eq!(schema.is_valid(&input), mode != "none", "{input}");
        assert_eq!(
            serde_json::from_value::<CreateChatCompletionInput>(input).is_ok(),
            mode != "none"
        );
    }
    for (selection, valid) in [
        (json!({"mode":"auto","tools":[]}), true),
        (json!({"tools":[]}), false),
        (json!({"mode":"auto"}), false),
        (
            json!({"mode":"auto","tools":[{"type":"custom","custom":{"name":"run_python"}}]}),
            false,
        ),
        (json!({"mode":"auto","tools":[{"type":"other"}]}), false),
    ] {
        let input = json!({
            "model":"test","messages":[],
            "tool_choice":{"type":"allowed_tools","allowed_tools":selection}
        });
        assert_eq!(schema.is_valid(&input), valid, "{input}");
        assert_eq!(
            serde_json::from_value::<CreateChatCompletionInput>(input).is_ok(),
            valid
        );
    }
}

#[test]
fn custom_chat_tools_calls_and_streams_match_the_generated_schema() {
    canonical::<CreateChatCompletionRequest>(json!({
        "model":"test","messages":[{"role":"assistant","tool_calls":[{
            "type":"custom","id":"c1","custom":{"name":"run_python","input":"print(2 + 3)"}
        }]}], "tools":[{"type":"custom","custom":{"name":"run_python","format":{"type":"text"}}}],
        "tool_choice":{"type":"custom","custom":{"name":"run_python"}}
    }));
    canonical::<CreateChatCompletionResponse>(json!({
        "id":"chat-1","object":"chat.completion","created":1,"model":"test",
        "choices":[{"index":0,"message":{"role":"assistant","tool_calls":[{
            "id":"c1","type":"custom","custom":{"name":"run_python","input":"print(2 + 3)"}
        }]},"finish_reason":"tool_calls","logprobs":null}]
    }));
    canonical::<CreateChatCompletionStreamResponse>(json!({
        "id":"chat-1","object":"chat.completion.chunk","created":1,"model":"test",
        "choices":[{"index":0,"delta":{"tool_calls":[{
            "index":0,"id":"c1","type":"custom","custom":{"name":"run_python","input":"print("}
        }]},"finish_reason":null,"logprobs":null}]
    }));
}

#[test]
fn custom_deserializers_produce_schema_valid_canonical_messages() {
    // These accepted input forms normalize before serialization. The schema
    // describes the canonical shape, not every custom input/alias branch.
    canonical::<CreateChatCompletionRequest>(json!({
        "model":"test",
        "messages":[
            {"role":"root","content":"policy"},
            {"role":"system","tools":[{"name":"lookup"}]},
            {"role":"assistant","reasoning":"thinking","content":null,
             "tool_calls":[{"id":"call1","function":{"name":"lookup","arguments":{"q":"hi"}}}]}
        ],
        "stream_options":{"include_usage":null,"continuous_usage_stats":null}
    }));
}

#[test]
fn multimodal_request_and_completion_preserve_native_shapes() {
    canonical::<CreateChatCompletionRequest>(json!({
        "model":"test","messages":[{"role":"user","content":[
            {"type":"text","text":"describe"},
            {"type":"image_url","image_url":{"url":"https://example.com/image.png"}}
        ]}],"mm_processor_kwargs":{"size":256},"reasoning_effort":"high"
    }));
    canonical::<CreateCompletionRequest>(json!({
        "model":"test","prompt":[],"echo":true,"stream_options":{"include_usage":true}
    }));
    let schema = validator::<CreateCompletionRequest>();
    for echo in [json!(1), json!("true")] {
        let request = json!({"model":"test","prompt":"hi","echo":echo});
        assert!(!schema.is_valid(&request));
        assert!(serde_json::from_value::<CreateCompletionRequest>(request).is_err());
    }
}

#[test]
fn custom_content_schema_preserves_the_tagged_envelope() {
    let schema = validator::<CreateChatCompletionRequest>();
    for role in ["user", "tool"] {
        let mut message = json!({"role":role,"content":[{
            "type":"custom","kind":"chemistry","fields":{"items":[null,true,3]}
        }]});
        if role == "tool" {
            message["tool_call_id"] = json!("call_1");
        }
        let request = json!({"model":"test","messages":[message]});
        canonical::<CreateChatCompletionRequest>(request.clone());

        let mut unknown = request.clone();
        unknown["messages"][0]["content"][0]["unexpected"] = json!(true);
        assert!(!schema.is_valid(&unknown), "{unknown}");

        let mut missing_fields = request;
        missing_fields["messages"][0]["content"][0]
            .as_object_mut()
            .unwrap()
            .remove("fields");
        assert!(!schema.is_valid(&missing_fields), "{missing_fields}");
    }
}

#[test]
fn unary_and_stream_responses_retain_reasoning_and_usage() {
    canonical::<CreateChatCompletionResponse>(json!({
        "id":"chat-1","object":"chat.completion","created":1,"model":"test",
        "choices":[{"index":0,"message":{"role":"assistant","content":"hi",
                    "reasoning_content":"thought"},"finish_reason":"stop","logprobs":null}]
    }));
    canonical::<CreateChatCompletionStreamResponse>(json!({
        "id":"chat-1","object":"chat.completion.chunk","created":1,"model":"test",
        "choices":[{"index":0,"delta":{"content":"hi","reasoning_content":"thought"},
                    "finish_reason":null,"logprobs":null}]
    }));
}

#[test]
fn stop_schema_accepts_empty_arrays_and_preserves_variant_shapes() {
    let chat_schema = validator::<CreateChatCompletionRequest>();
    let completion_schema = validator::<CreateCompletionRequest>();
    for stop in [json!([]), json!("end"), json!(["end"]), json!([576])] {
        let chat = json!({
            "model":"test", "messages":[{"role":"user","content":"hi"}], "stop":stop
        });
        let completion = json!({"model":"test","prompt":"hi","stop":stop});
        assert!(chat_schema.is_valid(&chat), "{chat}");
        assert!(completion_schema.is_valid(&completion), "{completion}");
        canonical::<CreateChatCompletionRequest>(chat);
        canonical::<CreateCompletionRequest>(completion);
    }
    for stop in [json!(["end", 576]), json!([-1]), json!(true)] {
        let chat = json!({
            "model":"test", "messages":[{"role":"user","content":"hi"}], "stop":stop
        });
        let completion = json!({"model":"test","prompt":"hi","stop":stop});
        assert!(!chat_schema.is_valid(&chat), "{chat}");
        assert!(!completion_schema.is_valid(&completion), "{completion}");
        assert!(serde_json::from_value::<CreateChatCompletionRequest>(chat).is_err());
        assert!(serde_json::from_value::<CreateCompletionRequest>(completion).is_err());
    }
}

fn required_nullable_output<T: ToSchema + DeserializeOwned + Serialize>(
    input: Value,
    required_fields: &[(&str, &str)],
    omitted_fields: &[&str],
) {
    let parsed: T = serde_json::from_value(input).unwrap();
    let output = serde_json::to_value(parsed).unwrap();
    let schema = validator::<T>();
    assert!(schema.is_valid(&output), "{output}");
    for &(parent, field) in required_fields {
        assert_eq!(
            output.pointer(parent).unwrap().get(field),
            Some(&Value::Null)
        );
        let mut missing = output.clone();
        missing
            .pointer_mut(parent)
            .unwrap()
            .as_object_mut()
            .unwrap()
            .remove(field);
        assert!(
            !schema.is_valid(&missing),
            "missing {parent}/{field}: {missing}"
        );
        // Deserialization remains permissive; this schema describes output.
        assert!(serde_json::from_value::<T>(missing).is_ok());
    }
    for pointer in omitted_fields {
        assert!(output.pointer(pointer).is_none(), "{pointer}: {output}");
    }
}

#[test]
fn unary_response_requires_always_serialized_nullable_fields() {
    required_nullable_output::<CreateChatCompletionResponse>(
        json!({
            "id":"chat-1","object":"chat.completion","created":1,"model":"test",
            "choices":[{"index":0,"message":{"role":"assistant"}}]
        }),
        &[
            ("/choices/0/message", "content"),
            ("/choices/0/message", "refusal"),
            ("/choices/0", "finish_reason"),
            ("/choices/0", "logprobs"),
        ],
        &[
            "/choices/0/message/tool_calls",
            "/choices/0/message/reasoning_content",
            "/usage",
        ],
    );
}

#[test]
fn stream_response_requires_always_serialized_nullable_fields() {
    required_nullable_output::<CreateChatCompletionStreamResponse>(
        json!({
            "id":"chat-1","object":"chat.completion.chunk","created":1,"model":"test",
            "choices":[{"index":0,"delta":{}}]
        }),
        &[("/choices/0", "finish_reason"), ("/choices/0", "logprobs")],
        &[
            "/choices/0/delta/content",
            "/choices/0/delta/refusal",
            "/usage",
        ],
    );
}

#[test]
fn logprobs_require_nullable_content_and_refusal() {
    required_nullable_output::<ChatChoiceLogprobs>(
        json!({}),
        &[("", "content"), ("", "refusal")],
        &[],
    );
    canonical::<ChatChoiceLogprobs>(json!({"content":[],"refusal":[]}));
}

#[test]
fn token_logprobs_require_nullable_bytes_but_not_token_id() {
    required_nullable_output::<ChatCompletionTokenLogprob>(
        json!({"token":"a","logprob":-0.5,"top_logprobs":[]}),
        &[("", "bytes")],
        &["/token_id"],
    );
    for bytes in [json!(null), json!([]), json!([97])] {
        let token = json!({"token":"a","logprob":-0.5,"bytes":bytes,"top_logprobs":[
            {"token":"a","token_id":115,"logprob":-0.5,"bytes":bytes}
        ]});
        canonical::<ChatCompletionTokenLogprob>(token.clone());
        let logprobs = json!({"content":[token.clone()],"refusal":[token]});
        canonical::<CreateChatCompletionResponse>(json!({
            "id":"chat-1","object":"chat.completion","created":1,"model":"test",
            "choices":[{"index":0,"message":{"role":"assistant"},"logprobs":logprobs}]
        }));
        canonical::<CreateChatCompletionStreamResponse>(json!({
            "id":"chat-1","object":"chat.completion.chunk","created":1,"model":"test",
            "choices":[{"index":0,"delta":{},"logprobs":logprobs}]
        }));
    }
}

#[test]
fn top_logprobs_use_local_candidate_schema() {
    let doc = document();
    let schemas = &doc["components"]["schemas"];
    let token = &schemas[ChatCompletionTokenLogprob::name().as_ref()];
    assert_eq!(
        token["properties"]["top_logprobs"]["items"]["$ref"],
        "#/components/schemas/dynamo_protocols.chat.TopLogprobs"
    );
    assert!(
        schemas["dynamo_protocols.chat.TopLogprobs"]["properties"]
            .get("token_id")
            .is_some()
    );
    required_nullable_output::<ChatCompletionTokenLogprob>(
        json!({"token":"a","logprob":-0.5,"top_logprobs":[{"token":"a","logprob":-0.5}]}),
        &[("/top_logprobs/0", "bytes")],
        &["/top_logprobs/0/token_id"],
    );
}
