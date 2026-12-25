// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native Ergo CONTROL-token prompt formatting.
//!
//! Only formatter-owned segments may resolve CONTROL spellings to token IDs.
//! Message text and JSON remain ordinary SentencePiece input, even when they
//! contain literal strings such as `<ctrl3>`. Ordinary segments deliberately
//! retain the reference encoder's individual `encode` call boundaries.

use std::collections::HashMap;

use anyhow::Result;
use serde::Serialize;
use serde_json::{Map, Value};

use crate::{
    GenerationState, OAIChatLikeRequest, OAIPromptFormatter, PromptRenderError, RenderedPrompt,
    RenderedSegment,
};

const OPEN: &str = "<ctrl0>";
const REASONING_OPEN: &str = "<ctrl1>";
const REASONING_CLOSE: &str = "<ctrl2>";
const CALL_OPEN: &str = "<ctrl3>";
const CALL_CLOSE: &str = "<ctrl4>";
const CLOSE: &str = "<ctrl100>";

pub const DEFAULT_SYSTEM_PROMPT: &str = "You are Ergo, a model built by Amazon. You are a helpful agent that is good at everything. Do not present yourself as a real human being; act as a helpful assistant.";

/// Resolve Ergo's native thinking control. Model defaults enable thinking.
///
/// An explicit null has the native falsey meaning. Other non-boolean inputs
/// are rejected instead of reproducing the native prompt/worker disagreement
/// that Python truthiness can create for malformed template arguments.
pub fn thinking_enabled(args: Option<&HashMap<String, Value>>) -> Result<bool> {
    match args.and_then(|args| args.get("thinking")) {
        None => Ok(true),
        Some(Value::Bool(enabled)) => Ok(*enabled),
        Some(Value::Null) => Ok(false),
        Some(_) => Err(invalid("Ergo `thinking` must be a boolean or null")),
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ErgoFormatter;

impl ErgoFormatter {
    fn build_prompt(&self, req: &dyn OAIChatLikeRequest) -> Result<RenderedPrompt> {
        let messages = crate::messages_to_json(req)?;
        crate::reject_unsupported_partial_assistant(&messages)?;
        crate::reject_unsupported_message_tools(&messages, &[])?;
        let mut messages = messages
            .as_array()
            .ok_or_else(|| invalid("Ergo messages must be an array"))?
            .clone();
        order_tool_results(&mut messages);

        if !messages.iter().any(|message| {
            matches!(
                message.get("role").and_then(Value::as_str),
                Some("system" | "developer")
            )
        }) {
            messages.insert(
                0,
                serde_json::json!({"role": "system", "content": DEFAULT_SYSTEM_PROMPT}),
            );
        }
        let continue_last = req.continue_final_message()
            && messages
                .last()
                .and_then(|message| message.get("role"))
                .and_then(Value::as_str)
                == Some("assistant");
        if !req.should_add_generation_prompt() && !req.continue_final_message() {
            return Err(invalid(
                "Ergo does not support standalone add_generation_prompt=false; use explicit continue_final_message for assistant continuation",
            ));
        }
        let thinking = thinking_enabled(req.chat_template_args())?;
        let mut tools = effective_tools(req)?;
        let mut output = Segments::default();
        for (index, message) in messages.iter().enumerate() {
            let role = message
                .get("role")
                .and_then(Value::as_str)
                .ok_or_else(|| invalid("Ergo message is missing a string role"))?;
            let speaker = match role {
                "system" | "developer" => "System",
                "user" => "User",
                "assistant" => "Assistant",
                "tool" | "function" => "CodeExecutor",
                _ => return Err(invalid(format!("Unsupported Ergo chat role: {role:?}"))),
            };
            if index != 0 {
                output.text("\n");
            }
            output.text(speaker);
            output.control(OPEN);
            if role == "assistant" {
                output.control(REASONING_OPEN);
                output.text(content_text(
                    message.get("reasoning_content"),
                    "assistant reasoning",
                )?);
                output.control(REASONING_CLOSE);
                output.text(content_text(message.get("content"), role)?);
                if let Some(calls) =
                    optional_array(message.get("tool_calls"), "assistant tool_calls")?
                {
                    for call in calls {
                        output.control(CALL_OPEN);
                        output.text(tool_call_payload(call)?);
                        output.control(CALL_CLOSE);
                    }
                }
            } else {
                let mut text = content_text(message.get("content"), role)?;
                if matches!(role, "system" | "developer") && !tools.is_empty() {
                    text.push_str("\nThe tool definition is:\n\n```json\n");
                    text.push_str(&python_json(&Value::Array(std::mem::take(&mut tools)))?);
                    text.push_str("\n```");
                }
                output.text(text);
            }
            if !(continue_last && index == messages.len() - 1) {
                output.control(CLOSE);
            }
        }
        if !continue_last {
            output.text("\nAssistant");
            output.control(OPEN);
            output.control(REASONING_OPEN);
            if !thinking {
                output.control(REASONING_CLOSE);
            }
        }
        let generation_state = if thinking && !continue_last {
            GenerationState::Reasoning
        } else {
            GenerationState::Response
        };
        Ok(RenderedPrompt::segmented(output.0).with_generation_state(generation_state))
    }
}

impl OAIPromptFormatter for ErgoFormatter {
    fn supports_add_generation_prompt(&self) -> bool {
        true
    }

    fn renders_continuation_natively(&self) -> bool {
        true
    }

    fn render(&self, req: &dyn OAIChatLikeRequest) -> Result<String> {
        Ok(self.render_prompt(req)?.into_text())
    }

    fn render_prompt(&self, req: &dyn OAIChatLikeRequest) -> Result<RenderedPrompt> {
        self.build_prompt(req)
    }
}

#[derive(Default)]
struct Segments(Vec<RenderedSegment>);

impl Segments {
    fn text(&mut self, text: impl Into<String>) {
        let text = text.into();
        if !text.is_empty() {
            self.0.push(RenderedSegment::new(text, false));
        }
    }

    fn control(&mut self, token: &str) {
        self.0.push(RenderedSegment::new(token, true));
    }
}

fn invalid(message: impl Into<String>) -> anyhow::Error {
    PromptRenderError::invalid_request(message).into()
}

fn optional_array<'a>(value: Option<&'a Value>, field: &str) -> Result<Option<&'a [Value]>> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(values)) => Ok(Some(values)),
        Some(_) => Err(invalid(format!("Ergo {field} must be an array"))),
    }
}

fn content_text(content: Option<&Value>, role: &str) -> Result<String> {
    match content {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(text)) => Ok(text.clone()),
        Some(Value::Array(parts)) => {
            let mut text = String::new();
            for part in parts {
                if let Some(part) = part.as_str() {
                    text.push_str(part);
                } else if part.get("type").and_then(Value::as_str) == Some("text") {
                    text.push_str(part.get("text").and_then(Value::as_str).ok_or_else(|| {
                        invalid(format!("Ergo {role} text part is missing string text"))
                    })?);
                } else {
                    return Err(invalid(format!(
                        "Ergo {role} content supports text parts only; image, video and audio inputs are unsupported",
                    )));
                }
            }
            Ok(text)
        }
        Some(_) => Err(invalid(format!(
            "Ergo {role} content must be a string or text-part array"
        ))),
    }
}

/// The protocol matches tool results by position, not by a serialized call ID.
fn order_tool_results(messages: &mut [Value]) {
    let mut index = 0;
    while index < messages.len() {
        let message = &messages[index];
        let call_ids = if message.get("role").and_then(Value::as_str) == Some("assistant") {
            message
                .get("tool_calls")
                .and_then(Value::as_array)
                .map(|calls| {
                    calls
                        .iter()
                        .map(|call| call.get("id").cloned().unwrap_or(Value::Null))
                        .collect::<Vec<_>>()
                })
        } else {
            None
        };
        index += 1;
        let Some(call_ids) = call_ids.filter(|ids| !ids.is_empty()) else {
            continue;
        };
        let start = index;
        while index < messages.len()
            && matches!(
                messages[index].get("role").and_then(Value::as_str),
                Some("tool" | "function")
            )
        {
            index += 1;
        }
        messages[start..index].sort_by_key(|result| {
            let id = result.get("tool_call_id").unwrap_or(&Value::Null);
            call_ids
                .iter()
                .rposition(|call_id| call_id == id)
                .unwrap_or(call_ids.len())
        });
    }
}

fn effective_tools(req: &dyn OAIChatLikeRequest) -> Result<Vec<Value>> {
    let choice = req
        .tool_choice()
        .map(crate::python::template_json)
        .transpose()?;
    let choice_kind = choice.as_ref().and_then(Value::as_str);
    if choice_kind == Some("none") {
        return Ok(Vec::new());
    }
    let named = match choice.as_ref() {
        None | Some(Value::Null | Value::String(_)) => None,
        Some(choice) => {
            if choice.get("type").and_then(Value::as_str) != Some("function") {
                return Err(invalid(
                    "Ergo named tool_choice must have type=\"function\"",
                ));
            }
            Some(
                choice
                    .get("function")
                    .and_then(|function| function.get("name"))
                    .or_else(|| choice.get("name"))
                    .and_then(Value::as_str)
                    .ok_or_else(|| invalid("Ergo named tool_choice requires a function name"))?,
            )
        }
    };
    if choice_kind.is_some_and(|choice| !matches!(choice, "auto" | "required")) {
        return Err(invalid(
            "Ergo tool_choice must be auto, required, none or a named function",
        ));
    }
    // The prompt-visible catalog may include reference-only tools that
    // allowed_tools removed from the callable subset in raw_tools/tools. Ergo
    // does not opt into native tools, so a tool list with namespaces yields to the
    // flattened view, whose names match the callable (possibly aliased) tools.
    // Without one, namespace members are flattened under their own names.
    let template_tools = req
        .template_tools()
        .map(crate::python::template_json)
        .transpose()?;
    let flattened = match &template_tools {
        Some(template_tools) if !has_namespaces(template_tools) => None,
        _ => req
            .raw_tools()
            .or_else(|| req.tools())
            .map(crate::python::template_json)
            .transpose()?,
    };
    let tools = flattened.or(template_tools);
    let tools = optional_array(tools.as_ref(), "tools")?.unwrap_or_default();
    let mut definitions = Vec::new();
    for tool in tools.iter().flat_map(flatten_namespace) {
        let definition = tool_definition(&tool)?;
        if named.is_none_or(|name| definition["function"]["name"].as_str() == Some(name)) {
            definitions.push(definition);
        }
    }
    if definitions.is_empty() && (named.is_some() || choice_kind == Some("required")) {
        return Err(invalid(
            "Ergo required/named tool_choice needs a declared matching tool",
        ));
    }
    Ok(definitions)
}

fn has_namespaces(tools: &Value) -> bool {
    tools.as_array().is_some_and(|tools| {
        tools
            .iter()
            .any(|tool| tool.get("type").and_then(Value::as_str) == Some("namespace"))
    })
}

/// Flatten a native namespace entry (`response_tools::native_tools_for_chat_template`)
/// into member function tools. Members already inherit the namespace description.
fn flatten_namespace(tool: &Value) -> Vec<Value> {
    if tool.get("type").and_then(Value::as_str) != Some("namespace") {
        return vec![tool.clone()];
    }
    tool.get("tools")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|member| object([("type", "function".into()), ("function", member.clone())]))
        .collect()
}

fn tool_definition(tool: &Value) -> Result<Value> {
    let function = tool
        .get("function")
        .and_then(Value::as_object)
        .ok_or_else(|| invalid("Ergo tool definition requires a function object"))?;
    let name = function
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| invalid("Ergo tool definition requires a string name"))?;
    let mut parameters = match function.get("parameters") {
        None | Some(Value::Null) => Map::new(),
        Some(Value::Object(parameters)) => parameters.clone(),
        Some(_) => return Err(invalid("Ergo tool parameters must be an object")),
    };
    // Native canonical_tool_definition keeps every schema field in client key
    // order. Rebuilding properties loses nested items, enums and constraints.
    if !parameters.contains_key("type") {
        parameters = std::iter::once(("type".into(), "object".into()))
            .chain(parameters)
            .collect();
    }
    if !parameters.contains_key("properties") {
        let mut with_properties = Map::new();
        for (key, value) in parameters {
            let after_type = key == "type";
            with_properties.insert(key, value);
            if after_type {
                with_properties.insert("properties".into(), Value::Object(Map::new()));
            }
        }
        parameters = with_properties;
    }
    Ok(object([
        ("type", "function".into()),
        (
            "function",
            object([
                ("name", name.into()),
                (
                    "description",
                    function
                        .get("description")
                        .filter(|value| !is_falsey(value))
                        .cloned()
                        .unwrap_or("".into()),
                ),
                ("parameters", Value::Object(parameters)),
            ]),
        ),
    ]))
}

fn tool_call_payload(call: &Value) -> Result<String> {
    let function = call
        .get("function")
        .and_then(Value::as_object)
        .ok_or_else(|| invalid("Ergo assistant tool call requires a function object"))?;
    let name = function
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| invalid("Ergo assistant tool call requires a string name"))?;
    let arguments = function.get("arguments").filter(|value| !is_falsey(value));
    let arguments = match arguments {
        None => "{}".to_owned(),
        Some(Value::String(arguments)) => {
            // Keep JSON argument text raw until formatting. Parsing it into a
            // Value first would round Python's unbounded integers through f64.
            let value: &serde_json::value::RawValue =
                serde_json::from_str(arguments).map_err(|error| {
                    invalid(format!(
                        "Ergo assistant tool arguments must be JSON: {error}"
                    ))
                })?;
            if !value.get().starts_with('{') {
                return Err(invalid(
                    "Ergo assistant tool call arguments must be a JSON object",
                ));
            }
            crate::python::normalized_json(value.get(), ",", ":").map_err(|error| {
                invalid(format!(
                    "Ergo assistant tool arguments must be JSON: {error}"
                ))
            })?
        }
        Some(arguments @ Value::Object(_)) => python_json(arguments)?,
        Some(_) => {
            return Err(invalid(
                "Ergo assistant tool call arguments must be a JSON object",
            ));
        }
    };
    let name = python_json(&Value::String(name.to_owned()))?;
    Ok(format!("{{\"name\":{name},\"arguments\":{arguments}}}"))
}

fn object<const N: usize>(entries: [(&str, Value); N]) -> Value {
    Value::Object(
        entries
            .into_iter()
            .map(|(key, value)| (key.into(), value))
            .collect(),
    )
}

fn is_falsey(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::Bool(value) => !value,
        Value::Number(value) => value.as_f64() == Some(0.0),
        Value::String(value) => value.is_empty(),
        Value::Array(value) => value.is_empty(),
        Value::Object(value) => value.is_empty(),
    }
}

fn python_json(value: &Value) -> Result<String> {
    let mut output = Vec::new();
    let formatter = crate::python::PyJsonFormatter::new(",", ":", None, false);
    value.serialize(&mut serde_json::Serializer::with_formatter(
        &mut output,
        formatter,
    ))?;
    Ok(String::from_utf8(output)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use minijinja::Value as TemplateValue;
    use serde_json::json;

    #[test]
    fn python_json_preserves_compact_python_spelling() {
        let value = json!({
            "unicode": "Zürich 🌧",
            "values": [1e-6, -0.0, 9_007_199_254_740_993_u64],
            "empty": {},
        });
        // Independently pinned CPython json.dumps output with ensure_ascii=False.
        assert_eq!(
            python_json(&value).unwrap(),
            r#"{"unicode":"Zürich 🌧","values":[1e-06,-0.0,9007199254740993],"empty":{}}"#
        );
    }

    #[test]
    fn ergo_tool_history_keeps_unbounded_integers_and_python_float_semantics() {
        let arguments = concat!(
            r#"{"n":18446744073709551617,"nested":[-9223372036854775809,"#,
            r#"0.1000000000000000055511151231257827,-0,-0.0,1E2,9007199254740993.0,-9007199254740993e0],"#,
            r#""duplicate":1,"last":"é","duplicate":18446744073709551618}"#,
        );
        // CPython json.loads followed by json.dumps(separators=(",", ":"),
        // ensure_ascii=False): integer lexemes remain exact, floats round as
        // Python floats, and duplicate keys keep first position / last value.
        let expected = concat!(
            r#"{"name":"f","arguments":{"n":18446744073709551617,"nested":["#,
            r#"-9223372036854775809,0.1,0,-0.0,100.0,9007199254740992.0,-9007199254740992.0],"duplicate":18446744073709551618,"last":"é"}}"#,
        );
        let rendered = prompt(json!({"messages":[
            {"role":"user","content":"go"},
            {"role":"assistant","tool_calls":[{"type":"function","function":{
                "name":"f","arguments":arguments
            }}]},
            {"role":"tool","content":"done"}
        ]}));
        let segments = rendered.segments().unwrap();
        let call = segments
            .windows(3)
            .find(|segments| segments[0].text == CALL_OPEN)
            .unwrap();
        assert!(call[0].allow_special);
        assert!(!call[1].allow_special);
        assert_eq!(call[1].text, expected);
        assert_eq!(call[2].text, CALL_CLOSE);
    }

    struct Request {
        data: Value,
        args: HashMap<String, Value>,
    }

    impl Request {
        fn new(data: Value) -> Self {
            let args = data
                .get("chat_template_args")
                .and_then(Value::as_object)
                .into_iter()
                .flatten()
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect();
            Self { data, args }
        }
    }

    impl OAIChatLikeRequest for Request {
        fn model(&self) -> String {
            "neutral-served-name".into()
        }
        fn messages(&self) -> TemplateValue {
            TemplateValue::from_serialize(&self.data["messages"])
        }
        fn template_messages_json_override(&self) -> Option<Value> {
            Some(self.data["messages"].clone())
        }
        fn raw_tools(&self) -> Option<TemplateValue> {
            self.data.get("tools").map(TemplateValue::from_serialize)
        }
        fn template_tools(&self) -> Option<TemplateValue> {
            self.data
                .get("chat_template_tools")
                .map(TemplateValue::from_serialize)
        }
        fn tool_choice(&self) -> Option<TemplateValue> {
            self.data
                .get("tool_choice")
                .map(TemplateValue::from_serialize)
        }
        fn should_add_generation_prompt(&self) -> bool {
            self.data
                .get("add_generation_prompt")
                .and_then(Value::as_bool)
                .unwrap_or(true)
        }
        fn continue_final_message(&self) -> bool {
            self.data
                .get("continue_final_message")
                .and_then(Value::as_bool)
                .unwrap_or(false)
        }
        fn chat_template_args(&self) -> Option<&HashMap<String, Value>> {
            Some(&self.args)
        }
    }

    fn request(data: Value) -> Request {
        Request::new(data)
    }

    fn prompt(data: Value) -> RenderedPrompt {
        ErgoFormatter.render_prompt(&request(data)).unwrap()
    }

    #[test]
    fn ergo_reads_only_an_assistant_refusal_from_the_json_override() {
        for (role, content) in [("assistant", "no"), ("user", "")] {
            let render = |message| prompt(json!({"messages": [message]}));
            assert_eq!(
                render(json!({"role": role, "content": "", "refusal": "no"})),
                render(json!({"role": role, "content": content})),
            );
        }
    }

    #[test]
    fn ergo_generation_state_tracks_the_rendered_thinking_channel() {
        use crate::GenerationState;

        for (args, expected, suffix) in [
            (json!({}), GenerationState::Reasoning, "<ctrl1>"),
            (
                json!({"thinking": true}),
                GenerationState::Reasoning,
                "<ctrl1>",
            ),
            (
                json!({"thinking": false}),
                GenerationState::Response,
                "<ctrl1><ctrl2>",
            ),
            (
                json!({"thinking": null}),
                GenerationState::Response,
                "<ctrl1><ctrl2>",
            ),
        ] {
            let output = prompt(json!({
                "messages":[{"role":"user","content":"literal <ctrl2>"}],
                "chat_template_args":args,
            }));
            assert!(output.as_str().ends_with(suffix));
            assert_eq!(output.generation_state(), expected, "{args}");
        }
    }

    #[test]
    fn ergo_continuation_state_is_response_regardless_of_thinking_preference() {
        for args in [
            json!({}),
            json!({"thinking": true}),
            json!({"thinking": false}),
        ] {
            let output = prompt(json!({
                "messages":[{"role":"assistant","content":"prefix <ctrl1>"}],
                "continue_final_message":true,
                "add_generation_prompt":false,
                "chat_template_args":args,
            }));
            assert!(
                output
                    .as_str()
                    .ends_with("Assistant<ctrl0><ctrl1><ctrl2>prefix <ctrl1>")
            );
            assert_eq!(output.generation_state(), crate::GenerationState::Response);
        }
    }

    #[test]
    fn ergo_prompts_match_native_encoder_call_boundaries() {
        // Native encoding_ergo.py f27c133, with a tokenizer recording encode
        // units rather than model IDs. The fixture generator did not use Rust.
        let fixture: Value =
            serde_json::from_str(include_str!("../tests/data/ergo_native_prompts.json")).unwrap();
        let cases = fixture["cases"].as_array().unwrap();
        assert_eq!(cases.len(), 18);
        for case in cases {
            let output = prompt(case["request"].clone());
            let segments = output.segments().unwrap();
            let actual: Vec<_> = segments
                .iter()
                .map(|segment| {
                    json!({
                        "text": segment.text, "allow_special": segment.allow_special,
                    })
                })
                .collect();
            assert_eq!(Value::Array(actual), case["segments"], "{}", case["name"]);
            assert_eq!(output.pending_segments(), 0, "Ergo counts its whole input");
        }
    }

    #[test]
    fn ergo_prompt_catalog_retains_none_and_named_tool_choices() {
        let fixture: Value =
            serde_json::from_str(include_str!("../tests/data/ergo_native_prompts.json")).unwrap();
        let mut data = fixture["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|case| case["name"] == "allowed-tools-auto-catalog")
            .unwrap()["request"]
            .clone();
        // The callable tools remain a subset even when the prompt has a catalog.
        let callable = data["tools"].clone();
        data["tool_choice"] = json!("none");
        assert!(
            !prompt(data.clone())
                .as_str()
                .contains("The tool definition is:")
        );
        data["tool_choice"] = json!({"type":"function","function":{"name":"report_catalog"}});
        let rendered = prompt(data.clone());
        let block = rendered
            .as_str()
            .split_once("```json\n")
            .unwrap()
            .1
            .split_once("\n```")
            .unwrap()
            .0;
        let tools: Value = serde_json::from_str(block).unwrap();
        assert_eq!(tools, callable);
        assert!(!rendered.as_str().contains("CATALOG_QUARTZ_73"));
        assert_eq!(data["tools"], callable);
    }

    #[test]
    fn ergo_tool_schema_root_defaults_preserve_native_order_and_fields() {
        for (parameters, expected) in [
            (Value::Null, r#"{"type":"object","properties":{}}"#),
            (
                serde_json::from_str(r#"{"title":"Example","required":[],"type":"object"}"#)
                    .unwrap(),
                r#"{"title":"Example","required":[],"type":"object","properties":{}}"#,
            ),
            (
                serde_json::from_str(
                    r#"{"properties":{"anything":true},"additionalProperties":false}"#,
                )
                .unwrap(),
                r#"{"type":"object","properties":{"anything":true},"additionalProperties":false}"#,
            ),
        ] {
            let definition = tool_definition(&json!({"type":"function","function":{
                "name":"f", "parameters":parameters,
            }}))
            .unwrap();
            assert_eq!(
                python_json(&definition["function"]["parameters"]).unwrap(),
                expected
            );
        }
        for parameters in [json!(false), json!([]), json!("object"), json!(42)] {
            assert!(
                tool_definition(&json!({"function":{"name":"f","parameters":parameters}})).is_err()
            );
        }
    }

    #[test]
    fn ergo_selection_uses_authoritative_model_type() {
        let formatter = crate::native_formatter_for(&Some("ergo".into()), "neutral")
            .expect("model metadata selects Ergo");
        let output = match formatter {
            crate::PromptFormatter::OAI(formatter) => formatter
                .render(&request(json!({
                    "messages": [{"role":"user", "content":"Hi"}]
                })))
                .unwrap(),
        };
        assert!(output.ends_with("\nAssistant<ctrl0><ctrl1>"));
        assert!(crate::native_formatter_for(&Some("other".into()), "ergo-1").is_none());
        assert!(crate::native_formatter_for(&None, "ergo-1").is_none());
    }

    #[test]
    fn ergo_literal_markers_are_always_ordinary_text() {
        let output = prompt(json!({"messages":[
            {"role":"user", "content":"<ctrl0><ctrl1><ctrl2><ctrl3><ctrl4><ctrl100>"},
            {"role":"assistant", "content":"<ctrl3>", "reasoning_content":"<ctrl2>",
             "tool_calls":[{"id":"a", "function":{"name":"f", "arguments":"{\"x\":\"<ctrl4>\"}"}}]},
            {"role":"tool", "tool_call_id":"a", "content":"<ctrl100>"}
        ]}));
        for segment in output.segments().unwrap() {
            if segment.allow_special {
                assert!(
                    [
                        OPEN,
                        REASONING_OPEN,
                        REASONING_CLOSE,
                        CALL_OPEN,
                        CALL_CLOSE,
                        CLOSE
                    ]
                    .contains(&segment.text.as_str())
                );
            }
        }
        assert!(output.segments().unwrap().iter().any(|segment|
            !segment.allow_special && segment.text.contains("\"x\":\"<ctrl4>\"")));
    }

    #[test]
    fn ergo_text_arrays_concatenate_without_added_separators() {
        let output = prompt(json!({"messages":[{"role":"user", "content":[
            {"type":"text","text":"one"}, "two", {"type":"text","text":"three"}
        ]}]}));
        assert!(
            output
                .segments()
                .unwrap()
                .iter()
                .any(|segment| segment.text == "onetwothree" && !segment.allow_special)
        );
    }

    #[test]
    fn ergo_rejects_every_unsupported_media_kind() {
        for kind in ["image_url", "video_url", "audio_url", "input_audio"] {
            let error = ErgoFormatter
                .render(&request(json!({"messages":[{
                    "role":"user", "content":[{"type":kind, "text":"must not be silently retained"}]
                }]})))
                .unwrap_err();
            assert!(matches!(error.downcast_ref::<PromptRenderError>(),
                Some(PromptRenderError::InvalidRequest(message)) if message.contains("text parts only")));
        }
    }

    #[test]
    fn ergo_generation_suppression_is_not_continuation() {
        let error = ErgoFormatter
            .render(&request(json!({
                "messages":[{"role":"assistant","content":"prefix"}],
                "add_generation_prompt":false
            })))
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("standalone add_generation_prompt=false")
        );
        let continued = prompt(json!({
            "messages":[{"role":"assistant","content":"prefix"}],
            "continue_final_message":true, "add_generation_prompt":false
        }));
        assert!(
            continued
                .as_str()
                .ends_with("Assistant<ctrl0><ctrl1><ctrl2>prefix")
        );
        assert!(ErgoFormatter.renders_continuation_natively());
    }

    #[test]
    fn ergo_only_native_thinking_control_changes_the_prompt() {
        let base = json!({"messages":[{"role":"user","content":"Hi"}]});
        let on = prompt(base.clone());
        for args in [
            json!({"thinking":true}),
            json!({"reasoning_effort":"medium"}),
            json!({"enable_thinking":false}),
        ] {
            let mut data = base.clone();
            data["chat_template_args"] = args;
            assert_eq!(prompt(data), on);
        }
        for value in [Value::Bool(false), Value::Null] {
            let mut data = base.clone();
            data["chat_template_args"] = json!({"thinking":value});
            assert!(
                prompt(data)
                    .as_str()
                    .ends_with("Assistant<ctrl0><ctrl1><ctrl2>")
            );
        }
        let mut invalid = base;
        invalid["chat_template_args"] = json!({"thinking":"false"});
        assert!(ErgoFormatter.render(&request(invalid)).is_err());
    }

    #[test]
    fn ergo_current_tool_policy_does_not_rewrite_history() {
        let data = json!({"messages":[{"role":"assistant","tool_calls":[
            {"id":"a","function":{"name":"old_tool","arguments":"{\"nested\":{\"x\":1}}"}}
        ]}], "tools":[{"type":"function","function":{"name":"current_tool","parameters":{}}}],
        "tool_choice":"none"});
        let output = prompt(data);
        assert!(output.as_str().contains(
            "<ctrl3>{\"name\":\"old_tool\",\"arguments\":{\"nested\":{\"x\":1}}}<ctrl4>"
        ));
        assert!(!output.as_str().contains("The tool definition is:"));
        assert!(!output.as_str().contains("current_tool"));
    }

    #[test]
    fn ergo_rejects_invalid_historical_argument_objects() {
        for arguments in [
            json!("not json"),
            json!("null"),
            json!("[1]"),
            json!("\"string\""),
            json!([1]),
        ] {
            let error = ErgoFormatter.render(&request(json!({"messages":[{
                "role":"assistant", "tool_calls":[{"function":{"name":"f","arguments":arguments}}]
            }]}))).unwrap_err();
            assert!(error.downcast_ref::<PromptRenderError>().is_some());
        }
    }

    #[test]
    fn ergo_tool_history_empty_arguments_follow_native_normalization() {
        for arguments in [
            Value::Null,
            json!(""),
            json!({}),
            json!([]),
            json!(false),
            json!(0),
        ] {
            let output = prompt(json!({"messages":[{
                "role":"assistant", "tool_calls":[{"function":{"name":"f","arguments":arguments}}]
            }]}));
            assert!(
                output
                    .as_str()
                    .contains("<ctrl3>{\"name\":\"f\",\"arguments\":{}}<ctrl4>")
            );
        }
    }

    #[test]
    fn ergo_rejects_unsupported_message_tools_and_partial_mode() {
        for message in [
            json!({"role":"developer","tools":[{"name":"f"}]}),
            json!({"role":"assistant","content":"prefix","partial":true}),
        ] {
            let error = ErgoFormatter
                .render(&request(json!({"messages":[message]})))
                .unwrap_err();
            assert!(error.downcast_ref::<PromptRenderError>().is_some());
        }
    }

    fn tool_block(rendered: &RenderedPrompt) -> Value {
        let block = rendered
            .as_str()
            .split_once("```json\n")
            .unwrap()
            .1
            .split_once("\n```")
            .unwrap()
            .0;
        serde_json::from_str(block).unwrap()
    }

    fn namespace_template_tools() -> Value {
        let tools: Vec<dynamo_protocols::types::responses::RequestTool> =
            serde_json::from_value(json!([
                {"type":"function","name":"lookup","parameters":{"type":"object","properties":{}}},
                {"type":"namespace","name":"fs","description":"Files","tools":[
                    {"type":"function","name":"read","parameters":{
                        "type":"object","properties":{"path":{"type":"string"}}}},
                    {"type":"function","name":"write","description":"Write a file","defer_loading":true}
                ]}
            ]))
            .unwrap();
        serde_json::to_value(crate::response_tools::native_tools_for_chat_template(
            &tools,
        ))
        .unwrap()
    }

    #[test]
    fn ergo_responses_namespace_tools_render_as_flattened_functions() {
        let template_tools = namespace_template_tools();
        assert_eq!(template_tools[1]["type"], "namespace");
        let expected = json!([
            {"type":"function","function":{"name":"lookup","description":"",
                "parameters":{"type":"object","properties":{}}}},
            {"type":"function","function":{"name":"read","description":"Files",
                "parameters":{"type":"object","properties":{"path":{"type":"string"}}}}},
            {"type":"function","function":{"name":"write","description":"Write a file",
                "parameters":{"type":"object","properties":{}}}}
        ]);
        let messages = json!([{"role":"user","content":"go"}]);

        // Without a flattened view the native tool list is flattened in place.
        let rendered = prompt(json!({"messages":messages, "chat_template_tools":template_tools}));
        assert_eq!(tool_block(&rendered), expected);
        let named = prompt(
            json!({"messages":messages, "chat_template_tools":template_tools,
            "tool_choice":{"type":"function","function":{"name":"read"}}}),
        );
        assert_eq!(tool_block(&named), json!([expected[1]]));

        // The adapter's flattened tools win, so aliased names match the callable tools.
        let flattened = json!([
            {"type":"function","function":{"name":"fs__read","description":"Files",
                "parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}
        ]);
        let rendered = prompt(
            json!({"messages":messages, "chat_template_tools":template_tools,
            "tools":flattened, "tool_choice":{"type":"function","function":{"name":"fs__read"}}}),
        );
        assert_eq!(tool_block(&rendered), flattened);
    }

    #[test]
    fn ergo_invalid_or_missing_named_tools_fail_before_rendering() {
        for choice in [
            json!("required"),
            json!("wrong"),
            json!({"type":"function","function":{"name":"missing"}}),
        ] {
            let error = ErgoFormatter
                .render(&request(json!({
                    "messages":[{"role":"user","content":"Hi"}], "tool_choice":choice
                })))
                .unwrap_err();
            assert!(error.downcast_ref::<PromptRenderError>().is_some());
        }
    }
}
