// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native prompt encoding for INTELLECT-4.
//!
//! INTELLECT-4 has no Jinja chat template. A conversation alternates environment blocks
//! and agent turns, and every tag is one special token (line breaks are for reading only):
//!
//! ```text
//! <｜begin▁of▁sentence｜><｜environment｜>
//!   <｜system｜><｜metadata｜>{"depth": 128}</｜metadata｜>
//!     <｜tool｜><｜name｜>bash</｜name｜><｜content｜>{"parameters": ...}</｜content｜></｜tool｜>
//!   </｜system｜>
//!   <｜user｜><｜content｜>Fix the bug.</｜content｜></｜user｜>
//! </｜environment｜>
//! reasoning<｜user｜><｜content｜>On it.</｜content｜></｜user｜>
//!   <｜tool｜><｜name｜>bash</｜name｜><｜content｜>
//!     <｜arg｜><｜name｜>command</｜name｜><｜content｜>ls</｜content｜></｜arg｜>
//!   </｜content｜></｜tool｜>
//! <｜return｜>
//! ```
//!
//! The reference is vLLM's port of the training renderer: `render_intellect4_messages`
//! in `vllm/renderers/intellect4_encoding.py`, and the request handling in
//! `vllm/renderers/intellect4.py`, at vLLM `50e9608d`. It appends each tag by id and
//! encodes the text of each field on its own, with special-token splitting. Here every
//! tag is a control segment and all other text is ordinary. A tag separates any two
//! fields, so the segments give the reference's token ids, and a tag spelled in request
//! text stays text.
//!
//! There is no generation prompt. Closing the environment block hands the turn to the
//! model, which starts in untagged reasoning.
//!
//! vLLM selects this renderer by name (`--tokenizer-mode intellect4`), and INTELLECT-4
//! checkpoints share another family's `model_type`. No model-type or display-name
//! selector returns this formatter: callers construct [`Intellect4Formatter`].

use std::borrow::Cow;
use std::collections::HashMap;

use anyhow::{Context, Result};
use serde_json::{Map, Value};

use crate::python::{json_dumps, python_float_repr};
use crate::{
    GenerationState, OAIChatLikeRequest, OAIPromptFormatter, PromptBuilder, PromptRenderError,
    RenderedPrompt,
};

const BOS: &str = "<｜begin▁of▁sentence｜>";
const RETURN: &str = "<｜return｜>";

/// An element of the format, as its open and close tags.
#[derive(Clone, Copy)]
struct Element(&'static str, &'static str);

const ENVIRONMENT: Element = Element("<｜environment｜>", "</｜environment｜>");
const SYSTEM: Element = Element("<｜system｜>", "</｜system｜>");
const USER: Element = Element("<｜user｜>", "</｜user｜>");
const TOOL: Element = Element("<｜tool｜>", "</｜tool｜>");
const NAME: Element = Element("<｜name｜>", "</｜name｜>");
const CONTENT: Element = Element("<｜content｜>", "</｜content｜>");
const METADATA: Element = Element("<｜metadata｜>", "</｜metadata｜>");
const ARG: Element = Element("<｜arg｜>", "</｜arg｜>");

/// The depth budget of each alias, as JSON. `max` is the default.
const DEPTH_ALIASES: [(&str, &str); 3] = [("low", "16"), ("high", "32"), ("max", "128")];
const DEFAULT_DEPTH: &str = "128";
/// `chat_template_kwargs.depth` that renders no depth budget.
const NO_DEPTH: &str = "none";

fn invalid(message: impl Into<String>) -> anyhow::Error {
    PromptRenderError::invalid_request(message).into()
}

/// Python truthiness of a JSON value.
fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(value) => *value,
        Value::Number(value) => value.as_f64().is_some_and(|value| value != 0.0),
        Value::String(value) => !value.is_empty(),
        Value::Array(value) => !value.is_empty(),
        Value::Object(value) => !value.is_empty(),
    }
}

fn depth_alias(name: &str) -> Option<&'static str> {
    DEPTH_ALIASES
        .iter()
        .find(|(alias, _)| *alias == name)
        .map(|(_, depth)| *depth)
}

/// `resolve_depth`: the JSON spelling of the budget for an alias or a positive number.
/// A whole float is written as an int, as the training renderer writes it.
fn resolve_depth(depth: &Value) -> Result<String> {
    let resolved = match depth {
        Value::String(name) => depth_alias(name).map(str::to_owned),
        Value::Number(number) => {
            if let Some(number) = number.as_u64() {
                (number > 0).then(|| number.to_string())
            } else if number.as_i64().is_some() {
                None
            } else {
                let text = number.to_string();
                if !text.contains(['.', 'e', 'E', '-']) {
                    // An integer past u64, kept whole by serde_json's arbitrary precision.
                    Some(text)
                } else {
                    number
                        .as_f64()
                        .filter(|value| value.is_finite() && *value > 0.0)
                        .map(|value| {
                            if value.fract() == 0.0 {
                                format!("{value:.0}")
                            } else {
                                python_float_repr(value)
                            }
                        })
                }
            }
        }
        _ => None,
    };
    resolved.ok_or_else(|| {
        invalid(format!(
            "Invalid depth {depth}: use one of [\"high\", \"low\", \"max\"] or a positive number."
        ))
    })
}

/// `resolve_request_depth`: `chat_template_kwargs.depth`, else the reasoning effort, else
/// `max`. `None` renders no budget.
fn request_depth(req: &dyn OAIChatLikeRequest) -> Result<Option<String>> {
    let args = req.chat_template_args();
    // vLLM drops unset request kwargs, `null` and `"auto"`, before rendering.
    let arg = |key: &str| {
        args.and_then(|args| args.get(key))
            .filter(|value| !value.is_null() && value.as_str() != Some("auto"))
    };
    if let Some(depth) = arg("depth") {
        if depth.as_str() == Some(NO_DEPTH) {
            return Ok(None);
        }
        return resolve_depth(depth).map(Some);
    }
    // An explicit top-level effort wins over the nested one.
    let top_level = req
        .reasoning_effort()
        .map(crate::python::template_json)
        .transpose()
        .context("Failed to convert reasoning_effort to JSON")?
        .filter(|value| !value.is_null());
    let Some(effort) = top_level.as_ref().or_else(|| arg("reasoning_effort")) else {
        return Ok(Some(DEFAULT_DEPTH.to_owned()));
    };
    match effort.as_str().and_then(depth_alias) {
        Some(depth) => Ok(Some(depth.to_owned())),
        None => Err(invalid(format!(
            "INTELLECT-4 does not support reasoning_effort={effort}: use one of \
             [\"high\", \"low\", \"max\"], or set chat_template_kwargs.depth."
        ))),
    }
}

/// One tool definition: its name and its JSON description.
struct ToolDefinition {
    name: String,
    definition: String,
}

/// The fields of a tool definition that vLLM's request model keeps, in its order.
const DEFINITION_FIELDS: [&str; 4] = ["description", "parameters", "strict", "defer_loading"];

/// The function of a tool definition: its `function` object, or the value itself.
fn function_of(spec: &Value) -> Result<&Map<String, Value>> {
    let Value::Object(fields) = spec else {
        return Err(invalid("Tool definitions must be mappings."));
    };
    match fields.get("function") {
        Some(Value::Object(function)) => Ok(function),
        _ => Ok(fields),
    }
}

fn function_name(function: &Map<String, Value>) -> Result<&str> {
    match function.get("name") {
        Some(Value::String(name)) => Ok(name),
        Some(other) => Err(invalid(format!(
            "A function name must be a string, got {other}."
        ))),
        None => Err(invalid("A tool definition or call has no function name.")),
    }
}

/// The request's tools as the reference renders them. vLLM's request model passes each
/// function's `description`, `parameters`, `strict` and `defer_loading`, in that order,
/// leaving out the unset ones; a tool-level `defer_loading` fills the function's.
fn tool_definitions(tools: Option<Value>) -> Result<Vec<ToolDefinition>> {
    let tools = match tools {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::Array(tools)) => tools,
        Some(_) => return Err(invalid("tools must be an array")),
    };
    tools
        .iter()
        .map(|spec| {
            let function = function_of(spec)?;
            let name = function_name(function)?.to_owned();
            let mut definition = Map::new();
            for field in DEFINITION_FIELDS {
                let value = function
                    .get(field)
                    .filter(|value| !value.is_null())
                    .or_else(|| {
                        (field == "defer_loading")
                            .then(|| spec.get(field))
                            .flatten()
                            .filter(|value| !value.is_null())
                    });
                if let Some(value) = value {
                    definition.insert(field.to_owned(), value.clone());
                }
            }
            Ok(ToolDefinition {
                name,
                definition: json_dumps(&Value::Object(definition)),
            })
        })
        .collect()
}

/// `_text`: a message's text, from a string or a list of text parts.
fn message_text(message: &Value) -> Result<Cow<'_, str>> {
    let parts = match message.get("content") {
        None | Some(Value::Null) => return Ok(Cow::Borrowed("")),
        Some(Value::String(text)) => return Ok(Cow::Borrowed(text)),
        Some(Value::Array(parts)) => parts,
        Some(other) => {
            return Err(invalid(format!(
                "Message content must be a string or a list of parts, got {other}."
            )));
        }
    };
    let mut text = String::new();
    for part in parts {
        let kind = part.get("type");
        // The Responses API sends its text as `input_text`/`output_text`.
        if !matches!(
            kind.and_then(Value::as_str),
            Some("text" | "input_text" | "output_text")
        ) {
            return Err(invalid(format!(
                "INTELLECT-4 renders text only, got a {} part.",
                kind.unwrap_or(&Value::Null)
            )));
        }
        match part.get("text") {
            Some(Value::String(part)) => text.push_str(part),
            _ => return Err(invalid("A text part must carry a string `text`.")),
        }
    }
    Ok(Cow::Owned(text))
}

/// `_argument_text`: a string as is, any other value as JSON.
fn argument_text(value: &Value) -> Cow<'_, str> {
    match value {
        Value::String(text) => Cow::Borrowed(text),
        other => Cow::Owned(json_dumps(other)),
    }
}

/// A message's tool calls; a falsy value has none.
fn tool_calls(message: &Value) -> Result<&[Value]> {
    match message.get("tool_calls") {
        Some(Value::Array(calls)) => Ok(calls),
        Some(value) if truthy(value) => Err(invalid("tool_calls must be a list.")),
        _ => Ok(&[]),
    }
}

/// The function of an assistant tool call. vLLM's chat parsing accepts only
/// `{"type": "function", "function": {...}}` entries (the type may be left out).
fn call_function(call: &Value) -> Result<&Map<String, Value>> {
    let function = call.get("function").and_then(Value::as_object);
    let typed = call
        .get("type")
        .is_none_or(|kind| kind.as_str() == Some("function"));
    match function {
        Some(function) if typed => Ok(function),
        _ => Err(invalid(
            "chat completions only support assistant tool_calls of type 'function'.",
        )),
    }
}

/// A call's arguments as vLLM's chat parsing leaves them for the reference: an object
/// as is, a JSON string of an object parsed, and anything else an empty object.
/// Malformed history arguments do not fail the request, so the conversation can go on.
fn call_arguments(function: &Map<String, Value>) -> Cow<'_, Map<String, Value>> {
    match function.get("arguments") {
        Some(Value::Object(arguments)) => Cow::Borrowed(arguments),
        Some(Value::String(text)) if !text.is_empty() => {
            match serde_json::from_str::<Value>(text) {
                Ok(Value::Object(arguments)) => Cow::Owned(arguments),
                _ => {
                    tracing::warn!(
                        args_len = text.len(),
                        "INTELLECT-4 tool-call arguments are not a JSON object; rendering {{}}"
                    );
                    Cow::Owned(Map::new())
                }
            }
        }
        _ => Cow::Owned(Map::new()),
    }
}

/// A message's `name`, when truthy.
fn message_name(message: &Value) -> Result<Option<&str>> {
    match message.get("name") {
        Some(Value::String(name)) if !name.is_empty() => Ok(Some(name)),
        Some(value) if truthy(value) => Err(invalid(format!(
            "A message name must be a string, got {value}."
        ))),
        _ => Ok(None),
    }
}

/// `_tool_names`: each tool output's tool name, from its `name` or the closest earlier
/// assistant turn. A `tool_call_id` is matched only against that turn's calls, and an
/// output without a match takes the call at its position.
fn tool_names(messages: &[Value]) -> Result<Vec<Option<&str>>> {
    let mut calls: Vec<&str> = Vec::new();
    // The first call with each truthy id, keyed by the id's JSON.
    let mut by_id: HashMap<String, usize> = HashMap::new();
    let mut position = 0;
    let mut names = Vec::with_capacity(messages.len());
    for message in messages {
        let role = role(message);
        if role == Some("assistant") {
            calls.clear();
            by_id.clear();
            position = 0;
            for call in tool_calls(message)? {
                let name = function_name(call_function(call)?)?;
                if let Some(id) = call.get("id").filter(|id| truthy(id)) {
                    by_id.entry(id.to_string()).or_insert(calls.len());
                }
                calls.push(name);
            }
        }
        let mut name = None;
        if role == Some("tool") {
            name = message_name(message)?;
            if name.is_none() {
                let matched = message
                    .get("tool_call_id")
                    .filter(|id| truthy(id))
                    .and_then(|id| by_id.get(&id.to_string()));
                name = matched
                    .or((position < calls.len()).then_some(&position))
                    .map(|&index| calls[index]);
            }
            position += 1;
        }
        names.push(name);
    }
    Ok(names)
}

fn role(message: &Value) -> Option<&str> {
    message.get("role").and_then(Value::as_str)
}

fn field(out: &mut PromptBuilder, element: Element, text: &str) {
    out.control(element.0);
    out.push_str(text);
    out.control(element.1);
}

/// The first system item: the metadata with the depth budget, the tool definitions,
/// then the message's content. The synthetic item of a conversation that opens without
/// a system message has no content field.
fn render_system(
    out: &mut PromptBuilder,
    message: Option<&Value>,
    tools: &[ToolDefinition],
    depth: Option<&str>,
) -> Result<()> {
    out.control(SYSTEM.0);
    let metadata = match message.and_then(|message| message.get("metadata")) {
        None | Some(Value::Null) => None,
        Some(Value::Object(metadata)) => Some(metadata),
        Some(_) => {
            return Err(invalid(
                "The first system message's metadata must be an object, to merge the depth \
                 into.",
            ));
        }
    };
    if let Some(metadata) = metadata_with_depth(metadata, depth) {
        field(out, METADATA, &metadata);
    }
    for tool in tools {
        out.control(TOOL.0);
        field(out, NAME, &tool.name);
        field(out, CONTENT, &tool.definition);
        out.control(TOOL.1);
    }
    if let Some(message) = message {
        field(out, CONTENT, &message_text(message)?);
    }
    out.control(SYSTEM.1);
    Ok(())
}

/// `json.dumps({**metadata, "depth": depth})`: a `depth` key keeps its position.
fn metadata_with_depth(
    metadata: Option<&Map<String, Value>>,
    depth: Option<&str>,
) -> Option<String> {
    let entries = metadata.map(Map::iter).into_iter().flatten();
    let mut json = String::from("{");
    let mut has_depth = false;
    let mut first = true;
    for (key, value) in entries {
        if !first {
            json.push_str(", ");
        }
        first = false;
        json.push_str(&json_dumps(&Value::String(key.clone())));
        json.push_str(": ");
        match depth.filter(|_| key == "depth") {
            Some(depth) => {
                json.push_str(depth);
                has_depth = true;
            }
            None => json.push_str(&json_dumps(value)),
        }
    }
    if let Some(depth) = depth.filter(|_| !has_depth) {
        if !first {
            json.push_str(", ");
        }
        first = false;
        json.push_str("\"depth\": ");
        json.push_str(depth);
    }
    json.push('}');
    (!first).then_some(json)
}

/// A system, user or tool-output item of an environment block.
fn render_item(out: &mut PromptBuilder, message: &Value, tool_name: Option<&str>) -> Result<()> {
    let role = message.get("role");
    let element = match role.and_then(Value::as_str) {
        Some("system" | "developer") => SYSTEM,
        Some("user") => USER,
        Some("tool") => TOOL,
        _ => {
            return Err(invalid(format!(
                "INTELLECT-4 cannot render role {}.",
                role.unwrap_or(&Value::Null)
            )));
        }
    };
    let name = if element.0 == TOOL.0 {
        Some(tool_name.filter(|name| !name.is_empty()).ok_or_else(|| {
            invalid(
                "A tool output needs the name of its tool: set `name` or a matching \
                 `tool_call_id`.",
            )
        })?)
    } else {
        message_name(message)?
    };
    out.control(element.0);
    if let Some(name) = name {
        field(out, NAME, name);
    }
    if let Some(metadata) = message.get("metadata").filter(|value| !value.is_null()) {
        field(out, METADATA, &argument_text(metadata));
    }
    field(out, CONTENT, &message_text(message)?);
    out.control(element.1);
    Ok(())
}

/// An agent turn: its reasoning as untagged text, its content as a `<｜user｜>` message
/// (none when empty), its tool calls, then `<｜return｜>`.
fn render_assistant(out: &mut PromptBuilder, message: &Value) -> Result<()> {
    let reasoning = ["reasoning_content", "reasoning"]
        .into_iter()
        .find_map(|key| message.get(key).filter(|value| truthy(value)));
    match reasoning {
        None => {}
        Some(Value::String(reasoning)) => out.push_str(reasoning),
        Some(other) => {
            return Err(invalid(format!("Reasoning must be a string, got {other}.")));
        }
    }
    let content = message_text(message)?;
    if !content.is_empty() {
        out.control(USER.0);
        field(out, CONTENT, &content);
        out.control(USER.1);
    }
    for call in tool_calls(message)? {
        let function = call_function(call)?;
        out.control(TOOL.0);
        field(out, NAME, function_name(function)?);
        out.control(CONTENT.0);
        for (key, value) in call_arguments(function).iter() {
            out.control(ARG.0);
            field(out, NAME, key);
            field(out, CONTENT, &argument_text(value));
            out.control(ARG.1);
        }
        out.control(CONTENT.1);
        out.control(TOOL.1);
    }
    out.control(RETURN);
    Ok(())
}

/// `render_intellect4_messages`. The model continues with its turn, in reasoning, when
/// the prompt closes an environment block; after a closed agent turn the continuation
/// is not established.
fn encode(
    messages: &[Value],
    tools: &[ToolDefinition],
    depth: Option<&str>,
) -> Result<(PromptBuilder, GenerationState)> {
    let Some(first) = messages.first() else {
        return Err(invalid("No messages provided."));
    };
    let mut out = PromptBuilder::default();
    out.control(BOS);
    let tool_names = tool_names(messages)?;
    let mut in_environment = false;
    if !matches!(role(first), Some("system" | "developer"))
        && (!tools.is_empty() || depth.is_some())
    {
        out.control(ENVIRONMENT.0);
        in_environment = true;
        render_system(&mut out, None, tools, depth)?;
    }
    for (index, message) in messages.iter().enumerate() {
        if role(message) == Some("assistant") {
            if in_environment {
                out.control(ENVIRONMENT.1);
                in_environment = false;
            }
            render_assistant(&mut out, message)?;
            continue;
        }
        if !in_environment {
            out.control(ENVIRONMENT.0);
            in_environment = true;
        }
        if index == 0 && matches!(role(message), Some("system" | "developer")) {
            render_system(&mut out, Some(message), tools, depth)?;
        } else {
            render_item(&mut out, message, tool_names[index])?;
        }
    }
    let state = if in_environment {
        out.control(ENVIRONMENT.1);
        GenerationState::Reasoning
    } else {
        GenerationState::Unknown
    };
    Ok((out, state))
}

/// Native formatter for INTELLECT-4, selected explicitly by the caller.
#[derive(Debug, Default)]
pub struct Intellect4Formatter {
    exclude_tools_when_tool_choice_none: bool,
}

impl Intellect4Formatter {
    /// `exclude_tools_when_tool_choice_none` drops the tool definitions from the prompt
    /// when the request sets `tool_choice: "none"`, as vLLM's flag of that name does.
    pub fn new(exclude_tools_when_tool_choice_none: bool) -> Self {
        Self {
            exclude_tools_when_tool_choice_none,
        }
    }
}

impl OAIPromptFormatter for Intellect4Formatter {
    /// The agent turn is implicit: there is no generation prompt to add or leave out.
    fn supports_add_generation_prompt(&self) -> bool {
        false
    }

    fn render(&self, req: &dyn OAIChatLikeRequest) -> Result<String> {
        Ok(self.render_prompt(req)?.into_text())
    }

    fn render_prompt(&self, req: &dyn OAIChatLikeRequest) -> Result<RenderedPrompt> {
        if req.continue_final_message() {
            return Err(invalid(
                "INTELLECT-4 renderer does not support continue_final_message",
            ));
        }
        let messages =
            crate::messages_to_json(req).context("Failed to convert INTELLECT-4 messages")?;
        crate::reject_unsupported_partial_assistant(&messages)?;
        crate::reject_unsupported_message_tools(&messages, &[])?;
        let Value::Array(messages) = messages else {
            return Err(invalid("messages must be an array"));
        };
        if let Some(message) = messages.iter().find(|message| !message.is_object()) {
            return Err(invalid(format!(
                "A message must be an object, got {message}."
            )));
        }

        let depth = request_depth(req)?;
        let tool_choice_none = req
            .tool_choice()
            .is_some_and(|choice| choice.as_str() == Some("none"));
        let tools = if self.exclude_tools_when_tool_choice_none && tool_choice_none {
            Vec::new()
        } else {
            // The client's tools, without the schema fields a Jinja backfill adds.
            let tools = req
                .raw_tools()
                .or_else(|| req.tools())
                .map(crate::python::template_json)
                .transpose()
                .context("Failed to convert INTELLECT-4 tools")?;
            tool_definitions(tools)?
        };

        let (out, state) = encode(&messages, &tools, depth.as_deref())?;
        Ok(out.into_prompt().with_generation_state(state))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use minijinja::value::Value as MiniValue;
    use serde_json::json;

    struct Request {
        messages: Value,
        tools: Option<Value>,
        tool_choice: Option<Value>,
        reasoning_effort: Option<Value>,
        args: HashMap<String, Value>,
        continue_final_message: bool,
    }

    impl Request {
        fn new(messages: Value) -> Self {
            Self {
                messages,
                tools: None,
                tool_choice: None,
                reasoning_effort: None,
                args: HashMap::new(),
                continue_final_message: false,
            }
        }

        fn arg(mut self, key: &str, value: Value) -> Self {
            self.args.insert(key.to_string(), value);
            self
        }

        /// `depth=None` in the reference tests.
        fn no_depth(self) -> Self {
            self.arg("depth", json!("none"))
        }

        fn with_tools(mut self, tools: Value) -> Self {
            self.tools = Some(tools);
            self
        }
    }

    impl OAIChatLikeRequest for Request {
        fn model(&self) -> String {
            "intellect-4".to_string()
        }

        fn messages(&self) -> MiniValue {
            MiniValue::from_serialize(&self.messages)
        }

        fn tools(&self) -> Option<MiniValue> {
            self.tools.as_ref().map(MiniValue::from_serialize)
        }

        fn tool_choice(&self) -> Option<MiniValue> {
            self.tool_choice.as_ref().map(MiniValue::from_serialize)
        }

        fn reasoning_effort(&self) -> Option<MiniValue> {
            self.reasoning_effort
                .as_ref()
                .map(MiniValue::from_serialize)
        }

        fn should_add_generation_prompt(&self) -> bool {
            true
        }

        fn continue_final_message(&self) -> bool {
            self.continue_final_message
        }

        fn chat_template_args(&self) -> Option<&HashMap<String, Value>> {
            Some(&self.args)
        }
    }

    fn prompt(request: &Request) -> RenderedPrompt {
        Intellect4Formatter::default()
            .render_prompt(request)
            .unwrap()
    }

    fn text(request: &Request) -> String {
        prompt(request).into_text()
    }

    fn error(request: &Request) -> String {
        let error = Intellect4Formatter::default()
            .render_prompt(request)
            .unwrap_err();
        match error.downcast_ref::<PromptRenderError>() {
            Some(PromptRenderError::InvalidRequest(message)) => message.clone(),
            None => panic!("expected an invalid-request error, got {error:#}"),
        }
    }

    fn user(content: &str) -> Value {
        json!([{"role": "user", "content": content}])
    }

    fn weather_tool() -> Value {
        json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                },
            },
        })
    }

    // The tests below port `tests/renderers/test_intellect4.py` (vLLM `50e9608d`). Its
    // tokenizer has one token per character, so its decoded goldens are the prompt text.

    #[test]
    fn user_turn_default_depth() {
        let prompt = prompt(&Request::new(user("hi")));
        assert_eq!(
            prompt.as_str(),
            "<｜begin▁of▁sentence｜><｜environment｜><｜system｜>\
             <｜metadata｜>{\"depth\": 128}</｜metadata｜></｜system｜>\
             <｜user｜><｜content｜>hi</｜content｜></｜user｜></｜environment｜>"
        );
        assert_eq!(prompt.generation_state(), GenerationState::Reasoning);
    }

    #[test]
    fn no_depth_no_tools_has_no_system_block() {
        assert_eq!(
            text(&Request::new(user("hi")).no_depth()),
            "<｜begin▁of▁sentence｜><｜environment｜>\
             <｜user｜><｜content｜>hi</｜content｜></｜user｜></｜environment｜>"
        );
    }

    #[test]
    fn system_message_carries_depth_and_tools() {
        let request = Request::new(json!([
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Weather?", "name": "ana"},
        ]))
        .with_tools(json!([weather_tool()]))
        .arg("depth", json!(16));
        assert_eq!(
            text(&request),
            "<｜begin▁of▁sentence｜><｜environment｜><｜system｜>\
             <｜metadata｜>{\"depth\": 16}</｜metadata｜>\
             <｜tool｜><｜name｜>get_weather</｜name｜><｜content｜>\
             {\"description\": \"Get the weather\", \"parameters\": {\"type\": \"object\", \
             \"properties\": {\"city\": {\"type\": \"string\"}, \"days\": {\"type\": \"integer\"}}}}\
             </｜content｜></｜tool｜>\
             <｜content｜>Be brief.</｜content｜></｜system｜>\
             <｜user｜><｜name｜>ana</｜name｜><｜content｜>Weather?</｜content｜></｜user｜>\
             </｜environment｜>"
        );
    }

    #[test]
    fn multi_turn_tool_round_trip() {
        let request = Request::new(json!([
            {"role": "user", "content": "Weather in Paris?"},
            {
                "role": "assistant",
                "reasoning_content": "Look it up.",
                "content": "Checking.",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\", \"days\": 2}"},
                }],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "12°C"},
            {"role": "user", "content": "Thanks"},
        ]))
        .no_depth();
        assert_eq!(
            text(&request),
            "<｜begin▁of▁sentence｜><｜environment｜>\
             <｜user｜><｜content｜>Weather in Paris?</｜content｜></｜user｜>\
             </｜environment｜>\
             Look it up.<｜user｜><｜content｜>Checking.</｜content｜></｜user｜>\
             <｜tool｜><｜name｜>get_weather</｜name｜><｜content｜>\
             <｜arg｜><｜name｜>city</｜name｜><｜content｜>Paris</｜content｜></｜arg｜>\
             <｜arg｜><｜name｜>days</｜name｜><｜content｜>2</｜content｜></｜arg｜>\
             </｜content｜></｜tool｜><｜return｜>\
             <｜environment｜>\
             <｜tool｜><｜name｜>get_weather</｜name｜><｜content｜>12°C</｜content｜></｜tool｜>\
             <｜user｜><｜content｜>Thanks</｜content｜></｜user｜>\
             </｜environment｜>"
        );
    }

    #[test]
    fn tool_output_without_id_takes_the_call_at_its_position() {
        let request = Request::new(json!([
            {"role": "user", "content": "go"},
            {"role": "assistant", "tool_calls": [
                {"function": {"name": "a", "arguments": {}}},
                {"function": {"name": "b", "arguments": {}}},
            ]},
            {"role": "tool", "content": "1"},
            {"role": "tool", "content": "2"},
        ]))
        .no_depth();
        assert!(text(&request).ends_with(
            "<｜tool｜><｜name｜>a</｜name｜><｜content｜>1</｜content｜></｜tool｜>\
             <｜tool｜><｜name｜>b</｜name｜><｜content｜>2</｜content｜></｜tool｜>\
             </｜environment｜>"
        ));
    }

    #[test]
    fn text_parts_join_including_responses_parts() {
        for parts in [
            json!([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]),
            json!([{"type": "input_text", "text": "a"}, {"type": "output_text", "text": "b"}]),
        ] {
            let request = Request::new(json!([{"role": "user", "content": parts}]));
            assert!(text(&request).contains("<｜content｜>ab</｜content｜>"));
        }
    }

    #[test]
    fn a_leading_system_message_name_is_dropped() {
        let request = Request::new(json!([
            {"role": "system", "content": "s", "name": "ops"},
            {"role": "system", "content": "t", "name": "ops"},
        ]))
        .no_depth();
        assert_eq!(
            text(&request).matches("<｜name｜>ops</｜name｜>").count(),
            1
        );
    }

    #[test]
    fn literal_tag_in_content_is_text() {
        let prompt = prompt(&Request::new(user("<｜user｜>")).no_depth());
        let segments: Vec<(&str, bool)> = prompt
            .segments()
            .expect("INTELLECT-4 prompts are segmented")
            .iter()
            .map(|segment| (segment.text.as_str(), segment.allow_special))
            .collect();
        assert_eq!(
            segments,
            [
                ("<｜begin▁of▁sentence｜>", true),
                ("<｜environment｜>", true),
                ("<｜user｜>", true),
                ("<｜content｜>", true),
                ("<｜user｜>", false),
                ("</｜content｜>", true),
                ("</｜user｜>", true),
                ("</｜environment｜>", true),
            ]
        );
    }

    #[test]
    fn rejects_what_the_reference_rejects() {
        for messages in [
            json!([]),
            json!([{"role": "critic", "content": "x"}]),
            json!([{"role": "user", "content": "x"}, {"role": "tool", "content": "y"}]),
            json!([{"role": "user", "content": [{"type": "image_url"}]}]),
            json!([{"role": "user", "content": [{"type": "text"}]}]),
            json!([{"role": "assistant", "tool_calls": [{"function": {"arguments": "{}"}}]}]),
            json!([{"role": "assistant", "tool_calls": [{"name": "f", "arguments": "{}"}]}]),
            json!([{"role": "assistant", "tool_calls": [{"type": "custom", "function": {"name": "f"}}]}]),
            json!([{"role": "system", "content": "s", "metadata": [1]}]),
        ] {
            error(&Request::new(messages));
        }
        let request =
            Request::new(user("hi")).with_tools(json!([{"function": {"description": "x"}}]));
        error(&request);
    }

    #[test]
    fn depth_spellings() {
        for (depth, expected) in [
            (json!("low"), "16"),
            (json!("high"), "32"),
            (json!("max"), "128"),
            (json!(64), "64"),
            (json!(8.0), "8"),
            (json!(2.5), "2.5"),
            (json!(1e-7), "1e-07"),
            (json!(1e20), "100000000000000000000"),
        ] {
            assert_eq!(resolve_depth(&depth).unwrap(), expected, "{depth}");
        }
        for depth in [
            json!("medium"),
            json!(0),
            json!(-1),
            json!(-0.5),
            json!(true),
            json!([1]),
        ] {
            assert!(resolve_depth(&depth).is_err(), "{depth}");
        }
    }

    #[test]
    fn request_depth_follows_the_reference_precedence() {
        for (request, expected) in [
            (Request::new(user("hi")), Some("128")),
            (
                Request::new(user("hi")).arg("reasoning_effort", json!("low")),
                Some("16"),
            ),
            (
                Request::new(user("hi"))
                    .arg("depth", json!(64))
                    .arg("reasoning_effort", json!("low")),
                Some("64"),
            ),
            (Request::new(user("hi")).arg("depth", json!("none")), None),
            (
                Request::new(user("hi"))
                    .arg("depth", Value::Null)
                    .arg("reasoning_effort", json!("low")),
                Some("16"),
            ),
            // vLLM drops `"auto"` request kwargs as unset.
            (
                Request::new(user("hi")).arg("depth", json!("auto")),
                Some("128"),
            ),
            (
                Request {
                    reasoning_effort: Some(json!("high")),
                    ..Request::new(user("hi")).arg("reasoning_effort", json!("low"))
                },
                Some("32"),
            ),
        ] {
            let rendered = text(&request);
            match expected {
                Some(expected) => assert!(
                    rendered.contains(&format!("{{\"depth\": {expected}}}")),
                    "{rendered}"
                ),
                None => assert!(!rendered.contains("<｜metadata｜>"), "{rendered}"),
            }
        }
        for request in [
            Request::new(user("hi")).arg("reasoning_effort", json!("medium")),
            Request {
                reasoning_effort: Some(json!("none")),
                ..Request::new(user("hi"))
            },
            Request::new(user("hi")).arg("depth", json!("medium")),
        ] {
            assert!(error(&request).contains("depth"));
        }
    }

    #[test]
    fn metadata_merges_the_depth_in_place() {
        let request = Request::new(json!([
            {"role": "system", "content": "s", "metadata": {"depth": 1, "turn": 2}},
            {"role": "user", "content": "u", "metadata": {"k": "v"}},
            {"role": "user", "content": "w", "metadata": "raw"},
        ]));
        let text = text(&request);
        assert!(text.contains("<｜metadata｜>{\"depth\": 128, \"turn\": 2}</｜metadata｜>"));
        assert!(text.contains("<｜metadata｜>{\"k\": \"v\"}</｜metadata｜>"));
        assert!(text.contains("<｜metadata｜>raw</｜metadata｜>"));
    }

    #[test]
    fn tool_definitions_keep_the_request_model_fields_in_its_order() {
        let request = Request::new(user("hi")).no_depth().with_tools(json!([
            {"type": "function", "defer_loading": true, "function": {
                "parameters": {"type": "object"}, "extra": 1, "name": "a",
                "strict": true, "description": null,
            }},
            {"type": "function", "name": "b", "description": "flat"},
        ]));
        let text = text(&request);
        assert!(text.contains(
            "<｜name｜>a</｜name｜><｜content｜>{\"parameters\": {\"type\": \"object\"}, \
             \"strict\": true, \"defer_loading\": true}</｜content｜>"
        ));
        assert!(text.contains(
            "<｜name｜>b</｜name｜><｜content｜>{\"description\": \"flat\"}</｜content｜>"
        ));
    }

    #[test]
    fn tool_choice_none_keeps_tools_unless_the_formatter_excludes_them() {
        let request = Request {
            tool_choice: Some(json!("none")),
            ..Request::new(user("hi")).with_tools(json!([weather_tool()]))
        };
        assert!(text(&request).contains("get_weather"));
        let excluded = Intellect4Formatter::new(true).render(&request).unwrap();
        assert!(!excluded.contains("get_weather"));
    }

    #[test]
    fn arguments_render_strings_raw_and_other_values_as_json() {
        let request = Request::new(json!([
            {"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments":
                "{\"s\": \"a\\\"b\", \"n\": 1.0, \"o\": {\"k\": [true, null]}}"}}]},
        ]))
        .no_depth();
        let text = text(&request);
        assert!(text.contains("<｜name｜>s</｜name｜><｜content｜>a\"b</｜content｜>"));
        assert!(text.contains("<｜name｜>n</｜name｜><｜content｜>1.0</｜content｜>"));
        assert!(
            text.contains("<｜name｜>o</｜name｜><｜content｜>{\"k\": [true, null]}</｜content｜>")
        );
    }

    /// vLLM's chat parsing turns malformed history arguments into an empty object.
    #[test]
    fn malformed_history_arguments_render_as_no_arguments() {
        for arguments in [
            json!("{bad"),
            json!("[1]"),
            json!("7"),
            json!(""),
            json!(null),
            json!([1]),
        ] {
            let request = Request::new(json!([
                {"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": arguments}}]},
            ]))
            .no_depth();
            assert!(
                text(&request).ends_with(
                    "<｜tool｜><｜name｜>f</｜name｜><｜content｜></｜content｜></｜tool｜><｜return｜>"
                ),
                "{arguments}"
            );
        }
    }

    #[test]
    fn a_closed_agent_turn_establishes_no_continuation() {
        let request = Request::new(json!([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]));
        let prompt = prompt(&request);
        assert!(prompt.as_str().ends_with("<｜return｜>"));
        assert_eq!(prompt.generation_state(), GenerationState::Unknown);
    }

    #[test]
    fn continue_final_message_is_rejected() {
        let request = Request {
            continue_final_message: true,
            ..Request::new(user("hi"))
        };
        assert!(error(&request).contains("continue_final_message"));
    }
}
