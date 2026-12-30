// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native Kimi K3 and K3.1 XTML prompt rendering.
//!
//! K3 does not ship a Jinja chat template. Its model-side `encoding_k3.py`
//! emits a sequence of segments where protocol markers are encoded with
//! tiktoken special IDs and message/tool data is encoded as ordinary text.
//! Keeping that distinction is required both for model parity and to prevent a
//! literal marker in user content from becoming prompt structure.

use std::collections::HashMap;

use anyhow::{Context, Result, bail};
use serde_json::Value;

use crate::{
    GenerationState, OAIChatLikeRequest, OAIPromptFormatter, PromptRenderError, RenderedPrompt,
    RenderedSegment, thinking_bool_from_args,
};

const OPEN_TOKEN: &str = "<|open|>";
const CLOSE_TOKEN: &str = "<|close|>";
const SEP_TOKEN: &str = "<|sep|>";
const END_OF_MSG_TOKEN: &str = "<|end_of_msg|>";
/// The one token this renderer emits per image.
///
/// This is the canonical frontend contract: exactly one `<|media_pad|>` per
/// image, for every engine. It is a registered special token in the K3
/// tokenizer (`config.json`'s `media_placeholder_token_id`), so it encodes to
/// a single id and stays one id no matter what surrounds it.
///
/// The checkpoint's other spelling, `<|kimi_image_placeholder|>`, is a plain
/// string that is *not* in the vocabulary — it BPE-shatters into several ids
/// whose boundaries depend on neighbouring text. Engines that want that form
/// (vLLM) convert from the pad on the worker side, where a single known id is
/// a reliable thing to substitute; matching a shattered string is not.
///
/// Equivalent to calling the checkpoint's own
/// `encoding_k3.build_chat_segments(image_prompts=["<|media_pad|>"] * n)` —
/// `image_prompts` is the model author's hook for exactly this choice, and
/// `<|kimi_image_placeholder|>` is only its `None` fallback.
const MEDIA_PAD: &str = "<|media_pad|>";
const VALID_THINKING_EFFORTS: &[&str] = &["low", "high", "max"];

/// Native Kimi checkpoint encoding selected from the model identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KimiVersion {
    K3,
    K31,
}

impl KimiVersion {
    /// Construct a formatter without repeating model detection.
    pub fn formatter(self, exclude_tools_when_tool_choice_none: bool) -> KimiK3Formatter {
        KimiK3Formatter {
            version: self,
            exclude_tools_when_tool_choice_none,
        }
    }
}

#[derive(Debug, Clone)]
pub struct KimiK3Formatter {
    exclude_tools_when_tool_choice_none: bool,
    version: KimiVersion,
}

impl KimiK3Formatter {
    pub fn new(exclude_tools_when_tool_choice_none: bool) -> Self {
        KimiVersion::K3.formatter(exclude_tools_when_tool_choice_none)
    }

    /// K3.1 permits BPE merges across adjacent text parts without reasoning.
    pub fn new_k31(exclude_tools_when_tool_choice_none: bool) -> Self {
        KimiVersion::K31.formatter(exclude_tools_when_tool_choice_none)
    }

    fn build_prompt(&self, req: &dyn OAIChatLikeRequest) -> Result<RenderedPrompt> {
        let messages = crate::messages_to_json(req).context("Failed to convert K3 messages")?;
        let Value::Array(messages) = messages else {
            anyhow::bail!("Kimi K3 messages must be an array");
        };
        let mut messages = normalize_tool_result_messages(messages)?;
        if self.version == KimiVersion::K31 {
            for message in &mut messages {
                join_text_parts(message)?;
            }
        }

        let tool_choice = req.tool_choice().map(json_value).transpose()?;
        let (tool_choice_kind, named_tool) = resolve_tool_choice(tool_choice.as_ref())?;
        let mut tools = req
            .tools()
            .map(crate::template::tools_before_schema_backfill)
            .map(json_value)
            .transpose()?;
        // A named tool_choice may target a message-level declaration that
        // never appears in the top-level list.
        if let Some(named_tool) = named_tool
            && !tools
                .as_ref()
                .is_some_and(|tools| contains_tool(tools, named_tool))
            && !messages
                .iter()
                .any(|message| message_declares_tool(message, named_tool))
        {
            return Err(PromptRenderError::invalid_request(format!(
                "tool named {named_tool:?} in tool_choice is not present in tools"
            ))
            .into());
        }
        if self.exclude_tools_when_tool_choice_none && tool_choice_kind == Some("none") {
            tools = None;
        }
        let tools = tools.map(deep_sort);

        let args = req.chat_template_args();
        // Moonshot's K3 API defines named tool choice as incompatible with
        // thinking. Make the public function-object form work without requiring
        // clients to know K3-specific chat-template arguments.
        let thinking = named_tool.is_none() && thinking_bool_from_args(args).unwrap_or(true);
        let request_effort = req.reasoning_effort();
        let thinking_effort = if thinking {
            resolve_thinking_effort(
                args,
                request_effort.as_ref().and_then(|value| value.as_str()),
            )?
        } else {
            None
        };
        let model_name = match self.version {
            KimiVersion::K3 => "Kimi K3",
            KimiVersion::K31 => "Kimi K3.1",
        };
        if let Some(thinking_effort) = thinking_effort
            && !VALID_THINKING_EFFORTS.contains(&thinking_effort)
        {
            return Err(PromptRenderError::invalid_request(format!(
                "Unsupported {model_name} thinking_effort={thinking_effort:?}; supported values are {}",
                VALID_THINKING_EFFORTS.join(", ")
            ))
            .into());
        }

        let response_format = req.response_format().map(json_value).transpose()?;
        let prompt = build_chat_segments(
            &messages,
            tools.as_ref(),
            tool_choice_kind,
            named_tool,
            response_format.as_ref(),
            req.should_add_generation_prompt(),
            thinking,
            thinking_effort,
        )?;
        Ok(prompt.with_applied_thinking(Some(thinking)))
    }
}

impl OAIPromptFormatter for KimiK3Formatter {
    fn supports_add_generation_prompt(&self) -> bool {
        true
    }

    fn media_message_order(&self, req: &dyn OAIChatLikeRequest) -> Option<Vec<usize>> {
        use dynamo_protocols::types::ChatCompletionRequestMessage as Message;
        let order = if let Some(messages) = req.typed_messages() {
            if !messages
                .iter()
                .any(|message| matches!(message, Message::Tool(_)))
            {
                return None;
            }
            tool_result_order(messages.iter().map(|message| {
                match message {
                    Message::Assistant(assistant) => OrderMessage::Assistant(
                        assistant
                            .tool_calls
                            .iter()
                            .flatten()
                            .map(|call| (call.id.as_str(), Some(call.function.name.as_str())))
                            .collect(),
                    ),
                    Message::Tool(tool) => OrderMessage::Tool(Some(tool.tool_call_id.as_str())),
                    _ => OrderMessage::Other,
                }
            }))
        } else {
            let messages = json_value(req.messages()).ok()?;
            let messages = messages.as_array()?;
            if !messages.iter().any(|message| message["role"] == "tool") {
                return None;
            }
            return Some(
                raw_tool_result_order(messages)
                    .into_iter()
                    .map(|(index, _)| index)
                    .collect(),
            );
        };
        Some(order.into_iter().map(|(index, _)| index).collect())
    }

    fn render(&self, req: &dyn OAIChatLikeRequest) -> Result<String> {
        Ok(self.render_prompt(req)?.into_text())
    }

    fn render_prompt(&self, req: &dyn OAIChatLikeRequest) -> Result<RenderedPrompt> {
        self.build_prompt(req)
    }
}

fn json_value(value: minijinja::value::Value) -> Result<Value> {
    crate::python::template_json(&value).context("Failed to convert template value to JSON")
}

fn resolve_tool_choice(tool_choice: Option<&Value>) -> Result<(Option<&str>, Option<&str>)> {
    match tool_choice {
        Some(Value::String(kind)) => Ok((Some(kind.as_str()), None)),
        Some(Value::Object(choice)) => {
            if choice.get("type").and_then(Value::as_str) != Some("function") {
                return Err(PromptRenderError::invalid_request(
                    "Kimi K3 named tool_choice must have type=\"function\"",
                )
                .into());
            }
            // Chat Completions uses function.name. Responses API uses a
            // top-level name and is normalized to the same internal request in
            // Dynamo, but accepting both shapes keeps this renderer reusable.
            let name = choice
                .get("function")
                .and_then(Value::as_object)
                .and_then(|function| function.get("name"))
                .or_else(|| choice.get("name"))
                .and_then(Value::as_str)
                .filter(|name| !name.is_empty())
                .ok_or_else(|| {
                    PromptRenderError::invalid_request(
                        "Kimi K3 named tool_choice requires a non-empty function name",
                    )
                })?;
            Ok((Some("specified"), Some(name)))
        }
        Some(Value::Null) | None => Ok((None, None)),
        Some(other) => Err(anyhow::anyhow!(
            "Unsupported Kimi K3 tool_choice value: {other}"
        )),
    }
}

fn contains_tool(tools: &Value, name: &str) -> bool {
    tools.as_array().is_some_and(|tools| {
        tools.iter().any(|tool| {
            tool.get("function")
                .and_then(Value::as_object)
                .and_then(|function| function.get("name"))
                .or_else(|| tool.get("name"))
                .and_then(Value::as_str)
                == Some(name)
        })
    })
}

/// Longest tool name Moonshot's vendor verifier accepts.
const MAX_TOOL_NAME_LEN: usize = 256;

/// The dynamic tool declaration carried by a system or developer message.
///
/// `Ok(Some(..))` for a non-empty `tools` array; `Ok(None)` when `tools` is
/// missing, `null`, or an empty array (an empty list declares nothing, so the
/// message is an ordinary turn); `Err` for any other JSON type.
fn dynamic_tools_of(message: &Value) -> Result<Option<&Vec<Value>>> {
    match message.get("tools") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(tools)) if tools.is_empty() => Ok(None),
        Some(Value::Array(tools)) => Ok(Some(tools)),
        Some(_) => Err(PromptRenderError::invalid_request(
            "Kimi K3 dynamic tool messages need `tools` to be an array",
        )
        .into()),
    }
}

/// Accepts both OpenAI-wrapped and bare Kimi tool declarations; rejects mixed
/// shapes so every entry has one unambiguous name.
fn dynamic_tool_entry_name(tool: &Value) -> Result<&str> {
    let object = tool.as_object().ok_or_else(|| {
        PromptRenderError::invalid_request("Kimi K3 dynamic tool entries must be JSON objects")
    })?;
    let name = match (object.get("type"), object.get("function")) {
        (Some(kind), function) => {
            if kind.as_str() != Some("function") {
                return Err(PromptRenderError::invalid_request(format!(
                    "Kimi K3 dynamic tool entries must have type=\"function\", got {kind}"
                ))
                .into());
            }
            let function = function.and_then(Value::as_object).ok_or_else(|| {
                PromptRenderError::invalid_request(
                    "Kimi K3 dynamic tool entries with type=\"function\" need a `function` object",
                )
            })?;
            function.get("name")
        }
        (None, Some(_)) => {
            return Err(PromptRenderError::invalid_request(
                "Kimi K3 dynamic tool entries with a `function` object need type=\"function\"",
            )
            .into());
        }
        (None, None) => object.get("name"),
    };
    let name = name.and_then(Value::as_str).ok_or_else(|| {
        PromptRenderError::invalid_request("Kimi K3 dynamic tool entries need a string `name`")
    })?;
    validate_tool_name(name)?;
    Ok(name)
}

/// Tool names must match `[A-Za-z_][A-Za-z0-9_-]*` and be at most
/// [`MAX_TOOL_NAME_LEN`] characters (Moonshot vendor verifier rules).
fn validate_tool_name(name: &str) -> Result<()> {
    let mut chars = name.chars();
    let valid_start = chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_');
    let valid_rest = chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
    if !valid_start || !valid_rest {
        return Err(PromptRenderError::invalid_request(format!(
            "Kimi K3 tool name {name:?} must match [A-Za-z_][A-Za-z0-9_-]*"
        ))
        .into());
    }
    if name.len() > MAX_TOOL_NAME_LEN {
        return Err(PromptRenderError::invalid_request(format!(
            "Kimi K3 tool name is {} characters; the maximum is {MAX_TOOL_NAME_LEN}",
            name.len()
        ))
        .into());
    }
    Ok(())
}

/// Validate top-level and message-level tools as one namespace: entries must
/// be well-formed and names unique. Raw requests retain the renderer's native
/// developer-tool support alongside Kimi's system-tool declarations.
fn validate_tool_declarations(top_level: Option<&Value>, messages: &[Value]) -> Result<()> {
    let mut seen = std::collections::HashSet::new();
    // The OpenAI schema does not enforce Kimi's tool-name rules.
    for tool in top_level.and_then(Value::as_array).into_iter().flatten() {
        let name = dynamic_tool_entry_name(tool)?;
        if !seen.insert(name) {
            return Err(PromptRenderError::invalid_request(format!(
                "tool {name:?} is declared more than once in `tools`"
            ))
            .into());
        }
    }
    for message in messages {
        let role = message.get("role").and_then(Value::as_str);
        if !matches!(role, Some("system" | "developer")) {
            if message.get("tools").is_some_and(|tools| !tools.is_null()) {
                return Err(PromptRenderError::invalid_request(format!(
                    "`tools` is only accepted on system or developer messages, not on role {}",
                    role.unwrap_or("<missing>")
                ))
                .into());
            }
            continue;
        }
        for tool in dynamic_tools_of(message)?.into_iter().flatten() {
            let name = dynamic_tool_entry_name(tool)?;
            if !seen.insert(name) {
                return Err(PromptRenderError::invalid_request(format!(
                    "tool {name:?} is declared more than once across `tools` and dynamic message tools"
                ))
                .into());
            }
        }
    }
    Ok(())
}

/// Whether `content` carries text: missing, `null`, `""`, and `[]` all count
/// as empty, matching Moonshot's "omit `content`" contract for dynamic tools.
fn content_is_non_empty(content: Option<&Value>) -> bool {
    match content {
        None | Some(Value::Null) => false,
        Some(Value::String(text)) => !text.is_empty(),
        Some(Value::Array(parts)) => !parts.is_empty(),
        Some(_) => true,
    }
}

fn message_declares_tool(message: &Value, name: &str) -> bool {
    matches!(
        message.get("role").and_then(Value::as_str),
        Some("system" | "developer")
    ) && message
        .get("tools")
        .is_some_and(|tools| contains_tool(tools, name))
}

fn resolve_thinking_effort<'a>(
    args: Option<&'a HashMap<String, Value>>,
    request_effort: Option<&'a str>,
) -> Result<Option<&'a str>> {
    let default_effort = crate::emit_default_thinking_effort(args)?.then_some("max");
    let request_effort = request_effort.filter(|effort| !matches!(*effort, "medium" | "xhigh"));
    let effort = match args.and_then(|args| args.get("thinking_effort")) {
        Some(native) => native.as_str().or(request_effort),
        None => request_effort.or_else(|| args?.get("reasoning_effort")?.as_str()),
    };
    Ok(effort.or(default_effort))
}

fn push_segment(segments: &mut Vec<RenderedSegment>, text: impl Into<String>, allow_special: bool) {
    let text = text.into();
    if !text.is_empty() {
        segments.push(RenderedSegment {
            text,
            allow_special,
        });
    }
}

fn control(segments: &mut Vec<RenderedSegment>, text: impl Into<String>) {
    push_segment(segments, text, true);
}

fn text(segments: &mut Vec<RenderedSegment>, text: impl Into<String>) {
    push_segment(segments, text, false);
}

fn escape_attr_value(value: impl std::fmt::Display) -> String {
    value
        .to_string()
        .replace('&', "&amp;")
        .replace('"', "&quot;")
}

fn open_tag(
    segments: &mut Vec<RenderedSegment>,
    tag: &str,
    attrs: impl IntoIterator<Item = (String, String)>,
) {
    control(segments, OPEN_TOKEN);
    text(segments, tag);
    for (key, value) in attrs {
        text(segments, format!(" {key}"));
        text(segments, "=\"");
        text(segments, escape_attr_value(value));
        text(segments, "\"");
    }
    control(segments, SEP_TOKEN);
}

fn close_tag(segments: &mut Vec<RenderedSegment>, tag: &str) {
    control(segments, CLOSE_TOKEN);
    text(segments, tag);
    control(segments, SEP_TOKEN);
}

fn end_of_msg(segments: &mut Vec<RenderedSegment>) {
    control(segments, END_OF_MSG_TOKEN);
}

fn internal_system_message(segments: &mut Vec<RenderedSegment>, message_type: &str, body: &str) {
    open_tag(
        segments,
        "message",
        [
            ("role".to_string(), "system".to_string()),
            ("type".to_string(), message_type.to_string()),
        ],
    );
    text(segments, body.trim());
    close_tag(segments, "message");
    end_of_msg(segments);
}

fn deep_sort(value: Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut entries: Vec<_> = map.into_iter().collect();
            entries.sort_by(|(left, _), (right, _)| left.cmp(right));
            Value::Object(
                entries
                    .into_iter()
                    .map(|(key, value)| (key, deep_sort(value)))
                    .collect(),
            )
        }
        Value::Array(items) => Value::Array(items.into_iter().map(deep_sort).collect()),
        other => other,
    }
}

fn compact_json(value: &Value) -> Result<String> {
    serde_json::to_string(value).context("Failed to serialize K3 JSON")
}

fn response_schema(response_format: &Value) -> Option<Value> {
    let json_schema = response_format.get("json_schema")?;
    if let Some(schema) = json_schema.get("schema") {
        return Some(schema.clone());
    }
    if let Some(schema) = json_schema.get("json_schema") {
        return Some(schema.clone());
    }
    Some(json_schema.clone())
}

fn value_as_body_text(value: &Value) -> Result<String> {
    match value {
        Value::String(value) => Ok(value.clone()),
        Value::Array(values) if values.iter().all(Value::is_string) => Ok(values
            .iter()
            .filter_map(Value::as_str)
            .filter(|value| !value.is_empty())
            .collect::<Vec<_>>()
            .join("\n")),
        other => compact_json(other),
    }
}

/// K3.1's encoding_k3.py joins all-text content unless the turn carries
/// reasoning. Keep mixed media and reasoning turns segmented as in K3.
fn join_text_parts(message: &mut Value) -> Result<()> {
    let Some(parts) = message.get("content").and_then(Value::as_array) else {
        return Ok(());
    };
    if parts.len() < 2
        || ["reasoning_content", "reasoning"]
            .iter()
            .any(|key| message[*key].as_str().is_some_and(|text| !text.is_empty()))
    {
        return Ok(());
    }
    let mut joined = String::new();
    let mut parts = parts.iter();
    while let Some(part) = parts.next() {
        if part["type"] != "text" {
            return Ok(());
        }
        let Some(text) = part["text"].as_str() else {
            // Mixed content uses the per-part renderer even if media comes last.
            if parts.any(|part| part["type"] != "text") {
                return Ok(());
            }
            return Err(PromptRenderError::invalid_request(
                "Kimi K3.1 text part requires a string",
            )
            .into());
        };
        joined.push_str(text);
    }
    message["content"] = joined.into();
    Ok(())
}

fn render_content_segments(
    segments: &mut Vec<RenderedSegment>,
    content: Option<&Value>,
) -> Result<()> {
    let Some(content) = content else {
        return Ok(());
    };
    match content {
        Value::Null => {}
        Value::String(value) => text(segments, value),
        Value::Array(parts) => {
            for part in parts {
                match part.get("type").and_then(Value::as_str) {
                    Some("image" | "image_url") => control(segments, MEDIA_PAD),
                    _ => {
                        if let Some(part_text) = part.get("text") {
                            text(segments, value_as_body_text(part_text)?);
                        }
                    }
                }
            }
        }
        other => text(segments, value_as_body_text(other)?),
    }
    Ok(())
}

fn render_role_message(
    segments: &mut Vec<RenderedSegment>,
    message: &Value,
    role: &str,
) -> Result<()> {
    let mut attrs = vec![("role".to_string(), role.to_string())];
    if let Some(name) = message
        .get("name")
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
    {
        attrs.push(("name".to_string(), name.to_string()));
    }
    open_tag(segments, "message", attrs);
    render_content_segments(segments, message.get("content"))?;
    close_tag(segments, "message");
    end_of_msg(segments);
    Ok(())
}

fn render_tool_declare(
    segments: &mut Vec<RenderedSegment>,
    tools: &Value,
    dynamic: bool,
) -> Result<()> {
    let tools = compact_json(tools)?;
    let body = if dynamic {
        format!(
            "## New Tools Available\n\
             The system dynamically extends the toolset via lazy-loading.\n\
             You have access to all existing and extended tools.\n\
             Here are the specs for the extended tools.\n\n\
             ```json\n{tools}\n```"
        )
    } else {
        format!(
            "# Tools\n\
             Here are the available tools, described in JSONSchema.\n\n\
             ```json\n{tools}\n```"
        )
    };
    open_tag(
        segments,
        "message",
        [
            ("role".to_string(), "system".to_string()),
            ("type".to_string(), "tool-declare".to_string()),
        ],
    );
    text(segments, body);
    close_tag(segments, "message");
    end_of_msg(segments);
    Ok(())
}

fn xtml_type(value: &Value) -> &'static str {
    match value {
        Value::Bool(_) => "boolean",
        Value::Null => "null",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Object(_) => "object",
        Value::Array(_) => "array",
    }
}

fn xtml_value(value: &Value) -> Result<String> {
    match value {
        Value::String(value) => Ok(value.clone()),
        // Python's `json.dumps(..., ensure_ascii=False)` uses `", "` and
        // `": "` separators by default. Preserve that byte shape in prompt
        // history; the compact form is used only for schemas/tool declarations.
        other => python_default_json(other),
    }
}

fn python_default_json(value: &Value) -> Result<String> {
    let compact = compact_json(value)?;
    let mut output = String::with_capacity(compact.len());
    let mut in_string = false;
    let mut escaped = false;
    for ch in compact.chars() {
        output.push(ch);
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
        } else if ch == '"' {
            in_string = true;
        } else if matches!(ch, ',' | ':') {
            output.push(' ');
        }
    }
    Ok(output)
}

/// One rendered tool-call argument: its key, XTML type and value text.
struct XtmlArgument {
    key: String,
    xtml_type: &'static str,
    text: String,
}

enum NormalizedArguments {
    Arguments(Vec<XtmlArgument>),
    JsonBlock(String),
}

/// Normalizes tool-call arguments for XTML rendering, like `encoding_k3.py`.
///
/// A JSON object string is split one level deep and each non-string value
/// keeps its original JSON text, so the prompt carries the bytes the client
/// sent (`1e2`, `1.50`, `[8,20]` and integers beyond `f64` are not rewritten).
/// Any other string, including whitespace-only or valid non-object JSON, is
/// rendered verbatim as a raw `json` block. Object arguments have no source
/// text and are serialized with Python's default separators.
fn normalize_arguments(arguments: Option<&Value>) -> Result<NormalizedArguments> {
    let Some(arguments) = arguments else {
        return Ok(NormalizedArguments::Arguments(Vec::new()));
    };
    match arguments {
        Value::Null => Ok(NormalizedArguments::Arguments(Vec::new())),
        Value::Object(arguments) => arguments
            .iter()
            .map(|(key, value)| {
                Ok(XtmlArgument {
                    key: key.clone(),
                    xtml_type: xtml_type(value),
                    text: xtml_value(value)?,
                })
            })
            .collect::<Result<_>>()
            .map(NormalizedArguments::Arguments),
        Value::String(arguments) if arguments.is_empty() => {
            Ok(NormalizedArguments::Arguments(Vec::new()))
        }
        Value::String(arguments) => Ok(parse_arguments_object(arguments).map_or_else(
            || NormalizedArguments::JsonBlock(arguments.clone()),
            NormalizedArguments::Arguments,
        )),
        _ => bail!("Kimi K3 tool call arguments must be an object or JSON object string"),
    }
}

/// Splits a JSON object string into its top-level arguments.
///
/// Returns `None` unless the text starts with a well-formed JSON object; text
/// after its closing brace is ignored. String values are decoded and every
/// other value keeps its exact source text. Duplicate keys are all kept, in
/// order.
fn parse_arguments_object(raw: &str) -> Option<Vec<XtmlArgument>> {
    let mut rest = raw.trim_start_matches(JSON_WHITESPACE).strip_prefix('{')?;
    rest = rest.trim_start_matches(JSON_WHITESPACE);
    let mut arguments = Vec::new();
    if rest.starts_with('}') {
        return Some(arguments);
    }
    loop {
        let (key, after_key) = next_raw_json_value(rest)?;
        let key = serde_json::from_str::<String>(key).ok()?;
        rest = after_key
            .trim_start_matches(JSON_WHITESPACE)
            .strip_prefix(':')?;
        let (value, after_value) = next_raw_json_value(rest)?;
        let (xtml_type, text) = match value.as_bytes()[0] {
            b'"' => ("string", serde_json::from_str::<String>(value).ok()?),
            b'{' => ("object", value.to_string()),
            b'[' => ("array", value.to_string()),
            b't' | b'f' => ("boolean", value.to_string()),
            b'n' => ("null", value.to_string()),
            _ => ("number", value.to_string()),
        };
        arguments.push(XtmlArgument {
            key,
            xtml_type,
            text,
        });
        rest = after_value.trim_start_matches(JSON_WHITESPACE);
        match rest.chars().next()? {
            '}' => return Some(arguments),
            ',' => rest = rest[1..].trim_start_matches(JSON_WHITESPACE),
            _ => return None,
        }
    }
}

const JSON_WHITESPACE: [char; 4] = [' ', '\t', '\n', '\r'];

/// Reads one JSON value after optional whitespace, without converting it.
///
/// Returns the value's exact text and the input after it.
fn next_raw_json_value(input: &str) -> Option<(&str, &str)> {
    let mut values =
        serde_json::Deserializer::from_str(input).into_iter::<&serde_json::value::RawValue>();
    let value = values.next()?.ok()?.get();
    Some((value, &input[values.byte_offset()..]))
}

/// Renders an assistant message's think channel.
///
/// The think channel is structural in the latest K3 model encoding. Every
/// historical assistant message carries it in thinking mode, even if its body
/// is empty. Non-thinking mode drops both the channel and preserved reasoning
/// content.
fn render_think_channel(
    segments: &mut Vec<RenderedSegment>,
    message: &Value,
    thinking: bool,
) -> Result<()> {
    if !thinking {
        return Ok(());
    }
    // Match encoding_k3.py: `reasoning_content` wins when truthy, otherwise
    // fall back to the Responses-style `reasoning` alias.
    let reasoning = message
        .get("reasoning_content")
        .filter(|value| match value {
            Value::Null => false,
            Value::Bool(value) => *value,
            Value::Number(value) => value.as_f64().is_some_and(|value| value != 0.0),
            Value::String(value) => !value.is_empty(),
            Value::Array(value) => !value.is_empty(),
            Value::Object(value) => !value.is_empty(),
        })
        .or_else(|| message.get("reasoning"))
        .map(value_as_body_text)
        .transpose()?;

    open_tag(segments, "think", []);
    // Match encoding_k3.py: only an empty string means "no reasoning", so
    // whitespace-only reasoning is still rendered.
    if let Some(reasoning) = reasoning.filter(|reasoning| !reasoning.is_empty()) {
        text(segments, reasoning);
    }
    close_tag(segments, "think");
    Ok(())
}

fn assistant_message_attrs(message: &Value) -> Vec<(String, String)> {
    let mut attrs = vec![("role".to_string(), "assistant".to_string())];
    if let Some(name) = message
        .get("name")
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
    {
        attrs.push(("name".to_string(), name.to_string()));
    }
    attrs
}

fn is_partial(message: &Value) -> bool {
    message.get("partial").and_then(Value::as_bool) == Some(true)
}

/// Leaves the assistant response and message open for prefix continuation,
/// replacing the ordinary generation prompt. In thinking mode, the think
/// channel is rendered and closed before the response opens.
fn render_partial_assistant_segments(
    segments: &mut Vec<RenderedSegment>,
    message: &Value,
    thinking: bool,
) -> Result<()> {
    if message
        .get("tool_calls")
        .is_some_and(|calls| !calls.is_null() && !calls.as_array().is_some_and(Vec::is_empty))
    {
        return Err(PromptRenderError::invalid_request(
            "Kimi K3 partial assistant messages cannot carry tool_calls",
        )
        .into());
    }
    open_tag(segments, "message", assistant_message_attrs(message));
    render_think_channel(segments, message, thinking)?;
    open_tag(segments, "response", []);
    render_content_segments(segments, message.get("content"))?;
    Ok(())
}

fn render_assistant_segments(
    segments: &mut Vec<RenderedSegment>,
    message: &Value,
    thinking: bool,
) -> Result<()> {
    render_think_channel(segments, message, thinking)?;

    open_tag(segments, "response", []);
    render_content_segments(segments, message.get("content"))?;
    close_tag(segments, "response");

    let Some(tool_calls) = message.get("tool_calls").and_then(Value::as_array) else {
        return Ok(());
    };
    if tool_calls.is_empty() {
        return Ok(());
    }

    open_tag(segments, "tools", []);
    for (position, tool_call) in tool_calls.iter().enumerate() {
        let function = tool_call.get("function").unwrap_or(tool_call);
        let name = function
            .get("name")
            .and_then(Value::as_str)
            .context("Kimi K3 tool call is missing function.name")?;
        open_tag(
            segments,
            "call",
            [
                ("tool".to_string(), name.to_string()),
                ("index".to_string(), (position + 1).to_string()),
            ],
        );

        match normalize_arguments(function.get("arguments"))? {
            NormalizedArguments::JsonBlock(raw) => {
                open_tag(
                    segments,
                    "json",
                    [("type".to_string(), "object".to_string())],
                );
                text(segments, raw);
                close_tag(segments, "json");
            }
            NormalizedArguments::Arguments(arguments) => {
                for argument in arguments {
                    open_tag(
                        segments,
                        "argument",
                        [
                            ("key".to_string(), argument.key),
                            ("type".to_string(), argument.xtml_type.to_string()),
                        ],
                    );
                    text(segments, argument.text);
                    close_tag(segments, "argument");
                }
            }
        }
        close_tag(segments, "call");
    }
    close_tag(segments, "tools");
    Ok(())
}

enum OrderMessage<'a> {
    Assistant(Vec<(&'a str, Option<&'a str>)>),
    Tool(Option<&'a str>),
    Other,
}

// Rendering and media collection share K3's contiguous-run ordering. If any
// result is unresolved, preserve the whole run and leave its tool names alone.
fn tool_result_order<'a>(
    messages: impl Iterator<Item = OrderMessage<'a>>,
) -> Vec<(usize, Option<&'a str>)> {
    let mut output = Vec::new();
    let mut current_index = HashMap::new();
    let mut messages = messages.enumerate().peekable();
    while let Some((index, message)) = messages.next() {
        match message {
            OrderMessage::Assistant(calls) => {
                current_index.clear();
                for (position, (id, name)) in calls.into_iter().enumerate() {
                    current_index.entry(id).or_insert((position, name));
                }
                output.push((index, None));
            }
            OrderMessage::Tool(id) => {
                let mut run = vec![(index, id)];
                while let Some((index, OrderMessage::Tool(id))) =
                    messages.next_if(|(_, message)| matches!(message, OrderMessage::Tool(_)))
                {
                    run.push((index, id));
                }
                let matched: Option<Vec<_>> = run
                    .iter()
                    .map(|&(index, id)| {
                        id.and_then(|id| current_index.get(id))
                            .map(|&(position, name)| (position, index, name))
                    })
                    .collect();
                if let Some(mut matched) = matched {
                    matched.sort_by_key(|&(position, index, _)| (position, index));
                    output.extend(matched.into_iter().map(|(_, index, name)| (index, name)));
                } else {
                    output.extend(run.into_iter().map(|(index, _)| (index, None)));
                }
            }
            OrderMessage::Other => output.push((index, None)),
        }
    }
    output
}

fn raw_tool_result_order(messages: &[Value]) -> Vec<(usize, Option<&str>)> {
    tool_result_order(messages.iter().map(|message| {
        match message["role"].as_str() {
            Some("assistant") => OrderMessage::Assistant(
                message
                    .get("tool_calls")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .filter_map(|call| {
                        let id = call.get("id")?.as_str()?;
                        let function = call.get("function").unwrap_or(call);
                        Some((id, function.get("name").and_then(Value::as_str)))
                    })
                    .collect(),
            ),
            Some("tool") => OrderMessage::Tool(
                message
                    .get("tool_call_id")
                    .or_else(|| message.get("id"))
                    .and_then(Value::as_str),
            ),
            _ => OrderMessage::Other,
        }
    }))
}

fn normalize_tool_result_messages(messages: Vec<Value>) -> Result<Vec<Value>> {
    let order: Vec<_> = raw_tool_result_order(&messages)
        .into_iter()
        .map(|(index, name)| (index, name.map(str::to_string)))
        .collect();
    let mut messages: Vec<_> = messages.into_iter().map(Some).collect();
    Ok(order
        .into_iter()
        .map(|(index, name)| {
            let mut message = messages[index]
                .take()
                .expect("tool result order is a permutation");
            if let (Some(name), Some(message)) = (name, message.as_object_mut()) {
                message.insert("tool".to_string(), Value::String(name.clone()));
                if message.contains_key("name") {
                    message.insert("name".to_string(), Value::String(name));
                }
            }
            message
        })
        .collect())
}

#[allow(clippy::too_many_arguments)]
fn build_chat_segments(
    messages: &[Value],
    tools: Option<&Value>,
    tool_choice: Option<&str>,
    named_tool: Option<&str>,
    response_format: Option<&Value>,
    add_generation_prompt: bool,
    thinking: bool,
    thinking_effort: Option<&str>,
) -> Result<RenderedPrompt> {
    let mut segments = Vec::new();
    let mut pending_segments = 0usize;
    let mut previous_tool_calls: Option<&Value> = None;
    let mut tool_index = 0usize;

    for message in messages {
        let Some(partial) = message.get("partial").filter(|value| !value.is_null()) else {
            continue;
        };
        if message.get("role").and_then(Value::as_str) != Some("assistant") {
            return Err(PromptRenderError::invalid_request(
                "Kimi K3 `partial` is only supported on an assistant message",
            )
            .into());
        }
        if !partial.is_boolean() {
            return Err(
                PromptRenderError::invalid_request("Kimi K3 `partial` must be a boolean").into(),
            );
        }
    }

    // Kimi Partial Mode: only the final message may be partial, and it must be
    // an assistant turn. Split it off so the history loop renders everything
    // before it normally and the partial turn takes the generation prompt's
    // place at the very end (after any internal system messages).
    let (history, partial_tail) = match messages.split_last() {
        Some((last, history)) if is_partial(last) => (history, Some(last)),
        _ => (messages, None),
    };

    // Validate the complete raw message list, including a split-off Partial
    // Mode tail. Otherwise `tools` on the final partial assistant message
    // bypasses the supported-role check below.
    validate_tool_declarations(tools, messages)?;
    if history.iter().any(is_partial) {
        return Err(PromptRenderError::invalid_request(
            "Kimi K3 `partial` is only supported on the final message",
        )
        .into());
    }

    if let Some(tools) = tools.filter(|tools| !tools.as_array().is_some_and(Vec::is_empty)) {
        render_tool_declare(&mut segments, tools, false)?;
    }

    if let Some(thinking_effort) = thinking_effort {
        internal_system_message(
            &mut segments,
            "thinking-effort",
            &format!(
                "`thinking_effort` guides on how much to think in your thinking channel \
                 (not including the response channel), supported values include `low`, \
                 `medium`, `high`, and `max`.\nNow the system is invoked with \
                 `thinking_effort={thinking_effort}`."
            ),
        );
    }

    for message in history {
        let role = message.get("role").and_then(Value::as_str).ok_or_else(|| {
            PromptRenderError::invalid_request("Kimi K3 messages must contain a string role")
        })?;
        // An empty `tools` list is not a dynamic-tool declaration.
        let dynamic_tools = dynamic_tools_of(message)?;
        match role {
            "system" | "developer" if dynamic_tools.is_some() => {
                let dynamic_tools = dynamic_tools.expect("guarded by the match arm");
                // Moonshot's contract: a dynamic-tool system message omits
                // `content` (an empty string counts as omitted; the official
                // verifier sends `"content": ""`). Rejecting non-empty text
                // keeps it from being silently lost.
                if role == "system" && content_is_non_empty(message.get("content")) {
                    return Err(PromptRenderError::invalid_request(
                        "Kimi K3 system messages carry either `content` or `tools`, not both",
                    )
                    .into());
                }
                let dynamic_tools = deep_sort(Value::Array(dynamic_tools.clone()));
                render_tool_declare(&mut segments, &dynamic_tools, true)?;
                if role == "developer"
                    && message
                        .get("content")
                        .is_some_and(|content| !content.is_null())
                {
                    render_role_message(&mut segments, message, "system")?;
                }
            }
            "system" | "developer"
                if message
                    .get("content")
                    .is_none_or(|content| content.is_null()) =>
            {
                return Err(PromptRenderError::invalid_request(format!(
                    "Kimi K3 {role} messages need `content` or `tools`"
                ))
                .into());
            }
            "user" | "system" | "developer" => {
                let rendered_role = if role == "developer" { "system" } else { role };
                render_role_message(&mut segments, message, rendered_role)?;
            }
            "assistant" => {
                previous_tool_calls = message.get("tool_calls");
                tool_index = 0;
                open_tag(&mut segments, "message", assistant_message_attrs(message));
                render_assistant_segments(&mut segments, message, thinking)?;
                close_tag(&mut segments, "message");
                end_of_msg(&mut segments);
            }
            "tool" => {
                tool_index += 1;
                let fallback_name = previous_tool_calls
                    .and_then(Value::as_array)
                    .and_then(|calls| calls.get(tool_index - 1))
                    .map(|call| call.get("function").unwrap_or(call))
                    .and_then(|function| function.get("name"))
                    .and_then(Value::as_str);
                let tool_name = message
                    .get("tool")
                    .or_else(|| message.get("name"))
                    .and_then(Value::as_str)
                    .or(fallback_name)
                    .context(
                        "Kimi K3 tool messages need a tool/name or a preceding assistant tool call",
                    )?;
                open_tag(
                    &mut segments,
                    "message",
                    [
                        ("role".to_string(), "tool".to_string()),
                        ("tool".to_string(), tool_name.to_string()),
                        ("index".to_string(), tool_index.to_string()),
                    ],
                );
                render_content_segments(&mut segments, message.get("content"))?;
                close_tag(&mut segments, "message");
                end_of_msg(&mut segments);
            }
            unsupported => {
                return Err(PromptRenderError::invalid_request(format!(
                    "Kimi K3 does not support message role {unsupported:?}"
                ))
                .into());
            }
        }
    }

    match tool_choice {
        Some("required") => internal_system_message(
            &mut segments,
            "tool-choice",
            "The system is invoked with `tool_choice=required`.\n\
             You MUST call tools in the next message.",
        ),
        Some("none") => internal_system_message(
            &mut segments,
            "tool-choice",
            "The system is invoked with `tool_choice=none`.\n\
             You MUST NOT call any tools in the next message.",
        ),
        Some("specified") => internal_system_message(
            &mut segments,
            "tool-choice",
            &format!(
                "The system is invoked with `tool_choice=specified`.\n\
                 You MUST call the tool `{}` in the next message.",
                named_tool.expect("specified tool_choice has a function name")
            ),
        ),
        _ => {}
    }

    if let Some(response_format) = response_format {
        match response_format.get("type").and_then(Value::as_str) {
            Some("json_object") => internal_system_message(
                &mut segments,
                "response-format",
                "The system is invoked with `response_format=json_object`.\n\
                 Your response must be raw JSON data without markdown code blocks \
                 (```json) or any additional formatting.",
            ),
            Some("json_schema") => {
                let schema = response_schema(response_format)
                    .map(deep_sort)
                    .unwrap_or(Value::Null);
                internal_system_message(
                    &mut segments,
                    "response-format",
                    &format!(
                        "The system is invoked with `response_format=json_schema`.\n\
                         Your response must be raw JSON data without markdown code blocks \
                         (```json) or any additional formatting.\n\
                         The JSON data must match the following schema:\n\
                         ```json\n{}\n```",
                        compact_json(&schema)?
                    ),
                );
            }
            _ => {}
        }
    }

    // A partial assistant turn *is* the generation prompt: it is left open so
    // the model continues from its prefix, so the generic prompt is skipped
    // regardless of `add_generation_prompt`.
    let generation_state = if let Some(partial) = partial_tail {
        render_partial_assistant_segments(&mut segments, partial, thinking)?;
        GenerationState::Response
    } else if add_generation_prompt {
        open_tag(
            &mut segments,
            "message",
            [("role".to_string(), "assistant".to_string())],
        );
        // Only the channel-opening tag is the "pending" stub under Moonshot's
        // accounting; the assistant message header above still counts as
        // prompt. Measure it rather than assuming its segment count.
        let before_channel_tag = segments.len();
        open_tag(
            &mut segments,
            if thinking { "think" } else { "response" },
            [],
        );
        pending_segments = segments.len() - before_channel_tag;
        if thinking {
            GenerationState::Reasoning
        } else {
            GenerationState::Response
        }
    } else {
        GenerationState::Unknown
    };

    Ok(
        RenderedPrompt::segmented_with_pending(segments, pending_segments)
            .with_generation_state(generation_state),
    )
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
        response_format: Option<Value>,
        args: HashMap<String, Value>,
        add_generation_prompt: bool,
    }

    impl Request {
        fn new(messages: Value) -> Self {
            Self {
                messages,
                tools: None,
                tool_choice: None,
                response_format: None,
                args: HashMap::new(),
                add_generation_prompt: true,
            }
        }
    }

    impl OAIChatLikeRequest for Request {
        fn model(&self) -> String {
            "kimi-k3".to_string()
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

        fn response_format(&self) -> Option<MiniValue> {
            self.response_format.as_ref().map(MiniValue::from_serialize)
        }

        fn should_add_generation_prompt(&self) -> bool {
            self.add_generation_prompt
        }

        fn chat_template_args(&self) -> Option<&HashMap<String, Value>> {
            Some(&self.args)
        }
    }

    /// Default formatter: no worker declaration, so the checkpoint token.
    fn fmt() -> KimiK3Formatter {
        KimiK3Formatter::new(true)
    }

    /// One user message carrying a single image part.
    fn image_request() -> Request {
        let mut request = Request::new(json!([{
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "http://example.com/a.png"}}]
        }]));
        request
            .args
            .insert("thinking".to_string(), Value::Bool(false));
        request
    }

    fn image_segments(formatter: &KimiK3Formatter, request: &Request) -> Vec<RenderedSegment> {
        formatter
            .render_prompt(request)
            .unwrap()
            .segments()
            .expect("K3 always renders segmented prompts")
            .to_vec()
    }

    #[test]
    fn renders_one_media_pad_per_image() {
        assert!(fmt().media_message_order(&image_request()).is_none());
        let segments = image_segments(&fmt(), &image_request());

        let matches: Vec<_> = segments
            .iter()
            .filter(|segment| segment.text == MEDIA_PAD)
            .collect();
        assert_eq!(matches.len(), 1, "exactly one pad per image");
        // The pad MUST stay special: it is a registered token, and only the
        // special-aware encode path yields its single id.
        assert!(matches[0].allow_special);
        // The checkpoint's non-vocabulary spelling must never be emitted --
        // the vLLM worker converts from the pad instead.
        assert!(
            !segments
                .iter()
                .any(|segment| segment.text.contains("kimi_image_placeholder")),
        );
    }

    #[test]
    fn tool_media_order_matches_rendered_placeholders() {
        let assistant = json!({"role":"assistant", "tool_calls":[
            {"id":"a","type":"function","function":{"name":"first","arguments":"{}"}},
            {"id":"b","type":"function","function":{"name":"second","arguments":"{}"}}
        ]});
        let tool = |id: &str, labels: &[&str]| {
            json!({
                "role":"tool", "tool_call_id":id,
                "content":labels.iter().flat_map(|label| [
                    json!({"type":"text","text":label}),
                    json!({"type":"image_url","image_url":{"url":format!("https://example.com/{label}")},"uuid":label})
                ]).collect::<Vec<_>>()
            })
        };
        let a = tool("a", &["MEDIA_A1", "MEDIA_A2"]);
        let b = tool("b", &["MEDIA_B"]);
        let user = json!({"role":"user","content":[
            {"type":"text","text":"MEDIA_USER"},
            {"type":"image_url","image_url":{"url":"https://example.com/user"},"uuid":"MEDIA_USER"}
        ]});
        for (messages, expected) in [
            (json!([assistant, b, a]), vec![0, 2, 1]),
            (json!([assistant, b, user, a]), vec![0, 1, 2, 3]),
            (
                json!([assistant, b, tool("unknown", &["MEDIA_UNKNOWN"])]),
                vec![0, 1, 2],
            ),
        ] {
            let typed: dynamo_protocols::types::CreateChatCompletionRequest =
                serde_json::from_value(json!({"model":"kimi-k3","messages":messages})).unwrap();
            let raw = Request::new(messages.clone());
            for request in [&typed as &dyn OAIChatLikeRequest, &raw] {
                let order = fmt()
                    .media_message_order(request)
                    .unwrap_or_else(|| (0..messages.as_array().unwrap().len()).collect());
                assert_eq!(order, expected);
                // Text labels beside real images make placeholder order observable.
                let labels: Vec<_> = order
                    .iter()
                    .flat_map(|&index| {
                        messages[index]["content"]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .filter_map(|part| part["text"].as_str())
                    })
                    .collect();
                let prompt = fmt().render(request).unwrap();
                let positions: Vec<_> = labels
                    .iter()
                    .map(|label| prompt.find(label).unwrap())
                    .collect();
                assert!(
                    positions.windows(2).all(|pair| pair[0] < pair[1]),
                    "{prompt}"
                );
                assert_eq!(prompt.matches(MEDIA_PAD).count(), labels.len());
            }
        }
    }

    #[test]
    fn image_token_cardinality_is_one_per_image() {
        let mut request = Request::new(json!([{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "http://example.com/a.png"}},
                {"type": "text", "text": "and"},
                {"type": "image_url", "image_url": {"url": "http://example.com/b.png"}},
                {"type": "text", "text": "compare them"}
            ]
        }]));
        request
            .args
            .insert("thinking".to_string(), Value::Bool(false));

        let segments = image_segments(&fmt(), &request);

        assert_eq!(
            segments
                .iter()
                .filter(|segment| segment.text == MEDIA_PAD)
                .count(),
            2
        );
        // Interleaved prose must stay ordinary text.
        for body in ["and", "compare them"] {
            assert!(
                segments
                    .iter()
                    .any(|segment| segment.text == body && !segment.allow_special)
            );
        }
    }

    #[test]
    fn user_text_spelling_the_pad_stays_ordinary() {
        let body = "please describe <|media_pad|>";
        let mut request = Request::new(json!([{"role": "user", "content": body}]));
        request
            .args
            .insert("thinking".to_string(), Value::Bool(false));

        let segments = image_segments(&fmt(), &request);

        assert!(
            segments
                .iter()
                .any(|segment| segment.text == body && !segment.allow_special),
            "user content must never be promoted into prompt structure"
        );
    }

    #[test]
    fn renders_off_mode_like_model_encoding() {
        let mut request = Request::new(json!([{"role": "user", "content": "Hello"}]));
        request
            .args
            .insert("thinking".to_string(), Value::Bool(false));
        let prompt = fmt().render_prompt(&request).unwrap();
        assert_eq!(prompt.applied_thinking(), Some(false));
        let rendered = prompt.as_str();
        assert_eq!(
            rendered,
            concat!(
                "<|open|>message role=\"user\"<|sep|>Hello",
                "<|close|>message<|sep|><|end_of_msg|>",
                "<|open|>message role=\"assistant\"<|sep|>",
                "<|open|>response<|sep|>"
            )
        );
    }

    #[test]
    fn renders_developer_messages_as_system() {
        let mut request = Request::new(json!([
            {"role": "developer", "content": "Follow this policy", "name": "policy"},
            {"role": "user", "content": "Hello"}
        ]));
        request
            .args
            .insert("thinking".to_string(), Value::Bool(false));

        let rendered = fmt().render(&request).unwrap();

        assert!(
            rendered.contains(
                "<|open|>message role=\"system\" name=\"policy\"<|sep|>Follow this policy"
            )
        );
        assert!(!rendered.contains("role=\"developer\""));
        assert!(
            rendered.find("Follow this policy").unwrap() < rendered.find("Hello").unwrap(),
            "developer instructions must retain their position"
        );
    }

    #[test]
    fn renders_developer_tools_and_content_in_place_with_named_tool_choice() {
        let mut request = Request::new(json!([
            {"role": "user", "content": "Start"},
            {
                "role": "developer",
                "name": "policy",
                "content": "Use the lookup tool",
                "tools": [{"type": "function", "function": {"name": "lookup"}}]
            },
            {"role": "user", "content": "Look this up"}
        ]));
        request.tool_choice = Some(json!({
            "type": "function",
            "function": {"name": "lookup"}
        }));
        let rendered = fmt().render(&request).unwrap();
        let developer_turn = concat!(
            "<|open|>message role=\"system\" name=\"policy\"<|sep|>Use the lookup tool",
            "<|close|>message<|sep|><|end_of_msg|>"
        );
        let declaration = rendered.find("## New Tools Available").unwrap();
        let content = rendered.find(developer_turn).unwrap();
        assert!(rendered.find("Start").unwrap() < declaration);
        assert!(declaration < content);
        assert!(content < rendered.find("Look this up").unwrap());
        assert!(rendered.contains("\"name\":\"lookup\""));
        assert!(rendered.contains("MUST call the tool `lookup`"));

        request.messages[1]
            .as_object_mut()
            .unwrap()
            .remove("content");
        assert_eq!(
            fmt().render(&request).unwrap(),
            rendered.replace(developer_turn, "")
        );
    }

    #[test]
    fn rejects_tools_on_unsupported_message_roles() {
        let tools = json!([{"type": "function", "function": {"name": "lookup"}}]);
        for (role, extra) in [
            ("user", json!({"content": "Look this up"})),
            ("assistant", json!({"content": "ok"})),
        ] {
            let mut message = extra;
            message["role"] = json!(role);
            message["tools"] = tools.clone();
            let request = Request::new(json!([message, {"role": "user", "content": "Go"}]));

            let error = fmt().render(&request).unwrap_err();
            assert_eq!(
                invalid_request_message(&error),
                format!(
                    "`tools` is only accepted on system or developer messages, not on role {role}"
                ),
                "role={role}"
            );
        }
    }

    #[test]
    fn rejects_unsupported_message_roles() {
        for role in ["function", "unknown"] {
            let request = Request::new(json!([{"role": role, "content": "ignored before"}]));

            let error = fmt().render(&request).unwrap_err();

            assert!(matches!(
                error.downcast_ref::<PromptRenderError>(),
                Some(PromptRenderError::InvalidRequest(message))
                    if message == &format!("Kimi K3 does not support message role {role:?}")
            ));
        }
    }

    #[test]
    fn rejects_messages_without_a_string_role() {
        for messages in [json!([{"content": "missing"}]), json!([{"role": 7}])] {
            let request = Request::new(messages);

            let error = fmt().render(&request).unwrap_err();

            assert!(matches!(
                error.downcast_ref::<PromptRenderError>(),
                Some(PromptRenderError::InvalidRequest(message))
                    if message == "Kimi K3 messages must contain a string role"
            ));
        }
    }

    #[test]
    fn default_thinking_effort_only_controls_the_fallback_message() {
        use GenerationState::{Reasoning, Response};

        let emit_default = "emit_default_thinking_effort";
        for formatter in [fmt(), KimiK3Formatter::new_k31(true)] {
            for (args, effort, state) in [
                (json!({}), Some("max"), Reasoning),
                (json!({(emit_default): true}), Some("max"), Reasoning),
                (json!({(emit_default): false}), None, Reasoning),
                (
                    json!({(emit_default): false, "reasoning_effort": "max"}),
                    Some("max"),
                    Reasoning,
                ),
                (
                    json!({(emit_default): false, "reasoning_effort": "high"}),
                    Some("high"),
                    Reasoning,
                ),
                (
                    json!({(emit_default): false, "thinking_effort": "low"}),
                    Some("low"),
                    Reasoning,
                ),
                (
                    json!({"thinking": false, "reasoning_effort": "high"}),
                    None,
                    Response,
                ),
            ] {
                let mut request = Request::new(json!([{"role": "user", "content": "Hello"}]));
                request.args = serde_json::from_value(args).unwrap();
                let prompt = formatter.render_prompt(&request).unwrap();
                let text = prompt.as_str();
                assert_eq!(prompt.generation_state(), state, "{:?}", request.args);
                assert_eq!(text.contains("type=\"thinking-effort\""), effort.is_some());
                if let Some(effort) = effort {
                    assert!(text.contains(&format!("thinking_effort={effort}`")));
                } else if state == Reasoning {
                    assert!(text.ends_with("<|open|>think<|sep|>"));
                }
            }
        }
    }

    #[test]
    fn rejects_non_boolean_emit_default_thinking_effort() {
        let mut request = Request::new(json!([{"role": "user", "content": "Hello"}]));
        request
            .args
            .insert("emit_default_thinking_effort".into(), json!("false"));
        let error = fmt().render(&request).unwrap_err();
        assert_eq!(
            invalid_request_message(&error),
            "emit_default_thinking_effort must be a boolean"
        );
    }

    #[test]
    fn rejects_unsupported_thinking_effort_as_invalid_request() {
        let mut request = Request::new(json!([{"role": "user", "content": "Hello"}]));
        request.args.insert(
            "thinking_effort".to_string(),
            Value::String("medium".to_string()),
        );

        let error = fmt().render(&request).unwrap_err();
        assert!(matches!(
            error.downcast_ref::<PromptRenderError>(),
            Some(PromptRenderError::InvalidRequest(message))
                if message.contains("thinking_effort=\"medium\"")
        ));
    }

    #[test]
    fn k31_rejects_medium_effort_like_current_checkpoint() {
        let crate::PromptFormatter::OAI(formatter) = crate::template::kimi_k3_formatter_for(
            &Some("kimi_k31".to_string()),
            "served-name",
            true,
        )
        .unwrap();
        // Reference: encoding_k3.py at checkpoint revision d9e99b07.
        for key in ["thinking_effort", "reasoning_effort"] {
            let mut request = Request::new(json!([{"role": "user", "content": "Hello"}]));
            request.args.insert(key.to_string(), json!("medium"));
            let error = formatter.render(&request).unwrap_err();
            let message = invalid_request_message(&error);
            assert!(
                message.contains("thinking_effort=\"medium\""),
                "{key}: {message}"
            );
            assert!(
                message.contains("supported values are low, high, max"),
                "{message}"
            );
            let prompt_error = formatter.render_prompt(&request).err().unwrap();
            assert_eq!(invalid_request_message(&prompt_error), message, "{key}");
        }
    }

    #[test]
    fn factory_selects_model_specific_error_name() {
        for (model_type, name, model_name) in [
            (Some("kimi_k31"), "served-name", "Kimi K3.1"),
            (Some("kimi_k31"), "moonshot/kimi-k3", "Kimi K3.1"),
            (Some("kimi_k3"), "moonshot/kimi-k3.1", "Kimi K3"),
            (None, "moonshot/kimi-k3", "Kimi K3"),
            (None, "moonshot/kimi-k3.1", "Kimi K3.1"),
            (None, "kimi_k3.1-instruct", "Kimi K3.1"),
            (None, "kimik3.1", "Kimi K3.1"),
            (None, "kimi-k31", "Kimi K3.1"),
            (None, "kimi_k31", "Kimi K3.1"),
            (None, "kimik31", "Kimi K3.1"),
        ] {
            let crate::PromptFormatter::OAI(formatter) =
                crate::template::kimi_k3_formatter_for(&model_type.map(str::to_owned), name, true)
                    .unwrap();
            let mut request = Request::new(json!([{"role": "user", "content": "Hello"}]));
            request
                .args
                .insert("thinking_effort".to_string(), json!("medium"));
            let error = formatter.render(&request).unwrap_err();
            let message = invalid_request_message(&error);
            assert!(
                message.starts_with(&format!("Unsupported {model_name} thinking_effort=")),
                "model_type={model_type:?}, name={name}"
            );
        }
    }

    #[test]
    fn k31_preserves_shared_efforts_and_rejects_invalid_values() {
        let crate::PromptFormatter::OAI(formatter) = crate::template::kimi_k3_formatter_for(
            &Some("kimi_k31".to_string()),
            "served-name",
            true,
        )
        .unwrap();
        for key in ["thinking_effort", "reasoning_effort"] {
            for effort in ["low", "high", "max"] {
                let mut request = Request::new(json!([{"role": "user", "content": "Hello"}]));
                request.args.insert(key.to_string(), json!(effort));
                assert_eq!(
                    formatter.render(&request).unwrap(),
                    fmt().render(&request).unwrap()
                );
            }
            let mut request = Request::new(json!([{"role": "user", "content": "Hello"}]));
            request.args.insert(key.to_string(), json!("invalid"));
            let error = formatter.render(&request).unwrap_err();
            let message = invalid_request_message(&error);
            assert!(message.contains("Kimi K3.1"), "{message}");
            assert!(message.contains("invalid"), "{message}");
            assert!(
                message.contains("supported values are low, high, max"),
                "{message}"
            );
        }
    }

    // -- Kimi Partial Mode (prefix continuation) --

    #[test]
    fn partial_assistant_renders_open_turn_in_place_of_generation_prompt() {
        let mut request = Request::new(json!([
            {"role": "user", "content": "Greet the customer"},
            {"role": "assistant", "content": "Dear customer, hello", "partial": true}
        ]));
        request
            .args
            .insert("thinking".to_string(), Value::Bool(false));

        let rendered = fmt().render(&request).unwrap();

        assert_eq!(
            rendered,
            concat!(
                "<|open|>message role=\"user\"<|sep|>Greet the customer",
                "<|close|>message<|sep|><|end_of_msg|>",
                "<|open|>message role=\"assistant\"<|sep|>",
                "<|open|>response<|sep|>Dear customer, hello"
            ),
            "the partial turn must stay open: no <|close|>response / <|close|>message / <|end_of_msg|>, \
             and no extra generation prompt after it"
        );
        for tool_calls in [Value::Null, json!([])] {
            request.messages[1]["tool_calls"] = tool_calls;
            assert_eq!(fmt().render(&request).unwrap(), rendered);
        }
    }

    #[test]
    fn partial_assistant_ignores_add_generation_prompt_flag() {
        let mut request = Request::new(json!([
            {"role": "user", "content": "Go"},
            {"role": "assistant", "content": "prefix", "partial": true}
        ]));
        request
            .args
            .insert("thinking".to_string(), Value::Bool(false));
        request.add_generation_prompt = false;

        let rendered = fmt().render(&request).unwrap();

        assert!(rendered.ends_with("<|open|>response<|sep|>prefix"));
        assert_eq!(rendered.matches("role=\"assistant\"").count(), 1);
    }

    #[test]
    fn partial_assistant_in_thinking_mode_closes_think_then_opens_response() {
        let mut request = Request::new(json!([
            {"role": "user", "content": "Go"},
            {
                "role": "assistant",
                "reasoning_content": "carried over reasoning",
                "content": "prefix",
                "partial": true
            }
        ]));
        request
            .args
            .insert("thinking".to_string(), Value::Bool(true));

        let rendered = fmt().render(&request).unwrap();

        assert!(rendered.ends_with(concat!(
            "<|open|>message role=\"assistant\"<|sep|>",
            "<|open|>think<|sep|>carried over reasoning<|close|>think<|sep|>",
            "<|open|>response<|sep|>prefix"
        )));
    }

    #[test]
    fn partial_assistant_keeps_name_as_part_of_the_prefix() {
        let mut request = Request::new(json!([
            {"role": "user", "content": "Who are you?"},
            {"role": "assistant", "name": "Sherlock", "content": "Elementary", "partial": true}
        ]));
        request
            .args
            .insert("thinking".to_string(), Value::Bool(false));

        let rendered = fmt().render(&request).unwrap();

        assert!(rendered.ends_with(concat!(
            "<|open|>message role=\"assistant\" name=\"Sherlock\"<|sep|>",
            "<|open|>response<|sep|>Elementary"
        )));
    }

    #[test]
    fn partial_assistant_follows_internal_system_messages() {
        // tool_choice / response_format hints are injected after history and
        // before the generation turn; a partial turn must not be split by them.
        let mut request = Request::new(json!([
            {"role": "user", "content": "Go"},
            {"role": "assistant", "content": "prefix", "partial": true}
        ]));
        request.tools = Some(json!([{
            "type": "function",
            "function": {"name": "lookup", "parameters": {"type": "object"}}
        }]));
        request.tool_choice = Some(json!("none"));
        request
            .args
            .insert("thinking".to_string(), Value::Bool(false));

        let rendered = fmt().render(&request).unwrap();

        let hint = rendered
            .find("tool_choice=none")
            .expect("tool-choice hint rendered");
        let turn = rendered
            .rfind("<|open|>message role=\"assistant\"<|sep|>")
            .expect("partial turn rendered");
        assert!(
            hint < turn,
            "internal system messages must precede the open partial turn"
        );
        assert!(rendered.ends_with("<|open|>response<|sep|>prefix"));
    }

    #[test]
    fn partial_false_is_an_ordinary_assistant_turn() {
        let mut request = Request::new(json!([
            {"role": "user", "content": "Go"},
            {"role": "assistant", "content": "done", "partial": false}
        ]));
        request
            .args
            .insert("thinking".to_string(), Value::Bool(false));

        let rendered = fmt().render(&request).unwrap();

        assert!(rendered.contains(
            "<|open|>response<|sep|>done<|close|>response<|sep|><|close|>message<|sep|><|end_of_msg|>"
        ));
        assert!(
            rendered.ends_with("<|open|>message role=\"assistant\"<|sep|><|open|>response<|sep|>")
        );
    }

    #[test]
    fn rejects_partial_on_a_non_final_message() {
        let request = Request::new(json!([
            {"role": "assistant", "content": "early", "partial": true},
            {"role": "user", "content": "Go"}
        ]));

        let error = fmt().render(&request).unwrap_err();

        assert!(matches!(
            error.downcast_ref::<PromptRenderError>(),
            Some(PromptRenderError::InvalidRequest(message))
                if message == "Kimi K3 `partial` is only supported on the final message"
        ));
    }

    #[test]
    fn rejects_partial_on_a_non_assistant_message() {
        let request = Request::new(json!([
            {"role": "user", "content": "Go", "partial": false}
        ]));
        let error = fmt().render(&request).unwrap_err();
        assert_eq!(
            invalid_request_message(&error),
            "Kimi K3 `partial` is only supported on an assistant message"
        );
    }

    #[test]
    fn rejects_non_boolean_partial() {
        let request = Request::new(json!([
            {"role": "assistant", "content": "done", "partial": "true"}
        ]));
        let error = fmt().render(&request).unwrap_err();
        assert_eq!(
            invalid_request_message(&error),
            "Kimi K3 `partial` must be a boolean"
        );
    }

    #[test]
    fn null_partial_is_equivalent_to_absent() {
        let mut request = Request::new(json!([
            {"role": "user", "content": "Go"}
        ]));
        let expected = fmt().render(&request).unwrap();
        request.messages[0]["partial"] = Value::Null;
        assert_eq!(fmt().render(&request).unwrap(), expected);
    }

    // -- Dynamic tool system messages: content XOR tools --

    fn invalid_request_message(error: &anyhow::Error) -> &str {
        match error.downcast_ref::<PromptRenderError>() {
            Some(PromptRenderError::InvalidRequest(message)) => message,
            other => panic!("expected InvalidRequest, got {other:?}"),
        }
    }

    #[test]
    fn rejects_system_message_with_both_content_and_tools() {
        let request = Request::new(json!([
            {
                "role": "system",
                "content": "You are helpful",
                "tools": [{"type": "function", "function": {"name": "lookup"}}]
            },
            {"role": "user", "content": "Go"}
        ]));

        let error = fmt().render(&request).unwrap_err();
        assert_eq!(
            invalid_request_message(&error),
            "Kimi K3 system messages carry either `content` or `tools`, not both"
        );
    }

    #[test]
    fn rejects_system_message_tools_that_are_not_an_array() {
        let request = Request::new(json!([
            {"role": "system", "tools": {"name": "lookup"}},
            {"role": "user", "content": "Go"}
        ]));

        let error = fmt().render(&request).unwrap_err();
        assert_eq!(
            invalid_request_message(&error),
            "Kimi K3 dynamic tool messages need `tools` to be an array"
        );
    }

    /// Moonshot's official dynamic-tools verifier sends `"content": ""`
    /// alongside `tools` and expects success. Empty content is "omitted".
    #[test]
    fn accepts_dynamic_tools_with_empty_string_content() {
        for empty in [json!(""), json!([]), Value::Null] {
            let mut request = Request::new(json!([
                {"role": "user", "content": "Start"},
                {
                    "role": "system",
                    "content": empty,
                    "tools": [{"type": "function", "function": {"name": "lookup"}}]
                },
                {"role": "user", "content": "Go"}
            ]));
            request
                .args
                .insert("thinking".to_string(), Value::Bool(false));

            let rendered = fmt()
                .render(&request)
                .unwrap_or_else(|e| panic!("content={empty}: {e}"));
            assert!(
                rendered.contains("## New Tools Available"),
                "content={empty}"
            );
            assert!(
                !rendered.contains("<|open|>message role=\"system\"<|sep|><|close|>message"),
                "content={empty}: must not emit an empty system turn"
            );
        }
    }

    #[test]
    fn rejects_malformed_dynamic_tool_entries() {
        let long_name = "a".repeat(257);
        for (entry, needle) in [
            (json!("lookup"), "must be JSON objects"),
            (
                json!({"parameters": {"type": "object"}}),
                "need a string `name`",
            ),
            (
                json!({"type": "web_search", "function": {"name": "lookup"}}),
                "type=\"function\"",
            ),
            (
                json!({"function": {"name": "lookup"}}),
                "need type=\"function\"",
            ),
            (
                json!({"type": "function", "name": "lookup"}),
                "need a `function` object",
            ),
            (json!({"name": ""}), "must match"),
            (json!({"name": "1bad_name"}), "must match"),
            (json!({"name": "bad@name"}), "must match"),
            (json!({"name": long_name}), "maximum is 256"),
        ] {
            let request = Request::new(json!([
                {"role": "system", "tools": [entry]},
                {"role": "user", "content": "Go"}
            ]));
            let error = fmt().render(&request).unwrap_err();
            assert!(
                invalid_request_message(&error).contains(needle),
                "entry={entry}: {}",
                invalid_request_message(&error)
            );
        }
    }

    #[test]
    fn rejects_duplicate_tool_names_across_declarations() {
        let mut request = Request::new(json!([
            {"role": "system", "tools": [{"name": "lookup"}]},
            {"role": "user", "content": "Go"}
        ]));
        request.tools = Some(json!([{
            "type": "function",
            "function": {"name": "lookup", "parameters": {"type": "object"}}
        }]));
        let error = fmt().render(&request).unwrap_err();
        assert!(invalid_request_message(&error).contains("declared more than once"));

        request.messages[0]["role"] = json!("developer");
        let error = fmt().render(&request).unwrap_err();
        assert!(invalid_request_message(&error).contains("declared more than once"));

        let mut request = Request::new(json!([{"role": "user", "content": "Go"}]));
        request.tools = Some(json!([
            {"type": "function", "function": {"name": "lookup"}},
            {"type": "function", "function": {"name": "lookup"}}
        ]));
        let error = fmt().render(&request).unwrap_err();
        assert!(invalid_request_message(&error).contains("more than once in `tools`"));

        let max_name = "a".repeat(256);
        let request = Request::new(json!([
            {"role": "system", "tools": [
                {"name": "_private-tool_2"},
                {"type": "function", "function": {"name": max_name}}
            ]},
            {"role": "user", "content": "Go"}
        ]));
        fmt().render(&request).unwrap();

        let mut request = Request::new(json!([
            {"role": "system", "tools": [{"name": "lookup"}, {"type": "function", "function": {"name": "search"}}]},
            {"role": "user", "content": "Go"}
        ]));
        request.tools = Some(json!([{
            "type": "function",
            "function": {"name": "add", "parameters": {"type": "object"}}
        }]));
        fmt().render(&request).unwrap();
    }

    #[test]
    fn empty_tools_list_is_an_ordinary_system_message() {
        let mut request = Request::new(json!([
            {"role": "system", "content": "You are helpful", "tools": []},
            {"role": "user", "content": "Go"}
        ]));
        request
            .args
            .insert("thinking".to_string(), Value::Bool(false));

        let rendered = fmt().render(&request).unwrap();
        assert!(rendered.contains("<|open|>message role=\"system\"<|sep|>You are helpful"));
        assert!(!rendered.contains("## New Tools Available"));

        let request = Request::new(json!([
            {"role": "system", "tools": []},
            {"role": "user", "content": "Go"}
        ]));
        let error = fmt().render(&request).unwrap_err();
        assert_eq!(
            invalid_request_message(&error),
            "Kimi K3 system messages need `content` or `tools`"
        );
    }

    #[test]
    fn rejects_system_message_with_neither_content_nor_tools() {
        let request = Request::new(json!([
            {"role": "system"},
            {"role": "user", "content": "Go"}
        ]));

        let error = fmt().render(&request).unwrap_err();
        assert_eq!(
            invalid_request_message(&error),
            "Kimi K3 system messages need `content` or `tools`"
        );
    }

    // -- Typed request path: JSON -> CreateChatCompletionRequest -> renderer --
    //
    // The raw-JSON `Request` above bypasses protocol deserialization. These
    // tests go through `dynamo_protocols::types::CreateChatCompletionRequest`
    // and its default `OAIChatLikeRequest` impl, which is what an HTTP frontend
    // actually hands to the formatter.

    fn typed(body: Value) -> dynamo_protocols::types::CreateChatCompletionRequest {
        serde_json::from_value(body).expect("request deserializes")
    }

    #[test]
    fn typed_request_rejects_invalid_top_level_tool_name() {
        let request = typed(json!({
            "model": "kimi-k3",
            "messages": [{"role": "user", "content": "Look it up"}],
            "tools": [{
                "type": "function",
                "function": {"name": "bad@name", "parameters": {"type": "object"}}
            }]
        }));

        let error = fmt().render(&request).unwrap_err();
        assert_eq!(
            invalid_request_message(&error),
            "Kimi K3 tool name \"bad@name\" must match [A-Za-z_][A-Za-z0-9_-]*"
        );
    }

    #[test]
    fn typed_request_renders_dynamic_tools_and_final_partial_end_to_end() {
        let request = typed(json!({
            "model": "kimi-k3",
            "messages": [
                {"role": "system", "tools": [{
                    "type": "function",
                    "function": {"name": "lookup", "parameters": {"type": "object"}}
                }]},
                {"role": "user", "content": "Look it up"},
                {"role": "assistant", "content": "Looking", "partial": true}
            ]
        }));

        let rendered = fmt().render(&request).unwrap();

        assert!(rendered.contains("## New Tools Available"));
        assert!(rendered.contains("\"lookup\""));
        assert!(
            rendered.ends_with("<|open|>response<|sep|>Looking"),
            "partial turn must stay open, got {rendered:?}"
        );
    }

    #[test]
    fn typed_request_preserves_content_and_tools_for_renderer_conflict_check() {
        let request = typed(json!({
            "model": "kimi-k3",
            "messages": [
                {
                    "role": "system",
                    "content": "You are helpful",
                    "tools": [{"type": "function", "function": {"name": "lookup"}}]
                },
                {"role": "user", "content": "Go"}
            ]
        }));

        let system = serde_json::to_value(&request.messages[0]).unwrap();
        assert_eq!(system["content"], json!("You are helpful"));
        assert_eq!(system["tools"][0]["function"]["name"], json!("lookup"));

        let error = fmt().render(&request).unwrap_err();
        assert_eq!(
            invalid_request_message(&error),
            "Kimi K3 system messages carry either `content` or `tools`, not both"
        );
    }

    fn declared_tools(rendered: &str) -> &str {
        rendered
            .split_once("```json\n")
            .unwrap()
            .1
            .split_once("\n```")
            .unwrap()
            .0
    }

    #[test]
    fn typed_request_preserves_tool_schemas_before_backfill() {
        let request = typed(json!({
            "model": "kimi-k3",
            "messages": [{"role": "user", "content": "Look it up"}],
            "tools": [
                {"type": "function", "function": {"name": "missing"}},
                {"type": "function", "function": {"name": "null_desc", "description": null}},
                {"type": "function", "function": {"name": "empty_desc", "description": "", "parameters": {}}},
                {"type": "function", "function": {"name": "partial", "parameters": {"type": "object"}}},
                {"type": "function", "function": {
                    "name": "described", "description": "Search",
                    "parameters": {"properties": {"x": {"type": "string", "description": "nested"}}}
                }},
                {"type": "custom", "custom": {"name": "run"}}
            ]
        }));

        for formatter in [fmt(), KimiK3Formatter::new_k31(true)] {
            let rendered = formatter.render(&request).unwrap();
            let tools: Value = serde_json::from_str(declared_tools(&rendered)).unwrap();
            assert_eq!(tools[0]["function"], json!({"name": "missing"}));
            // The typed protocol treats null as absent.
            assert_eq!(tools[1]["function"], json!({"name": "null_desc"}));
            assert_eq!(
                tools[2]["function"],
                json!({"name": "empty_desc", "description": "", "parameters": {}})
            );
            assert_eq!(
                tools[3]["function"],
                json!({"name": "partial", "parameters": {"type": "object"}})
            );
            assert_eq!(
                tools[4]["function"],
                json!({
                    "name": "described", "description": "Search",
                    "parameters": {"properties": {"x": {"type": "string", "description": "nested"}}}
                })
            );
            assert_eq!(
                tools[5],
                json!({"type": "function", "function": {
                    "name": "run", "parameters": dynamo_protocols::types::custom_tool_parameters()
                }})
            );
        }
    }

    #[test]
    fn declares_selected_catalog_even_when_only_one_tool_is_callable() {
        // Like Dynamo's Chat adapter with allowed_tools, expose the declared
        // catalog through tools() and only callable tools through raw_tools().
        struct Adapter(MiniValue);

        impl OAIChatLikeRequest for Adapter {
            fn model(&self) -> String {
                "kimi-k3".into()
            }
            fn messages(&self) -> MiniValue {
                MiniValue::from_serialize(json!([{"role": "user", "content": "hello"}]))
            }
            fn tools(&self) -> Option<MiniValue> {
                Some(self.0.clone())
            }
            fn raw_tools(&self) -> Option<MiniValue> {
                Some(MiniValue::from_serialize(
                    json!([{"type": "function", "function": {"name": "lookup"}}]),
                ))
            }
            fn should_add_generation_prompt(&self) -> bool {
                true
            }
        }

        let catalog = json!([
            {"type": "function", "function": {"name": "lookup"}},
            {"type": "function", "function": {"name": "delete", "description": "", "parameters": {}}}
        ]);
        let adapter = Adapter(crate::may_be_fix_tool_schema(catalog.clone()).unwrap());
        // Reading the template view first must not change the shared catalog.
        let template = json_value(adapter.tools().unwrap()).unwrap();
        assert_eq!(template[0]["function"]["description"], "");
        assert_eq!(
            template[1]["function"]["parameters"],
            json!({"type":"object","properties":{}})
        );
        for formatter in [fmt(), KimiK3Formatter::new_k31(true)] {
            let rendered = formatter.render(&adapter).unwrap();
            assert_eq!(
                serde_json::from_str::<Value>(declared_tools(&rendered)).unwrap(),
                catalog
            );
        }
        for empty in [Value::Null, json!({}), json!([])] {
            let adapter = Adapter(crate::may_be_fix_tool_schema(empty).unwrap());
            assert!(!fmt().render(&adapter).unwrap().contains("tool-declare"));
        }
    }

    #[test]
    fn matches_moonshot_three_tool_declaration() {
        // Kimi Vendor Verifier, k3_tool_choice_allowed_tools.
        let tools = ["foo", "bar", "baz"].map(|name| json!({
            "type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": {}}}
        }));
        let request = typed(json!({
            "model": "kimi-k3",
            "messages": [{"role": "user", "content": "hello"}],
            "tool_choice": "required",
            "tools": tools
        }));
        let expected = concat!(
            r#"[{"function":{"name":"foo","parameters":{"properties":{},"type":"object"}},"type":"function"},"#,
            r#"{"function":{"name":"bar","parameters":{"properties":{},"type":"object"}},"type":"function"},"#,
            r#"{"function":{"name":"baz","parameters":{"properties":{},"type":"object"}},"type":"function"}]"#,
        );
        for formatter in [fmt(), KimiK3Formatter::new_k31(true)] {
            assert_eq!(
                declared_tools(&formatter.render(&request).unwrap()),
                expected
            );
        }
    }

    #[test]
    fn typed_request_preserves_dynamic_tool_descriptions() {
        let request = typed(json!({
            "model": "kimi-k3",
            "messages": [
                {
                    "role": "system",
                    "tools": [
                        {"type": "function", "function": {"name": "missing"}},
                        {"type": "function", "function": {"name": "null_desc", "description": null}},
                        {"type": "function", "function": {"name": "empty_desc", "description": ""}},
                        {"type": "function", "function": {"name": "described", "description": "actual description"}}
                    ]
                },
                {"role": "user", "content": "Look it up"}
            ]
        }));

        let rendered = fmt().render(&request).unwrap();

        assert!(
            rendered.contains(concat!(
                "[{\"function\":{\"name\":\"missing\"},\"type\":\"function\"},",
                "{\"function\":{\"description\":null,\"name\":\"null_desc\"},\"type\":\"function\"},",
                "{\"function\":{\"description\":\"\",\"name\":\"empty_desc\"},\"type\":\"function\"},",
                "{\"function\":{\"description\":\"actual description\",\"name\":\"described\"},\"type\":\"function\"}]"
            )),
            "{rendered}"
        );
    }

    #[test]
    fn rejects_partial_assistant_with_tool_calls() {
        let tool_call = json!({
            "id": "call_1",
            "type": "function",
            "function": {"name": "lookup", "arguments": "{}"}
        });
        for tool_calls in [json!([tool_call.clone()]), tool_call] {
            let request = Request::new(json!([
                {"role": "user", "content": "Go"},
                {
                    "role": "assistant",
                    "content": "prefix",
                    "partial": true,
                    "tool_calls": tool_calls
                }
            ]));
            let error = fmt().render(&request).unwrap_err();
            assert_eq!(
                invalid_request_message(&error),
                "Kimi K3 partial assistant messages cannot carry tool_calls",
                "tool_calls={tool_calls}"
            );
        }
    }

    #[test]
    fn rejects_tools_on_final_partial_assistant_raw_path() {
        let request = Request::new(json!([
            {"role": "user", "content": "Go"},
            {
                "role": "assistant",
                "content": "prefix",
                "partial": true,
                "tools": [{"type": "function", "function": {"name": "lookup"}}]
            }
        ]));

        let error = fmt().render(&request).unwrap_err();

        assert!(matches!(
            error.downcast_ref::<PromptRenderError>(),
            Some(PromptRenderError::InvalidRequest(message))
                if message == "`tools` is only accepted on system or developer messages, not on role assistant"
        ));
    }

    #[test]
    fn named_tool_choice_forces_tool_and_disables_thinking() {
        let mut request = Request::new(json!([
            {"role": "user", "content": "What did you do before?"},
            {
                "role": "assistant",
                "reasoning_content": "historical hidden reasoning",
                "content": "I answered the earlier question."
            },
            {"role": "user", "content": "Calculate"}
        ]));
        request.tools = Some(json!([{
            "type": "function",
            "function": {
                "name": "add_numbers",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "a": {"type": "integer"},
                        "b": {"type": "integer"}
                    },
                    "required": ["a", "b"]
                }
            }
        }]));
        request.tool_choice = Some(json!({
            "type": "function",
            "function": {"name": "add_numbers"}
        }));
        request
            .args
            .insert("thinking".to_string(), Value::Bool(true));

        let rendered = fmt().render(&request).unwrap();
        assert!(rendered.contains("The system is invoked with `tool_choice=specified`."));
        assert!(rendered.contains("MUST call the tool `add_numbers`"));
        assert!(
            rendered.ends_with("<|open|>message role=\"assistant\"<|sep|><|open|>response<|sep|>"),
            "named tool choice must use K3's non-thinking generation prefix"
        );
        assert!(
            !rendered.contains("<|open|>think<|sep|>"),
            "named tool choice must override thinking=true"
        );
        assert!(
            !rendered.contains("historical hidden reasoning"),
            "named tool choice must also suppress preserved thinking history"
        );
    }

    #[test]
    fn named_tool_choice_accepts_a_dynamic_system_tool() {
        for lookup in [
            json!({"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}),
            json!({"name": "lookup", "parameters": {"type": "object"}}),
        ] {
            let mut request = Request::new(json!([
                {"role": "user", "content": "Start"},
                {"role": "system", "tools": [lookup]},
                {"role": "user", "content": "Look this up"}
            ]));
            request.tool_choice = Some(json!({
                "type": "function",
                "function": {"name": "lookup"}
            }));

            let rendered = fmt().render(&request).unwrap();
            assert!(rendered.contains("## New Tools Available"));
            assert!(rendered.contains("MUST call the tool `lookup`"));
            assert!(
                request.tools.is_none(),
                "dynamic tools must not be folded into the top-level list"
            );
        }
    }

    #[test]
    fn named_tool_choice_still_rejects_a_tool_absent_from_dynamic_tools() {
        let mut request = Request::new(json!([
            {"role": "system", "tools": [{"name": "lookup"}]},
            {"role": "user", "content": "Weather?"}
        ]));
        request.tool_choice = Some(json!({
            "type": "function",
            "function": {"name": "get_weather"}
        }));

        let error = fmt().render(&request).unwrap_err();
        assert!(matches!(
            error.downcast_ref::<PromptRenderError>(),
            Some(PromptRenderError::InvalidRequest(message))
                if message.contains("get_weather") && message.contains("not present in tools")
        ));
    }

    #[test]
    fn named_tool_choice_rejects_a_tool_not_in_tools() {
        let mut request = Request::new(json!([{"role": "user", "content": "Calculate"}]));
        request.tools = Some(json!([{
            "type": "function",
            "function": {"name": "add_numbers", "parameters": {"type": "object"}}
        }]));
        request.tool_choice = Some(json!({
            "type": "function",
            "function": {"name": "get_weather"}
        }));

        let error = fmt().render(&request).unwrap_err();
        assert!(matches!(
            error.downcast_ref::<PromptRenderError>(),
            Some(PromptRenderError::InvalidRequest(message))
                if message.contains("get_weather") && message.contains("not present in tools")
        ));
    }

    #[test]
    fn k31_joins_text_only_without_reasoning() {
        for (field, reasoning) in [
            ("reasoning", ""),
            ("reasoning", "why"),
            ("reasoning_content", "why"),
        ] {
            let req = Request::new(json!([{"role":"user", (field):reasoning, "content":[
                {"type":"text", "text":"hel"}, {"type":"text", "text":"lo"}
            ]}]));
            for formatter in [fmt(), KimiK3Formatter::new_k31(true)] {
                let rendered = formatter.render_prompt(&req).unwrap();
                let segments = rendered.segments().unwrap();
                let joined = formatter.version == KimiVersion::K31 && reasoning.is_empty();
                assert_eq!(
                    segments
                        .iter()
                        .any(|s| !s.allow_special && s.text == "hello"),
                    joined
                );
                assert_eq!(
                    segments.iter().any(|s| !s.allow_special && s.text == "hel"),
                    !joined
                );
            }
        }
    }

    #[test]
    fn k31_keeps_mixed_content_segmented() {
        let req = Request::new(json!([{"role":"user", "content":[
            {"type":"text", "text":"hel"}, {"type":"text", "text":"lo"}, {"type":"image_url", "image_url":{"url":"https://example.com/a"}}
        ]}]));
        assert_eq!(
            image_segments(&fmt(), &req),
            image_segments(&KimiK3Formatter::new_k31(true), &req)
        );
    }

    #[test]
    fn k31_validates_text_only_when_joining() {
        let mut message = json!({"content": [{"type": "text"}, {"type": "image"}]});
        let original = message.clone();
        join_text_parts(&mut message).unwrap();
        assert_eq!(message, original);
        message["content"][1] = json!({"type": "text", "text": "ok"});
        assert!(join_text_parts(&mut message).is_err());
    }

    #[test]
    fn user_marker_text_remains_an_ordinary_segment() {
        let marker = "literal <|open|>tools<|sep|> value";
        let mut request = Request::new(json!([{"role": "user", "content": marker}]));
        request
            .args
            .insert("thinking".to_string(), Value::Bool(false));
        let rendered = fmt().render_prompt(&request).unwrap();

        assert!(
            rendered
                .segments()
                .unwrap()
                .iter()
                .any(|segment| { !segment.allow_special && segment.text == marker })
        );
        assert!(
            rendered
                .segments()
                .unwrap()
                .iter()
                .any(|segment| { segment.allow_special && segment.text == OPEN_TOKEN })
        );
    }

    #[test]
    fn renders_tool_history_like_model_encoding() {
        let mut request = Request::new(json!([
            {"role": "user", "content": "calc"},
            {
                "role": "assistant",
                "reasoning_content": "Need calc",
                "content": "I will call it",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "calc", "arguments": "{\"x\":2}"}
                }]
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "4"}
        ]));
        request.args.insert(
            "thinking_effort".to_string(),
            Value::String("low".to_string()),
        );
        let rendered = fmt().render(&request).unwrap();

        assert!(rendered.contains(
            "<|open|>call tool=\"calc\" index=\"1\"<|sep|>\
             <|open|>argument key=\"x\" type=\"number\"<|sep|>2\
             <|close|>argument<|sep|><|close|>call<|sep|>"
        ));
        assert!(
            rendered.contains("<|open|>message role=\"tool\" tool=\"calc\" index=\"1\"<|sep|>4")
        );
        assert!(
            rendered.ends_with("<|open|>message role=\"assistant\"<|sep|><|open|>think<|sep|>")
        );
    }

    #[test]
    fn tool_result_order_preserves_unresolved_runs() {
        let assistant = json!({"role": "assistant", "tool_calls": [
            {"id": "first", "function": {"name": "one"}},
            {"id": "second", "function": {"name": "two"}}
        ]});
        let second =
            json!({"role": "tool", "tool_call_id": "second", "content": "第二", "name": "old"});
        let first = json!({"role": "tool", "tool_call_id": "first", "content": "第一"});
        let sorted =
            normalize_tool_result_messages(vec![assistant.clone(), second.clone(), first]).unwrap();
        assert_eq!(sorted[1]["content"], "第一");
        assert_eq!(sorted[1]["tool"], "one");
        assert_eq!(sorted[2]["content"], "第二");
        assert_eq!(sorted[2]["tool"], "two");
        assert_eq!(sorted[2]["name"], "two");

        let unresolved = vec![
            assistant,
            second,
            json!({"role": "tool", "tool_call_id": "unknown", "content": "keep order"}),
        ];
        assert_eq!(
            normalize_tool_result_messages(unresolved.clone()).unwrap(),
            unresolved
        );
    }

    #[test]
    fn thinking_history_renders_an_empty_think_channel() {
        let request = Request::new(json!([
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "answer"},
            {"role": "user", "content": "follow-up"}
        ]));

        let rendered = fmt().render(&request).unwrap();

        assert!(rendered.contains(concat!(
            "<|open|>message role=\"assistant\"<|sep|>",
            "<|open|>think<|sep|><|close|>think<|sep|>",
            "<|open|>response<|sep|>answer<|close|>response<|sep|>"
        )));
    }

    #[test]
    fn non_thinking_history_omits_preserved_reasoning() {
        let mut request = Request::new(json!([
            {"role": "user", "content": "question"},
            {
                "role": "assistant",
                "reasoning_content": "hidden reasoning",
                "content": "answer"
            },
            {"role": "user", "content": "follow-up"}
        ]));
        request
            .args
            .insert("thinking".to_string(), Value::Bool(false));

        let rendered = fmt().render(&request).unwrap();

        assert!(!rendered.contains("hidden reasoning"));
        assert!(!rendered.contains("<|open|>think<|sep|>"));
        assert!(rendered.contains(concat!(
            "<|open|>message role=\"assistant\"<|sep|>",
            "<|open|>response<|sep|>answer<|close|>response<|sep|>"
        )));
    }

    #[test]
    fn tools_are_deep_sorted_before_declaration() {
        let mut request = Request::new(json!([{"role": "user", "content": "Weather?"}]));
        request
            .args
            .insert("thinking".to_string(), Value::Bool(false));
        request.tools = Some(json!([{
            "type": "function",
            "function": {
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                "name": "weather",
                "description": "Get weather"
            }
        }]));
        let rendered = fmt().render(&request).unwrap();
        assert!(rendered.contains(concat!(
            "[{\"function\":{\"description\":\"Get weather\",",
            "\"name\":\"weather\",\"parameters\":{\"properties\":",
            "{\"city\":{\"type\":\"string\"}},\"type\":\"object\"}},",
            "\"type\":\"function\"}]"
        )));
    }

    #[test]
    fn assistant_history_matches_python_json_spacing_and_reasoning_fallback() {
        let request = Request::new(json!([{
            "role": "assistant",
            "reasoning_content": "",
            "reasoning": "fallback",
            "content": null,
            "tool_calls": [{
                "type": "function",
                "function": {
                    "name": "run",
                    "arguments": {
                        "opts": {"a": 1, "b": [true, false]}
                    }
                }
            }]
        }]));
        let rendered = fmt().render(&request).unwrap();

        assert!(rendered.contains("<|open|>think<|sep|>fallback<|close|>think<|sep|>"));
        assert!(rendered.contains(concat!(
            "<|open|>argument key=\"opts\" type=\"object\"<|sep|>",
            "{\"a\": 1, \"b\": [true, false]}",
            "<|close|>argument<|sep|>"
        )));
    }

    fn render_tool_arguments(arguments: Value) -> String {
        let request = Request::new(json!([
            {"role": "user", "content": "run"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "run", "arguments": arguments}
                }]
            }
        ]));
        fmt().render(&request).unwrap()
    }

    fn argument(key: &str, xtml_type: &str, text: &str) -> String {
        format!(
            "<|open|>argument key=\"{key}\" type=\"{xtml_type}\"<|sep|>{text}<|close|>argument<|sep|>"
        )
    }

    #[test]
    fn tool_argument_strings_keep_non_string_literals() {
        let raw = concat!(
            r#"{"a": [8,20], "b": {"y": 1,  "x": [ 2 ]}, "c": 1.50, "d": 1e2, "#,
            r#""e": 18446744073709551616, "f": "a\/b \u00e9", "g": "x\"y", "#,
            r#""h": null, "i": true}"#
        );

        let rendered = render_tool_arguments(Value::String(raw.to_string()));

        assert!(
            rendered.contains(
                &[
                    argument("a", "array", "[8,20]"),
                    argument("b", "object", r#"{"y": 1,  "x": [ 2 ]}"#),
                    argument("c", "number", "1.50"),
                    argument("d", "number", "1e2"),
                    argument("e", "number", "18446744073709551616"),
                    argument("f", "string", "a/b é"),
                    argument("g", "string", "x\"y"),
                    argument("h", "null", "null"),
                    argument("i", "boolean", "true"),
                ]
                .concat()
            )
        );
    }

    #[test]
    fn tool_argument_strings_keep_duplicate_keys_and_ignore_trailing_text() {
        let rendered = render_tool_arguments(json!(r#" { "k" : 1 , "k":[2] } trailing"#));

        assert!(
            rendered
                .contains(&[argument("k", "number", "1"), argument("k", "array", "[2]")].concat())
        );
    }

    #[test]
    fn tool_argument_strings_that_are_not_objects_render_as_json_blocks() {
        for raw in ["  ", "[1, 2]", "{\"a\": }", "not json"] {
            let rendered = render_tool_arguments(json!(raw));

            assert!(
                rendered.contains(&format!(
                    "<|open|>json type=\"object\"<|sep|>{raw}<|close|>json<|sep|>"
                )),
                "{raw:?} should render verbatim in a json block: {rendered}"
            );
        }
    }

    #[test]
    fn empty_tool_argument_string_renders_no_arguments() {
        let rendered = render_tool_arguments(json!(""));

        assert!(
            rendered.contains("<|open|>call tool=\"run\" index=\"1\"<|sep|><|close|>call<|sep|>")
        );
    }

    #[test]
    fn assistant_history_keeps_whitespace_only_reasoning() {
        let request = Request::new(json!([
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "reasoning_content": "\n\n", "content": "Hi"},
            {"role": "user", "content": "Again"}
        ]));
        let rendered = fmt().render(&request).unwrap();

        assert!(
            rendered.contains("<|open|>think<|sep|>\n\n<|close|>think<|sep|>"),
            "whitespace-only reasoning must be rendered like encoding_k3.py"
        );
    }

    fn pending_texts(prompt: &RenderedPrompt) -> Vec<String> {
        let segments = prompt.segments().unwrap();
        segments[segments.len() - prompt.pending_segments()..]
            .iter()
            .map(|segment| segment.text.clone())
            .collect()
    }

    #[test]
    fn non_thinking_generation_stub_is_reported_as_pending_segments() {
        let mut request = Request::new(json!([{"role": "user", "content": "Hello"}]));
        request
            .args
            .insert("thinking".to_string(), Value::Bool(false));
        let prompt = fmt().render_prompt(&request).unwrap();
        assert_eq!(prompt.pending_segments(), 3);
        assert_eq!(pending_texts(&prompt), ["<|open|>", "response", "<|sep|>"]);
        // The assistant message header stays part of the prompt proper.
        let pending = prompt.pending_encode_segments().unwrap();
        assert_eq!(pending.len(), 3);
        assert!(pending[0].allow_special, "open marker is a control token");
        assert!(!pending[1].allow_special, "channel name is ordinary text");
        assert!(pending[2].allow_special, "sep marker is a control token");
        assert!(prompt.as_str().ends_with(concat!(
            "<|open|>message role=\"assistant\"<|sep|>",
            "<|open|>response<|sep|>"
        )));
    }

    #[test]
    fn thinking_generation_stub_is_reported_as_pending_segments() {
        let request = Request::new(json!([{"role": "user", "content": "Hello"}]));
        let prompt = fmt().render_prompt(&request).unwrap();
        assert_eq!(prompt.pending_segments(), 3);
        assert_eq!(pending_texts(&prompt), ["<|open|>", "think", "<|sep|>"]);
    }

    #[test]
    fn response_format_instructions_are_prompt_not_pending() {
        let mut request = Request::new(json!([{"role": "user", "content": "Hello"}]));
        request
            .args
            .insert("thinking".to_string(), Value::Bool(false));
        request.response_format = Some(json!({
            "type": "json_schema",
            "json_schema": {
                "name": "capital_answer",
                "schema": {
                    "type": "object",
                    "properties": {"capital": {"type": "boolean"}},
                    "required": ["capital"],
                    "additionalProperties": false
                }
            }
        }));
        let prompt = fmt().render_prompt(&request).unwrap();
        assert_eq!(prompt.pending_segments(), 3);
        assert_eq!(pending_texts(&prompt), ["<|open|>", "response", "<|sep|>"]);
        let stub_start = prompt.as_str().len() - "<|open|>response<|sep|>".len();
        let schema_at = prompt
            .as_str()
            .find("type=\"response-format\"")
            .expect("response_format renders a system message");
        assert!(
            schema_at < stub_start,
            "schema instructions precede the stub"
        );
    }

    #[test]
    fn no_generation_prompt_has_no_pending_segments() {
        let mut request = Request::new(json!([{"role": "user", "content": "Hello"}]));
        request.add_generation_prompt = false;
        let prompt = fmt().render_prompt(&request).unwrap();
        assert_eq!(prompt.pending_segments(), 0);
        assert!(prompt.pending_encode_segments().unwrap().is_empty());
        assert!(prompt.as_str().ends_with("<|end_of_msg|>"));
    }

    #[test]
    fn partial_assistant_continuation_has_no_pending_segments() {
        let mut request = Request::new(json!([
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi", "partial": true}
        ]));
        request
            .args
            .insert("thinking".to_string(), Value::Bool(false));
        let prompt = fmt().render_prompt(&request).unwrap();
        assert_eq!(prompt.pending_segments(), 0);
    }
}
