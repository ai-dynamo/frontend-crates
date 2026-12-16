// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native prompt encoding for Qwen4 (`model_type: qwen4_moe`).
//!
//! The checkpoint ships no Jinja chat template at its root. Its model card names the
//! Python encoder in `encoding_qwen4.py` (`Qwen4ChatEncoder`) as the reference. That
//! encoder renders a conversation as an ordered list of segments and tokenizes each
//! segment on its own. Control tokens are recognized only in protocol segments, so
//! message data cannot inject them, and BPE never merges across a segment boundary,
//! so the boundaries are part of the token ids.
//!
//! This module reproduces that segment list one for one. Where the reference raises
//! `ValueError`, rendering fails with [`PromptRenderError::InvalidRequest`]. The one
//! extension is in the request controls: OpenAI reasoning-effort names that the model
//! was not trained with are mapped onto the trained ones instead of being rejected.

use std::collections::HashMap;

use anyhow::{Context, Result};
use serde_json::{Value, json};

use crate::python::{is_python_space, json_dumps};
use crate::{
    GenerationState, OAIChatLikeRequest, OAIPromptFormatter, PromptRenderError, RenderedPrompt,
    RenderedSegment,
};

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const TOOL_CALL_OPEN: &str = "<tool_call>";
const TOOL_CALL_CLOSE: &str = "</tool_call>";
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const IMAGE_PLACEHOLDER: &str = "<|vision_start|><|image_pad|><|vision_end|>";
const VIDEO_PLACEHOLDER: &str = "<|vision_start|><|video_pad|><|vision_end|>";
const AUDIO_PLACEHOLDER: &str = "<|audio_start|><|audio_pad|><|audio_end|>";

const TOOLS_HEADER: &str = "# Tools\n\n\
    You may call one or more functions to assist with the user query.\n\n\
    You are provided with function signatures within <tools></tools> XML tags:\n\
    <tools>\n";
const TOOLS_FOOTER: &str =
    "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
const TOOL_CALL_EXAMPLE: &str = "<function={function-name}>\n\
    <parameter={parameter-name}>\n\
    {parameter-value}\n\
    </parameter>\n\
    </function>\n";

fn invalid(message: impl Into<String>) -> anyhow::Error {
    PromptRenderError::invalid_request(message).into()
}

/// The reasoning efforts the model was trained with. The first system turn of every
/// prompt states the effective one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Effort {
    Xhigh,
    High,
    Low,
    Off,
}

impl Effort {
    /// The trained names, plus the effort names OpenAI clients send (`medium` is their
    /// default). The reference encoder raises on those; the aliases follow the table
    /// SGLang documents for this model (vLLM maps only `none`), so the prompt only ever
    /// states a trained name.
    fn parse(name: &str) -> Option<Self> {
        match name {
            "xhigh" | "max" | "ultra" => Some(Self::Xhigh),
            "high" | "medium" => Some(Self::High),
            "low" | "minimal" => Some(Self::Low),
            "off" | "none" => Some(Self::Off),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Xhigh => "xhigh",
            Self::High => "high",
            Self::Low => "low",
            Self::Off => "off",
        }
    }
}

/// `Qwen4ChatEncoder.normalize_thinking_controls`: the effective effort for an
/// `enable_thinking` toggle and a requested effort. Contradicting pairs are rejected.
fn resolve_effort(enable_thinking: Option<bool>, effort: Option<Effort>) -> Result<Effort> {
    match (enable_thinking, effort) {
        (None | Some(true), None) => Ok(Effort::High),
        (Some(false), None | Some(Effort::Off)) => Ok(Effort::Off),
        (None, Some(effort)) => Ok(effort),
        (Some(true), Some(effort)) if effort != Effort::Off => Ok(effort),
        (Some(enable_thinking), Some(effort)) => Err(invalid(format!(
            "conflict thinking settings: enable_thinking={enable_thinking} \
             reasoning_effort={:?}",
            effort.as_str()
        ))),
    }
}

struct Controls {
    effort: Effort,
    preserve_thinking: bool,
}

fn request_controls(req: &dyn OAIChatLikeRequest) -> Result<Controls> {
    let args = req.chat_template_args();
    let arg = |key: &str| {
        args.and_then(|args| args.get(key))
            .filter(|value| !value.is_null())
    };

    // `thinking` is the alias other families use for `enable_thinking`.
    let enable_thinking = match arg("thinking").or_else(|| arg("enable_thinking")) {
        None => None,
        Some(Value::Bool(enable_thinking)) => Some(*enable_thinking),
        Some(other) => {
            return Err(invalid(format!(
                "unsupported enable_thinking value: {other}, expected true, false, or null"
            )));
        }
    };

    // An explicit top-level effort wins over the nested one.
    let top_level = req
        .reasoning_effort()
        .map(crate::python::template_json)
        .transpose()
        .context("Failed to convert reasoning_effort to JSON")?
        .filter(|value| !value.is_null());
    let effort = match top_level.as_ref().or_else(|| arg("reasoning_effort")) {
        None => None,
        Some(Value::String(name)) => Some(Effort::parse(name).ok_or_else(|| {
            invalid(format!(
                "unsupported reasoning_effort value: {name:?}, expected one of \
                 xhigh, high, low, off (aliases: max, ultra, medium, minimal, none)"
            ))
        })?),
        Some(other) => {
            return Err(invalid(format!(
                "unsupported reasoning_effort value: {other}, expected one of \
                 xhigh, high, low, off"
            )));
        }
    };

    // `adaptive` leaves thinking to the model and no toggle is written for it,
    // so a reasoning gate would wait for the `</think>` that `off` prefills.
    let adaptive = arg("thinking_mode")
        .and_then(Value::as_str)
        .is_some_and(|mode| mode.eq_ignore_ascii_case("adaptive"));
    if adaptive && enable_thinking.is_none() && effort == Some(Effort::Off) {
        return Err(invalid(
            "conflict thinking settings: thinking_mode=\"adaptive\" reasoning_effort=\"off\"",
        ));
    }

    let preserve_thinking = match arg("preserve_thinking") {
        None => true,
        Some(Value::Bool(preserve_thinking)) => *preserve_thinking,
        Some(other) => {
            return Err(invalid(format!(
                "unsupported preserve_thinking value: {other}, expected true, false, or null"
            )));
        }
    };

    Ok(Controls {
        effort: resolve_effort(enable_thinking, effort)?,
        preserve_thinking,
    })
}

/// The segment list under construction. Empty text never makes a segment.
#[derive(Default)]
struct Segments(Vec<RenderedSegment>);

impl Segments {
    /// Protocol text; control tokens are recognized (`_sp` in the reference).
    fn control(&mut self, text: &str) {
        self.push(text, true);
    }

    /// Message data; tokenized as ordinary text (`_dt` in the reference).
    fn data(&mut self, text: &str) {
        self.push(text, false);
    }

    fn push(&mut self, text: &str, allow_special: bool) {
        if !text.is_empty() {
            self.0.push(RenderedSegment::new(text, allow_special));
        }
    }
}

/// Python's `str.strip()`.
fn python_strip(text: &str) -> &str {
    text.trim_matches(is_python_space)
}

/// `_as_text`: strings verbatim, everything else as `json.dumps(v, ensure_ascii=False)`.
fn as_text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => json_dumps(other),
    }
}

/// `_normalize_tools`: every tool in the `{"type": "function", "function": ...}` shape.
fn normalize_tools(tools: Option<Value>) -> Result<Vec<Value>> {
    let tools = match tools {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::Array(tools)) => tools,
        Some(_) => return Err(invalid("tools must be an array")),
    };
    tools
        .into_iter()
        .map(|tool| match tool {
            Value::Object(mut fields) => {
                if fields.get("type").and_then(Value::as_str) == Some("function")
                    && fields.contains_key("function")
                {
                    return Ok(Value::Object(fields));
                }
                // A wrapper without the type, or a bare function schema.
                let function = match fields.remove("function") {
                    Some(function) => function,
                    None => Value::Object(fields),
                };
                Ok(json!({"type": "function", "function": function}))
            }
            other => Err(invalid(format!("unsupported tool spec: {other}"))),
        })
        .collect()
}

/// `_render_tools_block`. Each schema is one data segment; the prose, the separators
/// and the `<tool_call>` markers of the format example are protocol text.
fn render_tools_block(out: &mut Segments, tools: &[Value]) {
    out.control(TOOLS_HEADER);
    for tool in tools {
        out.data(&json_dumps(tool));
        out.control("\n");
    }
    out.control(TOOLS_FOOTER);
    out.control(&format!("{TOOL_CALL_OPEN}\n"));
    out.data(TOOL_CALL_EXAMPLE);
    out.control(TOOL_CALL_CLOSE);
}

/// `_render_content`: text parts are data, media parts are placeholder control text.
fn render_content(out: &mut Segments, content: Option<&Value>) -> Result<()> {
    match content {
        None | Some(Value::Null) => {}
        Some(Value::String(text)) => out.data(text),
        Some(Value::Array(parts)) => {
            for part in parts {
                render_content_part(out, part)?;
            }
        }
        Some(other) => out.data(&as_text(other)),
    }
    Ok(())
}

fn render_content_part(out: &mut Segments, part: &Value) -> Result<()> {
    let fields = match part {
        Value::String(text) => {
            out.data(text);
            return Ok(());
        }
        Value::Object(fields) => fields,
        other => {
            return Err(invalid(format!(
                "content parts must be strings or objects, got {other}"
            )));
        }
    };
    match fields.get("type").and_then(Value::as_str) {
        Some("text") => match fields.get("text") {
            None | Some(Value::Null) => {}
            Some(Value::String(text)) => out.data(text),
            Some(other) => {
                return Err(invalid(format!(
                    "text content part must carry a string, got {other}"
                )));
            }
        },
        Some("image" | "image_url") => out.control(IMAGE_PLACEHOLDER),
        Some("video" | "video_url") => out.control(VIDEO_PLACEHOLDER),
        // `input_audio` is the OpenAI part type for inline audio.
        Some("audio" | "audio_url" | "input_audio") => out.control(AUDIO_PLACEHOLDER),
        other => {
            return Err(invalid(format!(
                "unsupported content part type: {}",
                other.map_or_else(|| "None".to_string(), |kind| format!("{kind:?}"))
            )));
        }
    }
    Ok(())
}

/// Strips the outer whitespace of an assistant content block, as the reference does so
/// a replayed turn re-encodes to the ids it had when generated. Only data text is
/// touched, and trimming stops at the first media placeholder from either end.
fn trim_outer_data(block: &mut Vec<RenderedSegment>) {
    for segment in block.iter_mut() {
        if segment.text.is_empty() {
            continue;
        }
        if segment.allow_special {
            break;
        }
        segment.text = segment.text.trim_start_matches(is_python_space).to_string();
        if !segment.text.is_empty() {
            break;
        }
    }
    for segment in block.iter_mut().rev() {
        if segment.text.is_empty() {
            continue;
        }
        if segment.allow_special {
            break;
        }
        segment.text = segment.text.trim_end_matches(is_python_space).to_string();
        if !segment.text.is_empty() {
            break;
        }
    }
    block.retain(|segment| !segment.text.is_empty());
}

/// The reasoning field of an assistant message: `reasoning_content`, or `reasoning`
/// when the former key is absent.
fn reasoning_of(message: &Value) -> Option<&Value> {
    let fields = message.as_object()?;
    if fields.contains_key("reasoning_content") {
        fields.get("reasoning_content")
    } else {
        fields.get("reasoning")
    }
}

/// `_reasoning_to_text`: a string verbatim, or the text of a list of parts.
fn reasoning_text(reasoning: Option<&Value>) -> Result<String> {
    let parts = match reasoning {
        None | Some(Value::Null) => return Ok(String::new()),
        Some(Value::String(text)) => return Ok(text.clone()),
        Some(Value::Array(parts)) => parts,
        Some(other) => return Ok(as_text(other)),
    };
    let mut text = String::new();
    for part in parts {
        match part {
            Value::String(part) => text.push_str(part),
            Value::Object(fields)
                if matches!(fields.get("type"), None | Some(Value::Null))
                    || fields.get("type").and_then(Value::as_str) == Some("text") =>
            {
                match fields.get("text") {
                    None => {}
                    Some(Value::String(part)) => text.push_str(part),
                    Some(other) => {
                        return Err(invalid(format!(
                            "reasoning text part must carry a string, got {other}"
                        )));
                    }
                }
            }
            other => text.push_str(&as_text(other)),
        }
    }
    Ok(text)
}

/// `_normalize_arguments`: the ordered `(key, value)` pairs of a tool call. Accepts a
/// JSON string, an object, or a list of objects whose pairs are concatenated.
fn normalize_arguments(arguments: Option<&Value>) -> Result<Vec<(String, Value)>> {
    let parsed;
    let arguments = match arguments {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::String(text)) => {
            let text = python_strip(text);
            if text.is_empty() {
                return Ok(Vec::new());
            }
            parsed = serde_json::from_str::<Value>(text)
                .map_err(|_| invalid(format!("tool arguments not valid JSON: {text:?}")))?;
            &parsed
        }
        Some(other) => other,
    };
    let pairs = |fields: &serde_json::Map<String, Value>| {
        fields
            .iter()
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect::<Vec<_>>()
    };
    match arguments {
        Value::Object(fields) => Ok(pairs(fields)),
        Value::Array(items) => {
            let mut all = Vec::new();
            for item in items {
                let Value::Object(fields) = item else {
                    return Err(invalid(format!(
                        "list argument element must be an object, got {item}"
                    )));
                };
                all.extend(pairs(fields));
            }
            Ok(all)
        }
        other => Err(invalid(format!(
            "unsupported arguments type: {other}, expected an object, a list of objects \
             or a JSON string of either"
        ))),
    }
}

/// `_tool_call_segments`. `<tool_call>` and `</tool_call>` are control tokens and so
/// hard tokenizer boundaries; the whole body between them is one data segment, which
/// gives the ids of tokenizing the rendered call text continuously.
fn render_tool_call(out: &mut Segments, call: &Value) -> Result<()> {
    let Value::Object(fields) = call else {
        return Err(invalid(format!("tool call must be an object, got {call}")));
    };
    let function = match fields.get("function") {
        Some(Value::Object(function)) => function,
        _ => fields,
    };
    let name = match function.get("name") {
        None => "",
        Some(Value::String(name)) => name,
        Some(other) => {
            return Err(invalid(format!(
                "tool call name must be a string, got {other}"
            )));
        }
    };

    let mut body = format!("<function={name}>\n");
    for (key, value) in normalize_arguments(function.get("arguments"))? {
        body.push_str("<parameter=");
        body.push_str(&key);
        body.push_str(">\n");
        body.push_str(&as_text(&value));
        body.push_str("\n</parameter>\n");
    }
    body.push_str("</function>\n");

    out.control(&format!("{TOOL_CALL_OPEN}\n"));
    out.data(&body);
    out.control(TOOL_CALL_CLOSE);
    Ok(())
}

/// `_render_assistant`: one tight think block, the trimmed content, then the calls.
fn render_assistant(out: &mut Segments, message: &Value, drop_reasoning: bool) -> Result<()> {
    out.control(&format!("{IM_START}assistant\n"));

    let mut content = Segments::default();
    render_content(&mut content, message.get("content"))?;
    trim_outer_data(&mut content.0);

    // Every historical assistant turn has exactly one think block; empty reasoning
    // renders as `<think></think>`.
    out.control(THINK_OPEN);
    if !drop_reasoning {
        out.data(python_strip(&reasoning_text(reasoning_of(message))?));
    }
    out.control(THINK_CLOSE);
    out.0.extend(content.0);

    match message.get("tool_calls") {
        None | Some(Value::Null) => {}
        Some(Value::Array(calls)) => {
            for call in calls {
                render_tool_call(out, call)?;
            }
        }
        Some(other) => {
            return Err(invalid(format!(
                "assistant tool_calls must be an array, got {other}"
            )));
        }
    }

    out.control(IM_END);
    out.control("\n");
    Ok(())
}

fn message_role(message: &Value) -> Option<&str> {
    message.get("role").and_then(Value::as_str)
}

/// Python's `str()` of a call id, for the id spellings JSON clients send.
fn call_id_text(id: &Value) -> Option<String> {
    match id {
        Value::String(id) => Some(id.clone()),
        Value::Number(id) => Some(id.to_string()),
        _ => None,
    }
}

/// `_tool_call_id_index`: call id to position in the assistant's `tool_calls`. Every
/// entry advances the position, entries without an id are skipped, and a repeated id
/// keeps its first position.
fn tool_call_positions(tool_calls: Option<&Value>) -> HashMap<String, usize> {
    let mut positions = HashMap::new();
    let calls = tool_calls.and_then(Value::as_array).into_iter().flatten();
    for (position, call) in calls.enumerate() {
        if let Some(id) = call.get("id").and_then(call_id_text) {
            positions.entry(id).or_insert(position);
        }
    }
    positions
}

/// The id a tool result answers: `tool_call_id`, or `id` when that key is absent.
fn tool_result_call_id(message: &Value) -> Option<String> {
    let fields = message.as_object()?;
    let id = if fields.contains_key("tool_call_id") {
        fields.get("tool_call_id")
    } else {
        fields.get("id")
    };
    id.and_then(call_id_text)
}

/// `_reorder_tool_results`: source message indices in rendered order. Each run of
/// consecutive tool messages is sorted into the order of the most recent assistant's
/// `tool_calls`. A run with a result whose id that assistant did not issue keeps its
/// input order.
fn rendered_message_order(messages: &[Value]) -> Vec<usize> {
    let mut order = Vec::with_capacity(messages.len());
    let mut positions = HashMap::new();
    let mut index = 0;
    while index < messages.len() {
        match message_role(&messages[index]) {
            Some("assistant") => {
                positions = tool_call_positions(messages[index].get("tool_calls"));
            }
            Some("tool") => {
                let mut run = Vec::new();
                let mut resolved = true;
                while index < messages.len() && message_role(&messages[index]) == Some("tool") {
                    let position = tool_result_call_id(&messages[index])
                        .and_then(|id| positions.get(&id).copied());
                    resolved &= position.is_some();
                    run.push((position, index));
                    index += 1;
                }
                if resolved {
                    run.sort_by_key(|&(position, index)| (position, index));
                }
                order.extend(run.into_iter().map(|(_, index)| index));
                continue;
            }
            _ => {}
        }
        order.push(index);
        index += 1;
    }
    order
}

/// `Qwen4ChatEncoder.encode`: the segment list of a whole conversation.
fn encode(
    messages: &[Value],
    tools: &[Value],
    controls: &Controls,
    add_generation_prompt: bool,
) -> Result<Vec<RenderedSegment>> {
    for message in messages {
        match message_role(message) {
            Some("system" | "developer" | "user" | "assistant" | "tool") => {}
            Some(role) => {
                return Err(invalid(format!(
                    "unsupported message role: {role:?}, expected system, user, assistant \
                     or tool"
                )));
            }
            None => return Err(invalid("message role must be a string")),
        }
    }

    // Without `preserve_thinking`, reasoning of the turns before the last user message
    // is dropped. A tool or system message does not begin a new task, and with no
    // user turn all reasoning is kept.
    let last_user = if controls.preserve_thinking {
        None
    } else {
        messages
            .iter()
            .rposition(|message| message_role(message) == Some("user"))
    };

    let mut out = Segments::default();

    // The first system turn always states the reasoning effort, and tools attach to it.
    out.control(&format!("{IM_START}system\n"));
    out.data(&format!(
        "Reasoning effort is set to {}.",
        controls.effort.as_str()
    ));
    if !tools.is_empty() {
        out.control("\n\n");
        render_tools_block(&mut out, tools);
    }
    out.control(&format!("{IM_END}\n"));

    for index in rendered_message_order(messages) {
        let message = &messages[index];
        match message_role(message) {
            Some("system" | "developer") => {
                out.control(&format!("{IM_START}system\n"));
                render_content(&mut out, message.get("content"))?;
                out.control(&format!("{IM_END}\n"));
            }
            Some("user") => {
                out.control(&format!("{IM_START}user\n"));
                render_content(&mut out, message.get("content"))?;
                out.control(&format!("{IM_END}\n"));
            }
            Some("assistant") => {
                let drop_reasoning = last_user.is_some_and(|last_user| index < last_user);
                render_assistant(&mut out, message, drop_reasoning)?;
            }
            // Tool results are their own turns; call ids and `<tool_response>` wrappers
            // are not rendered.
            Some("tool") => {
                out.control(&format!("{IM_START}tool\n"));
                render_content(&mut out, message.get("content"))?;
                out.control(&format!("\n{IM_END}\n"));
            }
            _ => unreachable!("roles are validated above"),
        }
    }

    if add_generation_prompt {
        out.control(&format!("{IM_START}assistant\n"));
        // The model continues inside the think block. With thinking off the empty
        // block is prefilled; there is no padding newline in either case.
        out.control(THINK_OPEN);
        if controls.effort == Effort::Off {
            out.control(THINK_CLOSE);
        }
    }
    Ok(out.0)
}

/// Native formatter for Qwen4 checkpoints (`model_type: qwen4_moe`).
#[derive(Debug, Default)]
pub struct Qwen4Formatter {
    exclude_tools_when_tool_choice_none: bool,
}

impl Qwen4Formatter {
    /// `exclude_tools_when_tool_choice_none` drops the tool declarations from the
    /// prompt when the request sets `tool_choice: "none"`. The reference encoder has no
    /// notion of tool choice and always renders the tools it is given.
    pub fn new(exclude_tools_when_tool_choice_none: bool) -> Self {
        Self {
            exclude_tools_when_tool_choice_none,
        }
    }
}

impl OAIPromptFormatter for Qwen4Formatter {
    fn supports_add_generation_prompt(&self) -> bool {
        true
    }

    fn render(&self, req: &dyn OAIChatLikeRequest) -> Result<String> {
        Ok(self.render_prompt(req)?.into_text())
    }

    /// Tool results are reordered by call order, and their media with them.
    fn media_message_order(&self, req: &dyn OAIChatLikeRequest) -> Option<Vec<usize>> {
        let Value::Array(messages) = crate::messages_to_json(req).ok()? else {
            return None;
        };
        let order = rendered_message_order(&messages);
        order
            .iter()
            .enumerate()
            .any(|(index, &source)| index != source)
            .then_some(order)
    }

    fn render_prompt(&self, req: &dyn OAIChatLikeRequest) -> Result<RenderedPrompt> {
        let messages = crate::messages_to_json(req).context("Failed to convert Qwen4 messages")?;
        crate::reject_unsupported_partial_assistant(&messages)?;
        crate::reject_unsupported_message_tools(&messages, &[])?;
        let Value::Array(messages) = messages else {
            return Err(invalid("messages must be an array"));
        };

        let controls = request_controls(req)?;

        let tool_choice_none = req
            .tool_choice()
            .is_some_and(|choice| choice.as_str() == Some("none"));
        let tools = if self.exclude_tools_when_tool_choice_none && tool_choice_none {
            Vec::new()
        } else {
            // Prefer the client's tools: the reference dumps each one as it was sent,
            // without the schema fields a Jinja backfill adds.
            let tools = req
                .raw_tools()
                .or_else(|| req.tools())
                .map(crate::python::template_json)
                .transpose()
                .context("Failed to convert Qwen4 tools")?;
            normalize_tools(tools)?
        };

        let add_generation_prompt = req.should_add_generation_prompt();
        let segments = encode(&messages, &tools, &controls, add_generation_prompt)?;
        let state = match (add_generation_prompt, controls.effort) {
            (false, _) => GenerationState::Unknown,
            (true, Effort::Off) => GenerationState::Response,
            (true, _) => GenerationState::Reasoning,
        };
        Ok(RenderedPrompt::segmented(segments).with_generation_state(state))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use minijinja::value::Value as MiniValue;

    struct Request {
        messages: Value,
        tools: Option<Value>,
        tool_choice: Option<Value>,
        reasoning_effort: Option<Value>,
        args: HashMap<String, Value>,
        add_generation_prompt: bool,
    }

    impl Request {
        fn new(messages: Value) -> Self {
            Self {
                messages,
                tools: None,
                tool_choice: None,
                reasoning_effort: None,
                args: HashMap::new(),
                add_generation_prompt: true,
            }
        }

        fn arg(mut self, key: &str, value: Value) -> Self {
            self.args.insert(key.to_string(), value);
            self
        }

        fn with_tools(mut self, tools: Value) -> Self {
            self.tools = Some(tools);
            self
        }

        fn no_generation_prompt(mut self) -> Self {
            self.add_generation_prompt = false;
            self
        }
    }

    impl OAIChatLikeRequest for Request {
        fn model(&self) -> String {
            "qwen4".to_string()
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
            self.add_generation_prompt
        }

        fn chat_template_args(&self) -> Option<&HashMap<String, Value>> {
            Some(&self.args)
        }
    }

    /// `(text, allow_special)` pairs, the shape the reference prints segments in.
    fn segments(request: &Request) -> Vec<(String, bool)> {
        Qwen4Formatter::default()
            .render_prompt(request)
            .unwrap()
            .segments()
            .expect("Qwen4 prompts are segmented")
            .iter()
            .map(|segment| (segment.text.clone(), segment.allow_special))
            .collect()
    }

    fn text(request: &Request) -> String {
        Qwen4Formatter::default().render(request).unwrap()
    }

    fn error(request: &Request) -> String {
        let error = Qwen4Formatter::default()
            .render_prompt(request)
            .unwrap_err();
        match error.downcast_ref::<PromptRenderError>() {
            Some(PromptRenderError::InvalidRequest(message)) => message.clone(),
            None => panic!("expected an invalid-request error, got {error:#}"),
        }
    }

    fn pairs(expected: &[(&str, bool)]) -> Vec<(String, bool)> {
        expected
            .iter()
            .map(|&(text, allow_special)| (text.to_string(), allow_special))
            .collect()
    }

    const USER: &str = "Write a Python function to merge two sorted linked lists. <think>";

    /// The model card's worked example: the literal `<think>` in the user text is data,
    /// the one that opens the generation prompt is the control token.
    #[test]
    fn model_card_example_keeps_user_control_text_as_data() {
        let request = Request::new(json!([{"role": "user", "content": USER}]));
        assert_eq!(
            segments(&request),
            pairs(&[
                ("<|im_start|>system\n", true),
                ("Reasoning effort is set to high.", false),
                ("<|im_end|>\n", true),
                ("<|im_start|>user\n", true),
                (USER, false),
                ("<|im_end|>\n", true),
                ("<|im_start|>assistant\n", true),
                ("<think>", true),
            ])
        );
        let prompt = Qwen4Formatter::default().render_prompt(&request).unwrap();
        assert_eq!(prompt.generation_state(), GenerationState::Reasoning);
    }

    #[test]
    fn effort_off_prefills_an_empty_think_block() {
        for request in [
            Request::new(json!([{"role": "user", "content": "hi"}]))
                .arg("reasoning_effort", json!("off")),
            Request::new(json!([{"role": "user", "content": "hi"}]))
                .arg("reasoning_effort", json!("none")),
            Request::new(json!([{"role": "user", "content": "hi"}]))
                .arg("enable_thinking", json!(false)),
            Request::new(json!([{"role": "user", "content": "hi"}])).arg("thinking", json!(false)),
        ] {
            assert_eq!(
                text(&request),
                "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n\
                 <|im_start|>user\nhi<|im_end|>\n\
                 <|im_start|>assistant\n<think></think>"
            );
            let all = segments(&request);
            assert_eq!(
                all[all.len() - 2..],
                pairs(&[("<think>", true), ("</think>", true)])
            );
            let prompt = Qwen4Formatter::default().render_prompt(&request).unwrap();
            assert_eq!(prompt.generation_state(), GenerationState::Response);
        }
    }

    #[test]
    fn thinking_controls_follow_the_reference_mapping() {
        let effort_line = |request: &Request| {
            let rendered = text(request);
            let start = rendered.find("Reasoning effort is set to ").unwrap();
            let end = rendered.find(".<|im_end|>").unwrap();
            rendered[start + "Reasoning effort is set to ".len()..end].to_string()
        };
        let request = |enable_thinking: Option<bool>, effort: Option<&str>| {
            let mut request = Request::new(json!([{"role": "user", "content": "hi"}]));
            if let Some(enable_thinking) = enable_thinking {
                request = request.arg("enable_thinking", json!(enable_thinking));
            }
            if let Some(effort) = effort {
                request = request.arg("reasoning_effort", json!(effort));
            }
            request
        };

        for (enable_thinking, effort, expected) in [
            (None, None, "high"),
            (None, Some("low"), "low"),
            (None, Some("high"), "high"),
            (None, Some("xhigh"), "xhigh"),
            (Some(false), Some("off"), "off"),
            (Some(true), None, "high"),
            (Some(true), Some("low"), "low"),
            (Some(true), Some("high"), "high"),
            (Some(true), Some("xhigh"), "xhigh"),
        ] {
            assert_eq!(
                effort_line(&request(enable_thinking, effort)),
                expected,
                "{enable_thinking:?} {effort:?}"
            );
        }

        for (enable_thinking, effort) in [
            (false, "low"),
            (false, "high"),
            (false, "xhigh"),
            (true, "off"),
        ] {
            assert!(
                error(&request(Some(enable_thinking), Some(effort)))
                    .starts_with("conflict thinking settings"),
                "{enable_thinking} {effort}"
            );
        }

        // OpenAI effort names map onto the trained ones.
        for (alias, expected) in [
            ("minimal", "low"),
            ("medium", "high"),
            ("max", "xhigh"),
            ("ultra", "xhigh"),
        ] {
            assert_eq!(
                effort_line(&request(None, Some(alias))),
                expected,
                "{alias}"
            );
        }
        // An alias conflicts with `enable_thinking` exactly like the name it maps to.
        assert_eq!(effort_line(&request(Some(true), Some("medium"))), "high");
        for (enable_thinking, effort) in [(false, "medium"), (true, "none")] {
            assert!(
                error(&request(Some(enable_thinking), Some(effort)))
                    .starts_with("conflict thinking settings"),
                "{enable_thinking} {effort}"
            );
        }

        // Any other name is rejected; names are case-sensitive, as in the reference.
        for effort in ["High", "extreme", ""] {
            assert!(
                error(&request(None, Some(effort)))
                    .starts_with("unsupported reasoning_effort value"),
                "{effort}"
            );
        }
        assert!(
            error(
                &Request::new(json!([{"role": "user", "content": "hi"}]))
                    .arg("reasoning_effort", json!(3))
            )
            .starts_with("unsupported reasoning_effort value")
        );
        assert!(
            error(
                &Request::new(json!([{"role": "user", "content": "hi"}]))
                    .arg("enable_thinking", json!("yes"))
            )
            .starts_with("unsupported enable_thinking value")
        );
    }

    #[test]
    fn top_level_effort_wins_over_the_nested_one() {
        let mut request = Request::new(json!([{"role": "user", "content": "hi"}]))
            .arg("reasoning_effort", json!("low"));
        request.reasoning_effort = Some(json!("xhigh"));
        assert!(
            text(&request)
                .starts_with("<|im_start|>system\nReasoning effort is set to xhigh.<|im_end|>\n")
        );
    }

    #[test]
    fn tools_attach_to_the_effort_system_turn() {
        let tool = json!({
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Look up 東京",
                "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}
            }
        });
        let request = Request::new(json!([
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "hi"}
        ]))
        .with_tools(json!([tool]));

        let schema = "{\"type\": \"function\", \"function\": {\"name\": \"lookup\", \
            \"description\": \"Look up 東京\", \"parameters\": {\"type\": \"object\", \
            \"properties\": {\"q\": {\"type\": \"string\"}}}}}";
        assert_eq!(
            segments(&request),
            pairs(&[
                ("<|im_start|>system\n", true),
                ("Reasoning effort is set to high.", false),
                ("\n\n", true),
                (
                    "# Tools\n\nYou may call one or more functions to assist with the user \
                     query.\n\nYou are provided with function signatures within \
                     <tools></tools> XML tags:\n<tools>\n",
                    true
                ),
                (schema, false),
                ("\n", true),
                (
                    "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
                    true
                ),
                ("<tool_call>\n", true),
                (
                    "<function={function-name}>\n<parameter={parameter-name}>\n\
                     {parameter-value}\n</parameter>\n</function>\n",
                    false
                ),
                ("</tool_call>", true),
                ("<|im_end|>\n", true),
                // The client's system message is its own turn, after the tools.
                ("<|im_start|>system\n", true),
                ("Be brief.", false),
                ("<|im_end|>\n", true),
                ("<|im_start|>user\n", true),
                ("hi", false),
                ("<|im_end|>\n", true),
                ("<|im_start|>assistant\n", true),
                ("<think>", true),
            ])
        );
    }

    #[test]
    fn tool_specs_are_normalized_to_the_function_wrapper() {
        let bare = json!({"name": "a", "parameters": {"type": "object"}});
        let untyped = json!({"function": {"name": "b"}, "extra": 1});
        let request = Request::new(json!([{"role": "user", "content": "hi"}]))
            .with_tools(json!([bare, untyped]));
        let rendered = text(&request);
        assert!(rendered.contains(
            "<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"a\", \
             \"parameters\": {\"type\": \"object\"}}}\n\
             {\"type\": \"function\", \"function\": {\"name\": \"b\"}}\n</tools>"
        ));

        let request =
            Request::new(json!([{"role": "user", "content": "hi"}])).with_tools(json!(["lookup"]));
        assert!(error(&request).starts_with("unsupported tool spec"));

        // No tools and an empty list both leave the system turn without a tools block.
        let request =
            Request::new(json!([{"role": "user", "content": "hi"}])).with_tools(json!([]));
        assert!(!text(&request).contains("# Tools"));
    }

    #[test]
    fn tool_choice_none_keeps_tools_unless_the_formatter_excludes_them() {
        let mut request = Request::new(json!([{"role": "user", "content": "hi"}]))
            .with_tools(json!([{"type": "function", "function": {"name": "a"}}]));
        request.tool_choice = Some(json!("none"));
        assert!(text(&request).contains("# Tools"));
        let excluded = Qwen4Formatter::new(true).render(&request).unwrap();
        assert!(!excluded.contains("# Tools"));
    }

    #[test]
    fn assistant_history_renders_think_content_and_calls_tightly() {
        let request = Request::new(json!([
            {"role": "user", "content": "weather?"},
            {
                "role": "assistant",
                "reasoning_content": "\n need the tool \n",
                "content": "  Checking.\n",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": "{\"city\": \"Tokyo\", \"days\": 3, \"units\": 1.0, \
                            \"opts\": {\"a\": [1, 2], \"b\": null}, \"flag\": true}"
                    }
                }]
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "sunny"}
        ]));
        assert_eq!(
            segments(&request)[6..],
            pairs(&[
                ("<|im_start|>assistant\n", true),
                ("<think>", true),
                ("need the tool", false),
                ("</think>", true),
                ("Checking.", false),
                ("<tool_call>\n", true),
                (
                    "<function=get_weather>\n\
                     <parameter=city>\nTokyo\n</parameter>\n\
                     <parameter=days>\n3\n</parameter>\n\
                     <parameter=units>\n1.0\n</parameter>\n\
                     <parameter=opts>\n{\"a\": [1, 2], \"b\": null}\n</parameter>\n\
                     <parameter=flag>\ntrue\n</parameter>\n\
                     </function>\n",
                    false
                ),
                ("</tool_call>", true),
                ("<|im_end|>", true),
                ("\n", true),
                ("<|im_start|>tool\n", true),
                ("sunny", false),
                ("\n<|im_end|>\n", true),
                ("<|im_start|>assistant\n", true),
                ("<think>", true),
            ])
        );
    }

    #[test]
    fn assistant_without_reasoning_or_content_keeps_an_empty_think_block() {
        let request = Request::new(json!([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "a", "function": {"name": "ping", "arguments": ""}},
                {"id": "b", "function": {"name": "pong"}}
            ]}
        ]))
        .no_generation_prompt();
        assert!(text(&request).ends_with(
            "<|im_start|>assistant\n<think></think>\
             <tool_call>\n<function=ping>\n</function>\n</tool_call>\
             <tool_call>\n<function=pong>\n</function>\n</tool_call><|im_end|>\n"
        ));
        let prompt = Qwen4Formatter::default().render_prompt(&request).unwrap();
        assert_eq!(prompt.generation_state(), GenerationState::Unknown);
    }

    #[test]
    fn tool_call_arguments_accept_the_reference_shapes() {
        let call = |arguments: Value| {
            let request = Request::new(json!([{
                "role": "assistant",
                "tool_calls": [{"function": {"name": "f", "arguments": arguments}}]
            }]))
            .no_generation_prompt();
            Qwen4Formatter::default()
                .render_prompt(&request)
                .map(|prompt| {
                    let text = prompt.into_text();
                    let start = text.find("<function=f>\n").unwrap() + "<function=f>\n".len();
                    let end = text.find("</function>").unwrap();
                    text[start..end].to_string()
                })
                .map_err(|error| error.to_string())
        };

        // An object, a JSON string of one, and a list of objects render alike; the
        // list form keeps repeated keys.
        let one = "<parameter=a>\n1\n</parameter>\n";
        assert_eq!(call(json!({"a": 1})).unwrap(), one);
        assert_eq!(call(json!(" {\"a\": 1}\n")).unwrap(), one);
        assert_eq!(
            call(json!([{"a": 1}, {"a": "x y"}])).unwrap(),
            format!("{one}<parameter=a>\nx y\n</parameter>\n")
        );
        assert_eq!(call(json!("  ")).unwrap(), "");
        assert_eq!(call(Value::Null).unwrap(), "");
        // String values are raw, so text that spells markup or JSON stays as written.
        assert_eq!(
            call(json!({"code": "if a < b:\n  print(\"</parameter>\")"})).unwrap(),
            "<parameter=code>\nif a < b:\n  print(\"</parameter>\")\n</parameter>\n"
        );

        assert!(
            call(json!("{not json"))
                .unwrap_err()
                .starts_with("tool arguments not valid JSON")
        );
        assert!(
            call(json!([1]))
                .unwrap_err()
                .starts_with("list argument element must be an object")
        );
        assert!(
            call(json!(7))
                .unwrap_err()
                .starts_with("unsupported arguments type")
        );
        assert!(
            call(json!("[1, 2]"))
                .unwrap_err()
                .starts_with("list argument element must be an object")
        );
    }

    #[test]
    fn assistant_content_trims_only_outer_data_text() {
        let request = Request::new(json!([{
            "role": "assistant",
            "content": [
                {"type": "text", "text": "  "},
                {"type": "text", "text": " first "},
                {"type": "text", "text": ""},
                {"type": "text", "text": " second \u{1f}"},
                {"type": "text", "text": " "}
            ]
        }]))
        .no_generation_prompt();
        assert_eq!(
            segments(&request)[3..],
            pairs(&[
                ("<|im_start|>assistant\n", true),
                ("<think>", true),
                ("</think>", true),
                ("first ", false),
                (" second", false),
                ("<|im_end|>", true),
                ("\n", true),
            ])
        );

        // Trimming stops at a media placeholder from either end.
        let request = Request::new(json!([{
            "role": "assistant",
            "content": [
                {"type": "text", "text": " a "},
                {"type": "image_url", "image_url": {"url": "x"}},
                {"type": "text", "text": " b "},
                {"type": "image_url", "image_url": {"url": "y"}},
                {"type": "text", "text": "  "}
            ]
        }]))
        .no_generation_prompt();
        assert_eq!(
            segments(&request)[6..11],
            pairs(&[
                ("a ", false),
                (IMAGE_PLACEHOLDER, true),
                (" b ", false),
                (IMAGE_PLACEHOLDER, true),
                ("<|im_end|>", true),
            ])
        );
    }

    #[test]
    fn reasoning_accepts_the_alias_and_part_lists() {
        let think = |message: Value| {
            let rendered = text(&Request::new(json!([message])).no_generation_prompt());
            let start = rendered.find("<think>").unwrap() + "<think>".len();
            let end = rendered.find("</think>").unwrap();
            rendered[start..end].to_string()
        };
        assert_eq!(
            think(json!({"role": "assistant", "reasoning": " plan "})),
            "plan"
        );
        assert_eq!(
            think(json!({"role": "assistant", "reasoning_content": [
                "a", {"type": "text", "text": "b"}, {"text": "c"}
            ]})),
            "abc"
        );
        // A present `reasoning_content` wins over the alias, even when null.
        assert_eq!(
            think(json!({"role": "assistant", "reasoning_content": null, "reasoning": "x"})),
            ""
        );
    }

    #[test]
    fn preserve_thinking_false_drops_reasoning_before_the_last_user_turn() {
        let messages = json!([
            {"role": "user", "content": "one"},
            {"role": "assistant", "reasoning_content": "first", "content": "1"},
            {"role": "user", "content": "two"},
            {"role": "assistant", "reasoning_content": "second", "content": "2"}
        ]);
        let kept = text(&Request::new(messages.clone()).no_generation_prompt());
        assert!(kept.contains("<think>first</think>1"));
        assert!(kept.contains("<think>second</think>2"));

        let dropped = text(
            &Request::new(messages.clone())
                .arg("preserve_thinking", json!(false))
                .no_generation_prompt(),
        );
        assert!(dropped.contains("<think></think>1"));
        assert!(dropped.contains("<think>second</think>2"));

        // `null` means the default, which preserves.
        let default = text(
            &Request::new(messages)
                .arg("preserve_thinking", Value::Null)
                .no_generation_prompt(),
        );
        assert_eq!(default, kept);

        // With no user turn there is no history boundary, so all reasoning is kept.
        let no_user = text(
            &Request::new(json!([
                {"role": "assistant", "reasoning_content": "only", "content": "x"}
            ]))
            .arg("preserve_thinking", json!(false))
            .no_generation_prompt(),
        );
        assert!(no_user.contains("<think>only</think>x"));

        assert!(
            error(
                &Request::new(json!([{"role": "user", "content": "hi"}]))
                    .arg("preserve_thinking", json!("no"))
            )
            .starts_with("unsupported preserve_thinking value")
        );
    }

    fn tool_history(results: Value) -> Request {
        let mut messages = vec![
            json!({"role": "user", "content": "go"}),
            json!({"role": "assistant", "tool_calls": [
                {"id": "a", "function": {"name": "first", "arguments": "{}"}},
                {"id": "b", "function": {"name": "second", "arguments": "{}"}}
            ]}),
        ];
        messages.extend(results.as_array().unwrap().iter().cloned());
        Request::new(Value::Array(messages))
    }

    #[test]
    fn tool_results_are_reordered_to_call_order() {
        let request = tool_history(json!([
            {"role": "tool", "tool_call_id": "b", "content": "B"},
            {"role": "tool", "tool_call_id": "a", "content": "A"}
        ]));
        assert!(
            text(&request)
                .contains("<|im_start|>tool\nA\n<|im_end|>\n<|im_start|>tool\nB\n<|im_end|>\n")
        );
        assert_eq!(
            Qwen4Formatter::default().media_message_order(&request),
            Some(vec![0, 1, 3, 2])
        );

        // Already in call order: no explicit media order is needed.
        let request = tool_history(json!([
            {"role": "tool", "tool_call_id": "a", "content": "A"},
            {"role": "tool", "tool_call_id": "b", "content": "B"}
        ]));
        assert_eq!(
            Qwen4Formatter::default().media_message_order(&request),
            None
        );
    }

    #[test]
    fn a_run_with_an_unknown_call_id_keeps_its_input_order() {
        for results in [
            json!([
                {"role": "tool", "tool_call_id": "b", "content": "B"},
                {"role": "tool", "tool_call_id": "zzz", "content": "Z"},
                {"role": "tool", "tool_call_id": "a", "content": "A"}
            ]),
            json!([
                {"role": "tool", "tool_call_id": "b", "content": "B"},
                {"role": "tool", "content": "Z"},
                {"role": "tool", "tool_call_id": "a", "content": "A"}
            ]),
        ] {
            let request = tool_history(results);
            assert!(text(&request).contains(
                "<|im_start|>tool\nB\n<|im_end|>\n<|im_start|>tool\nZ\n<|im_end|>\n\
                 <|im_start|>tool\nA\n<|im_end|>\n"
            ));
            assert_eq!(
                Qwen4Formatter::default().media_message_order(&request),
                None
            );
        }
    }

    #[test]
    fn call_ids_stay_valid_across_a_user_turn_and_reset_at_the_next_assistant() {
        // The id index is replaced only by an assistant message, so a second run after
        // a user turn still sorts by the same calls.
        let request = tool_history(json!([
            {"role": "tool", "tool_call_id": "a", "content": "A1"},
            {"role": "user", "content": "more"},
            {"role": "tool", "tool_call_id": "b", "content": "B2"},
            {"role": "tool", "tool_call_id": "a", "content": "A2"}
        ]));
        assert_eq!(
            Qwen4Formatter::default().media_message_order(&request),
            Some(vec![0, 1, 2, 3, 5, 4])
        );

        let request = tool_history(json!([
            {"role": "assistant", "content": "done"},
            {"role": "tool", "tool_call_id": "b", "content": "B"},
            {"role": "tool", "tool_call_id": "a", "content": "A"}
        ]));
        assert_eq!(
            Qwen4Formatter::default().media_message_order(&request),
            None
        );
    }

    #[test]
    fn media_parts_are_placeholder_control_segments() {
        let request = Request::new(json!([{
            "role": "user",
            "content": [
                {"type": "text", "text": "look <|image_pad|>"},
                {"type": "image_url", "image_url": {"url": "http://example.com/a.png"}},
                {"type": "video_url", "video_url": {"url": "http://example.com/a.mp4"}},
                {"type": "input_audio", "input_audio": {"data": "", "format": "wav"}},
                "tail"
            ]
        }]));
        assert_eq!(
            segments(&request)[4..9],
            pairs(&[
                ("look <|image_pad|>", false),
                (IMAGE_PLACEHOLDER, true),
                (VIDEO_PLACEHOLDER, true),
                (AUDIO_PLACEHOLDER, true),
                ("tail", false),
            ])
        );

        let request = Request::new(json!([{
            "role": "user",
            "content": [{"type": "file", "file": {"file_id": "f"}}]
        }]));
        assert_eq!(error(&request), "unsupported content part type: \"file\"");
    }

    #[test]
    fn developer_is_a_system_turn_and_other_roles_are_rejected() {
        let request = Request::new(json!([
            {"role": "developer", "content": "Rules."},
            {"role": "user", "content": "hi"}
        ]));
        assert!(text(&request).contains("<|im_start|>system\nRules.<|im_end|>\n"));

        let request = Request::new(json!([{"role": "function", "content": "x"}]));
        assert!(error(&request).starts_with("unsupported message role: \"function\""));
        let request = Request::new(json!([{"content": "x"}]));
        assert_eq!(error(&request), "message role must be a string");
    }

    #[test]
    fn non_string_content_is_rendered_as_python_json() {
        let request = Request::new(json!([
            {"role": "tool", "content": {"temp": 21.5, "ok": true}}
        ]))
        .no_generation_prompt();
        assert!(
            text(&request)
                .ends_with("<|im_start|>tool\n{\"temp\": 21.5, \"ok\": true}\n<|im_end|>\n")
        );
    }

    #[test]
    fn factory_selects_the_formatter_by_model_type_only() {
        let selected = |model_type: Option<&str>| {
            crate::qwen4_formatter_for(&model_type.map(str::to_owned), false).is_some()
        };
        assert!(selected(Some("qwen4_moe")));
        // The previous generation ships a Jinja template and keeps using it.
        assert!(!selected(Some("qwen4_exp")));
        assert!(!selected(None));
        // The selector that takes no `tool_choice: "none"` setting must not pick Qwen4.
        assert!(crate::native_formatter_for(&Some("qwen4_moe".to_string()), "qwen4-35b").is_none());
    }

    /// The shared request rules run before the formatter: a nested `off` must reach
    /// it beside `thinking: false`, not as a contradicting pair.
    #[test]
    fn nested_effort_off_passes_through_the_shared_request_rules() {
        let nested = [("reasoning_effort".to_string(), json!("off"))];
        let mut args = Some(HashMap::from(nested));
        crate::request_rules::fold_reasoning_args(&mut args, None, None);
        let mut request = Request::new(json!([{"role": "user", "content": "hi"}]));
        request.args = args.unwrap();
        assert!(text(&request).ends_with("<|im_start|>assistant\n<think></think>"));
    }

    /// The `qwen3` gate reads only the toggles, and the shared rules write
    /// none under `adaptive`: `off` would close the prompt under an open gate.
    #[test]
    fn adaptive_thinking_conflicts_with_effort_off() {
        use crate::request_rules::{ThinkingInput, fold_reasoning_args};
        use crate::thinking::sglang_reasoning_enabled;
        let folded = |mode: Option<ThinkingInput>, effort: &str, top_level: bool| {
            let nested = [("reasoning_effort".to_string(), json!(effort))];
            let mut args = (!top_level).then(|| HashMap::from(nested));
            fold_reasoning_args(&mut args, mode, top_level.then(|| json!(effort)));
            let mut request = Request::new(json!([{"role": "user", "content": "hi"}]));
            request.args = args.unwrap();
            request
        };
        let gate = |req: &Request| sglang_reasoning_enabled(Some("qwen3"), Some(&req.args));
        let state = |request: &Request| {
            Qwen4Formatter::default()
                .render_prompt(request)
                .unwrap()
                .generation_state()
        };

        let off = folded(None, "off", false);
        assert_eq!(state(&off), GenerationState::Response);
        assert!(!gate(&off));
        let high = folded(Some(ThinkingInput::Adaptive), "high", false);
        assert_eq!(state(&high), GenerationState::Reasoning);
        assert!(gate(&high));
        for (effort, top_level) in [("off", false), ("none", false), ("off", true)] {
            let request = folded(Some(ThinkingInput::Adaptive), effort, top_level);
            assert!(gate(&request), "{effort} {top_level}");
            assert_eq!(
                error(&request),
                "conflict thinking settings: thinking_mode=\"adaptive\" reasoning_effort=\"off\""
            );
        }
    }

    #[test]
    fn shared_selection_passes_the_tool_choice_none_setting() {
        let mut request = Request::new(json!([{"role": "user", "content": "hi"}]))
            .with_tools(json!([{"type": "function", "function": {"name": "a"}}]));
        request.tool_choice = Some(json!("none"));
        let skip_hf = || panic!("Qwen4 must not read an HF template");
        for exclude in [false, true] {
            let selection = crate::model::FormatterSelection {
                model_type: Some("qwen4_moe"),
                exclude_tools_when_tool_choice_none: exclude,
                ..Default::default()
            };
            let (crate::PromptFormatter::OAI(formatter), kind) = selection.select(skip_hf).unwrap();
            assert_eq!(kind, crate::model::FormatterKind::Qwen4);
            let rendered = formatter.render(&request).unwrap();
            assert_eq!(rendered.contains("# Tools"), !exclude);
        }
    }
}
