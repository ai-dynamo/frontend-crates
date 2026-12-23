// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Prompt Formatting
//!
//! Standalone, runtime-free chat-template / prompt formatting for
//! OpenAI-compatible inference frontends. Renders HuggingFace `chat_template`
//! jinja2 (via `minijinja` + `minijinja-contrib` pycompat), handles tool
//! usage formatting and generation-prompt handling.
//!
//! Consumers implement [`OAIChatLikeRequest`] for their request type (or use
//! the ready-made impl for `dynamo-protocols`' OpenAI chat request) and render
//! with a [`PromptFormatter`] built from a HuggingFace `tokenizer_config.json`
//! ([`ChatTemplate`]).
//!
//! This crate is a *bridge* between OpenAI request types ([`dynamo_protocols`])
//! and prompt rendering. Most formatters return text; segment-sensitive
//! formats (native ones, and chat templates unless
//! [`ChatTemplate::with_request_control_tokens_as_text`] turns it off)
//! preserve tokenizer policy through [`RenderedPrompt`].
//! [`native_formatter_for_with`] gives the native DeepSeek and Inkling
//! formatters the same choice.

// TODO:
// 1. Query if `add_generation_prompt` is present in the prompt template
// 2. Support for models with add_generation_prompt:
//    - PALS (Prefix-Assisted Language Sampling)
//    - Continuation - Detected on user turns, where we can return
//      partial assistant responses without add_generation_prompt

use anyhow::{Context, Result};
use minijinja::value::Value;
use std::collections::HashMap;
use std::sync::Arc;

/// Re-export of `dynamo-tokenizers` as a one-import convenience: consumers that
/// want both tokenization and chat templating can reach the tokenizer types via
/// `dynamo_renderer::dynamo_tokenizers::*` without adding a second dependency.
pub use dynamo_tokenizers;

pub mod beam;
pub mod deepseek;
pub mod ergo;
pub mod inkling;
pub mod kimi_k3;
pub mod mistral;
pub mod model;
mod python;
pub mod qwen4;
pub mod request_rules;
mod template;
pub mod thinking;

pub use template::{
    ChatTemplate, ChatTemplateContentFormat, ChatTemplateValue, ContextMixins, MediaPlaceholders,
    deepseek_formatter_for, kimi_k3_formatter_for, may_be_fix_tool_schema, native_formatter_for,
    native_formatter_for_with, qwen4_formatter_for,
};

/// Selects which context-mixin behaviors a template renders with.
///
/// Carried on the model deployment card (`prompt_context`) and consumed by the
/// chat-template renderer via [`ContextMixins`].
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum PromptContextMixin {
    /// Support OAI Chat Messages and Tools
    OaiChat,

    /// Enables templates with `{{datetime}}` to be rendered with the current date and time.
    Llama3DateTime,
}

/// Shared helper: extract a boolean thinking toggle from `chat_template_args`.
///
/// Reads the two equivalent keys (`thinking`, `enable_thinking` — vLLM's
/// canonical kwarg) in order and returns the first bool value found, or `None`
/// if neither key is present (or neither carries a bool). Used by the V4
/// formatter's `resolve_thinking_mode` and by reasoning-parser gating in
/// consumers so both paths agree on the signal interpretation.
pub fn thinking_bool_from_args(args: Option<&HashMap<String, serde_json::Value>>) -> Option<bool> {
    let args = args?;
    for key in ["thinking", "enable_thinking"] {
        if let Some(v) = args.get(key).and_then(|x| x.as_bool()) {
            return Some(v);
        }
    }
    None
}

fn emit_default_thinking_effort(args: Option<&HashMap<String, serde_json::Value>>) -> Result<bool> {
    match args.and_then(|args| args.get("emit_default_thinking_effort")) {
        Some(serde_json::Value::Bool(emit)) => Ok(*emit),
        None | Some(serde_json::Value::Null) => Ok(true),
        Some(_) => Err(PromptRenderError::invalid_request(
            "emit_default_thinking_effort must be a boolean",
        )
        .into()),
    }
}

#[derive(Debug)]
pub enum TokenInput {
    Single(Vec<u32>),
    Batch(Vec<Vec<u32>>),
}

#[derive(Debug)]
pub enum TextInput {
    Single(String),
    Batch(Vec<String>),
}

#[derive(Debug)]
pub enum PromptInput {
    Tokens(TokenInput),
    Text(TextInput),
}

/// One owned prompt segment with an explicit special-token trust boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderedSegment {
    pub text: String,
    pub allow_special: bool,
}

impl RenderedSegment {
    pub fn new(text: impl Into<String>, allow_special: bool) -> Self {
        Self {
            text: text.into(),
            allow_special,
        }
    }

    pub fn as_encode_segment(&self) -> dynamo_tokenizers::EncodeSegment<'_> {
        dynamo_tokenizers::EncodeSegment::new(&self.text, self.allow_special)
    }
}

/// The continuation point established by a prompt renderer.
///
/// This describes emitted structure, not the request's thinking preference.
/// Consumers should resolve it once for parser and constraint initialization.
/// It does not specify who owns the reasoning boundary or a parser's policy.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum GenerationState {
    /// No claim about the continuation point, including arbitrary templates.
    #[default]
    Unknown,
    /// The assistant turn comes next but no content channel has been selected.
    Unopened,
    /// Generation continues inside reasoning.
    Reasoning,
    /// Generation continues inside the response channel.
    Response,
}

/// A rendered prompt plus its optional tokenization boundaries.
///
/// The prompt owns its segment text while `dynamo-tokenizers` borrows that text
/// during encoding. Keeping the types separate preserves the tokenizer crate's
/// published zero-copy `EncodeSegment<'_>` API.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderedPrompt {
    text: String,
    segments: Option<Vec<RenderedSegment>>,
    generation_state: GenerationState,
    /// Number of trailing segments that form the assistant generation stub.
    ///
    /// Some reference APIs (Moonshot's Kimi K3) render a channel-opening stub
    /// such as `<|open|>response<|sep|>` after the conversation so the model
    /// starts inside the right channel, but exclude those tokens from the
    /// reported `usage.prompt_tokens`. The renderer records how many trailing
    /// segments belong to that stub so callers can apply the same convention
    /// without hardcoding a token count. Zero for every other prompt.
    pending_segments: usize,
    /// Thinking state the selected formatter applied, when it can report one.
    applied_thinking: Option<bool>,
}

impl RenderedPrompt {
    pub fn text(text: String) -> Self {
        Self {
            text,
            segments: None,
            generation_state: GenerationState::Unknown,
            pending_segments: 0,
            applied_thinking: None,
        }
    }

    pub fn segmented(segments: Vec<RenderedSegment>) -> Self {
        Self::segmented_with_pending(segments, 0)
    }

    /// Build a segmented prompt whose last `pending_segments` segments are the
    /// assistant generation stub (see [`RenderedPrompt::pending_segments`]).
    ///
    /// # Panics
    ///
    /// Panics if `pending_segments` exceeds the number of segments; a renderer
    /// that claims more pending segments than it produced is a bug.
    pub fn segmented_with_pending(segments: Vec<RenderedSegment>, pending_segments: usize) -> Self {
        assert!(
            pending_segments <= segments.len(),
            "pending_segments ({pending_segments}) exceeds rendered segments ({})",
            segments.len()
        );
        let text = segments
            .iter()
            .map(|segment| segment.text.as_str())
            .collect();
        Self {
            text,
            segments: Some(segments),
            generation_state: GenerationState::Unknown,
            pending_segments,
            applied_thinking: None,
        }
    }

    /// Attach the continuation point established by this prompt's encoder.
    ///
    /// Any later transformation of the prompt must preserve this fact or reset
    /// it to `Unknown`. Do not infer it from untrusted message text.
    pub fn with_generation_state(mut self, state: GenerationState) -> Self {
        self.generation_state = state;
        self
    }

    /// Attach the thinking state applied by this formatter.
    /// Dynamo keeps its own request rules until it adopts parser preparation.
    pub fn with_applied_thinking(mut self, thinking: Option<bool>) -> Self {
        self.applied_thinking = thinking;
        self
    }

    /// Thinking state applied by this formatter, or None when it cannot report one.
    /// Dynamo keeps its own request rules until it adopts parser preparation.
    pub fn applied_thinking(&self) -> Option<bool> {
        self.applied_thinking
    }

    pub fn generation_state(&self) -> GenerationState {
        self.generation_state
    }

    pub fn as_str(&self) -> &str {
        &self.text
    }

    pub fn segments(&self) -> Option<&[RenderedSegment]> {
        self.segments.as_deref()
    }

    pub fn encode_segments(&self) -> Option<Vec<dynamo_tokenizers::EncodeSegment<'_>>> {
        Some(
            self.segments()?
                .iter()
                .map(RenderedSegment::as_encode_segment)
                .collect(),
        )
    }

    /// Number of trailing segments that form the assistant generation stub.
    ///
    /// Zero when the prompt is unsegmented, when no generation prompt was
    /// added, or when the renderer has no stub convention to report.
    pub fn pending_segments(&self) -> usize {
        self.pending_segments
    }

    /// The trailing generation-stub segments, or `None` for unsegmented prompts.
    ///
    /// Callers that report usage under the reference API's convention encode
    /// these and subtract their token count from the physical prompt length.
    pub fn pending_encode_segments(&self) -> Option<Vec<dynamo_tokenizers::EncodeSegment<'_>>> {
        let segments = self.segments()?;
        let start = segments.len() - self.pending_segments;
        Some(
            segments[start..]
                .iter()
                .map(RenderedSegment::as_encode_segment)
                .collect(),
        )
    }

    /// Discard tokenization boundaries, pending segments, and generation-state metadata.
    pub fn into_text(self) -> String {
        self.text
    }
}

/// Prompt text a native renderer writes in order: its own control tokens become
/// control segments, and all other text, template wording and request text
/// alike, joins one ordinary segment until the next control token.
///
/// Segments then break only where the tokenizer already splits on added tokens,
/// so a prompt that spells no control token in its text encodes to the same ids
/// as its joined text, and one that does keeps that spelling ordinary.
#[derive(Debug, Default)]
pub(crate) struct PromptBuilder {
    segments: Vec<RenderedSegment>,
}

impl PromptBuilder {
    pub(crate) fn control(&mut self, token: &str) {
        self.segments.push(RenderedSegment::new(token, true));
    }

    pub(crate) fn push_str(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        match self.segments.last_mut() {
            Some(segment) if !segment.allow_special => segment.text.push_str(text),
            _ => self.segments.push(RenderedSegment::new(text, false)),
        }
    }

    pub(crate) fn push(&mut self, ch: char) {
        self.push_str(ch.encode_utf8(&mut [0; 4]));
    }

    pub(crate) fn into_prompt(self) -> RenderedPrompt {
        RenderedPrompt::segmented(self.segments)
    }
}

impl std::fmt::Write for PromptBuilder {
    fn write_str(&mut self, text: &str) -> std::fmt::Result {
        self.push_str(text);
        Ok(())
    }
}

/// A prompt-rendering failure caused by the request rather than server state.
///
/// Callers can downcast an [`anyhow::Error`] to this type and map it to their
/// protocol's invalid-request status without treating every template failure as
/// a client error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PromptRenderError {
    InvalidRequest(String),
}

impl PromptRenderError {
    pub fn invalid_request(message: impl Into<String>) -> Self {
        Self::InvalidRequest(message.into())
    }
}

impl std::fmt::Display for PromptRenderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidRequest(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for PromptRenderError {}

/// Trait that defines a request that can map to an OpenAI-like request.
///
/// Implement this for your request type to render it through a
/// [`PromptFormatter`]. Media/multimodal IO config is intentionally *not* part
/// of this trait — it is a preprocessing concern owned by the consumer, kept
/// off the rendering surface so this crate stays runtime-free.
pub trait OAIChatLikeRequest {
    fn model(&self) -> String;
    fn messages(&self) -> Value;
    /// Preserve Responses replay metadata that typed Chat messages cannot express.
    /// Typed messages remain available for media collection.
    fn template_messages_json_override(&self) -> Option<serde_json::Value> {
        None
    }

    /// Optional fast path for rendering without calling [`Self::messages`].
    ///
    /// Returning `Some` requires the same serialized messages, including all
    /// transformations, as `messages()`. Adapters that rewrite messages must
    /// return `None` unless this slice includes those same changes.
    fn typed_messages(&self) -> Option<&[dynamo_protocols::types::ChatCompletionRequestMessage]> {
        None
    }
    fn tools(&self) -> Option<Value> {
        None
    }
    /// Unadapted tools, when available. This may be only the callable subset
    /// under `allowed_tools`. Renderers that need the selected prompt catalog
    /// and custom-tool conversion should use [`Self::tools`] instead.
    fn raw_tools(&self) -> Option<Value> {
        None
    }
    /// Namespace/deferred tool definitions retained by a Responses adapter.
    /// The formatter uses these only when its selected template supports them.
    fn template_tools(&self) -> Option<Value> {
        None
    }
    fn tool_choice(&self) -> Option<Value> {
        None
    }
    fn response_format(&self) -> Option<Value> {
        None
    }

    /// OpenAI-compatible reasoning-effort control, when the request type
    /// exposes it as a top-level field.
    fn reasoning_effort(&self) -> Option<Value> {
        None
    }

    fn should_add_generation_prompt(&self) -> bool;

    /// Whether the caller explicitly requested continuation of the final turn.
    ///
    /// This is distinct from suppressing a new generation prompt. Native
    /// protocols can assign different semantics to those two operations.
    fn continue_final_message(&self) -> bool {
        false
    }

    /// Optional additional args to merge into the chat template context
    fn chat_template_args(&self) -> Option<&HashMap<String, serde_json::Value>> {
        None
    }

    /// Returns the type of input for the prompt. Default is Text.
    fn prompt_input_type(&self) -> PromptInput {
        PromptInput::Text(TextInput::Single(String::new()))
    }

    /// Extract tokens if the input is pre-tokenized
    fn extract_tokens(&self) -> Option<TokenInput> {
        None
    }

    fn extract_text(&self) -> Option<TextInput> {
        None
    }

    fn mm_processor_kwargs(&self) -> Option<&serde_json::Value> {
        None
    }
}

/// Native renderers and normalization work on JSON, so avoid a MiniJinja
/// round trip when the request exposes its typed messages.
pub(crate) fn messages_to_json(req: &dyn OAIChatLikeRequest) -> Result<serde_json::Value> {
    // Apply replay metadata before the typed fast path can discard it.
    let mut messages = if let Some(messages) = req.template_messages_json_override() {
        Ok(messages)
    } else if let Some(messages) = req.typed_messages() {
        // Custom API calls must become function calls even on this fast path.
        dynamo_protocols::types::chat_messages_for_function_template(messages)
    } else {
        crate::python::template_json(req.messages())
    }
    .context("Failed to convert messages to JSON")?;
    normalize_refusals(&mut messages);
    Ok(messages)
}

/// Make an assistant's refusal ordinary text in `content`, the field that templates
/// and native formatters read. As in vLLM, a `refusal` part becomes a `text` part,
/// and a top-level `refusal` is used only when `content` is empty.
pub(crate) fn normalize_refusals(messages: &mut serde_json::Value) {
    for message in messages.as_array_mut().into_iter().flatten() {
        if message["role"] != "assistant" {
            continue;
        }
        let parts = message.get_mut("content").and_then(|c| c.as_array_mut());
        for part in parts.into_iter().flatten() {
            if part["type"] == "refusal"
                && part["refusal"].is_string()
                && let Some(part) = part.as_object_mut()
                && let Some(refusal) = part.shift_remove("refusal")
            {
                part.insert("type".into(), "text".into());
                part.insert("text".into(), refusal);
            }
        }
        let content = &message["content"];
        if (content.is_null() || *content == "" || content.as_array().is_some_and(Vec::is_empty))
            && message["refusal"].as_str().is_some_and(|r| !r.is_empty())
            && let Some(message) = message.as_object_mut()
            && let Some(refusal) = message.shift_remove("refusal")
        {
            message.insert("content".into(), refusal);
        }
    }
}

pub trait OAIPromptFormatter: Send + Sync + 'static {
    fn supports_add_generation_prompt(&self) -> bool;
    /// Older/native formatters keep flattened tools unless they opt into this shape.
    fn supports_native_tools(&self, _request: &dyn OAIChatLikeRequest) -> bool {
        false
    }
    fn render(&self, req: &dyn OAIChatLikeRequest) -> Result<String>;

    /// Source message indices in rendered media order; `None` preserves arrival order.
    /// An explicit order must be a permutation of all source-message indices.
    /// Parts within each message retain their original order.
    fn media_message_order(&self, _request: &dyn OAIChatLikeRequest) -> Option<Vec<usize>> {
        None
    }

    fn render_prompt(&self, req: &dyn OAIChatLikeRequest) -> Result<RenderedPrompt> {
        self.render(req).map(RenderedPrompt::text)
    }

    /// Whether this formatter leaves a final assistant turn open by itself
    /// when [`OAIChatLikeRequest::should_add_generation_prompt`] is false.
    /// Callers must then skip their marker-and-truncate emulation of
    /// `continue_final_message`.
    fn renders_continuation_natively(&self) -> bool {
        false
    }
}

/// Reject Kimi-style Partial Mode in a formatter that cannot leave the final
/// assistant turn open for continuation.
///
/// `partial: false` and `partial: null` are ordinary message metadata and are
/// intentionally ignored. Supporting formatters (currently Kimi K3) do not
/// call this helper and implement the open-turn rendering themselves.
pub(crate) fn reject_unsupported_partial_assistant(messages: &serde_json::Value) -> Result<()> {
    let has_partial =
        messages.as_array().into_iter().flatten().any(|message| {
            message.get("partial").and_then(serde_json::Value::as_bool) == Some(true)
        });
    if has_partial {
        return Err(PromptRenderError::invalid_request(
            "assistant `partial: true` is not supported by this model's prompt formatter",
        )
        .into());
    }
    Ok(())
}

/// Reject non-empty message-level tool declarations on roles where a formatter
/// does not support that field. `tools: null` and `tools: []` declare nothing.
pub(crate) fn reject_unsupported_message_tools(
    messages: &serde_json::Value,
    supported_tool_roles: &[&str],
) -> Result<()> {
    let offending = messages.as_array().into_iter().flatten().find(|message| {
        let declares_tools = message
            .get("tools")
            .is_some_and(|tools| !tools.is_null() && !tools.as_array().is_some_and(Vec::is_empty));
        let role_is_supported = message
            .get("role")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|role| supported_tool_roles.contains(&role));
        declares_tools && !role_is_supported
    });

    if let Some(message) = offending {
        let role = message
            .get("role")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("<missing>");
        return Err(PromptRenderError::invalid_request(format!(
            "message-level `tools` on role {role:?} are not supported by this model's prompt \
             formatter"
        ))
        .into());
    }
    Ok(())
}

#[derive(Clone)]
pub enum PromptFormatter {
    OAI(Arc<dyn OAIPromptFormatter>),
}

// No-op formatter: used for models without chat_template
#[derive(Debug, Default)]
pub struct NoOpFormatter;

impl OAIPromptFormatter for NoOpFormatter {
    fn supports_add_generation_prompt(&self) -> bool {
        false
    }

    fn render(&self, req: &dyn OAIChatLikeRequest) -> Result<String> {
        let messages = req.messages();
        let messages_json = serde_json::to_value(&messages)?;
        reject_unsupported_partial_assistant(&messages_json)?;
        reject_unsupported_message_tools(&messages_json, &[])?;

        let first_message = messages
            .get_item_by_index(0)
            .map_err(|_| anyhow::Error::msg("No message at index 0 or messages array is empty"))?;

        let content = first_message
            .get_attr("content")
            .map_err(|_| anyhow::Error::msg("First message has no 'content' field"))?;

        let content_str = content
            .as_str()
            .ok_or_else(|| anyhow::Error::msg("Message content is not a string"))?
            .to_string();
        Ok(content_str)
    }
}

impl PromptFormatter {
    pub fn no_op() -> Self {
        Self::OAI(Arc::new(NoOpFormatter))
    }
}

#[cfg(test)]
mod rendered_prompt_tests {
    use super::{
        NoOpFormatter, OAIPromptFormatter, PromptBuilder, PromptRenderError, RenderedPrompt,
        RenderedSegment,
    };

    #[test]
    fn owned_segments_borrow_into_tokenizer_segments() {
        let prompt = RenderedPrompt::segmented(vec![
            RenderedSegment::new("<|open|>", true),
            RenderedSegment::new("user text", false),
        ]);

        let segments = prompt.encode_segments().expect("segmented prompt");
        assert_eq!(segments[0].text, "<|open|>");
        assert!(segments[0].allow_special);
        assert_eq!(segments[1].text, "user text");
        assert!(!segments[1].allow_special);
        assert_eq!(prompt.as_str(), "<|open|>user text");
    }

    #[test]
    fn prompt_builder_joins_ordinary_text_between_control_tokens() {
        use std::fmt::Write;

        let mut prompt = PromptBuilder::default();
        prompt.control("<s>");
        prompt.push_str("user ");
        let turn = 2;
        write!(prompt, "turn {turn}").unwrap();
        prompt.push('.');
        prompt.push_str("");
        prompt.control("</s>");
        prompt.push_str("");
        prompt.control("<s>");

        assert_eq!(
            prompt.into_prompt().segments().unwrap(),
            [
                RenderedSegment::new("<s>", true),
                RenderedSegment::new("user turn 2.", false),
                RenderedSegment::new("</s>", true),
                RenderedSegment::new("<s>", true),
            ]
        );
    }

    #[test]
    fn no_op_formatter_rejects_unsupported_partial_assistant() {
        let request: dynamo_protocols::types::CreateChatCompletionRequest =
            serde_json::from_value(serde_json::json!({
                "model": "test",
                "messages": [
                    {"role": "user", "content": "Continue"},
                    {"role": "assistant", "content": "prefix", "partial": true}
                ]
            }))
            .unwrap();

        let error = NoOpFormatter.render(&request).unwrap_err();
        assert!(matches!(
            error.downcast_ref::<PromptRenderError>(),
            Some(PromptRenderError::InvalidRequest(message))
                if message.contains("`partial: true` is not supported")
        ));
    }

    #[test]
    fn no_op_formatter_rejects_message_level_tools() {
        let request: dynamo_protocols::types::CreateChatCompletionRequest =
            serde_json::from_value(serde_json::json!({
                "model": "test",
                "messages": [
                    {"role": "system", "tools": [{"name": "lookup"}]},
                    {"role": "user", "content": "Continue"}
                ]
            }))
            .unwrap();

        let error = NoOpFormatter.render(&request).unwrap_err();
        assert!(matches!(
            error.downcast_ref::<PromptRenderError>(),
            Some(PromptRenderError::InvalidRequest(message))
                if message.contains("message-level `tools`")
        ));
    }

    #[test]
    fn rendered_prompt_pending_segments_default_to_zero() {
        let prompt = RenderedPrompt::segmented(vec![RenderedSegment::new("a", false)]);
        assert_eq!(prompt.pending_segments(), 0);
        assert!(prompt.pending_encode_segments().unwrap().is_empty());
        assert_eq!(RenderedPrompt::text("a".to_string()).pending_segments(), 0);
        assert!(
            RenderedPrompt::text("a".to_string())
                .pending_encode_segments()
                .is_none()
        );
    }

    #[test]
    fn rendered_prompt_exposes_formatter_applied_thinking() {
        let prompt =
            RenderedPrompt::text("assistant".to_string()).with_applied_thinking(Some(true));
        assert_eq!(prompt.applied_thinking(), Some(true));
        assert_eq!(
            RenderedPrompt::text("assistant".to_string()).applied_thinking(),
            None
        );
    }

    #[test]
    fn rendered_prompt_exposes_trailing_pending_segments() {
        let prompt = RenderedPrompt::segmented_with_pending(
            vec![
                RenderedSegment::new("prompt", false),
                RenderedSegment::new("<|open|>", true),
                RenderedSegment::new("response", false),
                RenderedSegment::new("<|sep|>", true),
            ],
            3,
        );
        assert_eq!(prompt.as_str(), "prompt<|open|>response<|sep|>");
        assert_eq!(prompt.pending_segments(), 3);
        let pending: Vec<&str> = prompt
            .pending_encode_segments()
            .unwrap()
            .iter()
            .map(|segment| segment.text)
            .collect();
        assert_eq!(pending, ["<|open|>", "response", "<|sep|>"]);
    }

    #[test]
    #[should_panic(expected = "pending_segments")]
    fn rendered_prompt_rejects_more_pending_than_segments() {
        RenderedPrompt::segmented_with_pending(vec![RenderedSegment::new("a", false)], 2);
    }
}

pub mod response_tools;
