// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Opt-in request shaping for chat templates.
//!
//! Request admission and HTTP errors are the caller's responsibility. These
//! helpers are not applied implicitly by the existing formatters.

mod continuation;
mod thinking;
mod tool_arguments;

pub use continuation::Continuation;
pub use thinking::{
    ThinkingInput, ThinkingRules, apply_default_thinking, fold_reasoning_args,
    has_thinking_control, is_thinking_control_key, reasoning_effort_disables_thinking,
};
pub use tool_arguments::normalize_tool_call_arguments;

use crate::{OAIChatLikeRequest, PromptInput, RenderedPrompt, TextInput};

/// The source of a rendered prompt. Token and batch input bypass rendering.
pub enum PromptSource {
    Skip,
    Raw(RenderedPrompt),
    Template,
}

/// Choose the source without evaluating the raw text callback for normal
/// template requests or for ineligible input. A missing raw prompt falls back
/// to the template.
pub fn prompt_source(
    request: &dyn OAIChatLikeRequest,
    raw_prompt: impl FnOnce() -> Option<String>,
) -> PromptSource {
    if !matches!(request.prompt_input_type(), PromptInput::Text(_))
        || !matches!(request.extract_text(), Some(TextInput::Single(_)))
    {
        PromptSource::Skip
    } else if let Some(text) = raw_prompt() {
        PromptSource::Raw(RenderedPrompt::text(text))
    } else {
        PromptSource::Template
    }
}

/// Apply the opted-in transforms before a formatter sees message history.
/// A normalization error does not suppress rendering; templates may still
/// accept the unparsed argument. Continuation detects missing markers later.
pub fn prepare_messages(
    messages: &mut serde_json::Value,
    parse_tool_arguments: bool,
    continuation: Option<&Continuation<'_>>,
) {
    if parse_tool_arguments && let Err(error) = normalize_tool_call_arguments(messages) {
        tracing::error!(
            %error,
            "tool_call arguments normalization failed; template rendering may fail if it calls .items() on a string"
        );
    }
    if let Some(continuation) = continuation
        && let Err(error) = continuation.prepare(messages)
    {
        tracing::debug!(
            %error,
            "continue_final_message marker not appended; truncation will reject the request"
        );
    }
}

/// Whether to open a new generation turn. Request admission can reject
/// conflicting flags before this rendering guard is used.
pub fn should_add_generation_prompt(explicit: Option<bool>, continue_final: Option<bool>) -> bool {
    continue_final != Some(true) && explicit.unwrap_or(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ChatTemplate, ContextMixins, PromptFormatter, TokenInput};
    use minijinja::Value;
    use serde_json::json;

    struct Chat(serde_json::Value);

    impl OAIChatLikeRequest for Chat {
        fn model(&self) -> String {
            "chat".into()
        }

        fn messages(&self) -> Value {
            Value::from_serialize(&self.0)
        }

        fn should_add_generation_prompt(&self) -> bool {
            false
        }

        fn prompt_input_type(&self) -> PromptInput {
            if self.0.is_null() {
                PromptInput::Tokens(TokenInput::Single(vec![1]))
            } else {
                PromptInput::Text(TextInput::Single(String::new()))
            }
        }

        fn extract_text(&self) -> Option<TextInput> {
            Some(TextInput::Single(String::new()))
        }
    }

    #[test]
    fn open_turn_and_object_arguments_render_together() {
        let completed = json!([{
            "role": "assistant",
            "content": "prefix",
            "tool_calls": [{
                "type": "function",
                "function": {"name": "lookup", "arguments": "{\"query\":\"hello\"}"}
            }]
        }]);
        // Explicitly support either representation so the formatter itself
        // leaves string arguments untouched.
        let config: ChatTemplate = serde_json::from_value(json!({
            "chat_template": "{% for m in messages %}{% for c in m.tool_calls %}{% if c.function.arguments is string %}{{ c.function.arguments }}{% else %}{{ c.function.arguments.query }}{% endif %}{% endfor %}{{ m.content }}<eot>{% endfor %}"
        }))
        .unwrap();
        let PromptFormatter::OAI(formatter) =
            PromptFormatter::from_parts(config, ContextMixins::default(), false).unwrap();
        assert_eq!(
            formatter.render(&Chat(completed.clone())).unwrap(),
            r#"{"query":"hello"}prefix<eot>"#
        );
        let mut open = completed;
        let continuation = Continuation::new("test");
        prepare_messages(&mut open, true, Some(&continuation));
        let result = formatter.render_prompt(&Chat(open)).unwrap();
        assert_eq!(
            continuation.finish(result).unwrap().0.as_str(),
            "helloprefix"
        );
    }

    #[test]
    fn generation_flags_keep_continuation_distinct() {
        assert!(should_add_generation_prompt(None, None));
        assert!(should_add_generation_prompt(Some(true), Some(false)));
        assert!(!should_add_generation_prompt(Some(false), None));
        assert!(!should_add_generation_prompt(Some(true), Some(true)));
        assert!(!should_add_generation_prompt(None, Some(true)));
    }

    #[test]
    fn continuation_survives_template_rewriting_the_last_turn() {
        let mut messages = json!([
            {"role": "user", "content": "same"},
            {"role": "user", "content": "previous"},
            {"role": "assistant", "content": "same"},
        ]);
        let config: ChatTemplate = serde_json::from_value(json!({
            "chat_template": "{%- for m in messages -%}{% if loop.last %}{{ m.content | upper }}{% else %}{{ m.content }}{% endif %}|{%- endfor -%}closed",
        }))
        .unwrap();
        let PromptFormatter::OAI(formatter) =
            PromptFormatter::from_parts(config, ContextMixins::default(), false).unwrap();
        let continuation = Continuation::new("test");
        prepare_messages(&mut messages, false, Some(&continuation));
        let raw = formatter.render_prompt(&Chat(messages)).unwrap();
        assert_eq!(
            continuation.finish(raw).unwrap().0.as_str(),
            "same|previous|SAME"
        );
    }

    #[test]
    fn prompt_source_does_not_materialize_ineligible_input() {
        assert!(matches!(
            prompt_source(&Chat(json!(null)), || panic!(
                "token input bypasses raw text"
            )),
            PromptSource::Skip
        ));
        let text = Chat(json!([]));
        assert!(matches!(
            prompt_source(&text, || None),
            PromptSource::Template
        ));
        let PromptSource::Raw(prompt) = prompt_source(&text, || Some("as supplied".into())) else {
            panic!("explicit raw text must bypass the template");
        };
        assert_eq!(prompt.as_str(), "as supplied");
    }
}
