// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use anyhow::{Result, ensure};
use either::Either;
use minijinja::Environment;

use super::formatters::{configure_hf_jinja_env, normalize_jinja_syntax_only};
use super::tokcfg::named_templates;
use super::{ChatTemplate, ChatTemplateValue, ContextMixins, JinjaEnvironment};
use crate::PromptRenderError;

/// Compiled Hugging Face chat templates for rendering a caller-owned JSON context.
/// A renderer can be shared across threads and reused for multiple requests.
///
/// Supply the variables the template reads, including `messages`, `tools`,
/// `documents`, `add_generation_prompt`, and special tokens such as `bos_token`,
/// `eos_token`, and `unk_token`. Special tokens from [`ChatTemplate`] are not
/// injected. Configured [`ContextMixins`] supply fallbacks for missing keys
/// (for example, [`Llama3DateTime`](crate::PromptContextMixin::Llama3DateTime)
/// supplies `datetime`). Explicit JSON values, including `null` and `""`, win.
///
/// The MiniJinja environment uses `lstrip_blocks`/`trim_blocks` with
/// auto-escaping disabled (`AutoEscape::None`), Python `str` formatting for
/// floats, lists, and dictionaries during template interpolation and `|string`,
/// and for list and dict arguments in `|format`. It provides the `format`,
/// `string`, `trim`, `length`, `tojson`, and `fromjson` / `from_json` filters,
/// `minijinja-contrib`'s `pycompat` methods with Python whitespace/line-break
/// semantics, and the `raise_exception` and `strftime_now` functions. It
/// translates executable `{% generation %}` / `{% endgeneration %}` to
/// `{% with %}` / `{% endwith %}` and `.items()` to `|items`. It skips Dynamo's
/// OpenAI request rewrites, load-time capability probes, and semantic patches
/// for `EffortTemplate`, Gemma4, and MiniMax-M2.
///
/// # Trust boundary
///
/// Rendering returns a plain [`String`]. It bypasses the control-token literal
/// shielding (including Harmony shielding) that
/// [`render_prompt`](crate::OAIPromptFormatter::render_prompt) can carry in
/// [`RenderedPrompt`](crate::RenderedPrompt). Callers own the trust boundary
/// between template-authored markers and control-token spellings in input text.
///
/// # Example
///
/// ```
/// use dynamo_renderer::{ChatTemplateValue, ContextMixins, HfJinjaRenderer};
/// use serde_json::json;
///
/// let template: ChatTemplateValue = serde_json::from_value(json!("{{ messages[0].content }}"))?;
/// let renderer = HfJinjaRenderer::from_template(&template, ContextMixins::default())?;
/// let context = json!({"messages": [{"role": "user", "content": "Hello"}]});
/// assert_eq!(renderer.render_raw_context("default", &context)?, "Hello");
/// # Ok::<(), anyhow::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct HfJinjaRenderer {
    env: Environment<'static>,
    mixins: ContextMixins,
}

impl HfJinjaRenderer {
    /// Compile the `chat_template` field of a tokenizer configuration.
    /// Returns an error if the field is absent or its templates cannot be compiled.
    pub fn new(config: &ChatTemplate, mixins: ContextMixins) -> Result<Self> {
        Self::from_template(config.required_chat_template()?, mixins)
    }

    /// Compile a single source as both `default` and `tool_use`, or register
    /// the declared names in a list of templates. List entries may be
    /// `{"name": "...", "template": "..."}` pairs or maps from names to sources.
    /// Returns an error for invalid syntax or a list containing no templates.
    pub fn from_template(template: &ChatTemplateValue, mixins: ContextMixins) -> Result<Self> {
        let mut env = JinjaEnvironment::default().env();
        env.set_auto_escape_callback(|_| minijinja::AutoEscape::None);
        configure_hf_jinja_env(&mut env);
        match &template.0 {
            Either::Left(source) => {
                let normalized = normalize_jinja_syntax_only(source);
                env.add_template_owned("default", normalized.clone())?;
                env.add_template_owned("tool_use", normalized)?;
            }
            Either::Right(entries) => {
                for (name, source) in named_templates(entries) {
                    env.add_template_owned(name.clone(), normalize_jinja_syntax_only(source))?;
                }
                ensure!(
                    env.templates().next().is_some(),
                    "chat_template contains no named templates"
                );
            }
        }
        Ok(Self { env, mixins })
    }

    /// Whether a compiled template is available under this exact name.
    pub fn has_template(&self, name: &str) -> bool {
        self.env.get_template(name).is_ok()
    }

    /// Render the named template with the supplied JSON object and any mixin
    /// fallbacks. Returns [`PromptRenderError::InvalidRequest`] for a non-object
    /// context or, when `serde_json/arbitrary_precision` is enabled, for a JSON
    /// number outside MiniJinja's representable range (integers outside
    /// `i128..=u128` or non-finite floats). In a default build (without
    /// `arbitrary_precision`), `serde_json` rounds integers outside `i64..=u64`
    /// to `f64` when the caller parses the context, so they render as floats
    /// rather than returning `InvalidRequest`. Propagates MiniJinja lookup and
    /// rendering errors.
    pub fn render_raw_context(
        &self,
        template_name: &str,
        context: &serde_json::Value,
    ) -> Result<String> {
        let serde_json::Value::Object(entries) = context else {
            return Err(PromptRenderError::invalid_request(
                "raw template context must be a JSON object",
            )
            .into());
        };
        let tmpl = self.env.get_template(template_name)?;
        let ctx = self.mixins.context_with_fallbacks(entries)?;
        Ok(tmpl.render(&ctx)?)
    }
}
