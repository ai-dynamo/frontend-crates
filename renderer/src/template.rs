// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::HashSet, sync::Arc};

use anyhow::{Ok, Result};
use minijinja::Environment;

use super::PromptContextMixin;
use super::kimi_k3::KimiVersion;

mod context;
mod effort;
mod formatters;
mod minimax_m2;
mod oai;
mod tokcfg;
mod tool_result_order;

use super::{OAIPromptFormatter, PromptFormatter};
pub use oai::may_be_fix_tool_schema;
pub(crate) use oai::tools_before_schema_backfill;
pub use tokcfg::{ChatTemplate, ChatTemplateValue};

/// If the model is a DeepSeek family whose HF repo doesn't ship a Jinja
/// `chat_template`, return the native Rust formatter for it. Returns `None`
/// for everything else (the caller then loads the HF `tokenizer_config.json`
/// template via [`PromptFormatter::from_parts`]).
///
/// `model_type_lower` is the lowercased `config.json` `model_type` (authoritative,
/// survives `--served-model-name` renames); `display_name_lower` is the
/// lowercased served name, used only as a fallback when `model_type` is absent.
pub fn deepseek_formatter_for(
    model_type_lower: &Option<String>,
    display_name_lower: &str,
) -> Option<PromptFormatter> {
    if is_deepseek_v41(model_type_lower, display_name_lower) {
        return Some(PromptFormatter::OAI(Arc::new(
            super::deepseek::v41::DeepSeekV41Formatter,
        )));
    }
    if is_deepseek_v4(model_type_lower, display_name_lower) {
        tracing::info!(
            model_type = ?model_type_lower,
            display_name = %display_name_lower,
            "Detected DeepSeek V4 model, using native Rust formatter",
        );
        return Some(PromptFormatter::OAI(Arc::new(
            super::deepseek::v4::DeepSeekV4Formatter::new_thinking(),
        )));
    }
    if is_deepseek_v3_2_non_exp(model_type_lower, display_name_lower) {
        tracing::info!("Detected DeepSeek V3.2 model (non-Exp), using native Rust formatter");
        return Some(PromptFormatter::OAI(Arc::new(
            super::deepseek::v32::DeepSeekV32Formatter::new_thinking(),
        )));
    }
    None
}

/// If the model is Kimi K3 or K3.1, return its native XTML formatter. Neither ships a
/// Jinja chat template and must preserve special-vs-ordinary segment boundaries
/// until tokenization.
pub fn kimi_k3_formatter_for(
    model_type_lower: &Option<String>,
    display_name_lower: &str,
    exclude_tools_when_tool_choice_none: bool,
) -> Option<PromptFormatter> {
    let formatter = KimiVersion::detect(model_type_lower.as_deref(), display_name_lower)?
        .formatter(exclude_tools_when_tool_choice_none);
    tracing::info!(
        model_type = ?model_type_lower,
        display_name = %display_name_lower,
        "Detected Kimi K3 family model, using native Rust XTML formatter",
    );
    Some(PromptFormatter::OAI(Arc::new(formatter)))
}

impl KimiVersion {
    /// Match lowercased identifiers. A configured model type takes precedence over aliases.
    pub fn detect(model_type: Option<&str>, name: &str) -> Option<Self> {
        match model_type {
            Some("kimi_k3") => Some(Self::K3),
            Some("kimi_k31") => Some(Self::K31),
            Some(_) => None,
            None if [
                "kimi-k3.1",
                "kimi_k3.1",
                "kimik3.1",
                "kimi-k31",
                "kimi_k31",
                "kimik31",
            ]
            .iter()
            .any(|needle| name.contains(needle)) =>
            {
                Some(Self::K31)
            }
            None if ["kimi-k3", "kimi_k3", "kimik3"]
                .iter()
                .any(|needle| name.contains(needle)) =>
            {
                Some(Self::K3)
            }
            None => None,
        }
    }
}

/// If the model is Qwen4 (`model_type: qwen4_moe`), return its native formatter. The
/// checkpoint ships no Jinja chat template at its root; its reference encoder must keep
/// special-vs-ordinary segment boundaries until tokenization.
///
/// Selection is by the `config.json` model type only. The previous generation
/// (`qwen4_exp`) ships a Jinja template and keeps using it.
///
/// Like Kimi K3, Qwen4 is not selected by [`native_formatter_for`]: the caller states here
/// whether `tool_choice: "none"` drops the tools from the prompt.
pub fn qwen4_formatter_for(
    model_type_lower: &Option<String>,
    exclude_tools_when_tool_choice_none: bool,
) -> Option<PromptFormatter> {
    if model_type_lower.as_deref() != Some("qwen4_moe") {
        return None;
    }
    tracing::info!(
        model_type = ?model_type_lower,
        "Detected Qwen4 model, using native Rust formatter",
    );
    Some(PromptFormatter::OAI(Arc::new(
        super::qwen4::Qwen4Formatter::new(exclude_tools_when_tool_choice_none),
    )))
}

/// Select a native formatter for model families that do not ship a usable HF
/// `chat_template`.
///
/// Inkling is selected only from the authoritative `config.json` model type;
/// unlike display-name substring matching, this remains stable under
/// `--served-model-name` aliases. DeepSeek keeps its existing fallback for
/// older model cards that do not publish `model_type`.
pub fn native_formatter_for(
    model_type_lower: &Option<String>,
    display_name_lower: &str,
) -> Option<PromptFormatter> {
    // Ergo has no HF chat template and needs native CONTROL-token framing.
    // Select by the checkpoint's model_type so served-name aliases cannot
    // change which prompt protocol is used.
    if model_type_lower.as_deref() == Some("ergo") {
        return Some(PromptFormatter::OAI(Arc::new(super::ergo::ErgoFormatter)));
    }
    if model_type_lower.as_deref() == Some("inkling_mm_model") {
        tracing::info!(
            model_type = ?model_type_lower,
            "Detected Inkling model, using native Rust formatter",
        );
        return Some(PromptFormatter::OAI(Arc::new(
            super::inkling::InklingFormatter,
        )));
    }

    deepseek_formatter_for(model_type_lower, display_name_lower)
}

/// [`native_formatter_for`], with the choice that
/// [`ChatTemplate::with_request_control_tokens_as_text`] gives chat templates.
///
/// These formatters return a segmented prompt, so a control-token spelling in
/// request text encodes as ordinary text. `false` turns that off: the prompt
/// comes back as one text and the tokenizer matches every spelling in it, as
/// before the formatters returned segments. Ergo keeps its segments either
/// way: its encoder tokenizes each segment on its own, so one text would give
/// other token IDs.
pub fn native_formatter_for_with(
    model_type_lower: &Option<String>,
    display_name_lower: &str,
    request_control_tokens_as_text: bool,
) -> Option<PromptFormatter> {
    let PromptFormatter::OAI(formatter) =
        native_formatter_for(model_type_lower, display_name_lower)?;
    let keeps_segments =
        request_control_tokens_as_text || model_type_lower.as_deref() == Some("ergo");
    Some(PromptFormatter::OAI(if keeps_segments {
        formatter
    } else {
        Arc::new(WholeText(formatter))
    }))
}

/// A formatter whose prompt is tokenized as one text, with the generation state
/// and applied thinking the inner formatter reports. Every other method is the
/// inner formatter's; forward any method added to [`OAIPromptFormatter`] here.
struct WholeText(Arc<dyn OAIPromptFormatter>);

impl OAIPromptFormatter for WholeText {
    fn supports_add_generation_prompt(&self) -> bool {
        self.0.supports_add_generation_prompt()
    }

    fn supports_native_tools(&self, request: &dyn super::OAIChatLikeRequest) -> bool {
        self.0.supports_native_tools(request)
    }

    fn render(&self, req: &dyn super::OAIChatLikeRequest) -> Result<String> {
        self.0.render(req)
    }

    fn media_message_order(&self, request: &dyn super::OAIChatLikeRequest) -> Option<Vec<usize>> {
        self.0.media_message_order(request)
    }

    fn render_prompt(&self, req: &dyn super::OAIChatLikeRequest) -> Result<super::RenderedPrompt> {
        let prompt = self.0.render_prompt(req)?;
        let state = prompt.generation_state();
        let thinking = prompt.applied_thinking();
        Ok(super::RenderedPrompt::text(prompt.into_text())
            .with_generation_state(state)
            .with_applied_thinking(thinking))
    }

    fn renders_continuation_natively(&self) -> bool {
        self.0.renders_continuation_natively()
    }
}

/// How message `content` is shaped before the HF chat template sees it, with
/// the semantics of vLLM's `--chat-template-content-format`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum ChatTemplateContentFormat {
    /// Probe the template at load and pick a shape for it (Dynamo's default).
    #[default]
    Auto,
    /// Flatten every message's content to one string, as vLLM's `string`
    /// format does with its default `interleave_mm_strings=False`: one
    /// placeholder per media item first, then the text parts, all joined
    /// with `\n`.
    String(MediaPlaceholders),
    /// Pass every message's content as a list of parts, as vLLM's `openai`
    /// format does.
    OpenAi,
}

/// The model's placeholder for each modality, as vLLM's `get_placeholder_str`
/// returns it. `{n}` is replaced with the item's 1-based index among that
/// modality's items in the whole conversation. An empty placeholder adds none.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MediaPlaceholders {
    pub image: String,
    pub video: String,
    pub audio: String,
}

impl PromptFormatter {
    pub fn from_parts(
        config: ChatTemplate,
        context: ContextMixins,
        exclude_tools_when_tool_choice_none: bool,
    ) -> Result<PromptFormatter> {
        Self::from_parts_with_content_format(
            config,
            context,
            exclude_tools_when_tool_choice_none,
            ChatTemplateContentFormat::Auto,
        )
    }

    /// [`PromptFormatter::from_parts`] with an explicit content format.
    pub fn from_parts_with_content_format(
        config: ChatTemplate,
        context: ContextMixins,
        exclude_tools_when_tool_choice_none: bool,
        content_format: ChatTemplateContentFormat,
    ) -> Result<PromptFormatter> {
        let mut formatter = HfTokenizerConfigJsonFormatter::with_options(
            config,
            context,
            exclude_tools_when_tool_choice_none,
        )?;
        // Like vLLM, warn when the forced format disagrees with the template.
        if matches!(content_format, ChatTemplateContentFormat::String(_))
            && formatter.requires_content_arrays
        {
            tracing::warn!(
                "chat template content format is `string`, but the template renders text only \
                 from content arrays, so message text may be dropped"
            );
        }
        formatter.content_format = content_format;
        Ok(Self::OAI(Arc::new(formatter)))
    }
}

/// Chat Template Jinja Renderer
///
/// Manages a Jinja environment with registered templates for chat formatting.
/// Handles two types of ChatTemplateValue templates:
///
/// 1. String template: Registered as the 'default' template
/// 2. Map template: Contains 'tool_use' and/or 'default' templates
///    - tool_use: Template for tool-based interactions
///    - default: Template for standard chat interactions
///
///   If the map contains both keys, the `tool_use` template is registered as the `tool_use` template
///   and the `default` template is registered as the `default` template.
struct JinjaEnvironment {
    env: Environment<'static>,
}

#[derive(Debug, Default, Clone, Copy)]
enum DeveloperFallback {
    #[default]
    Preserve,
    RewriteInPlace,
    Consolidate,
}

/// Which message-shape restrictions one chat template enforces, probed once at
/// load. Each rewrite in `normalize_system_messages` is gated on its own flag:
/// the restrictions are independent, so a template that rejects a non-leading
/// `system` (Qwen3.5) but accepts consecutive `user` turns keeps those turns
/// separate instead of being reshaped for a rule it does not have.
#[derive(Debug, Default, Clone, Copy)]
struct SystemNormalization {
    /// How to retain instructions the selected template omits or rejects.
    fallback_developer: DeveloperFallback,
    fallback_developer_in_history: DeveloperFallback,
    /// Template raises on a `system` turn that is not first.
    demote_nonleading_system: bool,
    /// Template raises on two adjacent `user` turns.
    coalesce_consecutive_users: bool,
}

impl SystemNormalization {
    /// A developer rewritten in place becomes a non-leading `system` turn; when
    /// this template demotes those to `user`, consolidate into the leading turn.
    fn keep_rewritten_developers_as_system(&mut self) {
        if self.demote_nonleading_system {
            for fallback in [
                &mut self.fallback_developer,
                &mut self.fallback_developer_in_history,
            ] {
                if matches!(fallback, DeveloperFallback::RewriteInPlace) {
                    *fallback = DeveloperFallback::Consolidate;
                }
            }
        }
    }

    fn is_required(&self) -> bool {
        !matches!(self.fallback_developer, DeveloperFallback::Preserve)
            || !matches!(
                self.fallback_developer_in_history,
                DeveloperFallback::Preserve
            )
            || self.demote_nonleading_system
            || self.coalesce_consecutive_users
    }
}

/// Formatter for HuggingFace tokenizer config JSON templates
///
/// Implements chat template rendering based on HuggingFace's tokenizer_config.json format.
/// Supports:
/// - Tool usage templates
/// - Generation prompts
/// - Context mixins for template customization
#[derive(Debug)]
struct HfTokenizerConfigJsonFormatter {
    default_effort_template: Option<effort::EffortTemplate>,
    tool_use_effort_template: Option<effort::EffortTemplate>,
    env: Environment<'static>,
    config: ChatTemplate,
    /// The model's control-token spellings. They are shielded in request text
    /// so only template-owned markers encode as control tokens, unless
    /// [`ChatTemplate::with_request_control_tokens_as_text`] turns that off
    /// for a template without Harmony framing.
    control_markers: oai::ControlMarkers,
    /// Marker rules for explicit reasoning in a template that skips inline
    /// `<think>` parsing. All other template-readable markers stay visible.
    explicit_reasoning_control_markers: Option<oai::ControlMarkers>,
    mixins: Arc<ContextMixins>,
    supports_add_generation_prompt: bool,
    /// How message content is shaped for the template. `Auto` uses
    /// `requires_content_arrays`, per-role text-array capabilities, and
    /// `image_placeholder_template`.
    content_format: ChatTemplateContentFormat,
    requires_content_arrays: bool,
    /// Roles whose text parts the selected template renders without printing
    /// their containers. Keep these arrays so the template owns separators.
    default_native_text_array_roles: Vec<&'static str>,
    tool_use_native_text_array_roles: Vec<&'static str>,
    /// When true, strip tool definitions from the chat template when tool_choice is "none".
    /// This prevents models from generating raw XML tool calls in the content field.
    exclude_tools_when_tool_choice_none: bool,
    /// Cached per selected template variant; native namespace rendering was
    /// introduced by the template's `deferred_render_mode` argument.
    /// A capable default must not opt an older tool-use variant into native tools.
    default_template_handles_native_tools: bool,
    tool_use_template_handles_native_tools: bool,
    /// Per selected template variant: true when the template puts each run of
    /// tool results into call order (GLM-5.3-Flash), so media must follow it.
    default_template_sorts_tool_results: bool,
    tool_use_template_sorts_tool_results: bool,
    /// True if the `default` template natively references `reasoning_content`.
    /// When true and rendering through `default`, skip injection — the template
    /// handles it. Tracked separately for `default` and `tool_use` because HF
    /// configs may register different sources for each: Gemma4's `tool_use`
    /// template is adapted by `normalize_chat_template_source` to read
    /// `reasoning_content`, while its `default` template is not. A single global
    /// flag would wrongly suppress injection on the untouched `default` path and
    /// silently drop prior assistant reasoning on no-tool renders.
    default_template_handles_reasoning: bool,
    /// True if the `tool_use` template natively references `reasoning_content`.
    /// See `default_template_handles_reasoning` for rationale.
    tool_use_template_handles_reasoning: bool,
    /// True if the `default` template renders a string `reasoning_content` but
    /// not the segment array sent with interleaved tool calls (MiniMax-M2 and
    /// Qwen3 read it only when it `is string`). When true and rendering through
    /// `default`, join the segments into the string the template expects.
    default_template_requires_reasoning_string: bool,
    /// See `default_template_requires_reasoning_string` for rationale.
    tool_use_template_requires_reasoning_string: bool,
    /// True when the `default` template renders `""` on tool-call assistant
    /// turns but rejects null or omitted `content`. When true, rendering normalizes
    /// null/omitted `content` to `""` on assistant messages with tool calls.
    default_template_requires_tool_call_content_string: bool,
    /// See `default_template_requires_tool_call_content_string` for rationale.
    tool_use_template_requires_tool_call_content_string: bool,
    /// Whether each variant keeps inline `<think>` spellings in content when
    /// `reasoning_content` supplies the reasoning separately.
    default_preserves_think_literals_with_reasoning: bool,
    tool_use_preserves_think_literals_with_reasoning: bool,
    /// Per-family placeholder template for image content parts when flattening
    /// mixed text+image content arrays into a single string (`preserve_arrays`
    /// = false path). `{n}` in the template is substituted with the 1-based
    /// image index. `None` when the model's chat template handles content
    /// arrays natively (Qwen-VL family) or when we have no flatten strategy
    /// for it (no MM-aware routing benefit either way).
    image_placeholder_template: Option<&'static str>,
    /// True if the `default` template branches on `tool_call.arguments is string`
    /// and renders string arguments verbatim (Qwen3, Hermes, etc.; templates that
    /// only use the test to reject strings don't count). When true and rendering
    /// through `default`, skip pre-parsing the JSON-string
    /// `tool_calls[].function.arguments` into an object — the template wants the
    /// raw string verbatim. Pre-parsing forces the `tojson`-with-object branch and
    /// re-emits with minijinja's compact separators, which breaks append-only
    /// prefix matching across multi-step tool-use turns. Tracked separately for
    /// `default` and `tool_use` because HF configs may register different sources
    /// for each, and because `arguments is string` is tool_calls-specific — legacy
    /// `function_call.arguments` lives outside that branch and is still
    /// normalized unconditionally.
    default_template_handles_tool_calls_arguments_string: bool,
    /// True if the `tool_use` template branches on `tool_call.arguments is string`.
    /// See `default_template_handles_tool_calls_arguments_string` for rationale.
    tool_use_template_handles_tool_calls_arguments_string: bool,
    /// Message-shape restrictions the `default` template enforces.
    default_system_normalization: SystemNormalization,
    /// Message-shape restrictions the `tool_use` template enforces.
    /// Kept separate because dict-form HF configs may register templates with
    /// different constraints.
    tool_use_system_normalization: SystemNormalization,
}

// /// OpenAI Standard Prompt Formatter
// pub trait StandardPromptFormatter {
//     fn render(&self, context: &impl StandardPromptContext) -> Result<String>;
// }

// pub trait StandardPromptContext {
//     fn messages(&self) -> Value;
//     fn tools(&self) -> Option<Value>;
// }

#[derive(Debug, Clone, Default)]
pub struct ContextMixins {
    context_mixins: HashSet<PromptContextMixin>,
}

fn is_deepseek_v41(model_type_lower: &Option<String>, display_name_lower: &str) -> bool {
    match model_type_lower.as_deref() {
        Some("deepseek_v41") => true,
        Some(_) => false,
        None => [
            "deepseek-v4.1",
            "deepseek_v4.1",
            "deepseek.v4.1",
            "deepseekv4.1",
        ]
        .iter()
        .any(|prefix| {
            display_name_lower
                .strip_prefix(prefix)
                .is_some_and(|suffix| suffix.is_empty() || suffix.starts_with(['-', '_', '.']))
        }),
    }
}

/// Decides whether to activate the DeepSeek-V4 native formatter.
///
/// Primary signal: config.json `model_type`. DeepSeek-V4-Pro and V4-Flash both
/// ship `"model_type": "deepseek_v4"`, set by the model author — this survives
/// any `--served-model-name` rename.
///
/// Fallback: `display_name`, tight-matched against
/// `^deepseek(?:[-_.])?v4(?:[-_.]|$)`. Only consulted when config.json is
/// absent (tokenizer-only MDCs) or unreadable; a concrete config.json value
/// that is *not* `deepseek_v4` is authoritative and suppresses the fallback.
fn is_deepseek_v4(model_type_lower: &Option<String>, display_name_lower: &str) -> bool {
    match model_type_lower.as_deref() {
        Some("deepseek_v4") => true,
        Some(_) => false, // config.json says something else — trust it
        None => is_deepseek_v4_name(display_name_lower),
    }
}

/// Decides whether to activate the DeepSeek-V3.2 (non-Exp) native formatter.
/// Same config-primary / name-fallback rule as V4.
fn is_deepseek_v3_2_non_exp(model_type_lower: &Option<String>, display_name_lower: &str) -> bool {
    let name_match = display_name_lower.contains("deepseek")
        && display_name_lower.contains("v3.2")
        && !display_name_lower.contains("exp");
    match model_type_lower.as_deref() {
        // HF ships `deepseek_v32` (no underscore between 3 and 2); Dynamo's
        // internal/tool-parser key is `deepseek_v3_2`. Accept both.
        Some("deepseek_v3_2" | "deepseek_v32") => !display_name_lower.contains("exp"),
        Some(_) => false,
        None => name_match,
    }
}

/// Tight, anchored match for DeepSeek-V4 display names. Equivalent to the
/// regex `^deepseek(?:[-_.])?v4(?:[-_.]|$)` over an already-lowercased string.
/// Written with string ops to avoid pulling in the `regex` crate.
///
/// Rejects composite names that previously short-circuited the V4 branch:
/// - `deepseek-v3.2-v4-foo` (the `v3.2` variant is the real one)
/// - `deepseek-v40` / `deepseek-v4pro` (no separator after `v4`)
/// - `my-deepseek-v4` (prefix must be at the start)
fn is_deepseek_v4_name(name_lower: &str) -> bool {
    let Some(rest) = name_lower.strip_prefix("deepseek") else {
        return false;
    };
    // Optional single separator between "deepseek" and "v4".
    let rest = rest
        .strip_prefix(|c: char| matches!(c, '-' | '_' | '.'))
        .unwrap_or(rest);
    let Some(after_v4) = rest.strip_prefix("v4") else {
        return false;
    };
    // `v4` must end the name or be followed by a separator — anything else
    // (e.g. `v40`, `v4pro`) is a different model family.
    after_v4.is_empty() || after_v4.starts_with(['-', '_', '.'])
}

#[cfg(test)]
mod detection_tests {
    use super::{KimiVersion, is_deepseek_v3_2_non_exp, is_deepseek_v4, is_deepseek_v4_name};

    #[test]
    fn kimi_k3_detection_prefers_config_model_type() {
        assert_eq!(
            KimiVersion::detect(Some("kimi_k3"), "kimi-k3.1"),
            Some(KimiVersion::K3)
        );
        assert_eq!(
            KimiVersion::detect(Some("kimi_k31"), "served-name"),
            Some(KimiVersion::K31)
        );
        assert_eq!(
            KimiVersion::detect(Some("kimi_k2"), "moonshot-kimi-k3"),
            None
        );
        assert_eq!(
            KimiVersion::detect(None, "moonshot-kimi-k3"),
            Some(KimiVersion::K3)
        );
        assert_eq!(
            KimiVersion::detect(None, "kimi_k3-instruct"),
            Some(KimiVersion::K3)
        );
        for name in [
            "kimi-k3.1-pro",
            "kimi_k3.1",
            "kimik3.1",
            "kimi-k31",
            "kimi_k31",
            "kimik31",
        ] {
            assert_eq!(
                KimiVersion::detect(None, name),
                Some(KimiVersion::K31),
                "{name}"
            );
        }
        assert_eq!(KimiVersion::detect(None, "kimi-k2.5"), None);
    }

    #[test]
    fn v4_name_matches_canonical_variants() {
        for name in [
            "deepseek-v4",
            "deepseek_v4",
            "deepseek.v4",
            "deepseekv4",
            "deepseek-v4-pro",
            "deepseek-v4-flash",
            "deepseek-v4-flash-2507",
            "deepseek-v4.1",
            "deepseek_v4_thinking",
        ] {
            assert!(is_deepseek_v4_name(name), "expected {name} to match V4");
        }
    }

    #[test]
    fn v4_name_rejects_non_v4() {
        // Composite names that previously short-circuited to V4 before the
        // V3.2 branch — now correctly rejected.
        for name in [
            "deepseek-v3.2-v4-foo",
            "my-deepseek-v4",
            "deepseek-v40",
            "deepseek-v4pro",
            "deepseekv40",
            "deepseek-v3",
            "deepseek-v3.2",
            "deepseek-r1",
            "qwen3-v4", // only deepseek-prefixed names qualify
            "dsflash",
            "",
        ] {
            assert!(
                !is_deepseek_v4_name(name),
                "expected {name} to NOT match V4",
            );
        }
    }

    #[test]
    fn v4_detection_prefers_config_model_type() {
        // config.json `model_type = "deepseek_v4"` wins regardless of what
        // the operator calls the model via --served-model-name.
        let v4 = Some("deepseek_v4".to_string());
        for display in ["dsflash", "my-pet-model", "llama-3-8b", ""] {
            assert!(
                is_deepseek_v4(&v4, display),
                "config says deepseek_v4, display {display:?} — expected V4",
            );
        }

        // A concrete non-V4 config.json suppresses the display-name fallback.
        // Even if the operator names the served model "deepseek-v4", a model
        // with `model_type = "llama"` is NOT DeepSeek-V4.
        let llama = Some("llama".to_string());
        for display in ["deepseek-v4", "deepseek-v4-flash", "anything"] {
            assert!(
                !is_deepseek_v4(&llama, display),
                "config says llama, display {display:?} — expected NOT V4",
            );
        }

        // No config.json — fall back to display-name match.
        assert!(is_deepseek_v4(&None, "deepseek-v4-flash"));
        assert!(!is_deepseek_v4(&None, "dsflash"));

        // A config.json with `"model_type": ""` is treated as "no signal" at
        // the call site (normalized to None before is_deepseek_v4 is called),
        // so the display-name fallback still runs — pin that contract.
        let empty: Option<String> = None;
        assert!(is_deepseek_v4(&empty, "deepseek-v4-flash"));
        assert!(!is_deepseek_v4(&empty, "dsflash"));
    }

    #[test]
    fn v3_2_detection_prefers_config_model_type() {
        // config says deepseek_v3_2, any non-"exp" display name triggers.
        let v3_2 = Some("deepseek_v3_2".to_string());
        assert!(is_deepseek_v3_2_non_exp(&v3_2, "whatever"));
        assert!(is_deepseek_v3_2_non_exp(&v3_2, "deepseek-v3.2"));
        // V3.2-Exp is a separate model family; suppress even via config.
        assert!(!is_deepseek_v3_2_non_exp(&v3_2, "deepseek-v3.2-exp"));

        // The actual HF config.json spelling has no underscore between 3 and 2
        // (`deepseek_v32`). It must trigger identically to the internal key.
        let hf_real = Some("deepseek_v32".to_string());
        assert!(is_deepseek_v3_2_non_exp(&hf_real, "whatever"));
        assert!(is_deepseek_v3_2_non_exp(&hf_real, "deepseek-v3.2-nvfp4"));
        assert!(!is_deepseek_v3_2_non_exp(&hf_real, "deepseek-v3.2-exp"));

        // Other config types lose regardless of display name.
        let other = Some("deepseek_v4".to_string());
        assert!(!is_deepseek_v3_2_non_exp(&other, "deepseek-v3.2"));

        // No config — fall back to the original display-name heuristic.
        assert!(is_deepseek_v3_2_non_exp(&None, "deepseek-v3.2-pro"));
        assert!(!is_deepseek_v3_2_non_exp(&None, "deepseek-v3.2-exp"));
        assert!(!is_deepseek_v3_2_non_exp(&None, "deepseek-v4"));
    }
}
