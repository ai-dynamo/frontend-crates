// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde::Serialize;

use super::thinking::{GrammarScope, OutputStart, Thinking, ThinkingDecl};
use super::{Tool, UnifiedParser, UnifiedParserFactory, UnifiedParserStartingState};
use crate::structural_tag::StructuralTagBuilder;

/// Selection restrictions applied only when the host automatically chooses a generation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum AutoSelection {
    #[default]
    Unified,
    /// A reasoning-only selector does not identify the model's tool grammar.
    RequiresToolSelector,
    /// Rendering and decoding require both configured selectors.
    RequiresBothSelectors,
}

/// Vocabulary needed to distinguish a supported native wire format.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct RequiredVocabularyToken {
    pub token: String,
    pub tokenizer_description: String,
    pub legacy_parser: Option<String>,
}

impl RequiredVocabularyToken {
    /// Describe a token that must be present in the model vocabulary.
    pub fn new(token: impl Into<String>, tokenizer_description: impl Into<String>) -> Self {
        Self {
            token: token.into(),
            tokenizer_description: tokenizer_description.into(),
            legacy_parser: None,
        }
    }
}

/// Native grammar inspection used by hosts that reconcile backend completion evidence.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum NativeGrammar {
    #[default]
    Opaque,
    QwenXml,
    GlmXml,
}

/// Recognize call boundaries when parsed events interrupt the raw model stream.
pub trait NativeToolBoundary: Send {
    fn observe(&mut self, text: &str);
    fn outside_call(&self) -> bool;
    fn can_restart_call(&self) -> bool;
    fn resolve_opener(&self, held: &str, text: &str) -> Option<bool>;
    fn partial_opener_suffix_start(&self, text: &str) -> Option<usize>;
    fn first_call_marker(&self, text: &str) -> Option<usize>;
}

/// A grammar that consumes a tokenized assistant prefix before generated deltas.
#[derive(Clone, Copy)]
#[non_exhaustive]
pub struct TokenPromptPrefix {
    pub encode: fn(&str) -> anyhow::Result<Vec<u32>>,
    pub empty_assistant_prefix: &'static str,
    pub batch_prefix: fn(&str) -> Option<&'static str>,
}

impl TokenPromptPrefix {
    /// Supply the encoder and assistant-prefix handling for a token-based parser.
    pub const fn new(
        encode: fn(&str) -> anyhow::Result<Vec<u32>>,
        empty_assistant_prefix: &'static str,
        batch_prefix: fn(&str) -> Option<&'static str>,
    ) -> Self {
        Self {
            encode,
            empty_assistant_prefix,
            batch_prefix,
        }
    }
}

pub type NativeResponsePrefix = fn(&str) -> (&str, &'static str);

/// Immutable integration policy supplied with a parser factory.
#[derive(Clone, Serialize)]
#[non_exhaustive]
pub struct UnifiedParserDescriptor {
    // Identity and selection.
    /// Parser family name; both constructors use their family argument.
    pub family: String,
    /// Optional human-readable label used in user-facing diagnostics; None by default.
    pub display_label: Option<String>,
    /// Alternate selectors; new starts empty and builtin copies its aliases argument.
    pub aliases: Vec<String>,
    /// Older model-config names used by the host to find this parser; empty in both constructors.
    pub legacy_configuration_selectors: Vec<String>,
    /// Tool selectors this reasoning grammar accepts; empty in both constructors.
    pub compatible_tool_selectors: Vec<String>,
    /// How Auto selects this grammar; Unified in both constructors.
    pub auto_selection: AutoSelection,
    /// Selectors that identify this tool grammar without a separate tool selector; crate-internal and empty in both constructors.
    pub(crate) auto_without_tool_selectors: Vec<String>,

    // Deprecation.
    /// Selectors that still work but are deprecated; empty in both constructors.
    pub deprecated_aliases: Vec<String>,
    /// Note shown for deprecated selectors; None in both constructors.
    pub deprecation_note: Option<String>,

    // Parser inputs and prefix replay.
    /// Tokenizer vocabulary required by this parser; empty in both constructors.
    pub required_tokens: Vec<RequiredVocabularyToken>,
    /// Whether the parser accepts text input; true in both constructors.
    pub text_input: bool,
    /// Whether the parser accepts token IDs; false in both constructors.
    pub token_id_input: bool,
    /// Whether callers can checkpoint consumed parser state and fork a choice; false in both constructors.
    pub continuation: bool,
    /// Whether model special tokens must be retained; false in new and true in builtin.
    pub preserve_special_tokens: bool,
    /// Handler for prefixes in tokenized assistant prompts; None in both constructors.
    #[serde(skip)]
    pub token_prompt_prefix: Option<TokenPromptPrefix>,

    // Reasoning and rendered prompt.
    /// Request controls and parser startup policy for reasoning.
    pub thinking: ThinkingDecl,
    /// Whether reasoning is required; false in both constructors.
    pub reasoning_mandatory: bool,
    /// Native reasoning markers; None in new and a think-marker pair in builtin.
    pub reasoning_markers: Option<(&'static str, &'static str)>,
    /// Prompt format used to infer the starting channel; NoPrefill in new and Think in builtin.
    pub prompt_style: super::prefill::PromptStyle,
    /// How a prompt's trailing reasoning marker determines whether reasoning remains open; Unspecified in both constructors.
    pub prompt_closure: super::prefill::PromptClosure,

    // Native tool grammar.
    /// Native tool-call grammar; Opaque in both constructors.
    pub native_grammar: NativeGrammar,
    /// Scanner that finds native tool-call boundaries; None in both constructors.
    #[serde(skip)]
    pub native_tool_boundary: Option<fn() -> Box<dyn NativeToolBoundary>>,
    /// Extracts text and the native response marker before JSON-based starting-state inference; None in both constructors.
    #[serde(skip)]
    pub native_response_prefix: Option<NativeResponsePrefix>,
    /// Native tool-call opener; None in both constructors.
    pub native_tool_call_marker: Option<&'static str>,
    /// Opener for native calls without an outer envelope; None in both constructors.
    pub native_bare_invoke_marker: Option<&'static str>,

    // Batch prefill.
    /// How batch output reveals its initial channel; ModelOpensChannels in new and MarkerPair in builtin.
    pub batch_prefill: BatchPrefill,
    /// Marker pair used by batch prefill; None in both constructors.
    pub batch_markers: Option<(&'static str, &'static str)>,
    /// Whether marker-free batch output starts in the response channel; false in new and true in builtin.
    pub marker_free_batch_response: bool,
    /// Whether a native call owns marker-like text that follows it; false in both constructors.
    pub native_call_owns_following_markers: bool,
    /// End finder for a complete native call at byte zero; crate-internal and None in both constructors.
    #[serde(skip)]
    pub(crate) batch_native_call_end: Option<fn(&str) -> Option<usize>>,

    // Output and completion.
    /// Whether the host must notify this parser about model EOS; false in both constructors.
    pub notify_model_eos: bool,
    /// Whether truncation drops native calls emitted only by the final flush; false in both constructors.
    pub discard_native_flush_calls_on_truncation: bool,
    /// Whether parser errors fail the request; false in both constructors.
    pub errors_are_fatal: bool,
    /// Whether separate message phases are preserved; false in both constructors.
    pub preserve_message_phases: bool,
    /// Whether legacy parsing clears pending backend tool-call arguments at terminal or EOF when parser v2 is not selected; false in both constructors.
    pub legacy_backend_completion: bool,
    /// How native tool-call indices are assigned; preserve source indices by default.
    pub native_tool_index_allocation: ToolIndexAllocation,
    /// Whether native calls must be complete before they are emitted; false by default.
    pub require_complete_native_tool_calls: bool,
    /// Whether Responses output preserves a bare tool name instead of normalizing it; false by default.
    pub responses_preserve_bare_tool_spelling: bool,
    /// Whether the parser remains active for content decoding when tool calls are disabled; false by default.
    pub retain_for_content_when_tool_calls_disabled: bool,
    /// When decoded content replaces raw aggregate text; never by default.
    pub aggregate_content_fallback: AggregateContentFallback,
    /// Whether calls explicitly confirmed by the parser survive finalization; false by default.
    pub retain_parser_confirmed_calls: bool,
    /// Whether named tool definitions are rendered eagerly for Responses; false by default.
    pub render_named_tool_eagerly: bool,

    // Guided output.
    /// Builder for constrained structural-tag guidance; None in both constructors.
    #[serde(skip)]
    pub structural_tag_builder: Option<&'static StructuralTagBuilder>,
    /// Constraint guidance for this parser; defaults in new, while builtin sets structural-tag fields from its builder.
    pub guidance: Guidance,
}

/// How raw output reveals the channel left open by an unavailable prompt.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum BatchPrefill {
    #[default]
    ModelOpensChannels,
    MarkerPair,
    NamedChannels,
    HarmonyChannels,
}

/// Constraint formats a parser can consume without changing its native wire format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct Guidance {
    /// Whether structural-tag guidance is available; false by default and derived from the builder in builtin.
    pub structural_tag: bool,
    /// Whether structural tags constrain every turn; false by default and derived from the builder in builtin.
    pub whole_turn: bool,
    /// Whether Mistral Lark guidance is available; false by default and in builtin.
    pub mistral_lark: bool,
    /// Native argument framing required by guidance; None by default and in builtin.
    pub argument_framing: Option<super::ArgumentFraming>,
    /// Whether malformed calls must be rejected; false by default and in builtin.
    pub reject_malformed_calls: bool,
    /// Whether EOS completes a guided call; false by default and in builtin.
    pub eos_completes_calls: bool,
    /// How guidance handles a forced tool choice; Generic by default and in builtin.
    pub forced_tool_choice: ForcedToolGuidance,
    /// Whether a reasoning selector can choose this guidance; false by default and in builtin.
    pub from_reasoning_selector: bool,
    /// Whether this parser owns reasoning-boundary guidance; false by default and in builtin.
    pub owns_reasoning_boundary: bool,
    /// Whether structured output uses parser-defined frames; false by default and in builtin.
    pub frames_structured_output: bool,
    /// Whether required parallel tool calls use a JSON array; false by default.
    pub required_parallel_tool_calls_as_array: bool,
    /// Whether JSON guidance can be wrapped when generation starts inside reasoning; false by default.
    pub reasoning_aware_json: bool,
    /// Whether backend reasoning-exclusion metadata is ignored; false by default.
    pub ignore_backend_reasoning_exclusion: bool,
    /// Whether structural guidance accepts arguments in any key order; true by default.
    pub supports_tool_arguments_any_order: bool,
}

impl Default for Guidance {
    fn default() -> Self {
        Self {
            structural_tag: false,
            whole_turn: false,
            mistral_lark: false,
            argument_framing: None,
            reject_malformed_calls: false,
            eos_completes_calls: false,
            forced_tool_choice: ForcedToolGuidance::default(),
            from_reasoning_selector: false,
            owns_reasoning_boundary: false,
            frames_structured_output: false,
            required_parallel_tool_calls_as_array: false,
            reasoning_aware_json: false,
            ignore_backend_reasoning_exclusion: false,
            supports_tool_arguments_any_order: true,
        }
    }
}

/// How parser events are mapped to externally visible tool-call indices.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ToolIndexAllocation {
    #[default]
    PreserveSource,
    Sequential,
}

/// When decoded content replaces the original text during aggregate finalization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum AggregateContentFallback {
    #[default]
    Never,
    WhenNativeMarkersArePresent,
    Always,
}

/// Constraint needed for a forced tool choice on this parser's wire format.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ForcedToolGuidance {
    #[default]
    Generic,
    Native,
    PreferTagForNamed,
    PreferTagForForced,
    RequireTagForNamed,
    RequireTagForForced,
}

impl ForcedToolGuidance {
    pub fn prefers_tag(self, named: bool) -> bool {
        self.requires_tag(named)
            || self == Self::PreferTagForForced
            || (named && self == Self::PreferTagForNamed)
    }

    pub fn requires_tag(self, named: bool) -> bool {
        self == Self::RequireTagForForced || (named && self == Self::RequireTagForNamed)
    }
}

impl UnifiedParserDescriptor {
    /// Default policy for a text parser with no additional integration requirements.
    pub fn new(family: impl Into<String>) -> Self {
        Self {
            // Identity and selection.
            family: family.into(),
            display_label: None,
            aliases: Vec::new(),
            legacy_configuration_selectors: Vec::new(),
            compatible_tool_selectors: Vec::new(),
            auto_selection: AutoSelection::Unified,
            auto_without_tool_selectors: Vec::new(),

            // Deprecation.
            deprecated_aliases: Vec::new(),
            deprecation_note: None,

            // Parser inputs and prefix replay.
            required_tokens: Vec::new(),
            text_input: true,
            token_id_input: false,
            continuation: false,
            preserve_special_tokens: false,
            token_prompt_prefix: None,

            // Reasoning and rendered prompt.
            thinking: ThinkingDecl::default(),
            reasoning_mandatory: false,
            reasoning_markers: None,
            prompt_style: super::prefill::PromptStyle::NoPrefill,
            prompt_closure: super::prefill::PromptClosure::Unspecified,

            // Native tool grammar.
            native_grammar: NativeGrammar::Opaque,
            native_tool_boundary: None,
            native_response_prefix: None,
            native_tool_call_marker: None,
            native_bare_invoke_marker: None,

            // Batch prefill.
            batch_prefill: BatchPrefill::ModelOpensChannels,
            batch_markers: None,
            marker_free_batch_response: false,
            native_call_owns_following_markers: false,
            batch_native_call_end: None,

            // Output and completion.
            notify_model_eos: false,
            discard_native_flush_calls_on_truncation: false,
            errors_are_fatal: false,
            preserve_message_phases: false,
            legacy_backend_completion: false,
            native_tool_index_allocation: ToolIndexAllocation::PreserveSource,
            require_complete_native_tool_calls: false,
            responses_preserve_bare_tool_spelling: false,
            retain_for_content_when_tool_calls_disabled: false,
            aggregate_content_fallback: AggregateContentFallback::Never,
            retain_parser_confirmed_calls: false,
            render_named_tool_eagerly: false,

            // Guided output.
            structural_tag_builder: None,
            guidance: Guidance::default(),
        }
    }

    pub(crate) fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.text_input || self.token_id_input,
            "parser must accept text or token IDs"
        );
        anyhow::ensure!(
            self.batch_prefill != BatchPrefill::MarkerPair
                || self.batch_markers.or(self.reasoning_markers).is_some(),
            "marker-pair prefill requires markers"
        );
        Ok(())
    }

    pub(super) fn native_call_markers(&self) -> impl Iterator<Item = &'static str> {
        self.native_tool_call_marker
            .into_iter()
            .chain(self.native_bare_invoke_marker)
    }

    pub(crate) fn builtin(family: &str, aliases: &[&str], configure: fn(&mut Self)) -> Self {
        let mut descriptor = Self::new(family);
        // Identity and selection.
        descriptor.aliases = aliases.iter().map(|s| (*s).to_owned()).collect();

        // Parser inputs and prefix replay.
        descriptor.preserve_special_tokens = true;

        // Reasoning and rendered prompt.
        descriptor.reasoning_markers = Some(("<think>", "</think>"));
        descriptor.prompt_style = super::prefill::PromptStyle::Think;

        // Batch prefill.
        descriptor.batch_prefill = BatchPrefill::MarkerPair;
        descriptor.marker_free_batch_response = true;
        configure(&mut descriptor);
        if let Some(builder) = descriptor.structural_tag_builder {
            descriptor.guidance.structural_tag = true;
            descriptor.guidance.whole_turn = builder.constrains_every_turn();
        }
        descriptor
    }

    /// Whether Auto must retain a split parser until a tool selector disambiguates the grammar.
    pub fn requires_tool_selector_in_auto(&self, reasoning: Option<&str>) -> bool {
        self.auto_selection == AutoSelection::RequiresToolSelector
            && !reasoning.is_some_and(|name| {
                self.auto_without_tool_selectors
                    .iter()
                    .any(|selector| selector == name)
            })
    }

    /// Whether a selector names this registration through its family or active alias.
    /// A deprecated name routes only when it is also present in `aliases`.
    pub fn accepts(&self, selector: &str) -> bool {
        self.family == selector || self.aliases.iter().any(|alias| alias == selector)
    }

    pub(super) fn configured_selectors(&self) -> impl Iterator<Item = &str> {
        std::iter::once(self.family.as_str())
            .chain(self.aliases.iter().map(String::as_str))
            .chain(
                self.legacy_configuration_selectors
                    .iter()
                    .map(String::as_str),
            )
    }

    pub(super) fn claims_configured_selector(&self, selector: &str) -> bool {
        self.configured_selectors().any(|name| name == selector)
    }

    /// Resolve a stream's initial channel from rendered prompt evidence and family defaults.
    pub fn stream_starting_state(
        &self,
        prompt_opened_reasoning: bool,
    ) -> UnifiedParserStartingState {
        self.start(
            &super::prefill::ParserPromptState {
                reasoning: prompt_opened_reasoning,
                ..Default::default()
            },
            Thinking::ModelDecides,
            None,
            GrammarScope::None,
            false,
        )
        .parser
    }

    /// Resolve parser state and grammar timing after the renderer reports its actual behavior.
    pub fn start(
        &self,
        prompt: &super::prefill::ParserPromptState,
        thinking: Thinking,
        applied_thinking: Option<bool>,
        grammar: GrammarScope,
        matching_tool: bool,
    ) -> OutputStart {
        self.thinking
            .start(prompt, thinking, applied_thinking, grammar, matching_tool)
    }

    /// Infer parser initialization from raw batch output when no rendered prompt is available.
    pub fn infer_batch_starting_state(&self, content: &str) -> UnifiedParserStartingState {
        use super::prefill::{
            first_unquoted_marker_position as position, marker_prefill_from_positions,
        };
        match self.batch_prefill {
            BatchPrefill::ModelOpensChannels => UnifiedParserStartingState::None,
            BatchPrefill::NamedChannels => super::prefill::named_channel_prefill(content),
            BatchPrefill::HarmonyChannels => super::prefill::beam_prefill(content),
            BatchPrefill::MarkerPair => {
                let (opener, closer) = self
                    .batch_markers
                    .or(self.reasoning_markers)
                    .expect("marker-pair descriptor");
                if let Some(call_end) = self.batch_native_call_end {
                    let mut saw_call = false;
                    let marker = super::prefill::first_unquoted_position_skipping(
                        content,
                        |offset| {
                            let tail = &content[offset..];
                            if self
                                .native_call_markers()
                                .any(|marker| tail.starts_with(marker))
                            {
                                saw_call = true;
                                Some(call_end(tail).map_or(content.len(), |end| offset + end))
                            } else {
                                None
                            }
                        },
                        |offset| {
                            let tail = &content[offset..];
                            tail.starts_with(opener) || tail.starts_with(closer)
                        },
                    );
                    return match marker {
                        Some(offset) if content[offset..].starts_with(closer) => {
                            UnifiedParserStartingState::Reasoning
                        }
                        None if !saw_call && self.marker_free_batch_response => {
                            UnifiedParserStartingState::Response
                        }
                        _ => UnifiedParserStartingState::None,
                    };
                }
                let open = position(content, opener);
                let close = position(content, closer);
                if self.native_call_owns_following_markers
                    && self
                        .native_call_markers()
                        .filter_map(|marker| position(content, marker))
                        .any(|tool| open.into_iter().chain(close).all(|at| tool < at))
                {
                    return UnifiedParserStartingState::None;
                }
                if open.is_none() && close.is_none() && self.marker_free_batch_response {
                    UnifiedParserStartingState::Response
                } else {
                    marker_prefill_from_positions(open, close)
                }
            }
        }
    }
}

#[derive(Clone)]
pub(crate) enum Factory {
    LegacyLinked(UnifiedParserFactory),
    Linked(UnifiedParserFactory),
}

impl Factory {
    pub(crate) fn linked(&self) -> Option<UnifiedParserFactory> {
        match self {
            Self::LegacyLinked(factory) | Self::Linked(factory) => Some(*factory),
        }
    }
}

/// A resolved descriptor and factory, retained together even after registry changes.
#[derive(Clone)]
#[non_exhaustive]
pub struct UnifiedParserRegistration {
    pub descriptor: UnifiedParserDescriptor,
    pub(crate) factory: Factory,
    pub(crate) vendor: bool,
    pub(crate) requested_selector: Option<String>,
}

impl UnifiedParserRegistration {
    /// Inspect the rendered prompt through the registered implementation.
    pub fn inspect_prompt(
        &self,
        prompt: Option<&str>,
        header_search_end: Option<usize>,
    ) -> anyhow::Result<super::prefill::ParserPromptState> {
        Ok(self.descriptor.resolve_prompt(prompt, header_search_end))
    }

    /// Whether this registration came from the startup override API.
    pub fn is_vendor(&self) -> bool {
        self.vendor
    }

    /// Check token preservation at model admission. Factory-only registrations use
    /// the parser trait because their registration carries no decoding policy.
    pub fn preserves_special_tokens(&self) -> anyhow::Result<bool> {
        match self.factory {
            Factory::LegacyLinked(_) => self
                .create(&[])
                .map(|parser| parser.preserve_special_tokens()),
            Factory::Linked(_) => Ok(self.descriptor.preserve_special_tokens),
        }
    }

    /// Create fresh parser state for one choice using this registration's factory.
    pub fn create(&self, tools: &[Tool]) -> anyhow::Result<Box<dyn UnifiedParser>> {
        let family = &self.descriptor.family;
        let parser = match &self.factory {
            Factory::LegacyLinked(factory) | Factory::Linked(factory) => factory(tools),
        }?;
        tracing::debug!(
            target: "dynamo_parsers_v2",
            family = %family,
            requested = self.requested_selector.as_deref().unwrap_or(family),
            source = if self.vendor { "vendor" } else { "builtin" },
            "v2 UNIFIED parser active"
        );
        let parser = super::blank_tool_turn::wrap(family, parser);
        if crate::tool_calling::debug::debug_enabled() {
            return Ok(super::DebugUnifiedParser::wrap(family, parser));
        }
        Ok(parser)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn descriptors_match_the_effective_parsers_and_aliases() {
        for registration in super::super::unified_parser_registrations() {
            let descriptor = &registration.descriptor;
            let parser = registration.create(&[]).unwrap();
            assert_eq!(
                descriptor.preserve_special_tokens,
                parser.preserve_special_tokens(),
                "{}",
                descriptor.family
            );
            let inputs = parser.input_capabilities();
            assert_eq!(descriptor.text_input, inputs.text, "{}", descriptor.family);
            assert_eq!(
                descriptor.token_id_input, inputs.token_ids,
                "{}",
                descriptor.family
            );
            for selector in std::iter::once(&descriptor.family).chain(&descriptor.aliases) {
                let resolved = super::super::resolve_unified_parser(selector).unwrap();
                assert_eq!(resolved.descriptor.family, descriptor.family);
                assert_eq!(
                    super::super::canonical_unified_family(selector),
                    Some(descriptor.family.as_str()),
                    "{selector}"
                );
                assert!(super::super::REGISTERED_UNIFIED_FAMILIES.contains(&selector.as_str()));
                assert!(
                    super::super::resolve_unified_parser_pair(Some(selector), Some(selector))
                        .is_some()
                );
            }
        }
    }

    #[test]
    fn selector_acceptance_is_exact_for_every_registered_name() {
        for registration in super::super::unified_parser_registrations() {
            for selector in std::iter::once(&registration.descriptor.family)
                .chain(&registration.descriptor.aliases)
            {
                assert!(registration.descriptor.accepts(selector), "{selector}");
                for near_miss in [
                    selector.to_uppercase(),
                    format!(" {selector}"),
                    format!("{selector} "),
                    format!("{selector}."),
                    format!("{selector}-"),
                    format!("{selector}_"),
                    format!("{selector}-friendly-example"),
                ] {
                    assert!(
                        !registration.descriptor.accepts(&near_miss),
                        "accepted unregistered selector {near_miss:?} for {selector}"
                    );
                }
            }
        }
    }

    #[test]
    fn reasoning_only_auto_exceptions_are_selector_specific() {
        let qwen = super::super::resolve_unified_parser("qwen3")
            .unwrap()
            .descriptor;
        assert!(qwen.requires_tool_selector_in_auto(Some("qwen3")));
        assert!(!qwen.requires_tool_selector_in_auto(Some("qwen3_coder")));
        for selector in ["nemotron_v3", "nemotron3"] {
            let descriptor = super::super::resolve_unified_parser(selector)
                .unwrap()
                .descriptor;
            assert!(descriptor.requires_tool_selector_in_auto(Some(selector)));
        }
    }

    #[test]
    fn deprecated_alias_metadata_does_not_override_an_active_alias() {
        let glimmer = super::super::resolve_unified_parser("muse_glimmer").unwrap();
        assert!(
            glimmer
                .descriptor
                .deprecated_aliases
                .iter()
                .any(|alias| alias == "muse")
        );
        assert!(
            glimmer
                .descriptor
                .aliases
                .iter()
                .any(|alias| alias == "muse")
        );

        let active = super::super::resolve_unified_parser("muse").unwrap();
        assert_eq!(active.descriptor.family, "muse_glimmer");
        assert_eq!(
            super::super::resolve_unified_parser("muse_spark_open")
                .unwrap()
                .descriptor
                .family,
            "muse_spark"
        );
    }

    #[test]
    fn configuration_fallback_requires_one_owner_and_prefers_a_direct_selector() {
        use super::super::resolve_unified_parser_pair_in as resolve;

        let route = |family: &str, legacy: Option<&str>| {
            let mut entry = super::super::resolve_unified_parser("mistral_4").unwrap();
            entry.descriptor.family = family.into();
            entry.descriptor.legacy_configuration_selectors =
                legacy.into_iter().map(str::to_owned).collect();
            entry
        };
        let entries = [route("new", Some("old")), route("other", Some("old"))];
        assert!(resolve(&entries, Some("old"), None).is_none());
        assert_eq!(
            resolve(&entries[..1], Some("old"), None)
                .unwrap()
                .descriptor
                .family,
            "new",
        );
        let entries = [route("new", Some("old")), route("old", None)];
        assert_eq!(
            resolve(&entries, Some("old"), None)
                .unwrap()
                .descriptor
                .family,
            "old",
        );
        for near_miss in [
            "OLD",
            "old-name",
            "old.name",
            " old",
            "old ",
            "old-friendly-example",
        ] {
            assert!(
                resolve(&entries[..1], Some(near_miss), None).is_none(),
                "{near_miss:?}"
            );
        }
    }

    #[test]
    fn selector_pair_policy_preserves_borrowed_grammars_and_rejects_mismatches() {
        let resolve = super::super::resolve_unified_parser_pair;
        assert_eq!(
            resolve(Some("qwen3_coder"), Some("nemotron3"))
                .unwrap()
                .descriptor
                .family,
            "nemotron_v3"
        );
        assert!(resolve(Some("qwen3_coder"), Some("mistral")).is_none());
        for near_miss in [
            "NEMOTRON3",
            "nemotron-3",
            "nemotron.3",
            " nemotron3",
            "nemotron3 ",
        ] {
            assert!(
                resolve(Some("qwen3_coder"), Some(near_miss)).is_none(),
                "{near_miss:?}"
            );
        }
        assert!(resolve(Some("unknown"), Some("unknown")).is_none());
        assert!(resolve(None, None).is_none());
        assert_eq!(
            resolve(Some("mistral"), None)
                .unwrap()
                .descriptor
                .required_tokens[0]
                .token,
            "[ARGS]"
        );
    }
}
