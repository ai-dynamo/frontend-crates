// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Unified parsing: ONE streaming state machine per stream that owns reasoning,
//! visible content, and tool calls, and emits ONE ordered event stream.
//!
//! # Why this exists
//!
//! Dynamo serves today by chaining two independent parsers: a reasoning parser
//! strips `<think>...</think>` over the whole stream into a single assembled
//! `reasoning_text` field, and a tool parser then scans the leftover content.
//! That shape cannot represent WHERE reasoning happened. Every thought is
//! hoisted to the front and merged into one span, so
//!
//! ```text
//! <think>Look it up.</think><tool_call>…</tool_call><think>Now answer.</think>It's 18C.
//! ```
//!
//! serves as `reasoning("Look it up.Now answer.")` → call → `text("It's 18C.")`:
//! the second thought moved ahead of the call it followed and fused with the
//! first. A client rendering thoughts inline shows them in the wrong place, and
//! a client counting reasoning turns sees one where there were two.
//!
//! Ordering is not a field the split can add; it is lost at the seam between the
//! two parsers. So a unified parser owns the whole grammar and emits deltas in
//! the order the model produced them:
//!
//! ```text
//! reasoning("Look it up.") | tool_call(get_weather, …) | reasoning("Now answer.") | text("It's 18C.")
//! ```
//!
//! # Shape
//!
//! [`UnifiedParserEvent`] is the streaming vocabulary — what one parser advance
//! produced, in order. [`UnifiedEvent`] is the assembled view: adjacent same-kind deltas
//! coalesced and per-call argument fragments joined into one typed object
//! (`I8`). [`assemble`] is the single implementation of that fold, so callers
//! and conformance harnesses never reimplement it and drift.
//!
//! Note the distinction between a unified INTERFACE and a unified PARSER. An
//! interface that internally calls a reasoning parser and then hands its leftover
//! content to a tool parser still has the seam described above — it has only moved
//! it behind one method. This is the latter: one state machine sees every byte and
//! decides its channel, so there is no handoff for ordering to be lost across.
//!
//! The public contract here is deliberately ALIGNED WITH PEER TRAITS — the Rust
//! streaming-parser contracts serving engines already expose — so this crate can be
//! adopted without a translation layer. Where it diverges from the peer shape, the
//! divergence is stated at the item.

pub mod beam;
mod blank_tool_turn;
pub mod deepseek_v4;
pub mod deepseek_v41;
pub mod ergo;
pub mod gemma4;
pub mod glm47;
mod guided_cursor;
#[cfg(feature = "harmony")]
pub mod harmony;
pub mod hermes;
pub mod kimi_k2;
pub mod kimi_k3;
pub mod minimax_m3;
pub mod mistral;
pub mod muse_glimmer;
pub mod muse_spark;
mod nemotron_v4;
pub mod qwen3;
mod shared_input;
pub mod solar_open2;
#[cfg(test)]
mod streaming_checkpoints;
pub mod thinking;
mod token_input;
pub use token_input::DecodedPiece;
pub(crate) use token_input::{restore_guided_literals, shield_guided_literals};

use crate::tool_calling::json_prefix::JsonPrefixState;

pub use guided_cursor::{CommittedCall, GuidedJsonCursor};

#[cfg(feature = "harmony")]
use crate::tool_calling::scan::marker_prefix_suffix_len;
use crate::tool_calling::scan::{GuidedInvokePrefix, GuidedInvokePrefixContext};
use crate::tool_calling::traits::{Result, Tool};

#[cfg(test)]
use crate::tool_calling::scan::ReasoningSpec;
#[cfg(test)]
use crate::tool_calling::traits::{ToolCallDelta, ToolParseResult};
mod events;
pub use events::{
    ArgumentFraming, InvalidGuidedPayload, InvalidGuidedPayloadKind, InvalidGuidedPayloadPolicy,
    MalformedToolCall, MalformedToolCallPolicy, MessagePhase, NativeToolCompletion,
    ReasoningPrefillState, ResponseFraming, ToolCallPolicy, UnifiedEvent, UnifiedParserEvent,
    UnifiedParserInit, UnifiedParserInputCapabilities, UnifiedParserStartingState,
    UnifiedToolOutputMode,
};
pub mod prefill;
mod registration;
pub use registration::{
    AutoSelection, BatchPrefill, ForcedToolGuidance, Guidance, NativeGrammar, NativeToolBoundary,
    RequiredVocabularyToken, TokenPromptPrefix, UnifiedParserDescriptor, UnifiedParserRegistration,
};
pub use thinking::{
    DisabledStart, GrammarScope, KeyRead, OutputStart, ReasoningWhenOff, SilentStart, SwitchKey,
    Thinking, ThinkingDecl, ThinkingError, ThinkingRequest,
};
mod parser;
pub use parser::{UnifiedParser, UnifiedParserContinuation, UnifiedParserExt};
mod output;
pub(crate) use output::Kind;
pub use output::{UnifiedParserOutput, assemble, assemble_with_tool_indices, tool_arguments_raw};
mod native;
#[cfg(feature = "harmony")]
pub(crate) use native::GuidedPrefilledHeader;
pub(crate) use native::{GuidedRouted, NativeUnified, ScannerUnified};

mod guided_channel;
pub(crate) use guided_channel::{
    GuidedChannel, GuidedChannelState, GuidedReasoning, GuidedReasoningFilter, GuidedTurnScope,
};
mod guided_payload;
use guided_payload::parse_required_guided_calls;
#[cfg(test)]
use guided_payload::{
    GuidedAppendCursor, GuidedMode, GuidedNativeHeader, GuidedState, ResponsePrefillProbe,
    guided_payload_syntax_boundary, guided_pending_suffix_len,
};
pub(crate) use guided_payload::{
    GuidedGrammar, GuidedPrefix, GuidedPrefixContext, GuidedPrefixFactory, GuidedPrefixScanner,
    count_guided_prefix_bytes,
};
#[cfg(test)]
pub(crate) use guided_payload::{
    guided_append_work, guided_prefix_examined_bytes, reset_guided_append_work,
    reset_guided_prefix_examined_bytes,
};
mod debug;
use debug::DebugUnifiedParser;

/// Inspect a rendered assistant prefill using the selected parser's grammar.
///
/// Prefer [`UnifiedParser::inspect_reasoning_prefill`] when a parser has already
/// been created for the request.
pub fn inspect_reasoning_prefill(family: &str, rendered: &str) -> Option<ReasoningPrefillState> {
    create_unified_parser_for_family(family, &[])
        .ok()?
        .inspect_reasoning_prefill(rendered)
}

/// How a vendor supplies a parser: given the request's tools, build one parser for
/// one stream.
///
/// A plain `fn` pointer, not a boxed closure, so registering is `const`-friendly and
/// a factory cannot capture per-request state by accident — the per-stream state
/// belongs in the parser the factory returns (`I4`).
pub type UnifiedParserFactory = fn(&[Tool]) -> Result<Box<dyn UnifiedParser>>;

/// Built-in token-native families that require a model-bound decoder and
/// validated control IDs rather than the context-free tool-only factory.
pub const TOKEN_NATIVE_UNIFIED_FAMILIES: &[&str] = &["ergo"];

/// Whether a family must be constructed with its model's token protocol.
pub fn is_token_native_unified_family(family: &str) -> bool {
    TOKEN_NATIVE_UNIFIED_FAMILIES.contains(&family)
}

/// Descriptors for built-ins that need model-bound token protocols instead of the
/// context-free tools factory. They are discoverable, but intentionally excluded
/// from [`unified_parser_registrations`] because their protocol is request-specific.
pub fn token_native_unified_descriptors() -> Vec<UnifiedParserDescriptor> {
    TOKEN_NATIVE_UNIFIED_FAMILIES
        .iter()
        .map(|family| {
            let mut descriptor = UnifiedParserDescriptor::new(*family);
            descriptor.text_input = false;
            descriptor.token_id_input = true;
            descriptor.preserve_special_tokens = true;
            descriptor
        })
        .collect()
}

/// Vendor-supplied families, consulted BEFORE the built-in table.
///
/// Checking this first is what makes "implement your own version of a family we
/// already ship" work: registering `qwen3` shadows the built-in `qwen3` for the
/// whole process, and unregistering restores it. An add-only registry would force a
/// vendor who disagrees with one of our families to fork the crate.
static VENDOR_PARSERS: std::sync::LazyLock<
    std::sync::RwLock<std::collections::HashMap<String, UnifiedParserRegistration>>,
> = std::sync::LazyLock::new(|| std::sync::RwLock::new(std::collections::HashMap::new()));

/// Register `factory` for `family`, returning whatever it displaced.
///
/// Returns `Some(previous)` if this replaced an earlier VENDOR registration, and
/// `None` otherwise — including when it shadows a built-in, since the built-in is
/// still there and returns as soon as this registration is removed. Callers that
/// care whether they are shadowing should ask
/// [`builtin_unified_families`] first.
///
/// Factory-only overrides retain selector routing. The host can call
/// [`UnifiedParserRegistration::preserves_special_tokens`] to query the factory.
/// Use [`register_unified_parser_with_descriptor`] for additional integration policy.
///
/// # Startup-only
///
/// Register during startup, BEFORE serving. Every access is guarded by one `RwLock`,
/// and a create linearizes at the moment it reads the table — so the outcome is always
/// SOME well-defined selection, never undefined behaviour or a torn read. What is not
/// guaranteed is ORDERING against an overlapping mutation: the lookup copies the factory
/// and releases the lock before calling it, so a create that read the table first can
/// finish building after a concurrent `unregister` returns. Registering at startup
/// avoids having to reason about that window at all. A parser already constructed keeps
/// what it was built with, so a request in progress never changes implementation
/// mid-stream.
pub fn register_unified_parser(
    family: &str,
    factory: UnifiedParserFactory,
) -> Option<UnifiedParserFactory> {
    let mut descriptor = UnifiedParserDescriptor::new(family);
    if let Some(active) = resolve_unified_parser_pair(Some(family), None) {
        descriptor.compatible_tool_selectors = active.descriptor.compatible_tool_selectors;
        descriptor.legacy_configuration_selectors =
            active.descriptor.legacy_configuration_selectors;
        descriptor.auto_selection = active.descriptor.auto_selection;
        descriptor.auto_without_tool_selectors = active.descriptor.auto_without_tool_selectors;
    }
    register_linked_unified_parser(descriptor, registration::Factory::LegacyLinked(factory))
        .expect("an existing or default descriptor is valid")
        .and_then(|entry| entry.factory.linked())
}

/// Register metadata and factory atomically during startup. Aliases may not steal another family.
pub fn register_unified_parser_with_descriptor(
    descriptor: UnifiedParserDescriptor,
    factory: UnifiedParserFactory,
) -> Result<Option<UnifiedParserRegistration>> {
    register_linked_unified_parser(descriptor, registration::Factory::Linked(factory))
}

fn register_linked_unified_parser(
    mut descriptor: UnifiedParserDescriptor,
    factory: registration::Factory,
) -> Result<Option<UnifiedParserRegistration>> {
    let requested = descriptor.family.clone();
    anyhow::ensure!(
        !descriptor.family.is_empty(),
        "parser family must not be empty"
    );
    if let Some(builtin) = builtin_unified_registrations()
        .iter()
        .find(|entry| {
            entry
                .descriptor
                .claims_configured_selector(&descriptor.family)
        })
        .cloned()
    {
        descriptor.family = builtin.descriptor.family;
        descriptor.aliases.extend(builtin.descriptor.aliases);
        descriptor
            .legacy_configuration_selectors
            .extend(builtin.descriptor.legacy_configuration_selectors);
    }
    descriptor.guidance.structural_tag = descriptor.structural_tag_builder.is_some();
    descriptor.guidance.whole_turn = descriptor
        .structural_tag_builder
        .is_some_and(|builder| builder.constrains_every_turn());
    let mut vendors = VENDOR_PARSERS.write().unwrap_or_else(|e| e.into_inner());
    if let Some(previous) = vendors.values().find(|entry| {
        entry
            .descriptor
            .claims_configured_selector(&descriptor.family)
    }) {
        descriptor.family = previous.descriptor.family.clone();
        descriptor
            .aliases
            .extend(previous.descriptor.aliases.clone());
        descriptor.legacy_configuration_selectors.extend(
            previous
                .descriptor
                .legacy_configuration_selectors
                .iter()
                .cloned(),
        );
    }
    descriptor.aliases.sort();
    descriptor.aliases.dedup();
    descriptor.legacy_configuration_selectors.sort();
    descriptor.legacy_configuration_selectors.dedup();
    descriptor.validate()?;
    let builtins = builtin_unified_registrations();
    for name in descriptor.configured_selectors() {
        anyhow::ensure!(!name.is_empty(), "parser alias must not be empty");
        let collision = builtins.iter().chain(vendors.values()).any(|entry| {
            entry.descriptor.family != descriptor.family
                && entry.descriptor.claims_configured_selector(name)
        });
        anyhow::ensure!(
            !collision,
            "parser selector '{name}' belongs to another family"
        );
    }
    let family = descriptor.family.clone();
    let shadows_builtin = builtin_unified_registrations()
        .iter()
        .any(|entry| entry.descriptor.claims_configured_selector(&requested));
    let previous = vendors.insert(
        family.clone(),
        UnifiedParserRegistration {
            descriptor,
            factory,
            vendor: true,
            requested_selector: None,
        },
    );
    tracing::info!(
        target: "dynamo_parsers_v2",
        family = %family,
        requested = %requested,
        shadows_builtin,
        replaced_vendor = previous.is_some(),
        "unified parser registered"
    );
    Ok(previous)
}

/// Remove a startup registration through its canonical name or alias.
pub fn unregister_unified_parser(family: &str) -> Option<UnifiedParserFactory> {
    let mut vendors = VENDOR_PARSERS.write().unwrap_or_else(|e| e.into_inner());
    let key = vendors
        .values()
        .find(|entry| entry.descriptor.claims_configured_selector(family))?
        .descriptor
        .family
        .clone();
    vendors
        .remove(&key)
        .and_then(|entry| entry.factory.linked())
}

/// Families currently registered by a vendor, sorted.
pub fn vendor_unified_families() -> Vec<String> {
    let mut names: Vec<_> = VENDOR_PARSERS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .keys()
        .cloned()
        .collect();
    names.sort();
    names
}

/// Snapshot effective registrations without constructing parser state.
pub fn unified_parser_registrations() -> Vec<UnifiedParserRegistration> {
    let vendors = VENDOR_PARSERS.read().unwrap_or_else(|e| e.into_inner());
    let mut entries = builtin_unified_registrations().to_vec();
    entries.retain(|entry| !vendors.contains_key(&entry.descriptor.family));
    entries.extend(vendors.values().cloned());
    entries.sort_by(|a, b| a.descriptor.family.cmp(&b.descriptor.family));
    entries
}

/// Resolve aliases against the same effective factory and metadata snapshot.
pub fn resolve_unified_parser(selector: &str) -> Option<UnifiedParserRegistration> {
    let vendors = VENDOR_PARSERS.read().unwrap_or_else(|e| e.into_inner());
    let mut entry = vendors
        .values()
        .find(|entry| entry.descriptor.accepts(selector))
        .cloned()
        .or_else(|| {
            builtin_unified_registrations()
                .iter()
                .find(|entry| entry.descriptor.accepts(selector))
                .cloned()
        });
    drop(vendors);
    if let Some(entry) = &mut entry {
        entry.requested_selector = Some(selector.to_owned());
    }
    entry
}

/// Resolve compatible selectors, preferring the reasoning grammar when it borrows tool syntax.
pub fn resolve_unified_parser_pair(
    tool: Option<&str>,
    reasoning: Option<&str>,
) -> Option<UnifiedParserRegistration> {
    let mut entry =
        resolve_unified_parser_pair_in(&unified_parser_registrations(), tool, reasoning)?.clone();
    entry.requested_selector = Some(format!("tool={tool:?}, reasoning={reasoning:?}"));
    Some(entry)
}

fn configured_selector_family<'a>(
    entries: &'a [UnifiedParserRegistration],
    selector: &str,
) -> Option<&'a str> {
    if let Some(entry) = entries
        .iter()
        .find(|entry| entry.descriptor.accepts(selector))
    {
        return Some(&entry.descriptor.family);
    }
    let mut matches = entries
        .iter()
        .filter(|entry| entry.descriptor.claims_configured_selector(selector));
    let entry = matches.next()?;
    matches.next().is_none().then_some(&entry.descriptor.family)
}

/// Resolve a selector pair using one host-retained effective catalog.
pub fn resolve_unified_parser_pair_in<'a>(
    entries: &'a [UnifiedParserRegistration],
    tool: Option<&str>,
    reasoning: Option<&str>,
) -> Option<&'a UnifiedParserRegistration> {
    let canonical = |selector| configured_selector_family(entries, selector);
    let tool = match tool {
        Some(selector) => Some(canonical(selector)?),
        None => None,
    };
    let reasoning = match reasoning {
        Some(selector) => Some(canonical(selector)?),
        None => None,
    };
    entries.iter().find(|entry| {
        let descriptor = &entry.descriptor;
        match (tool, reasoning) {
            (Some(tool), Some(reasoning)) => {
                descriptor.family == reasoning
                    && (descriptor.family == tool
                        || descriptor
                            .compatible_tool_selectors
                            .iter()
                            .any(|selector| canonical(selector) == Some(tool)))
            }
            (Some(selector), None) | (None, Some(selector)) => descriptor.family == selector,
            (None, None) => false,
        }
    })
}

/// Enforce descriptor-owned restrictions before automatic generation selection.
pub fn validate_auto_unified_pair(tool: Option<&str>, reasoning: Option<&str>) -> Result<()> {
    validate_auto_unified_pair_in(&unified_parser_registrations(), tool, reasoning)
}

/// Validate automatic selection against the same retained catalog as pair resolution.
pub fn validate_auto_unified_pair_in(
    entries: &[UnifiedParserRegistration],
    tool: Option<&str>,
    reasoning: Option<&str>,
) -> Result<()> {
    let tool_family = tool.and_then(|selector| configured_selector_family(entries, selector));
    let reasoning_family =
        reasoning.and_then(|selector| configured_selector_family(entries, selector));
    for entry in entries {
        let descriptor = &entry.descriptor;
        let family = Some(descriptor.family.as_str());
        if reasoning_family == family && descriptor.requires_tool_selector_in_auto(reasoning) {
            anyhow::ensure!(
                tool_family.is_some()
                    && resolve_unified_parser_pair_in(entries, tool, reasoning).is_some(),
                "family '{}' requires a compatible --dyn-tool-call-parser when selected by --dyn-reasoning-parser in Auto mode",
                descriptor.family
            );
        }
        if descriptor.auto_selection == AutoSelection::RequiresBothSelectors
            && (tool_family == family || reasoning_family == family)
        {
            anyhow::ensure!(
                tool_family == family && reasoning_family == family,
                "family '{}' requires both --dyn-tool-call-parser and --dyn-reasoning-parser to select that family",
                descriptor.family
            );
        }
    }
    Ok(())
}

/// THE built-in registry. One line per family — adding a family is adding a line
/// here and nothing else in this crate.
///
/// It used to be two things that had to agree: a `match` in the constructor and a
/// `REGISTERED_UNIFIED_FAMILIES` const the tests iterate. Adding a family meant
/// editing both, and a family added to one but not the other either failed to
/// construct or silently skipped its coverage. The macro generates both from this
/// single list, so they cannot disagree.
///
/// A family may carry aliases: the conformance corpus calls the Qwen XML grammar
/// `qwen3` while the tool-only registry calls it `qwen3_coder`, and callers should
/// not have to know which name they arrived with.
macro_rules! unified_registry {
    ($($(#[cfg($cfg:meta)])? $family:literal $(| $alias:literal)* => ($ctor:path, $configure:expr)),+ $(,)?) => {
        unified_registry!(@entries $((all($($cfg)?)) $family $(| $alias)* => ($ctor, $configure),)+);
    };
    (@entries $(($cfg:meta) $family:literal $(| $alias:literal)* => ($ctor:path, $configure:expr),)+) => {
        /// Built-in native grammar names, including compatibility aliases.
        pub const REGISTERED_UNIFIED_FAMILIES: &[&str] = &[$(#[cfg($cfg)] $family, $(#[cfg($cfg)] $alias,)*)+];

        /// Every built-in selector, excluding vendor registrations.
        pub fn builtin_unified_families() -> &'static [&'static str] {
            REGISTERED_UNIFIED_FAMILIES
        }

        /// Canonical built-in grammar name. Use `resolve_unified_parser` for vendor discovery.
        pub fn canonical_unified_family(family: &str) -> Option<&'static str> {
            match family {
                "ergo" => Some("ergo"),
                $(#[cfg($cfg)] $family $(| $alias)* => Some($family),)+
                _ => None,
            }
        }

        pub(crate) fn builtin_unified_registrations() -> &'static [UnifiedParserRegistration] {
            static ENTRIES: std::sync::LazyLock<Vec<UnifiedParserRegistration>> = std::sync::LazyLock::new(|| vec![$(#[cfg($cfg)] UnifiedParserRegistration {
                descriptor: UnifiedParserDescriptor::builtin($family, &[$($alias),*], $configure),
                factory: registration::Factory::Linked(|tools| Ok($ctor(tools))),
                vendor: false,
                requested_selector: None,
            }),+]);
            &ENTRIES
        }

        /// Construct fresh state from the effective startup registration.
        pub fn create_unified_parser_for_family(
            family: &str,
            tools: &[Tool],
        ) -> Result<Box<dyn UnifiedParser>> {
            if let Some(registration) = resolve_unified_parser(family) {
                return registration.create(tools);
            }
            #[cfg(not(feature = "harmony"))]
            if matches!(family, "gpt_oss" | "harmony") {
                anyhow::bail!("family '{family}' requires the 'harmony' feature");
            }
            if canonical_unified_family(family) == Some("ergo") {
                anyhow::bail!(
                    "Ergo requires validated model CONTROL ids and token-native input; \
                     construct unified::ergo::ErgoParser with its model protocol"
                );
            }
            anyhow::bail!(
                "no unified parser for family '{family}'. Built-in: {:?}. \
                 Vendor-registered: {:?}. To supply your own, call \
                 dynamo_parsers_v2::register_unified_parser(\"{family}\", your_factory) \
                 before serving.",
                REGISTERED_UNIFIED_FAMILIES,
                vendor_unified_families(),
            )
        }
    };
}

unified_registry! {
    "deepseek_v4" | "deepseek-v4" | "deepseekv4" => (deepseek_v4::deepseek_v4_unified, |d| {
        d.thinking = thinking::ThinkingDecl::new(thinking::DEEPSEEK_SWITCH_KEYS, thinking::Thinking::On);
        d.native_tool_call_marker = Some("<｜DSML｜tool_calls>");
        d.structural_tag_builder = Some(&crate::structural_tag::builders::DEEPSEEK_DSML);
    }),
    "deepseek_v41" | "deepseekv41" => (deepseek_v41::deepseek_v41_unified, |d| {
        d.legacy_backend_completion = true;
        d.thinking = thinking::ThinkingDecl::new(thinking::DEEPSEEK_SWITCH_KEYS, thinking::Thinking::On);
        d.thinking.forward_open_reasoning = true;
        d.native_tool_call_marker = Some("<｜DSML｜ calls>");
        d.structural_tag_builder = Some(&crate::structural_tag::builders::DEEPSEEK_DSML_V41);
    }),
    "gemma4" | "gemma-4" => (gemma4::gemma4_unified, |d| {
        d.thinking = thinking::ThinkingDecl::new(thinking::BOOL_SWITCH_KEYS, thinking::Thinking::Off);
        d.thinking.reasoning_when_off = thinking::ReasoningWhenOff::WithMatchingTool;
        d.thinking.disabled_start = thinking::DisabledStart::Response;
        d.prompt_style = prefill::PromptStyle::PartialThought;
        d.reasoning_markers = Some(("<|channel>", "<channel|>"));
        d.marker_free_batch_response = false;
        d.native_tool_call_marker = Some("<|tool_call>");
    }),
    "glm47" | "glm45" => (glm47::glm47_unified, |d| {
        d.native_grammar = NativeGrammar::GlmXml;
        d.thinking = thinking::ThinkingDecl::new(thinking::BOOL_SWITCH_KEYS, thinking::Thinking::On);
        d.thinking.reasoning_when_off = thinking::ReasoningWhenOff::AlwaysParse;
        d.prompt_closure = prefill::PromptClosure::ClosedWhenPresent;
        d.native_tool_call_marker = Some("<tool_call>");
        d.structural_tag_builder = Some(&crate::structural_tag::builders::GLM47);
    }),
    "hermes" => (hermes::hermes_unified, |_| {}),
    "solar_open2" => (solar_open2::solar_open2_unified, |d| {
        d.thinking = thinking::ThinkingDecl::new(thinking::SOLAR_SWITCH_KEYS, thinking::Thinking::On);
        d.thinking.effort_levels = Some(&["medium", "high"]);
        d.preserve_special_tokens = false;
        d.prompt_style = prefill::PromptStyle::Marker;
        d.prompt_closure = prefill::PromptClosure::ClosedWhenPresent;
        d.reasoning_markers = Some((solar_open2::REASONING_START, solar_open2::REASONING_END));
        d.batch_prefill = BatchPrefill::ModelOpensChannels;
        d.marker_free_batch_response = false;
        d.native_tool_call_marker = Some(solar_open2::CALL_START);
    }),
    "qwen3" | "qwen3_coder" => (qwen3::qwen3_unified, |d| {
        d.thinking = thinking::ThinkingDecl::new(thinking::BOOL_SWITCH_KEYS, thinking::Thinking::On);
        d.native_tool_boundary = Some(crate::tool_calling::qwen3_coder::native_tool_boundary);
        d.auto_without_tool_selectors.push("qwen3_coder".into());
        d.native_grammar = NativeGrammar::QwenXml;
        d.native_tool_call_marker = Some("<tool_call>");
        d.auto_selection = AutoSelection::RequiresToolSelector;
        d.structural_tag_builder = Some(&crate::structural_tag::builders::QWEN3_CODER);
    }),
    "nemotron_v3" | "nemotron3" => (qwen3::nemotron_v3_unified, |d| {
        d.thinking = thinking::ThinkingDecl::new(thinking::BOOL_SWITCH_KEYS, thinking::Thinking::On);
        d.native_tool_boundary = Some(crate::tool_calling::qwen3_coder::native_tool_boundary);
        d.native_grammar = NativeGrammar::QwenXml;
        d.native_tool_call_marker = Some("<tool_call>");
        d.thinking.silent = thinking::SilentStart::InReasoning;
        d.thinking.disabled_start = thinking::DisabledStart::Response;
        d.compatible_tool_selectors.extend(["qwen3", "qwen3_coder"].map(str::to_owned));
        d.auto_selection = AutoSelection::RequiresToolSelector;
        d.structural_tag_builder = Some(&crate::structural_tag::builders::QWEN3_CODER);
    }),
    "nemotron_v4" => (nemotron_v4::nemotron_v4_unified, |d| {
        d.thinking = thinking::ThinkingDecl::new(thinking::BOOL_SWITCH_KEYS, thinking::Thinking::On);
        d.thinking.silent = thinking::SilentStart::InReasoning;
        d.thinking.disabled_start = thinking::DisabledStart::Response;
        d.compatible_tool_selectors.push("qwen3_coder".into());
        // The native reader owns tool boundaries so it can use decoded token provenance.
        d.native_tool_call_marker = Some("<tool_call>");
        d.notify_model_eos = true;
        d.structural_tag_builder = Some(&crate::structural_tag::builders::NEMOTRON_V4);
        d.guidance.argument_framing = Some(ArgumentFraming::SchemaConstrained);
    }),
    "minimax_m3" | "minimax-m3" => (minimax_m3::minimax_m3_unified, |d| {
        d.thinking = thinking::ThinkingDecl::new(thinking::MINIMAX_SWITCH_KEYS, thinking::Thinking::ModelDecides);
        d.thinking.forward_open_reasoning = true;
        d.thinking.disable_for_constrained_generation = true;
        d.thinking.disabled_start = thinking::DisabledStart::Response;
        d.prompt_style = prefill::PromptStyle::Marker;
        d.prompt_closure = prefill::PromptClosure::OpenUnlessClosed;
        d.reasoning_markers = Some(("<mm:think>", "</mm:think>"));
        d.native_tool_call_marker = Some(minimax_m3::BLOCK_START);
        d.native_bare_invoke_marker = Some(minimax_m3::FUNCTION_START);
        d.native_call_owns_following_markers = true;
        d.batch_native_call_end = Some(minimax_m3::batch_native_call_end);
        d.structural_tag_builder = Some(&crate::structural_tag::builders::MINIMAX_M3);
    }),
    "muse_glimmer" | "muse" => (muse_glimmer::muse_glimmer_unified, |d| {
        d.legacy_backend_completion = true;
        d.prompt_style = prefill::PromptStyle::RecipientChannels;
        d.reasoning_markers = None;
        d.batch_prefill = BatchPrefill::MarkerPair;
        d.batch_markers = Some(("<|start|>", "<|eom|>"));
        d.marker_free_batch_response = false;
        d.native_tool_call_marker = Some("<atem:invoke");
        d.deprecated_aliases.push("muse".into());
        d.deprecation_note = Some("Muse Spark Open is a different parser: `muse_spark_open`".into());
    }),
    "muse_spark" | "muse_spark_open" => (muse_spark::muse_spark_unified, |d| {
        d.thinking = thinking::ThinkingDecl::new(&[], thinking::Thinking::On);
        d.thinking.reasoning_when_off = thinking::ReasoningWhenOff::AlwaysParse;
        d.native_response_prefix = Some(|output| (output.trim_start(), "to="));
        d.guidance.forced_tool_choice = ForcedToolGuidance::RequireTagForForced;
        d.guidance.from_reasoning_selector = true;
        d.guidance.owns_reasoning_boundary = true;
        d.preserve_message_phases = true;
        d.reasoning_markers = None;
        d.batch_prefill = BatchPrefill::MarkerPair;
        d.batch_markers = Some(("<|start|>", "<|eom|>"));
        d.marker_free_batch_response = false;
        d.native_tool_call_marker = Some("<atem:invoke");
        d.structural_tag_builder = Some(&crate::structural_tag::builders::MUSE_SPARK);
    }),
    "beam" => (beam::beam_unified, |d| {
        d.thinking = thinking::ThinkingDecl::new(&[], thinking::Thinking::On);
        d.thinking.reasoning_when_off = thinking::ReasoningWhenOff::AlwaysParse;
        d.guidance.forced_tool_choice = ForcedToolGuidance::Native;
        d.errors_are_fatal = true;
        d.reasoning_mandatory = true;
        d.guidance.argument_framing = Some(ArgumentFraming::SchemaConstrained);
        d.guidance.reject_malformed_calls = true;
        d.guidance.eos_completes_calls = true;
        d.prompt_style = prefill::PromptStyle::WholeTurnChannels;
        d.reasoning_markers = None;
        d.batch_prefill = BatchPrefill::HarmonyChannels;
        d.native_tool_call_marker = Some("<|start|>assistant to=");
        d.auto_selection = AutoSelection::RequiresBothSelectors;
        d.structural_tag_builder = Some(&crate::structural_tag::builders::BEAM);
    }),
    "kimi_k2" | "kimi_k25" => (kimi_k2::kimi_k2_unified, |d| {
        d.thinking = thinking::ThinkingDecl::new(thinking::BOOL_SWITCH_KEYS, thinking::Thinking::ModelDecides);
        d.guidance.forced_tool_choice = ForcedToolGuidance::PreferTagForForced;
        d.native_tool_call_marker = Some("<|tool_call_begin|>");
        d.structural_tag_builder = Some(&crate::structural_tag::builders::KIMI_K2);
    }),
    "kimi_k3" | "kimi-k3" => (kimi_k3::kimi_k3_unified, |d| {
        d.thinking = thinking::ThinkingDecl::new(thinking::BOOL_SWITCH_KEYS, thinking::Thinking::On);
        d.thinking.forward_open_reasoning = true;
        d.thinking.materialize_default = true;
        d.thinking.disable_for_named_tool = true;
        d.guidance.forced_tool_choice = ForcedToolGuidance::PreferTagForNamed;
        d.prompt_style = prefill::PromptStyle::NamedChannels;
        d.reasoning_markers = None;
        d.batch_prefill = BatchPrefill::NamedChannels;
        d.native_tool_call_marker = Some("<|open|>call");
        d.structural_tag_builder = Some(&crate::structural_tag::builders::KIMI_K3);
    }),
    "mistral_4" => (mistral::mistral_unified, |d| {
        d.native_response_prefix = Some(|output| (output.trim_start_matches([' ', '\r', '\n', '\t']), "[THINK]"));
        d.thinking = thinking::ThinkingDecl::new(thinking::EFFORT_SWITCH_KEYS, thinking::Thinking::Off);
        d.thinking.reasoning_when_off = thinking::ReasoningWhenOff::AlwaysParse;
        d.reasoning_markers = Some(("[THINK]", "[/THINK]"));
        d.marker_free_batch_response = false;
        let legacy_selector = "mistral";
        d.legacy_configuration_selectors.push(legacy_selector.into());
        d.required_tokens.push(RequiredVocabularyToken {
            token: "[ARGS]".into(),
            tokenizer_description: "Mistral tokenizer v11 or later".into(),
            legacy_parser: Some(legacy_selector.into()),
        });
        d.discard_native_flush_calls_on_truncation = true;
        d.guidance.mistral_lark = true;
    }),
    #[cfg(feature = "harmony")]
    "gpt_oss" | "harmony" => (harmony::gpt_oss_unified, |d| {
        d.thinking = thinking::ThinkingDecl::new(&[], thinking::Thinking::On);
        d.thinking.reasoning_when_off = thinking::ReasoningWhenOff::AlwaysParse;
        d.continuation = true;
        d.token_prompt_prefix = Some(harmony::TOKEN_PROMPT_PREFIX);
        d.guidance.frames_structured_output = true;
        d.prompt_style = prefill::PromptStyle::Harmony;
        d.reasoning_markers = None;
        d.batch_prefill = BatchPrefill::ModelOpensChannels;
        d.token_id_input = true;
        d.structural_tag_builder = Some(&crate::structural_tag::builders::HARMONY);
    }),
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn auto_selection_enforces_descriptor_tool_selector_requirements() {
        assert!(validate_auto_unified_pair(None, Some("qwen3")).is_err());
        assert!(validate_auto_unified_pair(Some("qwen3_coder"), Some("qwen3")).is_ok());
        assert!(validate_auto_unified_pair(None, Some("qwen3_coder")).is_ok());
    }

    #[test]
    fn nemotron_v4_paired_selector_parses_qwen_structural_tags() {
        use crate::structural_tag::{
            StructuralTagContext, StructuralTagSchemaMode, StructuralTagToolChoice as Choice,
        };
        use serde_json::json;

        let registration =
            resolve_unified_parser_pair(Some("qwen3_coder"), Some("nemotron_v4")).unwrap();
        assert_eq!(registration.descriptor.family, "nemotron_v4");
        assert!(registration.descriptor.native_tool_boundary.is_none());
        let tools = [Tool {
            name: "weather".into(),
            description: None,
            parameters: json!({
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
                "additionalProperties": false,
            }),
            strict: Some(true),
        }];
        let builder = crate::structural_tag_builder_for_family("nemotron_v4").unwrap();
        let open = json!({"type": "token", "token": "<tool_call>"});
        let close = json!({"type": "token", "token": "</tool_call>"});
        for choice in [Choice::Named("weather"), Choice::Required, Choice::Auto] {
            let tag = builder
                .build(&StructuralTagContext {
                    tool_choice: choice,
                    tools: &tools,
                    parallel_tool_calls: Some(false),
                    schema_mode: StructuralTagSchemaMode::Auto,
                    structured_output_schema: None,
                    starts_in_reasoning: true,
                })
                .unwrap()
                .unwrap();
            let elements = &tag["format"]["elements"];
            assert_eq!(
                elements[0]["elements"][1],
                json!({"type": "token", "token": "</think>"})
            );
            assert_eq!(elements[1]["value"], "\n\n");
            let calls = &elements[2];
            if choice == Choice::Named("weather") {
                assert_eq!(calls["elements"][0], open);
                assert_eq!(calls["elements"][2], close);
            } else {
                assert_eq!(calls["type"], "token_triggered_tags");
                assert_eq!(calls["trigger_tokens"], json!(["<tool_call>"]));
                assert_eq!(calls["at_least_one"], choice == Choice::Required);
                assert_eq!(calls["tags"][0]["begin"], open);
                assert_eq!(calls["tags"][0]["end"], close);
            }
        }

        let body = "\n<function=weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n";
        let parse = |tokens: &[&str]| {
            let mut parser = registration.create(&tools).unwrap();
            let mut output = UnifiedParserOutput::default();
            parser.parse_token_texts_into(tokens, &mut output).unwrap();
            output.append(&mut parser.finish().unwrap());
            assemble(&output.events)
        };
        assert_eq!(
            parse(&[
                "Thought",
                "</",
                "think>",
                " quoted",
                "</think>",
                "\n\n",
                "<tool_call>",
                body,
                "</tool_call>"
            ]),
            vec![
                UnifiedEvent::Reasoning {
                    text: "Thought</think> quoted".into()
                },
                UnifiedEvent::ToolCall {
                    name: "weather".into(),
                    arguments: json!({"city": "Paris"}),
                },
            ]
        );
        assert_eq!(
            parse(&[
                "Thought", "</think>", "<", "tool", "_call>", body, "</", "tool", "_call>"
            ]),
            vec![
                UnifiedEvent::Reasoning {
                    text: "Thought".into()
                },
                UnifiedEvent::Text {
                    text: format!("<tool_call>{body}</tool_call>")
                },
            ]
        );
    }

    #[test]
    fn rendered_prefill_uses_the_selected_parser_reasoning_markers() {
        use ReasoningPrefillState::{Closed, Open, Unknown};

        for (family, open, close) in [
            ("glm47", "<think>", "</think>"),
            ("qwen3_coder", "<think>", "</think>"),
            ("nemotron3", "<think>", "</think>"),
            ("mistral_4", "[THINK]", "[/THINK]"),
            ("gemma4", "<|channel>thought\n", "<channel|>"),
        ] {
            let parser = create_unified_parser_for_family(family, &[]).unwrap();
            assert_eq!(
                parser.inspect_reasoning_prefill(open),
                Some(Open),
                "{family}"
            );
            assert_eq!(
                parser.inspect_reasoning_prefill(&format!("{open}{close} ")),
                Some(Closed),
                "{family}",
            );
            assert_eq!(
                parser.inspect_reasoning_prefill("assistant"),
                Some(Unknown),
                "{family}"
            );
        }
        assert_eq!(inspect_reasoning_prefill("beam", "<think>"), None);
    }

    // Corpus requests carry decoded text; capability admission and wrapper
    // forwarding require calls to the token-ID API itself.
    #[test]
    fn token_capabilities_and_rejection_match_through_debug_wrapper() {
        #[cfg(feature = "harmony")]
        let ids = harmony::encode_harmony("hello").unwrap();
        #[cfg(not(feature = "harmony"))]
        let ids = [0];
        for family in builtin_unified_families() {
            let supports_tokens = matches!(*family, "gpt_oss" | "harmony");
            let mut reference = create_unified_parser_for_family(family, &[]).unwrap();
            reference.initialize(&[]).unwrap();
            let expected = reference.parse_complete("hello").unwrap();
            for wrapped in [false, true] {
                let inner = create_unified_parser_for_family(family, &[]).unwrap();
                let mut parser: Box<dyn UnifiedParser> = if wrapped {
                    Box::new(DebugUnifiedParser {
                        family: family.to_string(),
                        inner,
                    })
                } else {
                    inner
                };
                assert_eq!(
                    parser.input_capabilities(),
                    UnifiedParserInputCapabilities {
                        text: true,
                        token_ids: supports_tokens,
                    },
                    "{family} wrapped={wrapped}"
                );
                assert_eq!(
                    parser.preserve_special_tokens(),
                    reference.preserve_special_tokens()
                );
                parser.initialize(&[]).unwrap();
                let mut out = UnifiedParserOutput::default();
                let result = parser.parse_token_ids_into(&ids, &mut out);
                if supports_tokens {
                    result.unwrap();
                } else {
                    assert!(
                        result
                            .unwrap_err()
                            .to_string()
                            .contains("does not support token-id ingestion")
                    );
                    assert!(out.events.is_empty());
                    parser.initialize(&[]).unwrap();
                    parser.parse_into("hello", &mut out).unwrap();
                }
                out.append(&mut parser.finish().unwrap());
                assert_eq!(out.assembled(), expected, "{family} wrapped={wrapped}");
                parser.reset();
                parser.initialize(&[]).unwrap();
                assert_eq!(parser.parse_complete("hello").unwrap(), expected);
            }
        }
    }

    #[test]
    fn guided_native_body_cursor_waits_for_marker_holdback() {
        let prefix = "<invoke>";
        let body_start = "<message>";
        let invoke_end = "<handoff>";
        let candidate = format!("{prefix}{body_start}{{");
        let body_at = prefix.len() + body_start.len();
        let mut header = GuidedNativeHeader::default();

        assert_eq!(
            header.append(&candidate, prefix, 0, Some(body_start)),
            Some(true)
        );
        header.begin_body(&[body_start], true);
        assert_eq!(header.body_scanned, body_at);
        assert_eq!(header.body_end(&candidate, invoke_end, false), None);
        assert_eq!(header.body_scanned, body_at);
    }

    fn competing_observation(
        parser: &mut dyn UnifiedParser,
        init: &UnifiedParserInit,
        chunks: &[&str],
    ) -> (Vec<UnifiedEvent>, Vec<String>, Vec<usize>) {
        parser.reset();
        parser.initialize_request(init.clone()).unwrap();
        let mut out = UnifiedParserOutput::default();
        let mut errors = Vec::new();
        for chunk in chunks {
            if let Err(error) = parser.parse_into(chunk, &mut out) {
                errors.push(error.to_string());
                break;
            }
        }
        match parser.finish() {
            Ok(mut tail) => out.append(&mut tail),
            Err(error) => errors.push(error.to_string()),
        }
        let completed = out
            .events
            .iter()
            .filter_map(|event| match event {
                UnifiedParserEvent::ToolCall(delta) if delta.complete => Some(delta.tool_index),
                _ => None,
            })
            .collect();
        (out.assembled(), errors, completed)
    }

    #[test]
    fn guided_competing_marker_property_matrix() {
        let mut failures = 0;
        let mut examples = Vec::new();
        for (family, open, header, close, thought, end, parameter) in [
            (
                "qwen3",
                "<function=",
                "f>",
                "</function>",
                "<think>",
                "</think>",
                "<parameter=x>",
            ),
            (
                "muse_glimmer",
                "<atem:invoke name=\"",
                "f\">",
                "</atem:invoke>",
                "<|start|>assistant to=self<|message|>",
                "<|eom|>",
                "<atem:parameter name=\"x\">",
            ),
            (
                "deepseek_v4",
                "<｜DSML｜invoke name=\"",
                "f\">",
                "</｜DSML｜invoke>",
                "<think>",
                "</think>",
                "<｜DSML｜parameter name=\"x\" string=\"true\">",
            ),
            (
                "deepseek_v41",
                "<｜DSML｜ invoke name=\"",
                "f\">",
                "</｜DSML｜ invoke>",
                "<think>",
                "</think>",
                "<｜DSML｜ parameter name=\"x\" string=\"true\">",
            ),
            (
                "gemma4",
                "call:",
                "f{",
                "<tool_call|>",
                "<|channel>thought\n",
                "<channel|>",
                "x:",
            ),
            (
                "kimi_k2",
                "<|tool_call_begin|>",
                "functions.f:0<|tool_call_argument_begin|>",
                "<|tool_call_end|>",
                "<think>",
                "</think>",
                "{\"x\":\"",
            ),
            (
                "kimi_k3",
                "<|open|>call tool=\"",
                "f\" index=\"0\"<|sep|>",
                "<|close|>call<|sep|>",
                "<|open|>think<|sep|>",
                "<|close|>think<|sep|>",
                "<|open|>argument key=\"x\" type=\"string\"<|sep|>",
            ),
        ] {
            let mut parser = create_unified_parser_for_family(family, &[]).unwrap();
            let mut checks = 0;
            let before_failures = failures;
            for head in [
                open.to_string(),
                format!("{open}{header}"),
                format!("{open}f\""),
            ] {
                for body in [
                    String::new(),
                    "é🙂".into(),
                    "{".into(),
                    "[".into(),
                    format!("{parameter}x"),
                    format!("{thought}x"),
                    format!("{thought}{thought}x"),
                    end.into(),
                    thought[..thought.len() - 1].into(),
                ] {
                    for tail in ["", close, end] {
                        for state in [
                            UnifiedParserStartingState::None,
                            UnifiedParserStartingState::Reasoning,
                            UnifiedParserStartingState::Response,
                        ] {
                            for policy in [
                                InvalidGuidedPayloadPolicy::RecoverAsText,
                                InvalidGuidedPayloadPolicy::Reject,
                                InvalidGuidedPayloadPolicy::StreamBestEffort,
                            ] {
                                for mode in [
                                    UnifiedToolOutputMode::Native,
                                    UnifiedToolOutputMode::GuidedJson { named_tool: None },
                                    UnifiedToolOutputMode::GuidedJson {
                                        named_tool: Some("f".into()),
                                    },
                                ] {
                                    let named = matches!(
                                        &mode,
                                        UnifiedToolOutputMode::GuidedJson {
                                            named_tool: Some(_)
                                        }
                                    );
                                    let payload = if named {
                                        r#"{"x":"ok"}"#
                                    } else {
                                        r#"[{"name":"f","arguments":{"x":"ok"}}]"#
                                    };
                                    let input = format!("{head}{body}{tail}{payload}");
                                    let init = UnifiedParserInit {
                                        starting_state: state,
                                        tool_output_mode: mode.clone(),
                                        invalid_guided_payload: policy,
                                        ..Default::default()
                                    };
                                    let whole =
                                        competing_observation(parser.as_mut(), &init, &[&input]);
                                    for (at, _) in input.char_indices() {
                                        let split = competing_observation(
                                            parser.as_mut(),
                                            &init,
                                            &[&input[..at], &input[at..]],
                                        );
                                        checks += 1;
                                        if split != whole {
                                            failures += 1;
                                            if examples.len() < 30 {
                                                examples.push(format!("{family} {state:?} {policy:?} {mode:?} split={at} input={input:?} whole={whole:?} split={split:?}"));
                                            }
                                        }
                                    }
                                    let chars: Vec<_> = input
                                        .char_indices()
                                        .map(|(at, ch)| &input[at..at + ch.len_utf8()])
                                        .collect();
                                    let scalar =
                                        competing_observation(parser.as_mut(), &init, &chars);
                                    checks += 1;
                                    if scalar != whole {
                                        failures += 1;
                                        if examples.len() < 30 {
                                            examples.push(format!("{family} {state:?} {policy:?} {mode:?} scalar input={input:?} whole={whole:?} scalar={scalar:?}"));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            println!(
                "competing matrix {family}: {checks} schedules, {} mismatches",
                failures - before_failures
            );
        }
        assert_eq!(failures, 0, "{}", examples.join("\n"));
    }

    #[test]
    fn guided_competing_channel_regressions_preserve_full_output() {
        for (family, prefix, state, reasoning, text, has_call) in [
            (
                "qwen3",
                "<function=<think>x</function>",
                UnifiedParserStartingState::None,
                "x</function>",
                "",
                false,
            ),
            (
                "muse_glimmer",
                "<atem:invoke name=\"x<|eom|>",
                UnifiedParserStartingState::None,
                "",
                "x",
                true,
            ),
            (
                "deepseek_v4",
                "<｜DSML｜invoke name=\"f\"><think>x</｜DSML｜invoke>",
                UnifiedParserStartingState::Reasoning,
                "f\">x",
                "",
                true,
            ),
            (
                "gemma4",
                "call:<|channel>thought\nx<channel|>",
                UnifiedParserStartingState::Reasoning,
                "call:x",
                "",
                true,
            ),
            (
                "kimi_k2",
                "<|tool_call_begin|>é🙂<|tool_call_end|>",
                UnifiedParserStartingState::Response,
                "",
                "",
                true,
            ),
            (
                "kimi_k2",
                "<|tool_call_begin|><think>x<|tool_call_end|>",
                UnifiedParserStartingState::Response,
                "",
                "",
                true,
            ),
            (
                "kimi_k2",
                "<|tool_call_begin|>f\"</think><|tool_call_end|>",
                UnifiedParserStartingState::Reasoning,
                "f\"",
                "",
                true,
            ),
            (
                "kimi_k2",
                "<|tool_call_begin|>{<|tool_call_end|>",
                UnifiedParserStartingState::Response,
                "",
                "{",
                true,
            ),
            (
                "qwen3",
                "<function={</function>",
                UnifiedParserStartingState::Response,
                "",
                "{</function>",
                true,
            ),
        ] {
            for policy in [
                InvalidGuidedPayloadPolicy::RecoverAsText,
                InvalidGuidedPayloadPolicy::Reject,
                InvalidGuidedPayloadPolicy::StreamBestEffort,
            ] {
                for named in [false, true] {
                    let payload = if named {
                        "{}"
                    } else {
                        r#"[{"name":"f","arguments":{}}]"#
                    };
                    let input = format!("{prefix}{payload}");
                    let mut expected = Vec::new();
                    if !text.is_empty() {
                        expected.push(UnifiedEvent::Text { text: text.into() });
                    }
                    if !reasoning.is_empty() {
                        expected.push(UnifiedEvent::Reasoning {
                            text: if has_call {
                                reasoning.into()
                            } else {
                                format!("{reasoning}{payload}")
                            },
                        });
                    }
                    if has_call {
                        expected.push(UnifiedEvent::ToolCall {
                            name: "f".into(),
                            arguments: serde_json::json!({}),
                        });
                    }
                    let init = UnifiedParserInit {
                        starting_state: state,
                        tool_output_mode: UnifiedToolOutputMode::GuidedJson {
                            named_tool: named.then(|| "f".into()),
                        },
                        invalid_guided_payload: policy,
                        ..Default::default()
                    };
                    let mut schedules: Vec<Vec<&str>> = input
                        .char_indices()
                        .map(|(at, _)| vec![&input[..at], &input[at..]])
                        .collect();
                    schedules.push(vec![&input]);
                    schedules.push(
                        input
                            .char_indices()
                            .map(|(at, ch)| &input[at..at + ch.len_utf8()])
                            .collect(),
                    );
                    let mut plain = create_unified_parser_for_family(family, &[]).unwrap();
                    let mut debug = crate::tool_calling::debug::debug_enabled().then(|| {
                        DebugUnifiedParser::wrap(
                            family,
                            create_unified_parser_for_family(family, &[]).unwrap(),
                        )
                    });
                    for chunks in schedules {
                        let run = |parser: &mut Box<dyn UnifiedParser>| {
                            parser.reset();
                            parser.initialize_request(init.clone()).unwrap();
                            let mut out = UnifiedParserOutput::default();
                            for chunk in &chunks {
                                parser.parse_into(chunk, &mut out).unwrap();
                            }
                            let finish = parser.finish();
                            if !has_call && policy == InvalidGuidedPayloadPolicy::Reject {
                                assert!(finish.unwrap_err().to_string().contains("Missing"));
                            } else {
                                out.append(&mut finish.unwrap());
                            }
                            assert_eq!(
                                out.assembled(),
                                expected,
                                "{family} {policy:?} named={named} chunks={chunks:?}"
                            );
                            assert_eq!(out.events.iter().filter(|e| matches!(e, UnifiedParserEvent::ToolCall(delta) if delta.complete)).count(), usize::from(has_call));
                            out.events
                        };
                        let plain_events = run(&mut plain);
                        if let Some(debug) = debug.as_mut() {
                            assert_eq!(run(debug), plain_events);
                        }
                    }
                }
            }
        }
    }

    fn assert_guided_envelope_matrix(
        family: &str,
        prefix: &str,
        state: UnifiedParserStartingState,
        before_call: &[UnifiedEvent],
    ) {
        let tools = [Tool {
            name: "get_weather".into(),
            description: None,
            parameters: serde_json::json!({"type":"object","properties":{"city":{"type":"string"}}}),
            strict: None,
        }];
        for policy in [
            InvalidGuidedPayloadPolicy::RecoverAsText,
            InvalidGuidedPayloadPolicy::Reject,
            InvalidGuidedPayloadPolicy::StreamBestEffort,
        ] {
            for named in [false, true] {
                let payload = if named {
                    r#"{"city":"Paris"}"#
                } else {
                    r#"[{"name":"get_weather","arguments":{"city":"Paris"}}]"#
                };
                let input = format!("{prefix}{payload}");
                let init = UnifiedParserInit {
                    starting_state: state,
                    tool_output_mode: UnifiedToolOutputMode::GuidedJson {
                        named_tool: named.then(|| "get_weather".into()),
                    },
                    invalid_guided_payload: policy,
                    ..Default::default()
                };
                let mut want = before_call.to_vec();
                want.push(UnifiedEvent::ToolCall {
                    name: "get_weather".into(),
                    arguments: serde_json::json!({"city":"Paris"}),
                });
                let mut schedules: Vec<Vec<&str>> = input
                    .char_indices()
                    .map(|(at, _)| vec![&input[..at], &input[at..]])
                    .collect();
                schedules.push(vec![&input]);
                schedules.push(
                    input
                        .char_indices()
                        .map(|(at, ch)| &input[at..at + ch.len_utf8()])
                        .collect(),
                );
                let mut plain = create_unified_parser_for_family(family, &tools).unwrap();
                let mut debug = crate::tool_calling::debug::debug_enabled().then(|| {
                    DebugUnifiedParser::wrap(
                        family,
                        create_unified_parser_for_family(family, &tools).unwrap(),
                    )
                });
                for (schedule, chunks) in schedules.iter().enumerate() {
                    let run = |parser: &mut Box<dyn UnifiedParser>| {
                        parser.reset();
                        parser.initialize_request(init.clone()).unwrap();
                        let mut out = UnifiedParserOutput::default();
                        for chunk in chunks {
                            parser.parse_into(chunk, &mut out).unwrap();
                        }
                        assert_eq!(
                            out.assembled(),
                            want,
                            "tool output must be available before EOF: {family} {state:?} {policy:?} named={named} schedule={schedule}"
                        );
                        assert_eq!(out.events.iter().filter(|event| matches!(event, UnifiedParserEvent::ToolCall(delta) if delta.complete)).count(), 1);
                        assert!(parser.finish().unwrap().events.is_empty());
                        assert!(parser.finish().is_err());
                        assert!(
                            parser
                                .parse_into("", &mut UnifiedParserOutput::default())
                                .is_err()
                        );
                        out.events
                    };
                    let plain_events = run(&mut plain);
                    if let Some(debug) = debug.as_mut() {
                        assert_eq!(run(debug), plain_events, "debug wrapper changed deltas");
                    }
                }
            }
        }
    }

    #[test]
    fn kimi_guided_response_uses_the_envelope_owner() {
        for family in ["kimi_k2", "kimi_k3"] {
            assert_guided_envelope_matrix(family, "", UnifiedParserStartingState::Response, &[]);
        }
    }

    #[test]
    fn guided_complete_native_body_is_owned_before_prefix_recovery() {
        for (family, prefix) in [
            (
                "qwen3",
                "<think>before <function=get_weather><parameter=city>Paris</parameter></function> after</think>",
            ),
            (
                "muse_glimmer",
                "<|start|>assistant to=self<|message|>before <atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Paris</atem:parameter></atem:invoke> after<|eom|>",
            ),
            (
                "deepseek_v41",
                "<think>before <｜DSML｜ invoke name=\"get_weather\"><｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter></｜DSML｜ invoke> after</think>",
            ),
            (
                "deepseek_v4",
                "<think>before <｜DSML｜invoke name=\"get_weather\"><｜DSML｜parameter name=\"city\" string=\"true\">Paris</｜DSML｜parameter></｜DSML｜invoke> after</think>",
            ),
            (
                "kimi_k2",
                "<think>before <|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"city\":\"Paris\"}<|tool_call_end|> after</think>",
            ),
            (
                "kimi_k3",
                "<|open|>think<|sep|>before <|open|>call tool=\"get_weather\" index=\"0\"<|sep|><|open|>argument key=\"city\" type=\"string\"<|sep|>Paris<|close|>argument<|sep|><|close|>call<|sep|> after<|close|>think<|sep|>",
            ),
            (
                "gemma4",
                "<|channel>thought\nbefore call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|> after<channel|>",
            ),
        ] {
            // The native body must not substitute for the guided call.
            let prefix = prefix.replace("Paris", "Rome");
            let quoted_markers = match family {
                "muse_glimmer" => "to=self<|message|>quoted<|eom|>",
                "kimi_k3" => "<|open|>think<|sep|>quoted<|close|>think<|sep|>",
                "gemma4" => "<|channel>thought\nquoted<channel|>",
                _ => "<think>quoted</think>",
            };
            for state in [
                UnifiedParserStartingState::None,
                UnifiedParserStartingState::Reasoning,
            ] {
                assert_guided_envelope_matrix(
                    family,
                    &prefix,
                    state,
                    &[UnifiedEvent::Reasoning {
                        text: "before  after".into(),
                    }],
                );
                assert_guided_envelope_matrix(
                    family,
                    &prefix.replace("Rome", quoted_markers),
                    state,
                    &[UnifiedEvent::Reasoning {
                        text: "before  after".into(),
                    }],
                );
                let unicode = prefix.replace("before ", "前é ").replace(" after", " 後🙂");
                assert_guided_envelope_matrix(
                    family,
                    &unicode,
                    state,
                    &[UnifiedEvent::Reasoning {
                        text: "前é  後🙂".into(),
                    }],
                );
            }
        }
    }

    #[test]
    fn guided_native_response_prefix_whitespace_is_split_invariant() {
        for (family, native) in [
            (
                "glm47",
                "<tool_call>f<arg_key>x</arg_key><arg_value>{\"city\":\"Rome\"}</arg_value></tool_call>",
            ),
            (
                "deepseek_v4",
                "<｜DSML｜invoke name=\"f\"><｜DSML｜parameter name=\"x\" string=\"false\">{\"city\":\"Rome\"}</｜DSML｜parameter></｜DSML｜invoke>",
            ),
            (
                "deepseek_v41",
                "<｜DSML｜ invoke name=\"f\"><｜DSML｜ parameter name=\"x\" string=\"false\">{\"city\":\"Rome\"}</｜DSML｜ parameter></｜DSML｜ invoke>",
            ),
            (
                "qwen3",
                "<function=f><parameter=x>{\"city\":\"Rome\"}</parameter></function>",
            ),
            (
                "muse_glimmer",
                "<atem:invoke name=\"f\"><atem:parameter name=\"x\">{\"city\":\"Rome\"}</atem:parameter></atem:invoke>",
            ),
        ] {
            for whitespace in [" ", "\n\t ", "\u{2003}"] {
                let prefix = format!("{native}{whitespace}ok then ");
                assert_guided_envelope_matrix(
                    family,
                    &prefix,
                    UnifiedParserStartingState::Response,
                    &[UnifiedEvent::Text {
                        text: "ok then ".into(),
                    }],
                );
            }
        }
    }

    #[test]
    fn guided_pending_response_headers_preserve_state_counterfactual() {
        for (family, prefix, visible, prose, thought) in [
            (
                "deepseek_v41",
                "I mean <think>self literal</think><｜DSML｜ invoke name=\"",
                "I mean <think>self literal</think>",
                "I mean ",
                "self literal",
            ),
            (
                "muse_glimmer",
                "I mean to=self<|message|>literal<|eom|><atem:invoke name=\"</atem:invoke>",
                "I mean to=selfliteral",
                "I mean",
                "literal",
            ),
        ] {
            assert_guided_envelope_matrix(
                family,
                prefix,
                UnifiedParserStartingState::Response,
                &[UnifiedEvent::Text {
                    text: visible.into(),
                }],
            );
            assert_guided_envelope_matrix(
                family,
                prefix,
                UnifiedParserStartingState::None,
                &[
                    UnifiedEvent::Text { text: prose.into() },
                    UnifiedEvent::Reasoning {
                        text: thought.into(),
                    },
                ],
            );
        }
        for (family, prefix) in [
            ("deepseek_v41", "<｜DSML｜ invoke name=\""),
            ("muse_glimmer", "<atem:invoke name=\"</atem:invoke>"),
        ] {
            assert_guided_envelope_matrix(
                family,
                prefix,
                UnifiedParserStartingState::Response,
                &[],
            );
        }
    }

    // The corpus observes events, not how often a retained native body is scanned.
    #[test]
    fn guided_native_body_scans_only_new_bytes() {
        for (family, open, close) in [
            (
                "qwen3",
                "<function=f><parameter=x>",
                "</parameter></function>",
            ),
            (
                "muse_glimmer",
                "<atem:invoke name=\"f\"><atem:parameter name=\"x\">",
                "</atem:parameter></atem:invoke>",
            ),
        ] {
            for state in [
                UnifiedParserStartingState::None,
                UnifiedParserStartingState::Reasoning,
                UnifiedParserStartingState::Response,
            ] {
                for policy in [
                    InvalidGuidedPayloadPolicy::Reject,
                    InvalidGuidedPayloadPolicy::RecoverAsText,
                    InvalidGuidedPayloadPolicy::StreamBestEffort,
                ] {
                    let mut previous_work = 0;
                    for repeats in [256, 512] {
                        let body = "é🙂<par{value}".repeat(repeats);
                        let whitespace = " ".repeat(repeats);
                        let input = format!(
                            "{open}{body}{close}{whitespace}[{{\"name\":\"f\",\"arguments\":{{\"x\":\"ok\"}}}}]"
                        );
                        let init = UnifiedParserInit {
                            starting_state: state,
                            tool_output_mode: UnifiedToolOutputMode::GuidedJson {
                                named_tool: None,
                            },
                            invalid_guided_payload: policy,
                            ..Default::default()
                        };
                        let mut whole = create_unified_parser_for_family(family, &[]).unwrap();
                        whole.initialize_request(init.clone()).unwrap();
                        let want = whole.parse_complete(&input).unwrap_or_else(|error| {
                            panic!("{family} {state:?} whole input: {error}")
                        });
                        assert_eq!(
                            want,
                            vec![UnifiedEvent::ToolCall {
                                name: "f".into(),
                                arguments: serde_json::json!({"x":"ok"})
                            }]
                        );
                        let mut streamed = create_unified_parser_for_family(family, &[]).unwrap();
                        streamed.initialize_request(init).unwrap();
                        reset_guided_prefix_examined_bytes();
                        let mut events = Vec::new();
                        for character in input.chars() {
                            events.extend(streamed.push(&character.to_string()).unwrap());
                        }
                        events.extend(streamed.finish().unwrap().events);
                        assert_eq!(assemble(&events), want, "{family} {state:?}");
                        let work = guided_prefix_examined_bytes();
                        println!(
                            "{family} {state:?} {policy:?}: {work} examined bytes for {} input bytes (body {})",
                            input.len(),
                            body.len()
                        );
                        assert!(work >= body.len(), "native-body bytes were not measured");
                        assert!(
                            work < input.len() * 200,
                            "{family} {state:?}: {work} examined bytes for {} input bytes",
                            input.len()
                        );
                        if previous_work > 0 {
                            assert!(
                                work <= previous_work * 2 + 256,
                                "body scan is not linear: {previous_work} -> {work}"
                            );
                        }
                        previous_work = work;
                    }
                }
            }
        }
    }

    #[cfg(feature = "harmony")]
    #[test]
    fn guided_native_json_body_scans_only_new_bytes() {
        let prefix = "<|start|>assistant to=functions.f<|channel|>commentary<|message|>";
        let mut previous_work = 0;
        for repeats in [256, 512] {
            let body = serde_json::to_string(&(0..repeats).collect::<Vec<_>>()).unwrap();
            let fallback = r#"[{"name":"f","arguments":{"x":"ok"}}]"#;
            let input = format!("{prefix}{body}<|call|> {fallback}");
            let init = UnifiedParserInit {
                tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool: None },
                ..Default::default()
            };
            let mut streamed = create_unified_parser_for_family("harmony", &[]).unwrap();
            streamed.initialize_request(init).unwrap();
            reset_guided_prefix_examined_bytes();
            let mut events = Vec::new();
            for character in input.chars() {
                events.extend(streamed.push(&character.to_string()).unwrap());
            }
            events.extend(streamed.finish().unwrap().events);

            assert_eq!(
                assemble(&events),
                vec![UnifiedEvent::ToolCall {
                    name: "f".into(),
                    arguments: serde_json::json!({"x":"ok"})
                }]
            );
            let work = guided_prefix_examined_bytes();
            println!(
                "harmony JSON body: {work} examined bytes for {} input bytes (body {})",
                input.len(),
                body.len()
            );
            assert!(work >= body.len(), "JSON body bytes were not measured");
            assert!(
                work < input.len() * 200,
                "{work} examined bytes for {} input bytes",
                input.len()
            );
            if previous_work > 0 {
                assert!(
                    work <= previous_work * 2 + 256,
                    "JSON body scan is not linear: {previous_work} -> {work}"
                );
            }
            previous_work = work;
        }
    }

    #[test]
    fn guided_native_parameter_braces_remain_owned_at_every_split() {
        for (family, prefix) in [
            (
                "qwen3",
                "<function=f><parameter=x>é🙂<par{value}</parameter></function>",
            ),
            (
                "muse_glimmer",
                "<atem:invoke name=\"f\"><atem:parameter name=\"x\">é🙂<par{value}</atem:parameter></atem:invoke>",
            ),
        ] {
            for state in [
                UnifiedParserStartingState::None,
                UnifiedParserStartingState::Reasoning,
                UnifiedParserStartingState::Response,
            ] {
                assert_guided_envelope_matrix(family, prefix, state, &[]);
                for body in [
                    r#"{"city":"Rome"}"#,
                    r#"[{"name":"get_weather","arguments":{"city":"Rome"}}]"#,
                ] {
                    let input = prefix.replace("é🙂<par{value}", body);
                    assert_guided_envelope_matrix(family, &input, state, &[]);
                }
            }
        }
    }

    #[test]
    fn guided_competing_channel_markers_do_not_bypass_native_ownership() {
        for state in [
            UnifiedParserStartingState::None,
            UnifiedParserStartingState::Reasoning,
        ] {
            assert_guided_envelope_matrix(
                "qwen3",
                "<function=<think>reason</think>",
                state,
                &[UnifiedEvent::Reasoning {
                    text: "reason".into(),
                }],
            );
        }
        assert_guided_envelope_matrix(
            "muse_glimmer",
            "<|start|>assistant to=self<|message|>before <atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Rome</atem:parameter></atem:invoke> after<|eom|>",
            UnifiedParserStartingState::Response,
            &[UnifiedEvent::Text {
                text: "assistant to=selfbefore after".into(),
            }],
        );
    }

    #[test]
    fn guided_pending_header_reset_does_not_contaminate_next_request() {
        for (family, prefix) in [
            ("qwen3", "<function=abé"),
            ("qwen3", "<function=f><parameter=x>é🙂<par{value}"),
            ("muse_glimmer", "<atem:invoke name=\"abc"),
            (
                "muse_glimmer",
                "<atem:invoke name=\"f\"><atem:parameter name=\"x\">é🙂<par{value}",
            ),
            ("deepseek_v41", "<｜DSML｜ invoke name=\"abc"),
            ("deepseek_v4", "<｜DSML｜invoke name=\"abc"),
            ("gemma4", "call:abc"),
            ("kimi_k2", "<|tool_call_begin|>functions.abc"),
            ("kimi_k3", "<|open|>call tool=\"abc"),
        ] {
            for state in [
                UnifiedParserStartingState::None,
                UnifiedParserStartingState::Reasoning,
                UnifiedParserStartingState::Response,
            ] {
                let init = UnifiedParserInit {
                    starting_state: state,
                    tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool: None },
                    ..Default::default()
                };
                let wrapped_modes = std::iter::once(false)
                    .chain(crate::tool_calling::debug::debug_enabled().then_some(true));
                for wrapped in wrapped_modes {
                    let mut parser = create_unified_parser_for_family(family, &[]).unwrap();
                    if wrapped {
                        parser = DebugUnifiedParser::wrap(family, parser);
                    }
                    parser.initialize_request(init.clone()).unwrap();
                    for ch in prefix.chars() {
                        parser.push(&ch.to_string()).unwrap();
                    }
                    assert!(parser.initialize_request(init.clone()).is_err());
                    parser.reset();
                    parser
                        .initialize_request(UnifiedParserInit::default())
                        .unwrap();
                    assert_eq!(
                        parser.parse_complete("answer").unwrap(),
                        vec![UnifiedEvent::Text {
                            text: "answer".into()
                        }]
                    );
                    parser.reset();
                    parser
                        .initialize_request(UnifiedParserInit {
                            tool_output_mode: UnifiedToolOutputMode::GuidedJson {
                                named_tool: Some("get_weather".into()),
                            },
                            invalid_guided_payload: InvalidGuidedPayloadPolicy::StreamBestEffort,
                            ..Default::default()
                        })
                        .unwrap();
                    assert_eq!(
                        parser.parse_complete(r#"{"city":"Paris"}"#).unwrap(),
                        vec![UnifiedEvent::ToolCall {
                            name: "get_weather".into(),
                            arguments: serde_json::json!({"city":"Paris"})
                        }]
                    );
                }
            }
        }
    }

    // Corpus Init cannot select StreamBestEffort. EOF must apply its provisional
    // commit contract even when native-envelope lookahead delayed the payload.
    #[test]
    fn guided_eof_exposed_named_payload_preserves_provisional_bytes() {
        let payload = r#"{<|close|>think<|sep|>{"x":"ok"}"#;
        let input =
            format!("<|open|>call tool=\"f\" index=\"0\"<|sep|><|close|>call<|sep|>{payload}");
        let init = UnifiedParserInit {
            starting_state: UnifiedParserStartingState::Reasoning,
            tool_output_mode: UnifiedToolOutputMode::GuidedJson {
                named_tool: Some("f".into()),
            },
            invalid_guided_payload: InvalidGuidedPayloadPolicy::StreamBestEffort,
            ..Default::default()
        };
        let mut schedules: Vec<Vec<&str>> = input
            .char_indices()
            .map(|(at, _)| vec![&input[..at], &input[at..]])
            .collect();
        schedules.push(vec![&input]);
        schedules.push(
            input
                .char_indices()
                .map(|(at, ch)| &input[at..at + ch.len_utf8()])
                .collect(),
        );
        let wrapped_modes = std::iter::once(false)
            .chain(crate::tool_calling::debug::debug_enabled().then_some(true));
        for wrapped in wrapped_modes {
            let mut parser = create_unified_parser_for_family("kimi_k3", &[]).unwrap();
            if wrapped {
                parser = DebugUnifiedParser::wrap("kimi_k3", parser);
            }
            for chunks in &schedules {
                parser.reset();
                parser.initialize_request(init.clone()).unwrap();
                let mut out = UnifiedParserOutput::default();
                for chunk in chunks {
                    parser.parse_into(chunk, &mut out).unwrap();
                }
                out.append(&mut parser.finish().unwrap());
                let deltas: Vec<_> = out
                    .events
                    .iter()
                    .filter_map(|event| match event {
                        UnifiedParserEvent::ToolCall(delta) => Some(delta),
                        _ => None,
                    })
                    .collect();
                assert_eq!(
                    deltas
                        .iter()
                        .filter_map(|delta| delta.name.as_deref())
                        .collect::<Vec<_>>(),
                    vec!["f"]
                );
                assert_eq!(
                    deltas
                        .iter()
                        .map(|delta| delta.arguments.as_str())
                        .collect::<String>(),
                    payload
                );
                assert!(
                    deltas
                        .iter()
                        .all(|delta| delta.tool_index == 0 && !delta.complete)
                );
                assert_eq!(
                    out.assembled(),
                    vec![UnifiedEvent::Text {
                        text: r#"{"x":"ok"}"#.into()
                    }]
                );
            }
        }
    }

    // Corpus Init cannot select StreamBestEffort, so this terminal-delta contract
    // needs a Rust regression rather than a generated corpus row.
    #[test]
    fn streamed_named_completion_requires_a_valid_object() {
        for payload in [r#"{"city":"Paris"}"#, r#"{"city":"Par"#] {
            let mut parser = create_unified_parser_for_family("qwen3", &[]).unwrap();
            parser
                .initialize_request(UnifiedParserInit {
                    tool_output_mode: UnifiedToolOutputMode::GuidedJson {
                        named_tool: Some("get_weather".into()),
                    },
                    invalid_guided_payload: InvalidGuidedPayloadPolicy::StreamBestEffort,
                    ..Default::default()
                })
                .unwrap();
            let mut events = parser.push(payload).unwrap();
            assert!(events.iter().any(|event| matches!(event, UnifiedParserEvent::ToolCall(delta) if !delta.arguments.is_empty())));
            events.extend(parser.finish().unwrap().events);
            assert_eq!(events.iter().filter(|event| matches!(event, UnifiedParserEvent::ToolCall(delta) if delta.complete)).count(), usize::from(payload.ends_with('}')));
        }
    }

    fn call(tool_index: usize, name: Option<&str>, arguments: &str) -> UnifiedParserEvent {
        UnifiedParserEvent::ToolCall(ToolCallDelta {
            tool_index,
            name: name.map(str::to_string),
            arguments: arguments.to_string(),
            complete: true,
        })
    }

    fn guided_events_at_every_split(
        family: &str,
        input: &str,
        starting_state: UnifiedParserStartingState,
    ) -> Vec<Vec<UnifiedEvent>> {
        let tools = vec![Tool {
            name: "get_weather".to_string(),
            description: None,
            parameters: serde_json::json!({"type":"object"}),
            strict: None,
        }];
        input
            .char_indices()
            .map(|(split, _)| split)
            .chain(std::iter::once(input.len()))
            .map(|split| {
                let mut parser = create_unified_parser_for_family(family, &tools).unwrap();
                parser
                    .initialize_request(UnifiedParserInit {
                        starting_state,
                        tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool: None },
                        invalid_guided_payload: InvalidGuidedPayloadPolicy::RecoverAsText,
                        ..UnifiedParserInit::default()
                    })
                    .unwrap();
                let mut events = parser.push(&input[..split]).unwrap();
                events.extend(parser.push(&input[split..]).unwrap());
                events.extend(parser.finish().unwrap().events);
                assemble(&events)
            })
            .collect()
    }

    #[test]
    fn response_prefill_keeps_literal_reasoning_markers_out_of_guided_json_at_every_split() {
        let payload = r#"[{"name":"get_weather","arguments":{"city":"Paris"}}]"#;
        for prefix in ["I mean <think>self literal</think>", "See [docs] before "] {
            let input = format!("{prefix}{payload}");
            let want = vec![
                UnifiedEvent::Text {
                    text: prefix.to_string(),
                },
                UnifiedEvent::ToolCall {
                    name: "get_weather".to_string(),
                    arguments: serde_json::json!({"city":"Paris"}),
                },
            ];
            for (index, got) in
                guided_events_at_every_split("qwen3", &input, UnifiedParserStartingState::Response)
                    .into_iter()
                    .enumerate()
            {
                assert_eq!(got, want, "qwen3 split {index}: {prefix}");
            }
        }
    }

    #[test]
    fn response_prefill_emits_prose_before_guided_payload_closes() {
        let mut parser = qwen3::qwen3_unified(&[]);
        parser
            .initialize_request(UnifiedParserInit {
                starting_state: UnifiedParserStartingState::Response,
                tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool: None },
                invalid_guided_payload: InvalidGuidedPayloadPolicy::RecoverAsText,
                ..UnifiedParserInit::default()
            })
            .unwrap();

        let prose = "The answer begins before the call. ";
        assert_eq!(
            parser.push(prose).unwrap(),
            vec![UnifiedParserEvent::Text(prose.into())],
            "response prose must not wait for a complete guided payload"
        );

        let payload = r#"[{"name":"get_weather","arguments":{"city":"Paris"}}]"#;
        let split = payload.find("Paris").expect("payload shape") + 2;
        assert_eq!(
            parser.push(&payload[..split]).unwrap(),
            Vec::<UnifiedParserEvent>::new(),
            "the incomplete payload must not dispatch a call"
        );
        assert_eq!(
            parser.push(&payload[split..]).unwrap(),
            vec![call(0, Some("get_weather"), r#"{"city":"Paris"}"#)],
            "the call must be emitted by the push that closes its payload"
        );
        assert!(parser.finish().unwrap().events.is_empty());
    }

    #[test]
    fn reject_response_prefill_buffers_prose_until_guided_payload_validates() {
        let mut parser = qwen3::qwen3_unified(&[]);
        parser
            .initialize_request(UnifiedParserInit {
                starting_state: UnifiedParserStartingState::Response,
                tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool: None },
                invalid_guided_payload: InvalidGuidedPayloadPolicy::Reject,
                ..UnifiedParserInit::default()
            })
            .unwrap();

        assert!(
            parser.push("ordinary response prose").unwrap().is_empty(),
            "Reject must not commit response prose before payload validation"
        );
        assert!(
            parser
                .push(r#"{"not_a_tool_call":true}"#)
                .unwrap()
                .is_empty(),
            "a complete non-call candidate is still uncommitted until finish"
        );

        let error = parser
            .finish()
            .expect_err("the malformed guided payload must be rejected");
        let typed = error
            .downcast_ref::<InvalidGuidedPayload>()
            .expect("Reject must return the typed guided-payload error");
        assert_eq!(typed.kind, InvalidGuidedPayloadKind::InvalidJson);
    }

    #[test]
    fn response_prefill_skips_valid_json_prose_before_required_calls_at_every_split() {
        let payload = r#"[{"name":"get_weather","arguments":{"city":"Paris"}}]"#;
        let prefix = "{\"message\":\"ordinary JSON prose\",\"items\":[\"cafe\",\"東京\"]} ";
        let input = format!("{prefix}{payload}");
        let want = vec![
            UnifiedEvent::Text {
                text: prefix.to_string(),
            },
            UnifiedEvent::ToolCall {
                name: "get_weather".to_string(),
                arguments: serde_json::json!({"city":"Paris"}),
            },
        ];
        for (index, got) in
            guided_events_at_every_split("qwen3", &input, UnifiedParserStartingState::Response)
                .into_iter()
                .enumerate()
        {
            assert_eq!(got, want, "qwen3 split {index}");
        }
    }

    #[test]
    fn response_prefill_skips_empty_array_before_required_calls_at_every_split() {
        let payload = r#"[{"name":"get_weather","arguments":{"city":"Paris"}}]"#;
        let prefix = "The result list is []. ";
        let input = format!("{prefix}{payload}");
        let want = vec![
            UnifiedEvent::Text {
                text: prefix.to_string(),
            },
            UnifiedEvent::ToolCall {
                name: "get_weather".to_string(),
                arguments: serde_json::json!({"city":"Paris"}),
            },
        ];
        for (index, got) in
            guided_events_at_every_split("qwen3", &input, UnifiedParserStartingState::Response)
                .into_iter()
                .enumerate()
        {
            assert_eq!(got, want, "qwen3 split {index}");
        }
    }

    #[test]
    fn response_prefill_discards_structural_whitespace_before_required_call_at_every_split() {
        let payload = r#"[{"name":"get_weather","arguments":{"city":"Paris"}}]"#;
        for starting_state in [
            UnifiedParserStartingState::None,
            UnifiedParserStartingState::Response,
        ] {
            let input = format!(" \n\t{payload}");
            let want = vec![UnifiedEvent::ToolCall {
                name: "get_weather".to_string(),
                arguments: serde_json::json!({"city":"Paris"}),
            }];
            for (index, got) in guided_events_at_every_split("qwen3", &input, starting_state)
                .into_iter()
                .enumerate()
            {
                assert_eq!(
                    got, want,
                    "split {index}, starting_state {starting_state:?}"
                );
            }
        }
    }

    #[test]
    fn response_prefill_resynchronizes_after_unmatched_bracket_prose_at_every_split() {
        let payload = r#"[{"name":"get_weather","arguments":{"city":"Paris"}}]"#;
        for prefix in ["See { unfinished prose ", "See { mismatched prose ] "] {
            let input = format!("{prefix}{payload}");
            let want = vec![
                UnifiedEvent::Text {
                    text: prefix.to_string(),
                },
                UnifiedEvent::ToolCall {
                    name: "get_weather".to_string(),
                    arguments: serde_json::json!({"city":"Paris"}),
                },
            ];

            for (index, got) in
                guided_events_at_every_split("qwen3", &input, UnifiedParserStartingState::Response)
                    .into_iter()
                    .enumerate()
            {
                assert_eq!(got, want, "qwen3 split {index}: {prefix}");
            }
        }
    }

    #[test]
    fn response_prefill_resynchronizes_after_invalid_json_before_required_call_at_every_split() {
        let payload = r#"[{"name":"get_weather","arguments":{"city":"Paris"}}]"#;
        for prefix in [
            r#"{"note":tru"#,
            r#"{"a""#,
            r#"{"a":x"#,
            r#"{"note":"bad\q"#,
        ] {
            let input = format!("{prefix}{payload}");
            let want = vec![
                UnifiedEvent::Text {
                    text: prefix.to_string(),
                },
                UnifiedEvent::ToolCall {
                    name: "get_weather".to_string(),
                    arguments: serde_json::json!({"city":"Paris"}),
                },
            ];

            for (index, got) in
                guided_events_at_every_split("qwen3", &input, UnifiedParserStartingState::Response)
                    .into_iter()
                    .enumerate()
            {
                assert_eq!(got, want, "qwen3 split {index}: {prefix}");
            }
        }
    }

    #[test]
    fn response_prefill_probe_scans_each_byte_once() {
        let input = r#"{"message":"ordinary JSON prose"} [{"name":"get_weather","arguments":{}}]"#;
        let expected_start = input.find('[').unwrap();
        let mut probe = ResponsePrefillProbe::default();
        let mut candidate = None;
        for end in input.char_indices().map(|(at, ch)| at + ch.len_utf8()) {
            while let Some(found) = probe.next_complete_value(&input[..end]) {
                if parse_required_guided_calls(&input[found.clone()])
                    .is_some_and(|calls| !calls.is_empty())
                {
                    candidate = Some(found);
                }
            }
            assert_eq!(probe.scan_at, end);
        }
        assert_eq!(candidate, Some(expected_start..input.len()));
    }

    #[test]
    fn response_prefill_probe_resynchronizes_malformed_nested_prose_linearly() {
        let malformed = format!("{{a{}", "{{".repeat(4096));
        let payload = r#"[{"name":"get_weather","arguments":{}}]"#;
        let input = format!("{malformed}{payload}");
        let mut probe = ResponsePrefillProbe::default();

        assert_eq!(
            probe.next_complete_value(&input),
            Some(malformed.len()..input.len()),
            "the payload must remain discoverable after malformed nested prose"
        );
        assert_eq!(
            probe.scan_steps,
            input.len(),
            "resynchronization must not rescan the accumulated candidate"
        );
    }

    #[test]
    fn guided_pending_probe_is_bounded_to_the_invoke_suffix() {
        let input = "x".repeat(32 * 1024);
        let probes = Cell::new(0);

        let policy = |_: GuidedPrefixContext<'_>| {
            probes.set(probes.get() + 1);
            GuidedPrefix::NoMatch
        };
        assert_eq!(
            guided_pending_suffix_len(
                &input,
                "call:",
                policy,
                GuidedPrefixContext {
                    text: &input,
                    at: 0,
                    outside_reasoning: true,
                    payload_is_empty: true,
                    preceded_by_response_text: false,
                    followed_by_competing_marker: false,
                },
            ),
            0
        );
        assert!(
            probes.get() <= "call:".len(),
            "guided holdback probed {} offsets for a {}-byte marker",
            probes.get(),
            "call:".len()
        );
    }

    #[test]
    fn guided_payload_boundary_accepts_multibyte_trailing_text() {
        let reasoning = GuidedReasoning::Pair(ReasoningSpec {
            start: "<think>",
            end: "</think>",
            forced_start: false,
            start_label: None,
            preserve_special_tokens: false,
        });

        assert_eq!(
            guided_payload_syntax_boundary(
                "[{\"name\":\"f\",\"arguments\":{}}]é",
                reasoning,
                &[],
                "</function>",
            ),
            None
        );
    }

    #[test]
    fn registered_families_all_create() {
        for family in REGISTERED_UNIFIED_FAMILIES {
            create_unified_parser_for_family(family, &[]).unwrap_or_else(|e| {
                panic!("REGISTERED_UNIFIED_FAMILIES entry '{family}' does not create: {e}")
            });
        }
    }

    #[test]
    fn unified_family_aliases_are_canonical_and_create() {
        for (alias, canonical) in [("kimi-k3", "kimi_k3"), ("deepseekv41", "deepseek_v41")] {
            assert_eq!(canonical_unified_family(alias), Some(canonical));
            assert!(REGISTERED_UNIFIED_FAMILIES.contains(&alias));
            assert!(create_unified_parser_for_family(alias, &[]).is_ok());
        }
    }

    #[test]
    fn guided_reset_restores_all_request_scoped_flags() {
        let mut guided = GuidedState::new(
            GuidedReasoning::Pair(ReasoningSpec {
                start: "<think>",
                end: "</think>",
                forced_start: false,
                start_label: None,
                preserve_special_tokens: false,
            }),
            GuidedGrammar {
                control_markers: vec!["<tool_call>".into(), "</tool_call>".into()],
                invoke_start: "<function=".into(),
                invoke_start_alternates: Vec::new(),
                invoke_end: "</function>".into(),
                native_body_start: None,
                invoke_boundary_factory: None,
                guided_prefix_policy: None,
                guided_prefix_factory: None,
            },
            None,
            UnifiedParserStartingState::None,
            InvalidGuidedPayloadPolicy::RecoverAsText,
        );
        assert_eq!(guided.native_header, GuidedNativeHeader::default());
        // Exhaustive construction makes a new field require an explicit lifecycle
        // assertion. The retained candidate is its checkpoint: rebasing prose
        // preserves it, consuming the candidate or resetting the request clears it.
        let checkpoint = GuidedNativeHeader {
            scanned: 13,
            start: Some(0),
            native: Some(true),
            body_channel_checked: true,
            holdback_len: 27,
            body_scanned: 19,
            body_content: Some(true),
            body_is_markup: true,
            body_end: Some(23),
            body_competitors: vec!["</think>".into()],
            body_pending: true,
            trailing_whitespace_pending: true,
            body_json_aware: false,
            body_json_string: false,
            body_json_escape: false,
        };
        guided.native_header = checkpoint.clone();
        guided.invoke_candidate = GuidedAppendCursor {
            len: 3,
            start: Some(1),
        };
        guided.invoke_prefix_candidate = GuidedAppendCursor {
            len: 4,
            start: Some(2),
        };
        guided.guided_prefix_candidate = GuidedAppendCursor {
            len: 5,
            start: Some(3),
        };
        guided.input.push_str("retained candidate");
        guided.reset_invoke_candidate_if_input_empty();
        assert_eq!(guided.native_header, checkpoint);
        assert_eq!(guided.invoke_candidate.start, Some(1));
        assert_eq!(guided.invoke_prefix_candidate.start, Some(2));
        assert_eq!(guided.guided_prefix_candidate.start, Some(3));
        guided.input.clear();
        guided.reset_invoke_candidate_if_input_empty();
        assert_eq!(guided.native_header, GuidedNativeHeader::default());
        assert_eq!(guided.invoke_candidate.start, None);
        assert_eq!(guided.invoke_prefix_candidate.start, None);
        assert_eq!(guided.guided_prefix_candidate.start, None);
        guided.native_header = checkpoint.clone();
        guided.guided_prefix_candidate.start = Some(3);
        guided.reset_invoke_candidate();
        assert_eq!(guided.native_header, GuidedNativeHeader::default());
        assert_eq!(guided.guided_prefix_candidate.start, None);
        guided
            .push_into("</tool_call>", &mut UnifiedParserOutput::default())
            .unwrap();
        assert!(guided.stripped_markup, "fixture did not mutate the flag");
        guided.payload_emitted = true;
        guided.native_header = checkpoint;

        guided.reset(UnifiedParserStartingState::None);

        assert!(!guided.stripped_markup);
        assert!(!guided.payload_emitted);
        assert_eq!(guided.mode, GuidedMode::OutsideReasoning);
        assert!(guided.input.is_empty());
        assert!(guided.json.is_empty());
        assert_eq!(guided.native_header, GuidedNativeHeader::default());
    }

    /// The returning and appending spellings are one implementation, so they
    /// cannot disagree — but only a test says so. Without this, `parse_into`
    /// could be re-implemented later and silently drift from `push`, which is
    /// the divergent-copy failure this crate keeps hitting.
    #[test]
    fn parse_into_and_push_agree_chunk_for_chunk() {
        let chunks = [
            "<think>weigh it</think>ok ",
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n",
            "</function>\n</tool_call>done",
        ];

        let mut pushed = Vec::new();
        let mut a = create_unified_parser_for_family("qwen3", &[]).unwrap();
        for c in chunks {
            pushed.extend(a.push(c).unwrap());
        }
        pushed.extend(a.finish().unwrap().events);

        let mut appended = UnifiedParserOutput::default();
        let mut b = create_unified_parser_for_family("qwen3", &[]).unwrap();
        for c in chunks {
            b.parse_into(c, &mut appended).unwrap();
        }
        appended.append(&mut b.finish().unwrap());

        assert_eq!(
            pushed, appended.events,
            "parse_into must commit exactly what push returns, in the same order"
        );
        assert_eq!(assemble(&pushed), appended.assembled());
        assert!(
            pushed
                .iter()
                .any(|d| matches!(d, UnifiedParserEvent::ToolCall(_))),
            "fixture should produce a call, otherwise this asserts nothing"
        );
    }

    /// The batch path must be able to emit the model's argument bytes, not a
    /// re-serialization of them. Without this, a non-streaming turn rewrites
    /// `{"city": "Tokyo"}` to `{"city":"Tokyo"}` while the streaming path (which
    /// forwards `ToolCallDelta.arguments`) does not — the two disagree on
    /// identical input, which is an `I6`/`I7` break on the batch path alone.
    #[test]
    fn raw_arguments_survive_assembly_verbatim() {
        let spaced = r#"{"city": "Tokyo",  "unit": "c"}"#;
        let deltas = vec![
            UnifiedParserEvent::Text("ok".into()),
            call(0, Some("get_weather"), &spaced[..14]),
            call(0, None, &spaced[14..]),
        ];

        let raw = tool_arguments_raw(&deltas);
        assert_eq!(
            raw.get(&0).map(String::as_str),
            Some(spaced),
            "fragments must rejoin byte-for-byte"
        );

        // The assembled view still parses, so semantic consumers are unchanged.
        let events = assemble(&deltas);
        let UnifiedEvent::ToolCall { arguments, .. } = &events[1] else {
            panic!("expected a tool call at position 1, got {events:?}")
        };
        assert_eq!(arguments["city"], "Tokyo");
        // …and the re-serialization is genuinely lossy, which is why raw is needed.
        assert_ne!(serde_json::to_string(arguments).unwrap(), spaced);
    }

    #[test]
    fn assemble_coalesces_adjacent_same_kind() {
        let out = assemble(&[
            UnifiedParserEvent::Reasoning("think".into()),
            UnifiedParserEvent::Reasoning("ing".into()),
            UnifiedParserEvent::Text("he".into()),
            UnifiedParserEvent::Text("llo".into()),
        ]);
        assert_eq!(
            out,
            vec![
                UnifiedEvent::Reasoning {
                    text: "thinking".into()
                },
                UnifiedEvent::Text {
                    text: "hello".into()
                },
            ]
        );
    }

    #[test]
    fn assemble_does_not_coalesce_across_a_call() {
        // The whole point of the surface: two thoughts separated by a call stay
        // two thoughts, in position.
        let out = assemble(&[
            UnifiedParserEvent::Reasoning("a".into()),
            call(0, Some("f"), r#"{"x":"1"}"#),
            UnifiedParserEvent::Reasoning("b".into()),
        ]);
        assert_eq!(out.len(), 3);
        assert_eq!(out[0], UnifiedEvent::Reasoning { text: "a".into() });
        assert_eq!(out[2], UnifiedEvent::Reasoning { text: "b".into() });
    }

    #[test]
    fn assemble_joins_argument_fragments_at_the_first_position() {
        let out = assemble(&[
            call(0, Some("f"), r#"{"x":"#),
            UnifiedParserEvent::Text("mid".into()),
            call(0, None, r#""1"}"#),
        ]);
        assert_eq!(
            out,
            vec![
                UnifiedEvent::ToolCall {
                    name: "f".into(),
                    arguments: serde_json::json!({"x": "1"}),
                },
                UnifiedEvent::Text { text: "mid".into() },
            ]
        );
    }

    // Overflow must not erase siblings at any depth in the Value projection.
    #[test]
    fn assemble_out_of_range_numbers_preserves_nested_siblings() {
        let raw = r#"{"before":true,"nested":{"value":1e400,"city":"Paris"},"items":[-1e400,1.5,null],"after":"ok"}"#;
        let projected = |raw: &str| {
            serde_json::from_str::<serde_json::Value>(raw)
                .unwrap_or_else(|_| serde_json::Value::String(raw.into()))
        };
        let expected = vec![UnifiedEvent::ToolCall {
            name: "f".into(),
            arguments: serde_json::json!({
                "before":true, "nested":{"value":projected("1e400"),"city":"Paris"},
                "items":[projected("-1e400"),1.5,null], "after":"ok"
            }),
        }];
        let split = raw.find("1e400").unwrap() + 2;
        assert_eq!(
            assemble(&[
                call(0, Some("f"), &raw[..split]),
                call(0, None, &raw[split..]),
            ]),
            expected
        );
        for malformed in [
            r#"{"value":1e400,"broken":}"#,
            r#"{"value":1e400} trailing"#,
            r#"{"value":1e+}"#,
        ] {
            assert_eq!(
                assemble(&[call(0, Some("f"), malformed)]),
                vec![UnifiedEvent::ToolCall {
                    name: "f".into(),
                    arguments: serde_json::json!({}),
                }]
            );
        }
    }

    #[test]
    fn assemble_defaults_unusable_arguments_to_empty_object() {
        // P3 / best-effort: a malformed payload must not error out the turn.
        let out = assemble(&[call(0, Some("f"), "not json")]);
        assert_eq!(
            out,
            vec![UnifiedEvent::ToolCall {
                name: "f".into(),
                arguments: serde_json::json!({}),
            }]
        );
    }

    #[test]
    fn assemble_keeps_a_malformed_completed_multi_fragment_call() {
        let mut first = match call(0, Some("f"), r#"{"x":"#) {
            UnifiedParserEvent::ToolCall(call) => call,
            _ => unreachable!(),
        };
        first.complete = false;
        let mut second = match call(0, None, "broken") {
            UnifiedParserEvent::ToolCall(call) => call,
            _ => unreachable!(),
        };
        second.complete = true;
        assert_eq!(
            assemble(&[
                UnifiedParserEvent::ToolCall(first),
                UnifiedParserEvent::ToolCall(second),
            ]),
            vec![UnifiedEvent::ToolCall {
                name: "f".into(),
                arguments: serde_json::json!({}),
            }]
        );
    }

    #[test]
    fn assemble_recoalesces_text_after_removing_interleaved_incomplete_calls() {
        let mut second = match call(1, Some("second"), r#"{"x":"#) {
            UnifiedParserEvent::ToolCall(call) => call,
            _ => unreachable!(),
        };
        second.complete = false;
        let mut first = match call(0, Some("first"), r#"{"y":"#) {
            UnifiedParserEvent::ToolCall(call) => call,
            _ => unreachable!(),
        };
        first.complete = false;
        assert_eq!(
            assemble(&[
                UnifiedParserEvent::Text("before".into()),
                UnifiedParserEvent::ToolCall(second),
                UnifiedParserEvent::Text("between".into()),
                UnifiedParserEvent::ToolCall(first),
                UnifiedParserEvent::Text("after".into()),
            ]),
            vec![UnifiedEvent::Text {
                text: "beforebetweenafter".into()
            }]
        );
    }

    #[test]
    fn indexed_assembly_keeps_sparse_interleaved_indices_after_drops() {
        let mut incomplete = call(2, Some("drop"), "{");
        if let UnifiedParserEvent::ToolCall(ref mut call) = incomplete {
            call.complete = false;
        }
        let deltas = vec![
            incomplete,
            call(9, Some("f"), "{\"x\":"),
            UnifiedParserEvent::Text("between".into()),
            call(5, Some("f"), "{\"x\":1}"),
            call(9, None, "1}"),
        ];
        let indexed = assemble_with_tool_indices(&deltas);
        assert_eq!(
            indexed.iter().map(|(index, _)| *index).collect::<Vec<_>>(),
            vec![Some(9), None, Some(5)]
        );
        assert_eq!(
            indexed
                .iter()
                .map(|(_, event)| event.clone())
                .collect::<Vec<_>>(),
            assemble(&deltas)
        );
    }

    #[test]
    fn tool_only_projection_drops_order_but_not_bytes() {
        let result = ToolParseResult::from_deltas(vec![
            UnifiedParserEvent::Reasoning("a".into()),
            call(0, Some("f"), "{}"),
            UnifiedParserEvent::Text("b".into()),
        ]);
        assert_eq!(
            result,
            ToolParseResult {
                normal_text: "ab".into(),
                calls: vec![ToolCallDelta {
                    tool_index: 0,
                    name: Some("f".into()),
                    arguments: "{}".into(),
                    complete: true,
                }],
            }
        );
    }

    #[test]
    fn debug_wrapper_preserves_capabilities_and_guided_deltas() {
        let mut plain = qwen3::qwen3_unified(&[]);
        let mut debug = DebugUnifiedParser::wrap("qwen3", qwen3::qwen3_unified(&[]));

        assert_eq!(
            plain.preserve_special_tokens(),
            debug.preserve_special_tokens()
        );
        assert_eq!(plain.tool_call_id(0), debug.tool_call_id(0));

        for parser in [&mut plain, &mut debug] {
            parser
                .initialize_request(UnifiedParserInit {
                    tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool: None },
                    invalid_guided_payload: InvalidGuidedPayloadPolicy::RecoverAsText,
                    ..UnifiedParserInit::default()
                })
                .unwrap();
        }
        for chunk in [
            "<think>checking</think>",
            r#"[{"name":"get_weather","arguments":{"city":"Paris"}}]"#,
        ] {
            assert_eq!(plain.push(chunk).unwrap(), debug.push(chunk).unwrap());
        }
        assert_eq!(
            plain.finish().unwrap().events,
            debug.finish().unwrap().events
        );
        assert_eq!(plain.reset(), debug.reset());
    }

    #[test]
    fn debug_wrapper_preserves_native_completion_metadata() {
        let partial = "<tool_call><function=get_weather><parameter=city>Paris";
        let mut plain = qwen3::qwen3_unified(&[]);
        let mut debug: Box<dyn UnifiedParser> = Box::new(DebugUnifiedParser {
            family: "qwen3".into(),
            inner: qwen3::qwen3_unified(&[]),
        });
        let mut plain_output = UnifiedParserOutput::default();
        let mut debug_output = UnifiedParserOutput::default();

        plain.parse_into(partial, &mut plain_output).unwrap();
        debug.parse_into(partial, &mut debug_output).unwrap();
        assert_eq!(plain_output, debug_output);
        assert_eq!(
            plain.has_pending_native_tool_call(),
            debug.has_pending_native_tool_call()
        );
        assert_eq!(
            plain.native_tool_completion(),
            debug.native_tool_completion()
        );

        assert_eq!(plain.finish().unwrap(), debug.finish().unwrap());
        assert_eq!(
            plain.native_tool_completion(),
            debug.native_tool_completion()
        );
        assert!(!plain.has_pending_native_tool_call());
        assert!(!debug.has_pending_native_tool_call());
    }

    #[test]
    fn debug_wrapper_preserves_message_phase_events() {
        let mut plain = muse_spark::muse_spark_unified(&[]);
        let mut debug: Box<dyn UnifiedParser> = Box::new(DebugUnifiedParser {
            family: "muse_spark".into(),
            inner: muse_spark::muse_spark_unified(&[]),
        });
        plain.preserve_message_phases(true);
        debug.preserve_message_phases(true);
        let input = concat!(
            "<|start|>assistant to=commentary<|message|>Checking.<|eom|>",
            "<|start|>assistant to=user<|message|>Done.<|eot|>"
        );

        assert_eq!(plain.push(input).unwrap(), debug.push(input).unwrap());
        assert_eq!(plain.finish().unwrap(), debug.finish().unwrap());
    }

    #[test]
    fn debug_wrapper_matches_gemma_across_reset_and_guided_reuse() {
        let tools = vec![Tool {
            name: "get_weather".into(),
            description: None,
            parameters: serde_json::json!({"type": "object"}),
            strict: None,
        }];
        let mut plain = gemma4::gemma4_unified(&tools);
        let mut debug = DebugUnifiedParser::wrap("gemma4", gemma4::gemma4_unified(&tools));
        let initial = UnifiedParserInit {
            tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool: None },
            invalid_guided_payload: InvalidGuidedPayloadPolicy::RecoverAsText,
            ..UnifiedParserInit::default()
        };

        for parser in [&mut plain, &mut debug] {
            parser
                .initialize_request(initial.clone())
                .expect("initial guided request");
            assert!(
                parser
                    .push("<|tool_call>call:get_weather{city:<|\"|>Par")
                    .expect("partial native-looking candidate")
                    .is_empty()
            );
        }
        assert_eq!(plain.reset(), debug.reset());

        let reuse = UnifiedParserInit {
            tool_output_mode: UnifiedToolOutputMode::GuidedJson {
                named_tool: Some("get_weather".into()),
            },
            invalid_guided_payload: InvalidGuidedPayloadPolicy::StreamBestEffort,
            ..UnifiedParserInit::default()
        };
        for parser in [&mut plain, &mut debug] {
            parser
                .initialize_request(reuse.clone())
                .expect("reused guided request");
        }
        assert_eq!(
            plain.push(r#"{"city":"Paris"}"#).expect("guided JSON"),
            debug.push(r#"{"city":"Paris"}"#).expect("guided JSON"),
            "the wrapper must preserve Gemma's pre-finish guided commit"
        );
        assert_eq!(
            plain.finish().expect("finish").events,
            debug.finish().expect("finish").events
        );
    }

    #[test]
    fn unified_event_matches_the_golden_corpus_schema() {
        let yaml = "- {kind: reasoning, text: \"a\"}\n\
                    - {kind: tool_call, name: f, arguments: {x: \"1\"}}\n\
                    - {kind: text, text: \"b\"}\n";
        let parsed: Vec<UnifiedEvent> = serde_yaml::from_str(yaml).expect("golden schema");
        assert_eq!(
            parsed,
            vec![
                UnifiedEvent::Reasoning { text: "a".into() },
                UnifiedEvent::ToolCall {
                    name: "f".into(),
                    arguments: serde_json::json!({"x": "1"}),
                },
                UnifiedEvent::Text { text: "b".into() },
            ]
        );
    }
}

#[cfg(test)]
mod append_seam_tests {
    use super::*;

    /// The peer's regression: joining two buffers must yield the same events as
    /// accumulating straight through, so the same bytes cannot describe a different
    /// event stream depending on how the caller batched them.
    /// The peer's exact seam regression: a multi-buffer join must produce the same
    /// events as one buffer accumulated straight through, across two appends and both
    /// text and reasoning runs.
    #[test]
    fn append_coalesces_adjacent_same_kind_events_across_the_seam() {
        let mut acc = UnifiedParserOutput::default();
        acc.push_text("hello");

        let mut second = UnifiedParserOutput::default();
        second.push_text(" world");
        second.push_reasoning("think");
        acc.append(&mut second);

        let mut third = UnifiedParserOutput::default();
        third.push_reasoning("ing");
        third.push_text("!");
        acc.append(&mut third);

        assert_eq!(
            acc.events,
            vec![
                UnifiedParserEvent::Text("hello world".to_string()),
                UnifiedParserEvent::Reasoning("thinking".to_string()),
                UnifiedParserEvent::Text("!".to_string()),
            ],
            "same-kind runs must merge across every seam, different kinds must not"
        );
        assert!(
            second.events.is_empty(),
            "append must consume the source events"
        );
        assert!(
            third.events.is_empty(),
            "append must consume the source events"
        );
    }

    /// Different kinds must NOT merge, and calls never merge with anything.
    #[test]
    fn append_keeps_distinct_kinds_separate() {
        let mut a = UnifiedParserOutput::default();
        a.push_text("visible");
        let mut b = UnifiedParserOutput::default();
        b.push_reasoning("thought");
        a.append(&mut b);

        assert_eq!(
            a.events.len(),
            2,
            "text and reasoning must stay distinct: {:?}",
            a.events
        );
    }
}

/// The recovery contract through the PUBLIC surface a caller actually uses:
/// `UnifiedParser::parse_into` with a caller-owned `UnifiedParserOutput`.
///
/// The scanner-level tests in `scan::recovery_tests` prove drain-after-success. They do
/// NOT prove this: they drive a `Vec` sink directly, so reverting `parse_into` to collect
/// into a local vector and copy at the end would leave them green while the caller's
/// committed events were silently dropped by `?`. These tests are that missing control.
#[cfg(test)]
mod parse_into_recovery_tests {
    use super::*;
    use crate::tool_calling::scan::test_support::{FailOnBoom, failing_scanner};

    fn parser() -> GuidedRouted<ScannerUnified<FailOnBoom>> {
        GuidedRouted::new(ScannerUnified::new(failing_scanner()))
    }

    fn call(index: usize) -> UnifiedParserEvent {
        UnifiedParserEvent::ToolCall(ToolCallDelta {
            tool_index: index,
            name: Some("ok".to_string()),
            arguments: "{}".to_string(),
            complete: true,
        })
    }

    /// A failure on the FIRST wrapped invoke: text committed before it survives.
    #[test]
    fn first_wrapped_failure_keeps_committed_text_and_recovers_the_invoke() {
        let mut p = parser();
        let mut out = UnifiedParserOutput::default();
        let r = p.parse_into(
            "prefix<tool_call><function=boom></function></tool_call>suffix",
            &mut out,
        );
        assert!(r.is_err(), "the injected emitter must surface its error");
        assert_eq!(
            out.events,
            vec![UnifiedParserEvent::Text("prefix".to_string())],
            "text committed before the failure belongs to the caller"
        );
        assert_eq!(
            p.reset(),
            "<tool_call><function=boom></function></tool_call>suffix"
        );
    }

    /// A failure on a LATER wrapped invoke: the call that already succeeded survives too.
    /// This is the case that a local-vector implementation loses entirely.
    #[test]
    fn later_wrapped_failure_keeps_the_call_that_already_succeeded() {
        let mut p = parser();
        let mut out = UnifiedParserOutput::default();
        let r = p.parse_into(
            "prefix<tool_call><function=ok></function><function=boom></function></tool_call>suffix",
            &mut out,
        );
        assert!(r.is_err(), "the injected emitter must surface its error");
        assert_eq!(
            out.events,
            vec![UnifiedParserEvent::Text("prefix".to_string()), call(0)],
            "an event already committed cannot be retracted by a later error"
        );
        assert_eq!(p.reset(), "<function=boom></function></tool_call>suffix");
    }

    #[test]
    fn first_bare_failure_keeps_committed_text_and_recovers_the_invoke() {
        let mut p = parser();
        let mut out = UnifiedParserOutput::default();
        let r = p.parse_into("prefix<function=boom></function>suffix", &mut out);
        assert!(r.is_err(), "the injected emitter must surface its error");
        assert_eq!(
            out.events,
            vec![UnifiedParserEvent::Text("prefix".to_string())],
            "text committed before the failure belongs to the caller"
        );
        assert_eq!(p.reset(), "<function=boom></function>suffix");
    }

    #[test]
    fn later_bare_failure_keeps_the_call_that_already_succeeded() {
        let mut p = parser();
        let mut out = UnifiedParserOutput::default();
        let r = p.parse_into(
            "prefix<function=ok></function><function=boom></function>suffix",
            &mut out,
        );
        assert!(r.is_err(), "the injected emitter must surface its error");
        assert_eq!(
            out.events,
            vec![UnifiedParserEvent::Text("prefix".to_string()), call(0)],
            "an event already committed cannot be retracted by a later error"
        );
        assert_eq!(p.reset(), "<function=boom></function>suffix");
    }
}

/// Every way of BUILDING this type must agree, not just the push helpers.
///
/// `append` was fixed to coalesce and `FromIterator` was not, so `collect()` still
/// produced a different event stream than pushing the same bytes. These pin every
/// constructor to the one merge rule so the next one cannot drift alone.
#[cfg(test)]
mod construction_parity_tests {
    use super::*;

    fn adjacent() -> Vec<UnifiedParserEvent> {
        vec![
            UnifiedParserEvent::Text("hel".to_string()),
            UnifiedParserEvent::Text("lo".to_string()),
            UnifiedParserEvent::Reasoning("thin".to_string()),
            UnifiedParserEvent::Reasoning("king".to_string()),
        ]
    }

    fn pushed() -> UnifiedParserOutput {
        let mut out = UnifiedParserOutput::default();
        for e in adjacent() {
            match e {
                UnifiedParserEvent::Text(t) => out.push_text(t),
                UnifiedParserEvent::Reasoning(t) => out.push_reasoning(t),
                UnifiedParserEvent::ToolCall(c) => out.push_call(c),
                boundary => out.events.push(boundary),
            }
        }
        out
    }

    #[test]
    fn collect_agrees_with_pushing_the_same_events() {
        let collected: UnifiedParserOutput = adjacent().into_iter().collect();
        assert_eq!(
            collected,
            pushed(),
            "`collect()` must apply the same merge rule as the push helpers"
        );
        assert_eq!(
            collected.events,
            vec![
                UnifiedParserEvent::Text("hello".to_string()),
                UnifiedParserEvent::Reasoning("thinking".to_string()),
            ],
            "adjacent same-kind events must merge when collected"
        );
    }

    #[test]
    fn append_agrees_with_pushing_the_same_events() {
        let mut joined = UnifiedParserOutput::default();
        let mut src: UnifiedParserOutput = adjacent().into_iter().collect();
        joined.append(&mut src);
        assert_eq!(
            joined,
            pushed(),
            "`append` must apply the same merge rule as the push helpers"
        );
    }
}

#[cfg(test)]
mod debug_marker_tests {
    use crate::tool_calling::debug::{DEBUG_ENV, is_truthy};

    /// The values `DYNAMO_PARSERS_DEBUG` must accept.
    ///
    /// Born from a real miss: the flag was set, the unified parser demonstrably
    /// ran, and no marker appeared — so an operator (and the author) concluded
    /// the parser was never reached. It cost hours.
    ///
    /// This asserts the PURE predicate, not `debug_enabled()`. That wrapper
    /// caches in a `OnceLock`, so a test that sets the env and calls it only
    /// passes when it happens to run before anything else touches the lock —
    /// which is exactly how the first version of this test passed locally and
    /// failed in CI. A global latch is not testable in-process; the parsing
    /// rule it depends on is.
    #[test]
    fn debug_env_accepts_the_documented_truthy_values() {
        assert_eq!(DEBUG_ENV, "DYNAMO_PARSERS_DEBUG");
        for v in ["1", "true", "TRUE", "on", "yes", "Yes"] {
            assert!(is_truthy(v), "{v:?} should enable debug output");
        }
        for v in ["0", "false", "off", "no", "", "maybe"] {
            assert!(!is_truthy(v), "{v:?} must NOT enable debug output");
        }
    }
}

/// Initialization must REJECT what it cannot represent, and a rejection must leave
/// the parser untouched.
///
/// These live here, not in an integration test, because they need a scanner built
/// WITHOUT `.with_reasoning(..)` — a shape no registered family has today, so it is
/// unreachable through the public registry. An earlier version of this test used
/// the built-in `qwen3`, which always installs a reasoning spec: it asserted that
/// `Reasoning` SUCCEEDS and so could never have caught the defect it was named for.
#[cfg(test)]
mod initialize_preflight_tests {
    use super::*;

    fn init(
        starting_state: UnifiedParserStartingState,
        tool_output_mode: UnifiedToolOutputMode,
    ) -> UnifiedParserInit {
        UnifiedParserInit {
            starting_state,
            tool_output_mode,
            invalid_guided_payload: InvalidGuidedPayloadPolicy::RecoverAsText,
            ..UnifiedParserInit::default()
        }
    }

    /// The REAL qwen3 scanner, built WITHOUT `.with_reasoning(..)`.
    ///
    /// Same plumbing every family uses; the single difference is the missing
    /// reasoning channel, which is precisely the condition under test.
    fn reasoningless()
    -> GuidedRouted<ScannerUnified<impl crate::tool_calling::scan::InvokeEmitter + Send + 'static>>
    {
        GuidedRouted::new(ScannerUnified::new(
            crate::tool_calling::qwen3_coder::qwen3_scanner(&[]),
        ))
    }

    #[test]
    fn explicit_reasoning_is_rejected_when_the_family_has_no_reasoning_channel() {
        let mut p = reasoningless();
        let err = p
            .initialize_request(init(
                UnifiedParserStartingState::Reasoning,
                UnifiedToolOutputMode::Native,
            ))
            .expect_err("Reasoning must be rejected: there is no channel to continue");
        assert!(err.to_string().contains("no reasoning channel"), "{err}");
    }

    #[test]
    fn neutral_and_response_starts_remain_accepted_without_a_reasoning_channel() {
        for state in [
            UnifiedParserStartingState::None,
            UnifiedParserStartingState::Response,
        ] {
            let mut p = reasoningless();
            assert!(
                p.initialize_request(init(state, UnifiedToolOutputMode::Native))
                    .is_ok(),
                "{state:?} must stay accepted; only an EXPLICIT Reasoning demand fails"
            );
        }
    }

    /// A rejected initialization must not have mutated anything. Otherwise a caller
    /// that catches the error and retries in a supported mode builds on half-applied
    /// state.
    #[test]
    fn a_rejected_initialization_leaves_the_parser_reusable() {
        let mut p = reasoningless();

        assert!(
            p.initialize_request(init(
                UnifiedParserStartingState::Reasoning,
                UnifiedToolOutputMode::Native
            ))
            .is_err()
        );
        assert_eq!(
            p.starting_state,
            UnifiedParserStartingState::None,
            "starting_state must be untouched by a rejected initialize"
        );

        // Guided is unsupported here too, and used to mutate before discovering that.
        assert!(
            p.initialize_request(init(
                UnifiedParserStartingState::None,
                UnifiedToolOutputMode::GuidedJson { named_tool: None }
            ))
            .is_err()
        );
        assert!(
            p.guided.is_none(),
            "a rejected guided initialize must not install guided state"
        );

        // ...and the parser still works through a supported mode afterwards.
        p.initialize_request(init(
            UnifiedParserStartingState::None,
            UnifiedToolOutputMode::Native,
        ))
        .expect("a supported mode must still initialize after two rejections");
        let out = p.push("plain text").unwrap();
        assert_eq!(out, vec![UnifiedParserEvent::Text("plain text".into())]);
    }

    /// Parse `input` whole, at every two-chunk split and one character per chunk.
    fn constrained_json_parses(
        family: &str,
        tools: &[Tool],
        state: UnifiedParserStartingState,
        framing: ResponseFraming,
        input: &str,
    ) -> Vec<UnifiedEvent> {
        let parser = || {
            let mut parser = create_unified_parser_for_family(family, tools).unwrap();
            parser.set_response_framing(framing).unwrap();
            parser
                .initialize_request(init(state, UnifiedToolOutputMode::Native))
                .unwrap();
            parser
        };
        let whole = parser().parse_complete(input).unwrap();
        for split in input.char_indices().map(|(at, _)| at) {
            let mut p = parser();
            let mut output = p.push(&input[..split]).unwrap();
            output.extend(p.push(&input[split..]).unwrap());
            output.extend(p.finish().unwrap().events);
            assert_eq!(assemble(&output), whole, "{family} split={split} {input:?}");
        }
        let mut p = parser();
        let mut output = Vec::new();
        for character in input.chars() {
            output.extend(p.push(character.encode_utf8(&mut [0; 4])).unwrap());
        }
        output.extend(p.finish().unwrap().events);
        assert_eq!(
            assemble(&output),
            whole,
            "{family} one character per chunk {input:?}"
        );
        whole
    }

    /// A family, the starting state it needs, the text that closes a thought and
    /// opens the answer, three of the family's own markers, and the text that ends
    /// the answer.
    type ConstrainedJsonFamily = (
        &'static str,
        UnifiedParserStartingState,
        &'static str,
        [&'static str; 3],
        &'static str,
    );

    /// One row for every registered family.
    fn constrained_json_families() -> Vec<ConstrainedJsonFamily> {
        use UnifiedParserStartingState::{None, Reasoning};
        vec![
            (
                "minimax_m3",
                Reasoning,
                "Plan.</mm:think>",
                ["</mm:think>", "<mm:think>", "]<]minimax[>[<tool_call>"],
                "",
            ),
            (
                "qwen3",
                Reasoning,
                "Plan.</think>\n\n",
                ["</think>", "<think>", "<tool_call>"],
                "",
            ),
            (
                "nemotron_v3",
                Reasoning,
                "Plan.</think>\n\n",
                ["</think>", "<think>", "<tool_call>"],
                "",
            ),
            (
                "nemotron_v4",
                Reasoning,
                "Plan.</think>\n\n",
                [
                    "</think>",
                    "<think>",
                    "<tool_call><function=get_weather></function></tool_call>",
                ],
                "",
            ),
            (
                "hermes",
                None,
                "<think>Plan.</think>",
                ["</think>", "<think>", "<tool_call>"],
                "",
            ),
            (
                "deepseek_v4",
                Reasoning,
                "Plan.</think>",
                ["</think>", "<think>", "<｜DSML｜tool_calls>"],
                "",
            ),
            (
                "deepseek_v41",
                Reasoning,
                "Plan.</think>",
                ["</think>", "<think>", "<｜DSML｜ calls>"],
                "",
            ),
            (
                "glm47",
                Reasoning,
                "Plan.</think>",
                ["</think>", "<think>", "<tool_call>"],
                "",
            ),
            (
                "kimi_k2",
                Reasoning,
                "Plan.</think>",
                ["</think>", "<think>", "<|tool_calls_section_begin|>"],
                "",
            ),
            (
                "kimi_k3",
                Reasoning,
                "Plan.<|close|>think<|sep|>",
                [
                    "<|close|>think<|sep|>",
                    "<|open|>think<|sep|>",
                    "<|open|>call",
                ],
                "",
            ),
            (
                "gemma4",
                None,
                "<|channel>thought\nPlan.<channel|>",
                ["<channel|>", "<|channel>thought\\n", "<|tool_call>"],
                "",
            ),
            (
                "mistral_4",
                None,
                "[THINK]Plan.[/THINK]",
                ["[/THINK]", "[THINK]", "[TOOL_CALLS]"],
                "",
            ),
            #[cfg(feature = "harmony")]
            (
                "gpt_oss",
                None,
                "<|channel|>analysis<|message|>Plan.<|end|><|start|>assistant<|channel|>final<|message|>",
                ["<|end|>", "<|channel|>", "<|call|>"],
                "<|return|>",
            ),
            (
                "beam",
                None,
                "<|channel|>analysis<|message|>Plan.<|end|><|start|>assistant<|channel|>final<|message|>",
                ["<|end|>", "<|channel|>", "<|call|>"],
                "",
            ),
            (
                "muse_spark",
                Reasoning,
                "Plan.<|eom|><|start|>assistant to=user<|message|>",
                ["<|eom|>", "<|start|>", "<|message|>"],
                "",
            ),
            (
                "muse_glimmer",
                None,
                "<|start|>assistant to=self<|message|>Plan.<|eom|><|start|>assistant<|message|>",
                ["<|eom|>", "<|start|>", "<|message|>"],
                "",
            ),
            (
                "solar_open2",
                Reasoning,
                "Plan.<|think:end|>",
                ["<|think:end|>", "<|think:start|>", "<|tool_call:start|>"],
                "",
            ),
        ]
    }

    #[test]
    fn constrained_json_answer_keeps_family_markers_after_a_thought() {
        let rows = constrained_json_families();
        for family in builtin_unified_families() {
            let canonical = canonical_unified_family(family).unwrap();
            assert!(
                rows.iter().any(|row| row.0 == canonical),
                "{family} needs a row"
            );
        }
        for (family, state, before, markers, after) in rows {
            let blank = &before[before.trim_end().len()..];
            for marker in markers {
                // A string answer is a document as well.
                let string = format!(r#""{marker}""#);
                let object = format!(r#"{{"note":"{marker}","more":["{marker}"]}}"#);
                for answer in [object, string] {
                    assert_eq!(
                        constrained_json_parses(
                            family,
                            &[],
                            state,
                            ResponseFraming::ConstrainedJson,
                            &format!("{before}{answer}{after}"),
                        ),
                        [
                            UnifiedEvent::Reasoning {
                                text: "Plan.".into()
                            },
                            UnifiedEvent::Text {
                                text: format!("{blank}{answer}")
                            },
                        ],
                        "{family} {marker:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn beam_constrained_string_keeps_mixed_markers_until_the_real_terminator() {
        let answer = r#""猫<|end|>\"<|call|>\\<|start|>\u263a<|return|>🙂<|end|>""#;
        let input = format!("<|channel|>final<|message|>{answer}<|return|>");
        assert_eq!(
            constrained_json_parses(
                "beam",
                &[],
                UnifiedParserStartingState::None,
                ResponseFraming::ConstrainedJson,
                &input,
            ),
            [UnifiedEvent::Text {
                text: answer.into()
            }]
        );
    }

    #[test]
    fn constrained_json_answer_starts_at_the_parsers_own_reasoning_boundary() {
        use ResponseFraming::{ConstrainedJson, Lenient};
        use UnifiedParserStartingState::{None, Reasoning, Response};
        let reasoning = |text: &str| UnifiedEvent::Reasoning { text: text.into() };
        let text = |text: &str| UnifiedEvent::Text { text: text.into() };
        let parse = |family, state, input: &str| {
            constrained_json_parses(family, &[], state, ConstrainedJson, input)
        };
        for (family, open, close) in [
            ("minimax_m3", "<mm:think>", "</mm:think>"),
            ("qwen3", "<think>", "</think>"),
        ] {
            let answer = format!(r#"{{"note":"{close}"}}"#);
            // With no thought at all, in the neutral and the prefilled-answer state.
            for state in [None, Response] {
                assert_eq!(parse(family, state, &answer), [text(&answer)], "{family}");
            }
            // After a thought the model opened itself.
            assert_eq!(
                parse(family, None, &format!("{open}Plan.{close}{answer}")),
                [reasoning("Plan."), text(&answer)],
                "{family}"
            );
            // A thought the prompt opened ends at its closer and nowhere else: one that
            // looks like a document, or quotes one, stays reasoning.
            for thought in [
                r#"{"city":"Paris"}"#,
                r#"{"plan":"x"#,
                r#"["step one","step two"] so far"#,
            ] {
                assert_eq!(
                    parse(family, Reasoning, thought),
                    [reasoning(thought)],
                    "{family} {thought:?}"
                );
            }
            // With quote-aware parsing an unbalanced quote in a thought holds its closer.
            if !crate::quote_aware_parsing() {
                let thought = r#"Draft {"note":"x"} with a " quote."#;
                assert_eq!(
                    parse(family, Reasoning, &format!("{thought}{close}{answer}")),
                    [reasoning(thought), text(&answer)],
                    "{family}"
                );
            }
            // Escapes, nesting, scalars and blanks inside the document; a
            // length-limited document.
            for document in [
                format!(r#"{{"a":["x\"{close}",{{"b":"\\"}}],"c":"{close}{open}"}}"#),
                format!(r#"[{{"note":"{close}"}},"{open}"]"#),
                format!(r#"{{"n":-1.5e+3,"ok":true,"x":null,"a":{{}},"note":"{close}"}}"#),
                format!("{{\n  \"n\": 1,\n  \"note\": \"{close}\"\n}}"),
                format!(r#"[1,"{close}"]"#),
                format!(r#"{{"note":"{close} and then"#),
                format!(r#"{{"note":"cut inside the marker {}"#, &close[..3]),
                // A string is a document too, closed or cut short.
                format!(r#""{close}""#),
                format!(r#""a \" then {close}"#),
            ] {
                assert_eq!(
                    parse(family, Reasoning, &format!("Plan.{close} {document}")),
                    [reasoning("Plan."), text(&format!(" {document}"))],
                    "{family}"
                );
            }
            // After the document closes the stream is parsed as before.
            assert_eq!(
                parse(
                    family,
                    Reasoning,
                    &format!("Plan.{close}{answer}{close} tail \"{close}\"")
                ),
                [
                    reasoning("Plan."),
                    text(&if crate::quote_aware_parsing() {
                        format!(r#"{answer} tail "{close}""#)
                    } else {
                        format!(r#"{answer} tail """#)
                    })
                ],
                "{family}"
            );
            // Anything that is not a leading document is parsed exactly as it is
            // without the framing.
            for input in [
                format!("Plan.{close}The literal \"{close}\" marker."),
                format!("Plan.{close}Answer: {answer}"),
                format!("Plan.{close}{{not json \"{close}\"}}"),
                format!("Plan.{close}{{ not json \"{close}\" }}"),
                format!("Plan.{close}{{\"a\":{close}\"x\"}}"),
                format!("Plan.{close}[THINK] \"{close}\""),
                format!("Plan.{close}{{"),
                format!("Plan.{close}\"Paris\" is the answer.{close} \"{close}\""),
            ] {
                assert_eq!(
                    parse(family, Reasoning, &input),
                    constrained_json_parses(family, &[], Reasoning, Lenient, &input),
                    "{family} {input:?}"
                );
            }
        }
    }

    #[test]
    fn constrained_json_answer_leaves_tool_calls_around_it_intact() {
        let tools = [Tool {
            name: "get_weather".into(),
            description: Option::None,
            parameters: serde_json::json!({
                "type": "object",
                "properties": {"city": {"type": "string"}}
            }),
            strict: Option::None,
        }];
        let call = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
        let answer = r#"{"note":"<tool_call>"}"#;
        let weather = UnifiedEvent::ToolCall {
            name: "get_weather".into(),
            arguments: serde_json::json!({"city": "Paris"}),
        };
        let reasoning = UnifiedEvent::Reasoning {
            text: "Plan.".into(),
        };
        let parse = |input: &str| {
            constrained_json_parses(
                "qwen3",
                &tools,
                UnifiedParserStartingState::Reasoning,
                ResponseFraming::ConstrainedJson,
                input,
            )
        };
        // A call after the document, and a call instead of a document.
        assert_eq!(
            parse(&format!("Plan.</think>{answer}{call}")),
            [
                reasoning.clone(),
                UnifiedEvent::Text {
                    text: answer.into()
                },
                weather.clone(),
            ]
        );
        assert_eq!(
            parse(&format!("Plan.</think>{call}")),
            [reasoning.clone(), weather.clone()]
        );
        // A call the model made while thinking, then the document.
        assert_eq!(
            parse(&format!("Plan.{call}</think>{answer}")),
            [
                reasoning.clone(),
                weather.clone(),
                UnifiedEvent::Text {
                    text: answer.into()
                },
            ]
        );
        // The document ends at the first byte that is not JSON, so a call there is
        // still a call, also when its marker starts with a JSON bracket.
        let cut = UnifiedEvent::Text {
            text: r#"{"a":1,"#.into(),
        };
        assert_eq!(
            parse(&format!(r#"Plan.</think>{{"a":1,{call}"#)),
            [reasoning.clone(), cut.clone(), weather.clone()]
        );
        let mistral = |framing, input: &str| {
            constrained_json_parses(
                "mistral_4",
                &tools,
                UnifiedParserStartingState::None,
                framing,
                input,
            )
        };
        // Where JSON accepts a nested `[` (an array element, an object value) the
        // marker's own `[` is not part of the document either.
        for document in [r#"{"a":1,"#, "[1,", r#"{"a":"#, "[[1],", "[ ", r#"{"a":{"#] {
            assert_eq!(
                mistral(
                    ResponseFraming::ConstrainedJson,
                    &format!(
                        r#"[THINK]Plan.[/THINK]{document}[TOOL_CALLS]get_weather[ARGS]{{"city":"Paris"}}"#
                    ),
                ),
                [
                    reasoning.clone(),
                    UnifiedEvent::Text {
                        text: document.into()
                    },
                    weather.clone(),
                ],
                "{document:?}"
            );
            let thought = format!("[THINK]Plan.[/THINK]{document}[THINK]More.[/THINK]done");
            assert_eq!(
                mistral(ResponseFraming::ConstrainedJson, &thought),
                mistral(ResponseFraming::Lenient, &thought),
                "{document:?}"
            );
        }
    }

    #[test]
    fn constrained_json_answer_is_read_in_each_visible_message() {
        // Progress text in an earlier message does not leave the answer unread.
        let answer = r#"{"note":"<|eom|>"}"#;
        assert_eq!(
            constrained_json_parses(
                "muse_spark",
                &[],
                UnifiedParserStartingState::Reasoning,
                ResponseFraming::ConstrainedJson,
                &format!(
                    "Plan.<|eom|><|start|>assistant to=commentary<|message|>Checking.<|eom|>\
                     <|start|>assistant to=user<|message|>{answer}"
                ),
            ),
            [
                UnifiedEvent::Reasoning {
                    text: "Plan.".into()
                },
                UnifiedEvent::Text {
                    text: format!("Checking.{answer}")
                },
            ]
        );
        // A channel body that is one string, closed or cut short, in every message
        // and in a prefilled answer.
        use ResponseFraming::{ConstrainedJson, Lenient};
        use UnifiedParserStartingState::{None, Response};
        let text = |text: &str| [UnifiedEvent::Text { text: text.into() }];
        let beam = |state, framing, input: &str| {
            constrained_json_parses("beam", &[], state, framing, input)
        };
        const FINAL: &str = "<|channel|>final<|message|>";
        assert_eq!(
            beam(
                None,
                ConstrainedJson,
                &format!(
                    r#"{FINAL}"<|end|>"<|end|><|start|>assistant{FINAL} "a \" \u00e9 <|call|>"<|return|>"#
                )
            ),
            text(r#""<|end|>" "a \" \u00e9 <|call|>""#)
        );
        assert_eq!(
            beam(
                None,
                ConstrainedJson,
                &format!(r#"{FINAL}"a \" then <|end|>"#)
            ),
            text(r#""a \" then <|end|>"#)
        );
        assert_eq!(
            beam(Response, ConstrainedJson, r#""<|return|>"<|return|>"#),
            text(r#""<|return|>""#)
        );
        // The string ends at its closing quote, so a later quote holds nothing. It
        // also ends at a byte a string cannot hold, and a thought is not a document.
        for input in [
            format!(r#"{FINAL}"Paris" is the capital of "France<|return|>"#),
            format!(r#"{FINAL}"Paris"<|return|> and "more<|return|>"#),
            format!("{FINAL}\"Line one\nLine two<|return|>"),
            format!(r#"{FINAL}"C:\q<|return|>"#),
            format!(r#"{FINAL}"\u12G<|return|>"#),
            format!(
                r#"<|channel|>analysis<|message|>"quoted<|end|><|start|>assistant{FINAL}ok<|return|>"#
            ),
        ] {
            assert_eq!(
                beam(None, ConstrainedJson, &input),
                beam(None, Lenient, &input),
                "{input:?}"
            );
        }
        // A call after the string is still a call.
        let tools = [Tool {
            name: "get_weather".into(),
            description: Option::None,
            parameters: serde_json::json!({
                "type": "object",
                "properties": {"city": {"type": "string"}}
            }),
            strict: Option::None,
        }];
        assert_eq!(
            constrained_json_parses(
                "beam",
                &tools,
                None,
                ConstrainedJson,
                &format!(
                    "{FINAL}\"<|call|>\"<|end|><|start|>assistant to=get_weather<|channel|>analysis \
                     <|constrain|>xml<|message|><rfl:parameter name=\"city\">\nParis\n</rfl:parameter><|call|>"
                ),
            ),
            [
                UnifiedEvent::Text {
                    text: r#""<|call|>""#.into()
                },
                UnifiedEvent::ToolCall {
                    name: "get_weather".into(),
                    arguments: serde_json::json!({"city": "Paris"}),
                },
            ]
        );
        // A stream that ended inside a string does not leak into the next one.
        let mut parser = create_unified_parser_for_family("beam", &[]).unwrap();
        parser.set_response_framing(ConstrainedJson).unwrap();
        let start = init(Response, UnifiedToolOutputMode::Native);
        parser.initialize_request(start.clone()).unwrap();
        parser.push(r#""open"#).unwrap();
        for answer in [r#""<|end|>""#, r#"{"note":"<|end|>"}"#] {
            parser.reset();
            parser.initialize_request(start.clone()).unwrap();
            assert_eq!(
                parser.parse_complete(&format!("{answer}<|end|>")).unwrap(),
                text(answer)
            );
        }
    }

    /// One family for each scanner that reads the document.
    fn constrained_json_scanner_families() -> impl Iterator<Item = ConstrainedJsonFamily> {
        constrained_json_families()
            .into_iter()
            .filter(|row| ["qwen3", "nemotron_v4", "kimi_k3", "muse_spark"].contains(&row.0))
    }

    #[test]
    fn constrained_json_answer_streams_as_it_arrives() {
        for (family, state, before, _, _) in constrained_json_scanner_families() {
            let mut parser = create_unified_parser_for_family(family, &[]).unwrap();
            parser
                .set_response_framing(ResponseFraming::ConstrainedJson)
                .unwrap();
            parser
                .initialize_request(init(state, UnifiedToolOutputMode::Native))
                .unwrap();
            parser.push(before).unwrap();
            // An opener, a long run of blanks and a key cut short: nothing waits
            // for the end of the stream.
            let document = format!("{{{}\"no", " ".repeat(64));
            let mut text = String::new();
            for character in document.chars() {
                for event in parser.push(character.encode_utf8(&mut [0; 4])).unwrap() {
                    if let UnifiedParserEvent::Text(piece) = event {
                        text.push_str(&piece);
                    }
                }
            }
            assert_eq!(text.trim_start(), document, "{family}");
        }
    }

    #[test]
    fn response_framing_leaves_guided_tool_output_to_its_reader() {
        let tools = [Tool {
            name: "get_weather".into(),
            description: Option::None,
            parameters: serde_json::json!({
                "type": "object",
                "properties": {"city": {"type": "string"}}
            }),
            strict: Option::None,
        }];
        let call = r#"{"name":"get_weather","arguments":{"city":"</think>"}}"#;
        for (family, state, before, _, _) in constrained_json_scanner_families() {
            let parse = |framing| {
                let mut parser = create_unified_parser_for_family(family, &tools).unwrap();
                parser.set_response_framing(framing).unwrap();
                parser
                    .initialize_request(init(
                        state,
                        UnifiedToolOutputMode::GuidedJson {
                            named_tool: Option::None,
                        },
                    ))
                    .unwrap();
                let mut output = Vec::new();
                for character in format!("{before}{call}").chars() {
                    output.extend(parser.push(character.encode_utf8(&mut [0; 4])).unwrap());
                }
                output.extend(parser.finish().unwrap().events);
                assemble(&output)
            };
            let guided = parse(ResponseFraming::Lenient);
            // This bare payload is the guided form of the first two families only;
            // the framing must change nothing for any of them.
            assert!(
                family == "muse_spark"
                    || guided.contains(&UnifiedEvent::ToolCall {
                        name: "get_weather".into(),
                        arguments: serde_json::json!({"city": "</think>"}),
                    }),
                "{family} {guided:?}"
            );
            assert_eq!(parse(ResponseFraming::ConstrainedJson), guided, "{family}");
        }
    }

    #[test]
    fn response_framing_is_request_scoped_and_survives_reset() {
        for (family, state, before, markers, _) in constrained_json_scanner_families() {
            let document = format!(r#"{{"note":"{}"}}"#, markers[0]);
            let answer = format!("{before}{document}");
            let want = [
                UnifiedEvent::Reasoning {
                    text: "Plan.".into(),
                },
                UnifiedEvent::Text {
                    text: format!("{}{document}", &before[before.trim_end().len()..]),
                },
            ];
            let start = init(state, UnifiedToolOutputMode::Native);
            let mut parser = create_unified_parser_for_family(family, &[]).unwrap();
            parser
                .set_response_framing(ResponseFraming::ConstrainedJson)
                .unwrap();
            parser.initialize_request(start.clone()).unwrap();
            assert_eq!(parser.parse_complete(&answer).unwrap(), want, "{family}");
            // A stream that ended inside a string does not leak into the next one.
            parser.reset();
            parser.initialize_request(start.clone()).unwrap();
            parser.push(&format!(r#"{before}{{"note":"open"#)).unwrap();
            parser.reset();
            parser.initialize_request(start.clone()).unwrap();
            assert_eq!(parser.parse_complete(&answer).unwrap(), want, "{family}");
            // The framing is fixed once parsing has started.
            parser.reset();
            parser.initialize_request(start).unwrap();
            parser.push("Plan.").unwrap();
            assert!(
                parser
                    .set_response_framing(ResponseFraming::Lenient)
                    .is_err(),
                "{family}"
            );
        }
    }
}
