// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;

use serde::Serialize;

use super::{UnifiedParserStartingState, prefill::ParserPromptState};

/// Resolved thinking behavior for a request.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Thinking {
    On,
    Off,
    #[default]
    ModelDecides,
}

/// How a renderer argument represents thinking state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum KeyRead {
    /// A boolean argument, where true means thinking is on.
    Bool,
    /// String values recognized for each state. The first value is emitted.
    Values {
        on: &'static [&'static str],
        off: &'static [&'static str],
        model_decides: &'static [&'static str],
    },
    /// Any string enables thinking except the listed disabled values.
    OnUnless { off: &'static [&'static str] },
}

/// A renderer argument that can control thinking.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct SwitchKey {
    pub name: &'static str,
    pub read: KeyRead,
}

pub const BOOL_SWITCH_KEYS: &[SwitchKey] = &[
    SwitchKey::new("thinking", KeyRead::Bool),
    SwitchKey::new("enable_thinking", KeyRead::Bool),
];

pub const DEEPSEEK_SWITCH_KEYS: &[SwitchKey] = &[
    SwitchKey::new("thinking", KeyRead::Bool),
    SwitchKey::new("enable_thinking", KeyRead::Bool),
    SwitchKey::new(
        "thinking_mode",
        KeyRead::Values {
            on: &["thinking"],
            off: &["chat"],
            model_decides: &[],
        },
    ),
];

pub const MINIMAX_SWITCH_KEYS: &[SwitchKey] = &[
    SwitchKey::new("thinking", KeyRead::Bool),
    SwitchKey::new("enable_thinking", KeyRead::Bool),
    SwitchKey::new(
        "thinking_mode",
        KeyRead::Values {
            on: &["enabled"],
            off: &["disabled"],
            model_decides: &["adaptive"],
        },
    ),
];

pub const EFFORT_SWITCH_KEYS: &[SwitchKey] = &[SwitchKey::new(
    "reasoning_effort",
    // `none` first: it is the spelling written back, the one Tekken accepts.
    KeyRead::OnUnless {
        off: &["none", "off"],
    },
)];

pub(super) const SOLAR_SWITCH_KEYS: &[SwitchKey] = &[SwitchKey::new(
    "reasoning_effort",
    KeyRead::OnUnless { off: &["low"] },
)];

impl SwitchKey {
    pub const fn new(name: &'static str, read: KeyRead) -> Self {
        Self { name, read }
    }
}

/// Starting state when the rendered prompt contains no reasoning state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum SilentStart {
    #[default]
    Watch,
    InReasoning,
}

/// State to use when reasoning was explicitly disabled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum DisabledStart {
    #[default]
    Infer,
    Response,
}

/// Whether to recognize a reasoning channel the model emits when generation is off.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ReasoningWhenOff {
    #[default]
    Disabled,
    AlwaysParse,
    WithMatchingTool,
}

/// Scope of a grammar-constrained generation request.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum GrammarScope {
    #[default]
    None,
    /// The grammar applies to the answer, after any reasoning closer.
    Answer,
    /// The grammar applies to the answer from the first generated token.
    AnswerNow,
    /// The grammar applies to the complete assistant turn.
    WholeTurn,
}

/// Data-only thinking behavior shared by request preparation and parser startup.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct ThinkingDecl {
    /// Renderer keys in precedence order. Empty means no request switch.
    pub keys: &'static [SwitchKey],
    /// Default used by `prepare` for the canonical selector when no request choice or key is supplied.
    /// Hosts retain alias-specific defaults, such as `kimi_k25`.
    /// Dynamo keeps its own request rules until it adopts `prepare`.
    pub default: Thinking,
    /// Write the canonical selector's default switch values when no choice was supplied.
    /// Hosts retain alias-specific writes, such as `kimi_k25`.
    /// Dynamo keeps its own request rules until it adopts `prepare`.
    pub materialize_default: bool,
    /// Ask an adopting host to forward an open-reasoning hint when the prompt opens it.
    /// Dynamo keeps its own request rules until it adopts `prepare`.
    pub forward_open_reasoning: bool,
    /// Starting state when no prompt evidence is available and thinking is on.
    pub silent: SilentStart,
    /// Starting state when reasoning is explicitly disabled.
    pub disabled_start: DisabledStart,
    /// Whether to keep parsing emitted reasoning when thinking generation is off.
    pub reasoning_when_off: ReasoningWhenOff,
    /// Disable thinking when the host reports a named tool for this parser.
    /// Dynamo keeps its own request rules until it adopts `prepare`.
    pub disable_for_named_tool: bool,
    /// Disable the default for constrained generation unless the client chose a mode.
    /// Dynamo keeps its own request rules until it adopts `prepare`.
    pub disable_for_constrained_generation: bool,
    /// Accepted effort levels for hosts that validate effort through `prepare`.
    /// Dynamo keeps its own request rules until it adopts `prepare`.
    pub effort_levels: Option<&'static [&'static str]>,
}

/// Normalized request inputs used by [`ThinkingDecl::prepare`].
/// Dynamo keeps its own request inputs until it adopts `prepare`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ThinkingRequest {
    /// An explicit client choice after protocol aliases have been normalized.
    pub client: Option<Thinking>,
    pub constrained_generation: bool,
    pub named_tool_selected: bool,
}

/// A value in a declared thinking argument could not be interpreted.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ThinkingError {
    ExpectedBoolean {
        key: &'static str,
    },
    UnsupportedValue {
        key: &'static str,
        value: String,
    },
    UnsupportedEffort {
        key: &'static str,
        value: String,
        supported: Vec<&'static str>,
    },
}

impl std::fmt::Display for ThinkingError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ExpectedBoolean { key } => {
                write!(formatter, "chat_template_args.{key} must be a boolean")
            }
            Self::UnsupportedValue { key, value } => {
                write!(formatter, "unsupported chat_template_args.{key}={value:?}")
            }
            Self::UnsupportedEffort {
                key,
                value,
                supported,
            } => write!(
                formatter,
                "unsupported chat_template_args.{key}={value:?}; supported values are {supported:?}"
            ),
        }
    }
}

impl std::error::Error for ThinkingError {}

impl ThinkingDecl {
    pub const fn new(keys: &'static [SwitchKey], default: Thinking) -> Self {
        Self {
            keys,
            default,
            materialize_default: false,
            forward_open_reasoning: false,
            silent: SilentStart::Watch,
            disabled_start: DisabledStart::Infer,
            reasoning_when_off: ReasoningWhenOff::Disabled,
            disable_for_named_tool: false,
            disable_for_constrained_generation: false,
            effort_levels: None,
        }
    }

    /// Stage one, before rendering. Normalize client controls and declared template arguments.
    /// Dynamo keeps its own request rules until it adopts `prepare`.
    pub fn prepare(
        &self,
        request: &ThinkingRequest,
        args: &mut HashMap<String, serde_json::Value>,
    ) -> Result<Thinking, ThinkingError> {
        let mut from_args = None;
        for key in self.keys {
            let Some(value) = args.get(key.name) else {
                continue;
            };
            from_args = Some(read_key(*key, value, self.effort_levels)?);
            break;
        }

        let selected_from_request = request.client.is_some();
        let selected_from_args = from_args.is_some();
        let mut thinking = request.client.or(from_args).unwrap_or(self.default);
        let constrained_default = !selected_from_request
            && !selected_from_args
            && request.constrained_generation
            && self.disable_for_constrained_generation;
        let named_tool_override = request.named_tool_selected && self.disable_for_named_tool;
        if constrained_default || named_tool_override {
            thinking = Thinking::Off;
        }

        let changed = selected_from_request
            || selected_from_args
            || constrained_default
            || named_tool_override
            || self.materialize_default;
        if changed {
            for key in self.keys {
                write_key(*key, thinking, args);
            }
        }
        Ok(thinking)
    }

    /// Whether the parser should treat the request as having reasoning disabled.
    pub fn disables_reasoning(&self, thinking: Thinking, matching_tool: bool) -> bool {
        thinking == Thinking::Off
            && match self.reasoning_when_off {
                ReasoningWhenOff::Disabled => true,
                ReasoningWhenOff::AlwaysParse => false,
                ReasoningWhenOff::WithMatchingTool => !matching_tool,
            }
    }

    /// Stage two, after rendering. Combine prompt evidence with the applied thinking state.
    /// Dynamo passes no renderer-applied state while it keeps its own request rules.
    pub fn start(
        &self,
        prompt: &ParserPromptState,
        thinking: Thinking,
        applied_thinking: Option<bool>,
        grammar: GrammarScope,
        matching_tool: bool,
    ) -> OutputStart {
        let effective = match applied_thinking {
            Some(true) => Thinking::On,
            Some(false) => Thinking::Off,
            None => thinking,
        };

        let parser = if self.disables_reasoning(effective, matching_tool)
            && self.disabled_start == DisabledStart::Response
        {
            UnifiedParserStartingState::Response
        } else if let Some(state) = prompt.starting_state {
            state
        } else if let Some(channel) = prompt.channel {
            channel
        } else if prompt.reasoning_closed == Some(true) {
            UnifiedParserStartingState::Response
        } else if prompt.reasoning
            || (effective != Thinking::Off && self.silent == SilentStart::InReasoning)
        {
            UnifiedParserStartingState::Reasoning
        } else {
            UnifiedParserStartingState::None
        };

        OutputStart {
            parser,
            prefix: prompt.prefix.clone(),
            grammar_after_closer: grammar == GrammarScope::Answer
                && parser == UnifiedParserStartingState::Reasoning,
        }
    }
}

fn read_key(
    key: SwitchKey,
    value: &serde_json::Value,
    effort_levels: Option<&'static [&'static str]>,
) -> Result<Thinking, ThinkingError> {
    match key.read {
        KeyRead::Bool => value
            .as_bool()
            .map(|enabled| if enabled { Thinking::On } else { Thinking::Off })
            .ok_or(ThinkingError::ExpectedBoolean { key: key.name }),
        KeyRead::Values {
            on,
            off,
            model_decides,
        } => {
            let value = value.as_str().ok_or(ThinkingError::UnsupportedValue {
                key: key.name,
                value: value.to_string(),
            })?;
            if on.contains(&value) {
                Ok(Thinking::On)
            } else if off.contains(&value) {
                Ok(Thinking::Off)
            } else if model_decides.contains(&value) {
                Ok(Thinking::ModelDecides)
            } else {
                Err(ThinkingError::UnsupportedValue {
                    key: key.name,
                    value: value.to_owned(),
                })
            }
        }
        KeyRead::OnUnless { off } => {
            let value = value.as_str().ok_or(ThinkingError::UnsupportedValue {
                key: key.name,
                value: value.to_string(),
            })?;
            if let Some(levels) = effort_levels
                && !levels.contains(&value)
                && !off.contains(&value)
            {
                return Err(ThinkingError::UnsupportedEffort {
                    key: key.name,
                    value: value.to_owned(),
                    supported: levels.to_vec(),
                });
            }
            Ok(if off.contains(&value) {
                Thinking::Off
            } else {
                Thinking::On
            })
        }
    }
}

fn write_key(key: SwitchKey, thinking: Thinking, args: &mut HashMap<String, serde_json::Value>) {
    if let KeyRead::OnUnless { off } = key.read {
        match thinking {
            Thinking::Off => {
                if let Some(value) = off.first() {
                    args.insert(
                        key.name.to_owned(),
                        serde_json::Value::String((*value).to_owned()),
                    );
                } else {
                    args.remove(key.name);
                }
            }
            Thinking::On | Thinking::ModelDecides => {
                if args
                    .get(key.name)
                    .and_then(serde_json::Value::as_str)
                    .is_some_and(|value| off.contains(&value))
                {
                    args.remove(key.name);
                }
            }
        }
        return;
    }

    let value = match key.read {
        KeyRead::Bool => match thinking {
            Thinking::On => Some(serde_json::Value::Bool(true)),
            Thinking::Off => Some(serde_json::Value::Bool(false)),
            Thinking::ModelDecides => None,
        },
        KeyRead::Values {
            on,
            off,
            model_decides,
        } => {
            let values = match thinking {
                Thinking::On => on,
                Thinking::Off => off,
                Thinking::ModelDecides => model_decides,
            };
            values
                .first()
                .map(|value| serde_json::Value::String((*value).to_owned()))
        }
        KeyRead::OnUnless { .. } => unreachable!("handled above"),
    };
    if let Some(value) = value {
        args.insert(key.name.to_owned(), value);
    } else {
        args.remove(key.name);
    }
}

/// Result of parser initialization after prompt inspection.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct OutputStart {
    pub parser: UnifiedParserStartingState,
    pub prefix: Option<String>,
    pub grammar_after_closer: bool,
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use serde_json::json;

    use super::*;

    #[test]
    fn prepare_prefers_client_choice_and_writes_all_boolean_aliases() {
        let declaration = ThinkingDecl::new(BOOL_SWITCH_KEYS, Thinking::On);
        let mut args = HashMap::from([("thinking".to_owned(), json!(true))]);

        let result = declaration
            .prepare(
                &ThinkingRequest {
                    client: Some(Thinking::Off),
                    ..ThinkingRequest::default()
                },
                &mut args,
            )
            .unwrap();

        assert_eq!(result, Thinking::Off);
        assert_eq!(args.get("thinking"), Some(&json!(false)));
        assert_eq!(args.get("enable_thinking"), Some(&json!(false)));
    }

    #[test]
    fn prepare_leaves_an_untouched_default_out_of_template_args() {
        let declaration = ThinkingDecl::new(BOOL_SWITCH_KEYS, Thinking::On);
        let mut args = HashMap::new();

        let result = declaration
            .prepare(&ThinkingRequest::default(), &mut args)
            .unwrap();

        assert_eq!(result, Thinking::On);
        assert!(args.is_empty());
    }

    #[test]
    fn prepare_disables_adaptive_thinking_for_uncontrolled_constrained_output() {
        let mut declaration = ThinkingDecl::new(MINIMAX_SWITCH_KEYS, Thinking::ModelDecides);
        declaration.disable_for_constrained_generation = true;
        let mut args = HashMap::new();

        let result = declaration
            .prepare(
                &ThinkingRequest {
                    constrained_generation: true,
                    ..ThinkingRequest::default()
                },
                &mut args,
            )
            .unwrap();

        assert_eq!(result, Thinking::Off);
        assert_eq!(args.get("thinking"), Some(&json!(false)));
        assert_eq!(args.get("thinking_mode"), Some(&json!("disabled")));
    }

    #[test]
    fn prepare_preserves_an_enabled_effort_value() {
        let declaration = ThinkingDecl::new(EFFORT_SWITCH_KEYS, Thinking::Off);
        let mut args = HashMap::from([("reasoning_effort".to_owned(), json!("high"))]);

        let result = declaration
            .prepare(
                &ThinkingRequest {
                    client: Some(Thinking::On),
                    ..ThinkingRequest::default()
                },
                &mut args,
            )
            .unwrap();

        assert_eq!(result, Thinking::On);
        assert_eq!(args.get("reasoning_effort"), Some(&json!("high")));
    }

    #[test]
    fn mistral_reads_both_spellings_of_effort_off_and_writes_none() {
        let declaration = super::super::resolve_unified_parser("mistral_4")
            .unwrap()
            .descriptor;
        for effort in ["none", "off"] {
            let mut args = HashMap::from([("reasoning_effort".to_owned(), json!(effort))]);
            let thinking = declaration
                .thinking
                .prepare(&ThinkingRequest::default(), &mut args)
                .unwrap();
            assert_eq!(thinking, Thinking::Off, "{effort}");
            assert_eq!(args["reasoning_effort"], json!("none"), "{effort}");
        }
    }

    #[test]
    fn named_tool_disables_even_an_explicit_kimi_request() {
        let declaration = super::super::resolve_unified_parser("kimi_k3")
            .unwrap()
            .descriptor;
        let mut args = HashMap::new();
        let thinking = declaration
            .thinking
            .prepare(
                &ThinkingRequest {
                    client: Some(Thinking::On),
                    named_tool_selected: true,
                    ..Default::default()
                },
                &mut args,
            )
            .unwrap();
        assert_eq!(thinking, Thinking::Off);
        assert_eq!(args["thinking"], json!(false));
        assert_eq!(args["enable_thinking"], json!(false));
    }

    #[test]
    fn solar_effort_matches_the_renderer_default_and_levels() {
        let descriptor = crate::resolve_unified_parser("solar_open2")
            .unwrap()
            .descriptor;
        let request = ThinkingRequest::default();
        let mut args = HashMap::new();
        assert_eq!(
            descriptor.thinking.prepare(&request, &mut args),
            Ok(Thinking::On)
        );
        assert!(args.is_empty());
        for (value, expected) in [
            ("low", Thinking::Off),
            ("medium", Thinking::On),
            ("high", Thinking::On),
        ] {
            args.insert("reasoning_effort".into(), value.into());
            assert_eq!(
                descriptor.thinking.prepare(&request, &mut args),
                Ok(expected)
            );
        }
        args.insert("reasoning_effort".into(), "none".into());
        assert_eq!(
            descriptor.thinking.prepare(&request, &mut args),
            Err(ThinkingError::UnsupportedEffort {
                key: "reasoning_effort",
                value: "none".into(),
                supported: vec!["medium", "high"],
            })
        );
    }

    #[test]
    fn solar_prompt_opener_and_closed_pair_select_the_start() {
        let descriptor = crate::resolve_unified_parser("solar_open2")
            .unwrap()
            .descriptor;
        for (suffix, expected) in [
            ("<|think:start|>", UnifiedParserStartingState::Reasoning),
            (
                "<|think:start|><|think:end|>",
                UnifiedParserStartingState::Response,
            ),
            ("", UnifiedParserStartingState::None),
        ] {
            let prompt = descriptor.resolve_prompt(Some(suffix), None);
            assert_eq!(
                descriptor
                    .start(
                        &prompt,
                        Thinking::ModelDecides,
                        None,
                        GrammarScope::None,
                        false
                    )
                    .parser,
                expected
            );
        }
    }

    #[test]
    fn registered_always_parse_families_keep_reasoning_when_thinking_is_off() {
        let registrations = super::super::unified_parser_registrations();
        let mut always_parse = Vec::new();
        for registration in &registrations {
            let descriptor = &registration.descriptor;
            if descriptor.thinking.reasoning_when_off == ReasoningWhenOff::AlwaysParse {
                assert!(
                    !descriptor.thinking.disables_reasoning(Thinking::Off, false),
                    "{} must keep its reasoning parser active",
                    descriptor.family
                );
                always_parse.push(descriptor.family.as_str());
            }
        }
        always_parse.sort_unstable();
        assert_eq!(
            always_parse,
            [
                "beam",
                "glm47",
                #[cfg(feature = "harmony")]
                "gpt_oss",
                "mistral_4",
                "muse_spark",
            ]
        );

        let qwen = super::super::resolve_unified_parser("qwen3").unwrap();
        assert_eq!(
            qwen.descriptor.thinking.reasoning_when_off,
            ReasoningWhenOff::Disabled
        );
        assert!(
            qwen.descriptor
                .thinking
                .disables_reasoning(Thinking::Off, false)
        );
    }

    #[test]
    fn gemma_keeps_channel_recognition_with_its_tool_parser() {
        let declaration = super::super::resolve_unified_parser("gemma4")
            .unwrap()
            .descriptor;
        assert!(
            declaration
                .thinking
                .disables_reasoning(Thinking::Off, false)
        );
        assert!(!declaration.thinking.disables_reasoning(Thinking::Off, true));

        let prompt = ParserPromptState {
            reasoning: true,
            ..Default::default()
        };
        assert_eq!(
            declaration
                .start(&prompt, Thinking::Off, None, GrammarScope::None, false)
                .parser,
            UnifiedParserStartingState::Response,
        );
        assert_eq!(
            declaration
                .start(&prompt, Thinking::Off, None, GrammarScope::None, true)
                .parser,
            UnifiedParserStartingState::Reasoning,
        );
    }

    #[test]
    fn deepseek_effort_alone_leaves_the_renderers_mode_untouched() {
        let declaration = ThinkingDecl::new(DEEPSEEK_SWITCH_KEYS, Thinking::On);
        let args = HashMap::from([("reasoning_effort".to_owned(), json!("high"))]);
        let mut prepared = args.clone();
        declaration
            .prepare(&ThinkingRequest::default(), &mut prepared)
            .unwrap();
        assert_eq!(prepared, args);
    }

    #[test]
    fn prepare_rejects_invalid_declared_values() {
        let declaration = ThinkingDecl::new(BOOL_SWITCH_KEYS, Thinking::On);
        let mut args = HashMap::from([("thinking".to_owned(), json!("false"))]);

        let error = declaration
            .prepare(&ThinkingRequest::default(), &mut args)
            .unwrap_err();

        assert_eq!(error, ThinkingError::ExpectedBoolean { key: "thinking" });
    }

    #[test]
    fn start_uses_renderer_state_and_declaration_defaults() {
        let mut declaration = ThinkingDecl::new(&[], Thinking::On);
        declaration.silent = SilentStart::InReasoning;
        declaration.disabled_start = DisabledStart::Response;

        let reasoning = declaration.start(
            &ParserPromptState::default(),
            Thinking::On,
            None,
            GrammarScope::Answer,
            false,
        );
        assert_eq!(reasoning.parser, UnifiedParserStartingState::Reasoning);
        assert!(reasoning.grammar_after_closer);

        let response = declaration.start(
            &ParserPromptState::default(),
            Thinking::On,
            Some(false),
            GrammarScope::Answer,
            false,
        );
        assert_eq!(response.parser, UnifiedParserStartingState::Response);
        assert!(!response.grammar_after_closer);
    }

    #[test]
    fn start_preserves_explicit_prompt_state() {
        let declaration = ThinkingDecl::new(&[], Thinking::Off);
        let prompt = ParserPromptState {
            starting_state: Some(UnifiedParserStartingState::Reasoning),
            ..ParserPromptState::default()
        };

        let result = declaration.start(&prompt, Thinking::Off, None, GrammarScope::None, false);

        assert_eq!(result.parser, UnifiedParserStartingState::Reasoning);
    }
}
