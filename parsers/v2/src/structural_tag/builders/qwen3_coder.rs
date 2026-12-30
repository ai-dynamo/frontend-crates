// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::templated_tool_calls::TemplatedToolCallFormat;
use super::{StructuralTagBuilder, ToolCallGrammar};
use crate::structural_tag::policy::{ResolvedToolCallingPolicy, ToolCallingMode};
use crate::structural_tag::wire::{
    ConstStringFormat, Format, JsonSchemaStyle, NestedFormat, OrFormat, SequenceFormat,
    TokenDelimiter, TokenTagFormat, TokenTriggeredTagsFormat,
};
use dynamo_structural_tag::format::AnyTokensFormat;

pub(crate) static QWEN3_CODER: StructuralTagBuilder =
    StructuralTagBuilder::new(&QWEN3_CODER_FORMAT);
pub(crate) static NEMOTRON_V4: StructuralTagBuilder = StructuralTagBuilder::new(&NemotronV4Format);

const BARE_TOOL_CALL_BEGIN: &str = "<function=";

static QWEN3_CODER_FORMAT: TemplatedToolCallFormat = TemplatedToolCallFormat {
    tool_call_begin_prefix: "<tool_call>\n<function=",
    tool_call_begin_suffix: ">\n",
    tool_call_end: "\n</function>\n</tool_call>",
    // Dispatch before the excluded bare function marker enters free text.
    // The tag still requires the complete opening sequence above.
    tool_call_trigger: "<tool_call>",
    first_tool_call_prefix: "",
    tool_call_separator: "\n",
    arguments_style: JsonSchemaStyle::QwenXml,
    max_argument_whitespace: None,
    reasoning_begin: Some("<think>"),
    reasoning_end: Some("</think>"),
    reasoning_suffix: "\n\n",
    free_text_excludes: &[BARE_TOOL_CALL_BEGIN],
    tool_call_excludes: &["<tool_call>", BARE_TOOL_CALL_BEGIN],
    exclude_special_tokens: true,
};

const CALL_OPEN: &str = "<tool_call>";
const CALL_CLOSE: &str = "</tool_call>";
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

// Let the same Qwen schema and empty-call builder own the body. Move only the
// outer delimiters to tokens, outside all argument and empty-call alternatives.
static NEMOTRON_V4_BODY: TemplatedToolCallFormat = TemplatedToolCallFormat {
    tool_call_begin_prefix: "\n<function=",
    tool_call_end: "\n</function>\n",
    ..QWEN3_CODER_FORMAT
};

struct NemotronV4Format;

fn literal(value: String) -> Format {
    Format::ConstString(ConstStringFormat { value })
}

impl NemotronV4Format {
    fn calls(policy: &ResolvedToolCallingPolicy<'_>, any_order: bool) -> Vec<TokenTagFormat> {
        policy
            .tools
            .iter()
            .map(|tool| {
                let body = NEMOTRON_V4_BODY.tool_tag(tool, policy, any_order, "");
                TokenTagFormat {
                    begin: TokenDelimiter { token: CALL_OPEN },
                    content: Box::new(Format::Sequence(SequenceFormat {
                        elements: vec![literal(body.begin), *body.content, literal(body.end)],
                    })),
                    end: TokenDelimiter { token: CALL_CLOSE },
                }
            })
            .collect()
    }
}

impl ToolCallGrammar for NemotronV4Format {
    fn reasoning_begin(&self) -> Option<&'static str> {
        Some(THINK_OPEN)
    }

    fn reasoning_end(&self) -> Option<&'static str> {
        Some(THINK_CLOSE)
    }

    fn reasoning_suffix(&self) -> &'static str {
        QWEN3_CODER_FORMAT.reasoning_suffix
    }

    fn tool_call_excludes(&self) -> &'static [&'static str] {
        &[CALL_OPEN, CALL_CLOSE]
    }

    fn reasoning_tag(&self, begin: &str, end: &str, exclude_special_tokens: bool) -> Format {
        debug_assert!(begin.is_empty());
        let mut exclude_tokens = vec![end.to_string()];
        if exclude_special_tokens {
            exclude_tokens.extend(self.tool_call_excludes().iter().map(|s| (*s).to_owned()));
        }
        Format::Sequence(SequenceFormat {
            elements: vec![
                Format::AnyTokens(AnyTokensFormat { exclude_tokens }),
                Format::Token { token: THINK_CLOSE },
            ],
        })
    }

    fn build_without_tools(&self) -> Option<Format> {
        Some(Format::AnyTokens(AnyTokensFormat {
            exclude_tokens: self
                .tool_call_excludes()
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
        }))
    }

    fn build_triggered_calls(
        &self,
        policy: &ResolvedToolCallingPolicy<'_>,
        exclude_special_tokens: bool,
        any_order: bool,
    ) -> anyhow::Result<Format> {
        if policy.tools.is_empty() {
            return Ok(self
                .build_without_tools()
                .expect("Nemotron has a no-tool format"));
        }
        Ok(Format::TokenTriggeredTags(TokenTriggeredTagsFormat {
            trigger_tokens: vec![CALL_OPEN],
            tags: Self::calls(policy, any_order),
            exclude_tokens: if exclude_special_tokens {
                vec![THINK_OPEN, THINK_CLOSE, CALL_CLOSE]
            } else {
                Vec::new()
            },
            at_least_one: policy.mode == ToolCallingMode::Required,
            stop_after_first: policy.stop_after_first(),
        }))
    }

    fn build_auto_with_structured_output(
        &self,
        policy: &ResolvedToolCallingPolicy<'_>,
        schema: &serde_json::Value,
        any_order: bool,
    ) -> anyhow::Result<Format> {
        let answer = self.build_structured_output(schema);
        if policy.tools.is_empty() {
            return Ok(answer);
        }
        Ok(Format::Or(OrFormat {
            elements: vec![self.build_tool_calls_only(policy, any_order)?, answer],
        }))
    }

    fn build_tool_calls_only(
        &self,
        policy: &ResolvedToolCallingPolicy<'_>,
        any_order: bool,
    ) -> anyhow::Result<Format> {
        let mut calls = Self::calls(policy, any_order)
            .into_iter()
            .map(|call| {
                Format::Sequence(SequenceFormat {
                    elements: vec![
                        Format::Token {
                            token: call.begin.token,
                        },
                        *call.content,
                        Format::Token {
                            token: call.end.token,
                        },
                    ],
                })
            })
            .collect::<Vec<_>>();
        let first = if calls.len() == 1 {
            calls.pop().unwrap()
        } else {
            Format::Or(OrFormat { elements: calls })
        };
        if policy.stop_after_first() {
            return Ok(first);
        }
        let next = Format::Sequence(SequenceFormat {
            elements: vec![
                literal(QWEN3_CODER_FORMAT.tool_call_separator.to_owned()),
                first.clone(),
            ],
        });
        Ok(Format::Sequence(SequenceFormat {
            elements: vec![
                first,
                Format::Star(NestedFormat {
                    content: Box::new(next),
                }),
            ],
        }))
    }
}
