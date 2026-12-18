// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_structural_tag::schema::canonicalize_embedded_schemas;
use dynamo_structural_tag::{Tool, format as native, kimi_k2, kimi_k3};
use serde_json::Value;

use super::{StructuralTagBuilder, ToolCallGrammar, triggered_calls_format};
use crate::structural_tag::policy::{
    ResolvedToolCallingPolicy, ToolCallingMode, declared_tool_schema, resolve_tool_schema,
};
use crate::structural_tag::wire::{self, Format};

pub(crate) const KIMI_K2: StructuralTagBuilder = StructuralTagBuilder::new(&KimiK2);
pub(crate) const KIMI_K3: StructuralTagBuilder = StructuralTagBuilder::new(&KimiK3);
struct KimiK2;
struct KimiK3;

/// K2 forwards each tool schema to the backend verbatim, so it receives the
/// canonical (`resolve_tool_schema`) spelling.
fn with_tools<T>(
    policy: &ResolvedToolCallingPolicy<'_>,
    build: impl FnOnce(&[Tool<'_>]) -> T,
) -> T {
    let schemas: Vec<Value> = policy
        .tools
        .iter()
        .map(|tool| resolve_tool_schema(tool, policy.schema_mode))
        .collect();
    let tools: Vec<_> = policy
        .tools
        .iter()
        .zip(&schemas)
        .map(|(tool, parameters)| Tool {
            name: &tool.name,
            parameters,
        })
        .collect();
    build(&tools)
}

/// K3 resolves `$ref`s itself (percent-decoding them) to type its XTML
/// arguments, so it must see each schema as written; the JSON schemas it hands
/// on to the backend are canonicalized after it has built.
fn with_declared_tools(
    policy: &ResolvedToolCallingPolicy<'_>,
    build: impl FnOnce(&[Tool<'_>]) -> anyhow::Result<native::StructuralTag>,
) -> anyhow::Result<native::StructuralTag> {
    let schemas: Vec<Value> = policy
        .tools
        .iter()
        .map(|tool| declared_tool_schema(tool, policy.schema_mode))
        .collect();
    let tools: Vec<_> = policy
        .tools
        .iter()
        .zip(&schemas)
        .map(|(tool, parameters)| Tool {
            name: &tool.name,
            parameters,
        })
        .collect();
    let mut tag = build(&tools)?;
    canonicalize_embedded_schemas(&mut tag.format);
    Ok(tag)
}

fn k2_section(policy: &ResolvedToolCallingPolicy<'_>) -> native::TagFormat {
    with_tools(policy, |tools| {
        kimi_k2::section(native::Format::TagsWithSeparator(
            native::TagsWithSeparatorFormat {
                tags: tools.iter().map(kimi_k2::call_tag).collect(),
                separator: String::new(),
                at_least_one: true,
                stop_after_first: policy.stop_after_first(),
            },
        ))
    })
}

impl ToolCallGrammar for KimiK2 {
    fn reasoning_begin(&self) -> Option<&'static str> {
        Some("<think>")
    }
    fn reasoning_end(&self) -> Option<&'static str> {
        Some("</think>")
    }
    fn tool_call_excludes(&self) -> &'static [&'static str] {
        &[
            kimi_k2::TOOL_CALLS_SECTION_BEGIN,
            kimi_k2::TOOL_CALL_BEGIN_PREFIX,
        ]
    }
    fn build_triggered_calls(
        &self,
        policy: &ResolvedToolCallingPolicy<'_>,
        exclude: bool,
        any_order: bool,
    ) -> anyhow::Result<Format> {
        Ok(triggered_calls_format(
            kimi_k2::TOOL_CALLS_SECTION_BEGIN,
            vec![wire::import_tag(k2_section(policy), any_order)],
            self.reasoning_begin(),
            self.reasoning_end(),
            &[
                kimi_k2::TOOL_CALLS_SECTION_END,
                kimi_k2::TOOL_CALL_END,
                kimi_k2::TOOL_CALL_BEGIN_PREFIX,
                kimi_k2::TOOL_CALL_ARGUMENT_BEGIN,
            ],
            exclude,
            policy,
        ))
    }
    fn build_tool_calls_only(
        &self,
        policy: &ResolvedToolCallingPolicy<'_>,
        any_order: bool,
    ) -> anyhow::Result<Format> {
        Ok(Format::Tag(wire::import_tag(k2_section(policy), any_order)))
    }
}

fn k3_argument_options(
    policy: &ResolvedToolCallingPolicy<'_>,
    any_order: bool,
) -> kimi_k3::ArgumentOptions {
    let mut options = kimi_k3::ArgumentOptions::default();
    options.any_order = any_order;
    options.non_empty_required_strings = policy.non_empty_required_strings;
    options
}

impl ToolCallGrammar for KimiK3 {
    fn validate_options(
        &self,
        options: &crate::structural_tag::StructuralTagOptions,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            !(options.non_empty_required_string_arguments && options.tool_arguments_any_order),
            "non_empty_required_string_arguments cannot be combined with tool_arguments_any_order, which makes every argument optional"
        );
        Ok(())
    }

    fn reasoning_begin(&self) -> Option<&'static str> {
        Some(kimi_k3::THINK_OPEN)
    }
    fn reasoning_end(&self) -> Option<&'static str> {
        Some(kimi_k3::THINK_CLOSE)
    }
    fn tool_call_excludes(&self) -> &'static [&'static str] {
        &[kimi_k3::TOOLS_OPEN, kimi_k3::CALL_OPEN]
    }

    fn build_triggered_calls(
        &self,
        policy: &ResolvedToolCallingPolicy<'_>,
        exclude: bool,
        any_order: bool,
    ) -> anyhow::Result<Format> {
        let response = if policy.mode == ToolCallingMode::Required {
            native::Format::ConstString(native::ConstStringFormat {
                value: String::new(),
            })
        } else {
            // These boundaries select the constrained tools branch. They must
            // remain active even when optional marker exclusions are disabled.
            let mut excludes: Vec<_> = self
                .tool_call_excludes()
                .iter()
                .map(|s| (*s).to_owned())
                .collect();
            if exclude {
                excludes.extend([
                    self.reasoning_begin().unwrap().to_owned(),
                    self.reasoning_end().unwrap().to_owned(),
                ]);
            }
            native::Format::AnyText(native::AnyTextFormat { excludes })
        };
        let tag = with_declared_tools(policy, |tools| {
            kimi_k3::build_with_options(
                tools,
                policy.mode == ToolCallingMode::Required,
                policy.stop_after_first(),
                response,
                k3_argument_options(policy, any_order),
            )
        })?;
        Ok(wire::import_native(tag.format, any_order))
    }

    fn build_tool_calls_only(
        &self,
        policy: &ResolvedToolCallingPolicy<'_>,
        any_order: bool,
    ) -> anyhow::Result<Format> {
        let tag = with_declared_tools(policy, |tools| {
            kimi_k3::build_with_options(
                tools,
                true,
                policy.stop_after_first(),
                native::Format::ConstString(native::ConstStringFormat {
                    value: String::new(),
                }),
                k3_argument_options(policy, any_order),
            )
        })?;
        Ok(wire::import_native(tag.format, any_order))
    }

    fn build_structured_output(&self, schema: &Value) -> Format {
        // Wrap the schema in K3's native response envelope and import with
        // `any_order = false` so tool-argument ordering never weakens it.
        let response = kimi_k3::response(native::Format::JsonSchema(native::JsonSchemaFormat {
            json_schema: schema.clone(),
            style: native::JsonSchemaStyle::Json,
        }));
        wire::import_native(response, false)
    }
}
