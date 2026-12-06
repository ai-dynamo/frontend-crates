// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Model-family capabilities shared by parser construction and guided decoding.

use crate::structural_tag::StructuralTagBuilder;
use crate::unified::canonical_unified_family;

use super::debug::{self, DebugToolParser};
use super::dsml::DeepSeekV4ToolStreamParser;
use super::gemma4::Gemma4ToolStreamParser;
use super::glm47::Glm47ToolStreamParser;
use super::harmony::HarmonyToolStreamParser;
use super::kimi_k2::KimiK2ToolStreamParser;
use super::kimi_k3::KimiK3ToolStreamParser;
use super::minimax_m2::MiniMaxM2ToolStreamParser;
use super::minimax_m3::MiniMaxM3ToolStreamParser;
use super::muse_glimmer::MuseGlimmerToolStreamParser;
use super::muse_spark::MuseSparkToolStreamParser;
use super::qwen3_coder::Qwen3CoderToolStreamParser;
use super::traits::{Tool, ToolParser};

type ParserFactory = fn(&[Tool]) -> anyhow::Result<Box<dyn ToolParser>>;

struct FamilySpec {
    name: &'static str,
    parser_factory: ParserFactory,
    structural_tag_builder: Option<&'static StructuralTagBuilder>,
}

macro_rules! family_registry {
    ($($name:literal => ($parser:path, $structural_tag:expr)),+ $(,)?) => {
        const FAMILY_SPECS: &[FamilySpec] = &[
            $(FamilySpec {
                name: $name,
                parser_factory: $parser,
                structural_tag_builder: $structural_tag,
            }),+
        ];

        /// Every model family registered with a v2 tool parser.
        pub const REGISTERED_FAMILIES: &[&str] = &[$($name),+];
    };
}

family_registry! {
    "harmony"      => (HarmonyToolStreamParser::create, Some(&crate::structural_tag::builders::HARMONY)),
    "harmony_text" => (HarmonyToolStreamParser::create, Some(&crate::structural_tag::builders::HARMONY)),
    "deepseek_v4"  => (
        DeepSeekV4ToolStreamParser::create,
        Some(&crate::structural_tag::builders::DEEPSEEK_DSML)
    ),
    "qwen3_coder"  => (
        Qwen3CoderToolStreamParser::create,
        Some(&crate::structural_tag::builders::QWEN3_CODER)
    ),
    "muse_glimmer" => (MuseGlimmerToolStreamParser::create, None),
    // Forced Spark calls need native ATEM guidance rather than a JSON envelope.
    "muse_spark" => (
        MuseSparkToolStreamParser::create,
        Some(&crate::structural_tag::builders::MUSE_SPARK)
    ),
    "minimax_m2"   => (MiniMaxM2ToolStreamParser::create, None),
    "minimax_m3"   => (MiniMaxM3ToolStreamParser::create, Some(&crate::structural_tag::builders::MINIMAX_M3)),
    "gemma4"       => (Gemma4ToolStreamParser::create, None),
    "glm47"        => (
        Glm47ToolStreamParser::create,
        Some(&crate::structural_tag::builders::GLM47)
    ),
    "kimi_k2"      => (KimiK2ToolStreamParser::create, Some(&crate::structural_tag::builders::KIMI_K2)),
    "kimi_k3"      => (KimiK3ToolStreamParser::create, Some(&crate::structural_tag::builders::KIMI_K3)),
}

fn family_spec(family: &str) -> Option<&'static FamilySpec> {
    // Public and compatibility names must select the same parser and grammar.
    let family = match family {
        "muse_spark_open" => "muse_spark",
        // Qwen4 keeps the Qwen3-Coder tool-call grammar.
        "qwen4" => "qwen3_coder",
        family => family,
    };
    FAMILY_SPECS.iter().find(|spec| spec.name == family)
}

/// Create the Dynamo v2 tool parser for a registered model family.
pub fn create_tool_parser_for_family(
    family: &str,
    tools: &[Tool],
) -> anyhow::Result<Box<dyn ToolParser>> {
    let spec = family_spec(family)
        .ok_or_else(|| anyhow::anyhow!("no Dynamo parser v2 for family '{family}'"))?;
    let parser = (spec.parser_factory)(tools)?;

    // Optional stderr instrumentation so a host can confirm which parser ran.
    if debug::debug_enabled() {
        return Ok(DebugToolParser::wrap(family, parser));
    }
    Ok(parser)
}

/// Return the structural-tag builder for a model family, accepting Unified aliases: from
/// the tool-calling registry, or for a family served only by a unified parser (no
/// tool-call-only parser to carry it), from the structural-tag builders.
pub fn structural_tag_builder_for_family(family: &str) -> Option<&'static StructuralTagBuilder> {
    let canonical = canonical_unified_family(family).unwrap_or(family);
    FAMILY_SPECS
        .iter()
        .find(|spec| canonical_unified_family(spec.name).unwrap_or(spec.name) == canonical)
        .and_then(|spec| spec.structural_tag_builder)
        .or_else(|| crate::structural_tag::builders::unified_only_builder(canonical))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::structural_tag::{
        StructuralTagContext, StructuralTagSchemaMode, StructuralTagToolChoice,
    };

    #[test]
    fn registered_families_all_create() {
        for family in REGISTERED_FAMILIES {
            create_tool_parser_for_family(family, &[]).unwrap_or_else(|e| {
                panic!("REGISTERED_FAMILIES entry '{family}' does not create: {e}")
            });
        }
    }

    #[test]
    fn qwen4_alias_selects_the_qwen3_coder_parser() {
        let input = "Checking.<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
        let expected = create_tool_parser_for_family("qwen3_coder", &[])
            .unwrap()
            .parse_complete(input)
            .unwrap();
        let actual = create_tool_parser_for_family("qwen4", &[])
            .unwrap()
            .parse_complete(input)
            .unwrap();
        assert_eq!(expected.calls.len(), 1);
        assert_eq!(expected.calls[0].name.as_deref(), Some("get_weather"));
        assert_eq!(actual.calls, expected.calls);
        assert_eq!(actual.normal_text, expected.normal_text);
    }

    #[test]
    fn structural_tag_capability_is_declared_in_the_family_registry() {
        assert!(structural_tag_builder_for_family("qwen3_coder").is_some());
        assert!(structural_tag_builder_for_family("deepseek_v4").is_some());
        assert!(structural_tag_builder_for_family("glm47").is_some());
        assert!(structural_tag_builder_for_family("kimi_k2").is_some());
        assert!(structural_tag_builder_for_family("kimi_k3").is_some());
        // Unified-only family: no tool-calling entry, grammar still resolves.
        assert!(structural_tag_builder_for_family("beam").is_some());
        assert!(create_tool_parser_for_family("beam", &[]).is_err());
        assert!(structural_tag_builder_for_family("gemma4").is_none());
        assert!(structural_tag_builder_for_family("unknown").is_none());
    }

    #[test]
    fn structural_tag_registry_routes_families_to_expected_builders() {
        let tools = [Tool {
            name: "search".to_string(),
            description: None,
            parameters: json!({"type": "object"}),
            strict: Some(true),
        }];

        for (family, trigger) in [
            ("qwen3", "<tool_call>"),
            ("qwen3_coder", "<tool_call>"),
            ("qwen4", "<tool_call>"),
            ("deepseek_v4", "<｜DSML｜tool_calls>"),
            ("deepseek_v41", "<｜DSML｜ calls>"),
            ("glm47", "<tool_call>"),
        ] {
            let builder = structural_tag_builder_for_family(family)
                .unwrap_or_else(|| panic!("{family} should have a structural tag builder"));
            let tag = builder
                .build(&StructuralTagContext {
                    tool_choice: StructuralTagToolChoice::Auto,
                    tools: &tools,
                    parallel_tool_calls: None,
                    schema_mode: StructuralTagSchemaMode::Auto,
                    structured_output_schema: None,
                    starts_in_reasoning: false,
                })
                .unwrap_or_else(|error| panic!("{family} should build: {error}"))
                .unwrap_or_else(|| panic!("{family} should need a structural tag"));

            assert_eq!(tag["format"]["triggers"], json!([trigger]), "{family}");
        }
    }
}
