// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::StructuralTagBuilder;
use super::templated_tool_calls::TemplatedToolCallFormat;
use crate::structural_tag::wire::JsonSchemaStyle;

pub(crate) static GLM47: StructuralTagBuilder = StructuralTagBuilder::new(&GLM47_FORMAT);

const TOOL_CALL_BEGIN: &str = "<tool_call>";
const TOOL_CALL_END: &str = "</tool_call>";
const THINK_BEGIN: &str = "<think>";
const THINK_END: &str = "</think>";
const TOOL_CALL_MARKERS: &[&str] = &[
    TOOL_CALL_BEGIN,
    TOOL_CALL_END,
    "<arg_key>",
    "</arg_key>",
    "<arg_value>",
    "</arg_value>",
];
const FREE_TEXT_EXCLUDES: &[&str] = &[
    TOOL_CALL_END,
    "<arg_key>",
    "</arg_key>",
    "<arg_value>",
    "</arg_value>",
];

static GLM47_FORMAT: TemplatedToolCallFormat = TemplatedToolCallFormat {
    tool_call_begin_prefix: TOOL_CALL_BEGIN,
    tool_call_begin_suffix: "",
    tool_call_end: TOOL_CALL_END,
    tool_call_trigger: TOOL_CALL_BEGIN,
    first_tool_call_prefix: "",
    tool_call_separator: "",
    arguments_style: JsonSchemaStyle::GlmXml,
    max_argument_whitespace: None,
    reasoning_begin: Some(THINK_BEGIN),
    reasoning_end: Some(THINK_END),
    reasoning_suffix: "",
    free_text_excludes: FREE_TEXT_EXCLUDES,
    tool_call_excludes: TOOL_CALL_MARKERS,
    exclude_special_tokens: true,
};

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{GLM47, THINK_BEGIN, THINK_END, TOOL_CALL_END, TOOL_CALL_MARKERS};
    use crate::Tool;
    use crate::structural_tag::test_support::{build, tools};
    use crate::structural_tag::{StructuralTagSchemaMode, StructuralTagToolChoice};

    /// PR #516 review (rmccorm4): the v2 GLM builder forwards the schema to the
    /// backend without resolving `$ref`s, so it takes the canonical spelling —
    /// decoded exactly once, to the literal key XGrammar resolves.
    #[test]
    fn escaped_pointers_are_decoded_once_in_the_forwarded_schema() {
        let tools = [Tool {
            name: "pick".to_string(),
            description: None,
            parameters: json!({
                "type": "object",
                "properties": {
                    "a%20b": {"type": "integer"},
                    "a b": {"type": "string"},
                    "copy": {"$ref": "#/properties/a%2520b"}
                },
                "required": ["a%20b", "a b", "copy"]
            }),
            strict: Some(true),
        }];
        let actual = build(
            &GLM47,
            StructuralTagToolChoice::Required,
            &tools,
            None,
            StructuralTagSchemaMode::Auto,
            false,
        );
        let schema = &actual["format"]["tags"][0]["content"]["json_schema"];
        assert_eq!(schema["properties"]["copy"]["$ref"], "#/properties/a%20b");
        assert_eq!(schema["properties"]["a%20b"], json!({"type": "integer"}));
        assert_eq!(schema["properties"]["a b"], json!({"type": "string"}));
    }

    #[test]
    fn auto_builds_glm_triggered_dispatch() {
        let tools = tools();
        let actual = build(
            &GLM47,
            StructuralTagToolChoice::Auto,
            &tools,
            None,
            StructuralTagSchemaMode::Auto,
            false,
        );

        assert_eq!(actual["format"]["type"], "triggered_tags");
        assert_eq!(actual["format"]["triggers"], json!(["<tool_call>"]));
        assert_eq!(actual["format"]["at_least_one"], false);
        assert_eq!(actual["format"]["stop_after_first"], false);
        assert_eq!(
            actual["format"]["tags"][0]["begin"],
            "<tool_call>add_numbers"
        );
        assert_eq!(actual["format"]["tags"][0]["end"], "</tool_call>");
        assert_eq!(actual["format"]["tags"][0]["content"]["style"], "glm_xml");
        assert!(
            actual["format"]["tags"][0]["content"]
                .get("any_order")
                .is_none()
        );
        assert_eq!(
            actual["format"]["tags"][1]["content"]["json_schema"],
            tools[1].parameters
        );
    }

    #[test]
    fn required_starts_with_a_triggered_tool_call() {
        let tools = tools();
        let actual = build(
            &GLM47,
            StructuralTagToolChoice::Required,
            &tools,
            Some(false),
            StructuralTagSchemaMode::Auto,
            false,
        );

        assert_eq!(actual["format"]["type"], "triggered_tags");
        assert_eq!(actual["format"]["triggers"], json!(["<tool_call>"]));
        assert_eq!(actual["format"]["at_least_one"], true);
        assert_eq!(actual["format"]["stop_after_first"], true);
    }

    #[test]
    fn auto_excludes_non_trigger_markers_from_free_text() {
        let tools = tools();
        let actual = build(
            &GLM47,
            StructuralTagToolChoice::Auto,
            &tools,
            None,
            StructuralTagSchemaMode::Auto,
            false,
        );

        assert_eq!(
            actual["format"]["excludes"],
            json!([
                THINK_BEGIN,
                THINK_END,
                TOOL_CALL_END,
                "<arg_key>",
                "</arg_key>",
                "<arg_value>",
                "</arg_value>"
            ])
        );
    }

    #[test]
    fn named_builds_one_exact_glm_call() {
        let tools = tools();
        let actual = build(
            &GLM47,
            StructuralTagToolChoice::Named("get_weather"),
            &tools,
            Some(true),
            StructuralTagSchemaMode::Auto,
            false,
        );

        assert_eq!(actual["format"]["type"], "tag");
        assert_eq!(actual["format"]["begin"], "<tool_call>get_weather");
        assert_eq!(actual["format"]["end"], "</tool_call>");
        assert_eq!(actual["format"]["content"]["style"], "glm_xml");
        assert!(actual["format"].get("triggers").is_none());
    }

    #[test]
    fn none_excludes_glm_tool_call_markers() {
        let tools = tools();
        let actual = build(
            &GLM47,
            StructuralTagToolChoice::None,
            &tools,
            None,
            StructuralTagSchemaMode::Auto,
            false,
        );

        assert_eq!(actual["format"]["content"]["type"], "any_text");
        assert_eq!(
            actual["format"]["content"]["excludes"],
            json!(TOOL_CALL_MARKERS)
        );
    }
}
