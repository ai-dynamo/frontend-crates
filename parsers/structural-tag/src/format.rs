// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed representations of xgrammar structural tag formats.
//!
//! This module models the subset of the
//! [xgrammar structural tag API](https://xgrammar.mlc.ai/docs/structural_tag/structural_tag_api.html)
//! used by Dynamo for tool-call guided decoding. The types serialize to the JSON
//! shape expected by xgrammar backends.

use serde::ser::{SerializeMap, SerializeStruct};
use serde::{Deserialize, Serialize, Serializer};
use serde_json::Value;

/// Top-level structural tag wrapper.
///
/// Serializes to `{"type": "structural_tag", "format": ...}`.
#[derive(Debug, Clone)]
pub struct StructuralTag {
    pub format: Format,
}

impl Serialize for StructuralTag {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(2))?;
        map.serialize_entry("type", "structural_tag")?;
        map.serialize_entry("format", &self.format)?;
        map.end()
    }
}

/// A format node inside a structural tag.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Format {
    /// `{"type": "tag", "begin": ..., "content": ..., "end": ...}`
    Tag(TagFormat),
    /// `{"type": "triggered_tags", "triggers": [...], "tags": [...], ...}`
    TriggeredTags(TriggeredTagsFormat),
    /// `{"type": "tags_with_separator", "tags": [...], "separator": ..., ...}`
    TagsWithSeparator(TagsWithSeparatorFormat),
    /// `{"type": "sequence", "elements": [...]}`
    Sequence(SequenceFormat),
    /// `{"type": "json_schema", "json_schema": ..., "style": ...}`
    JsonSchema(JsonSchemaFormat),
    /// `{"type": "any_tokens", "exclude_tokens": [...]}`
    AnyTokens(AnyTokensFormat),
    /// `{"type": "any_text", "excludes": [...]}`
    AnyText(AnyTextFormat),
    /// `{"type": "const_string", "value": ...}`
    ConstString(ConstStringFormat),
    /// `{"type": "regex", "pattern": ...}`
    Regex(RegexFormat),
    /// `{"type": "optional", "content": ...}`
    Optional(OptionalFormat),
    /// `{"type": "or", "elements": [...]}`
    Or(OrFormat),
    /// `{"type": "star", "content": ...}`
    Star(StarFormat),
}

impl Format {
    pub(crate) fn visit_json_schemas(&mut self, visit: &mut impl FnMut(&mut JsonSchemaFormat)) {
        match self {
            Self::JsonSchema(schema) => visit(schema),
            Self::Tag(tag) => tag.content.visit_json_schemas(visit),
            Self::TriggeredTags(tags) => {
                for tag in &mut tags.tags {
                    tag.content.visit_json_schemas(visit);
                }
            }
            Self::TagsWithSeparator(tags) => {
                for tag in &mut tags.tags {
                    tag.content.visit_json_schemas(visit);
                }
            }
            Self::Sequence(sequence) => {
                for element in &mut sequence.elements {
                    element.visit_json_schemas(visit);
                }
            }
            Self::Or(or) => {
                for element in &mut or.elements {
                    element.visit_json_schemas(visit);
                }
            }
            Self::Optional(optional) => optional.content.visit_json_schemas(visit),
            Self::Star(star) => star.content.visit_json_schemas(visit),
            Self::AnyTokens(_) | Self::AnyText(_) | Self::ConstString(_) | Self::Regex(_) => {}
        }
    }
}

/// `tag` format: `begin + content + end`.
///
/// Always serializes with `"type": "tag"` so it is valid both as a
/// standalone format node and inside `TriggeredTagsFormat.tags`.
#[derive(Debug, Clone)]
pub struct TagFormat {
    pub begin: String,
    pub content: Box<Format>,
    pub end: String,
}

impl Serialize for TagFormat {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(4))?;
        map.serialize_entry("type", "tag")?;
        map.serialize_entry("begin", &self.begin)?;
        map.serialize_entry("content", &self.content)?;
        map.serialize_entry("end", &self.end)?;
        map.end()
    }
}

/// `triggered_tags`: free text until a trigger, then one of the configured tags.
#[derive(Debug, Clone, Serialize)]
pub struct TriggeredTagsFormat {
    pub triggers: Vec<String>,
    pub tags: Vec<TagFormat>,
    pub at_least_one: bool,
    pub stop_after_first: bool,
}

/// `tags_with_separator`: a tag sequence with fixed separators and no free text.
#[derive(Debug, Clone, Serialize)]
pub struct TagsWithSeparatorFormat {
    pub tags: Vec<TagFormat>,
    pub separator: String,
    pub at_least_one: bool,
    pub stop_after_first: bool,
}

/// `sequence`: a fixed sequence of format nodes.
#[derive(Debug, Clone, Serialize)]
pub struct SequenceFormat {
    pub elements: Vec<Format>,
}

/// Content style for `json_schema` format nodes.
///
/// Controls how xgrammar renders tool arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JsonSchemaStyle {
    /// Standard JSON output.
    #[default]
    Json,
    /// Qwen-style XML: `<parameter=name>value</parameter>`.
    QwenXml,
    /// MiniMax-style XML: `<parameter name="name">value</parameter>`.
    MinimaxXml,
    /// DeepSeek DSML XML parameter format.
    DeepseekXml,
}

/// `json_schema` content format.
#[derive(Debug, Clone)]
pub struct JsonSchemaFormat {
    /// Full schema object, or `true` for unconstrained JSON.
    pub json_schema: Value,

    /// Output style for generated arguments.
    pub style: JsonSchemaStyle,
}

impl Serialize for JsonSchemaFormat {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let schema = crate::open_arrays::opened_schema(&self.json_schema);
        let mut state = serializer.serialize_struct("JsonSchemaFormat", 2)?;
        state.serialize_field("json_schema", schema.as_ref())?;
        state.serialize_field("style", &self.style)?;
        state.end()
    }
}

/// `any_tokens` format: match zero or more tokens, excluding specific ones.
#[derive(Debug, Clone, Serialize)]
pub struct AnyTokensFormat {
    pub exclude_tokens: Vec<String>,
}

/// `any_text` format: match zero or more tokens, excluding arbitrary text.
#[derive(Debug, Clone, Serialize)]
pub struct AnyTextFormat {
    pub excludes: Vec<String>,
}

/// A fixed literal string.
#[derive(Debug, Clone, Serialize)]
pub struct ConstStringFormat {
    pub value: String,
}

/// Text matching an xgrammar-compatible regular expression.
#[derive(Debug, Clone, Serialize)]
pub struct RegexFormat {
    pub pattern: String,
}

/// An optional child format.
#[derive(Debug, Clone, Serialize)]
pub struct OptionalFormat {
    pub content: Box<Format>,
}

/// One of several child formats.
#[derive(Debug, Clone, Serialize)]
pub struct OrFormat {
    pub elements: Vec<Format>,
}

/// Zero or more repetitions of a child format.
#[derive(Debug, Clone, Serialize)]
pub struct StarFormat {
    pub content: Box<Format>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn structural_tag_serializes_correctly() {
        let tag = StructuralTag {
            format: Format::Tag(TagFormat {
                begin: "<think>".to_string(),
                content: Box::new(Format::AnyTokens(AnyTokensFormat {
                    exclude_tokens: vec!["<eos>".to_string()],
                })),
                end: "</think>".to_string(),
            }),
        };

        let value = serde_json::to_value(&tag).unwrap();
        assert_eq!(value["type"], "structural_tag");
        assert_eq!(value["format"]["type"], "tag");
        assert_eq!(value["format"]["begin"], "<think>");
        assert_eq!(value["format"]["content"]["type"], "any_tokens");
    }

    #[test]
    fn any_text_serializes_correctly() {
        let format = Format::AnyText(AnyTextFormat {
            excludes: vec!["<tool_call>\n<function=".to_string()],
        });

        let value = serde_json::to_value(&format).unwrap();
        assert_eq!(value["type"], "any_text");
        assert_eq!(value["excludes"][0], "<tool_call>\n<function=");
    }

    #[test]
    fn sequence_serializes_correctly() {
        let format = Format::Sequence(SequenceFormat {
            elements: vec![Format::AnyText(AnyTextFormat { excludes: vec![] })],
        });

        let value = serde_json::to_value(&format).unwrap();
        assert_eq!(value["type"], "sequence");
        assert_eq!(value["elements"][0]["type"], "any_text");
    }

    #[test]
    fn triggered_tags_serializes_at_least_one_when_false() {
        let format = TriggeredTagsFormat {
            triggers: vec!["<fn=".to_string()],
            tags: vec![],
            at_least_one: false,
            stop_after_first: false,
        };

        let value = serde_json::to_value(&format).unwrap();
        assert_eq!(value["at_least_one"], false);
    }

    #[test]
    fn triggered_tags_includes_at_least_one_when_true() {
        let format = TriggeredTagsFormat {
            triggers: vec!["<fn=".to_string()],
            tags: vec![],
            at_least_one: true,
            stop_after_first: false,
        };

        let value = serde_json::to_value(&format).unwrap();
        assert_eq!(value["at_least_one"], true);
    }

    #[test]
    fn json_schema_serializes_default_style() {
        let format = JsonSchemaFormat {
            json_schema: json!(true),
            style: JsonSchemaStyle::Json,
        };

        let value = serde_json::to_value(&format).unwrap();
        assert_eq!(value["style"], "json");
    }

    #[test]
    fn json_schema_serializes_non_default_style() {
        let format = JsonSchemaFormat {
            json_schema: json!(true),
            style: JsonSchemaStyle::QwenXml,
        };

        let value = serde_json::to_value(&format).unwrap();
        assert_eq!(value["style"], "qwen_xml");
    }

    #[test]
    fn kimi_builders_serialize_open_array_items() {
        let parameters = json!({"type":"object", "required":["labels"],
            "properties":{"labels":{"type":"array", "maxItems":2}}});
        let tools = [crate::Tool {
            name: "record",
            parameters: &parameters,
        }];
        let k2 = serde_json::to_value(crate::kimi_k2::build(&tools, false, true, true).unwrap())
            .unwrap();
        let k3 = serde_json::to_value(
            crate::kimi_k3::build(
                &tools,
                true,
                true,
                Format::ConstString(ConstStringFormat {
                    value: String::new(),
                }),
                false,
            )
            .unwrap(),
        )
        .unwrap();
        let k2_leaf = &k2["format"]["elements"][1]["content"]["elements"][2];
        let k3_call = &k3["format"]["elements"][3]["content"]["tags"][0];
        let k3_leaf = &k3_call["content"]["elements"][2]["elements"][0]["content"];
        let expected = json!({"type":"array", "maxItems":2, "items":{}});
        assert_eq!(k2_leaf["json_schema"]["properties"]["labels"], expected);
        assert_eq!(k3_leaf["json_schema"], expected);
        for leaf in [k2_leaf, k3_leaf] {
            assert_eq!(leaf["type"], "json_schema");
            assert_eq!(leaf["style"], "json");
        }
    }

    #[test]
    fn kimi_k3_format_nodes_serialize_correctly() {
        let format = Format::Sequence(SequenceFormat {
            elements: vec![
                Format::Optional(OptionalFormat {
                    content: Box::new(Format::ConstString(ConstStringFormat {
                        value: "<|open|>response<|sep|>".to_string(),
                    })),
                }),
                Format::Star(StarFormat {
                    content: Box::new(Format::Or(OrFormat {
                        elements: vec![Format::Regex(RegexFormat {
                            pattern: "[0-9]+".to_string(),
                        })],
                    })),
                }),
            ],
        });

        let value = serde_json::to_value(format).unwrap();
        assert_eq!(value["elements"][0]["type"], "optional");
        assert_eq!(value["elements"][0]["content"]["type"], "const_string");
        assert_eq!(value["elements"][1]["type"], "star");
        assert_eq!(value["elements"][1]["content"]["type"], "or");
        assert_eq!(
            value["elements"][1]["content"]["elements"][0]["type"],
            "regex"
        );
    }
}
