// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::OAIChatLikeRequest;
use anyhow::Result;
use minijinja::{Value, value::merge_maps};

#[derive(Debug, Clone, Copy)]
pub(super) enum EffortTemplate {
    GptOss,
    Glm,
    Beam,
    MuseGlimmer,
}

impl EffortTemplate {
    pub(super) fn detect(source: &str) -> Option<Self> {
        if source.contains("emit_default_thinking_effort")
            && super::formatters::template_references_variable(
                source,
                "emit_default_thinking_effort",
            )
        {
            return None;
        }
        if source.contains("{%- macro build_system_message() -%}")
            && source.contains(r#"{%- set reasoning_effort = "medium" %}"#)
            && source.contains(GPT_OSS_LINE)
        {
            Some(Self::GptOss)
        } else if source.starts_with("[gMASK]<sop>")
            && source.contains("<|system|>Reasoning Effort: {{ effective_reasoning_effort | capitalize }}")
            && [GLM52_DEFAULT, GLM53_DEFAULT].iter().any(|tag| source.contains(tag))
        {
            Some(Self::Glm)
        } else if source.contains("{%- macro build_system_message(builtin_tool_definitions) -%}")
            && source.contains("{%- set reasoning_effort = 512 %}")
            && source.contains(BEAM_LINE)
        {
            Some(Self::Beam)
        } else if source.contains("{%- macro render_reasoning() -%}")
            && source.contains("set rs = reasoning_strength if reasoning_strength is defined and reasoning_strength else 'high'")
            && source.contains(MUSE_CALL)
        {
            Some(Self::MuseGlimmer)
        } else {
            None
        }
    }

    // Called at executable Jinja tag boundaries, so quoted examples and raw blocks stay literal.
    pub(super) fn guarded_tag(self, source: &str) -> Option<(usize, String)> {
        let (block, end) = match self {
            Self::GptOss if source.starts_with(GPT_OSS_LINE) => (GPT_OSS_LINE, "{% endif %}"),
            Self::Beam if source.starts_with(BEAM_LINE) => (BEAM_LINE, "{% endif %}"),
            Self::Glm => {
                let tag = [GLM52_DEFAULT, GLM53_DEFAULT]
                    .into_iter()
                    .find(|tag| source.starts_with(tag))?;
                let replacement = tag.replace(
                    "else 'max'",
                    "else ('max' if emit_default_thinking_effort is not false else none)",
                );
                return Some((tag.len(), replacement));
            }
            Self::MuseGlimmer => {
                let rest = source.strip_prefix(MUSE_SEPARATOR)?.trim_start();
                let after = rest.strip_prefix(MUSE_CALL)?;
                (&source[..source.len() - after.len()], "{% endif -%}")
            }
            _ => return None,
        };
        Some((
            block.len(),
            format!("{{%- if emit_default_thinking_effort is not false %}}{block}{end}"),
        ))
    }

    pub(super) fn context(self, req: &dyn OAIChatLikeRequest, ctx: Value) -> Result<Value> {
        let args = req.chat_template_args();
        if crate::emit_default_thinking_effort(args)? {
            return Ok(ctx);
        }
        let key = match self {
            Self::MuseGlimmer => "reasoning_strength",
            _ => "reasoning_effort",
        };
        let native_effort = ctx.get_attr(key)?;
        let has_explicit_effort = match self {
            Self::MuseGlimmer => native_effort.is_true(),
            _ => !native_effort.is_undefined() && !native_effort.is_none(),
        };
        let explicit = has_explicit_effort
            .then_some(native_effort)
            .or_else(|| {
                req.reasoning_effort()
                    .filter(|effort| {
                        !(matches!(self, Self::Beam) && effort.as_str() == Some("none"))
                    })
                    .map(normalize_effort_override)
            })
            .or_else(|| {
                args?
                    .get("reasoning_effort")
                    .map(crate::python::template_value)
            });
        if let Some(effort) = explicit.filter(|v| !v.is_none() && !v.is_undefined()) {
            let overrides = Value::from_iter([
                ("emit_default_thinking_effort", Value::from(true)),
                (key, effort),
            ]);
            return Ok(merge_maps([ctx, overrides]));
        }
        Ok(ctx)
    }
}

const GPT_OSS_LINE: &str = r#"{{- "Reasoning: " + reasoning_effort + "\n\n" }}"#;
const BEAM_LINE: &str = r#"{{- "\n\nReasoning effort: " + (reasoning_effort | string) }}"#;
const GLM52_DEFAULT: &str = "{%- set effective_reasoning_effort = 'high' if reasoning_effort is defined and reasoning_effort == 'high' else 'max' -%}";
const GLM53_DEFAULT: &str = "{%- set effective_reasoning_effort = reasoning_effort if reasoning_effort is defined and reasoning_effort in ['low', 'high'] else 'max' -%}";
const MUSE_SEPARATOR: &str = r"{{- '\n\n' -}}";
const MUSE_CALL: &str = "{{- render_reasoning() -}}";

fn normalize_effort_override(effort: Value) -> Value {
    use minijinja::value::ValueKind;

    if !matches!(
        effort.kind(),
        ValueKind::Map | ValueKind::Seq | ValueKind::Iterable
    ) {
        return effort;
    }
    crate::python::template_json(&effort)
        .map(|json| crate::python::template_value(&json))
        .unwrap_or(effort)
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::collections::HashMap;

    use minijinja::Value;
    use serde_json::json;

    use crate::{ChatTemplate, ContextMixins, OAIChatLikeRequest, PromptFormatter};

    struct EffortRequest {
        effort: Option<Value>,
        args: HashMap<String, serde_json::Value>,
    }

    impl OAIChatLikeRequest for EffortRequest {
        fn model(&self) -> String {
            "test-model".to_string()
        }

        fn messages(&self) -> Value {
            Value::from_serialize(json!([{"role": "user", "content": "hi"}]))
        }

        fn reasoning_effort(&self) -> Option<Value> {
            self.effort.clone()
        }

        fn should_add_generation_prompt(&self) -> bool {
            true
        }

        fn chat_template_args(&self) -> Option<&HashMap<String, serde_json::Value>> {
            (!self.args.is_empty()).then_some(&self.args)
        }
    }

    struct OneShotEffortRequest {
        effort: RefCell<Option<Value>>,
        args: HashMap<String, serde_json::Value>,
    }

    impl OAIChatLikeRequest for OneShotEffortRequest {
        fn model(&self) -> String {
            "test-model".to_string()
        }

        fn messages(&self) -> Value {
            Value::from_serialize(json!([{"role": "user", "content": "hi"}]))
        }

        fn reasoning_effort(&self) -> Option<Value> {
            self.effort.borrow_mut().take()
        }

        fn should_add_generation_prompt(&self) -> bool {
            true
        }

        fn chat_template_args(&self) -> Option<&HashMap<String, serde_json::Value>> {
            (!self.args.is_empty()).then_some(&self.args)
        }
    }

    #[test]
    fn numeric_effort_overrides_normalize_before_tojson() {
        let beam_template = concat!(
            "{%- macro build_system_message(builtin_tool_definitions) -%}",
            "{%- if reasoning_effort is not defined -%}{%- set reasoning_effort = 512 %}{%- endif -%}",
            "{{- \"\\n\\nReasoning effort: \" + (reasoning_effort | string) }}",
            "|json={{ reasoning_effort | tojson }}",
            "{%- endmacro -%}",
            "{{- build_system_message([]) -}}"
        );
        let config: ChatTemplate =
            serde_json::from_value(json!({ "chat_template": beam_template })).unwrap();
        let PromptFormatter::OAI(beam) =
            PromptFormatter::from_parts(config, ContextMixins::default(), false).unwrap();

        let mut req = EffortRequest {
            effort: Some(Value::from_serialize(json!(32))),
            args: HashMap::from([("emit_default_thinking_effort".into(), json!(false))]),
        };
        assert_eq!(
            beam.render(&req).unwrap(),
            "\n\nReasoning effort: 32|json=32"
        );

        // Native 128-bit integer overrides survive in both default and arbitrary_precision builds.
        req.effort = Some(Value::from(18446744073709551617_u128));
        assert_eq!(
            beam.render(&req).unwrap(),
            "\n\nReasoning effort: 18446744073709551617|json=18446744073709551617"
        );

        // Caller-owned map in chat_template_args stays a map when native_effort wins.
        req.effort = None;
        req.args.insert(
            "reasoning_effort".into(),
            json!({"$serde_json::private::Number": "42"}),
        );
        assert_eq!(
            beam.render(&req).unwrap(),
            "\n\nReasoning effort: {'$serde_json::private::Number': '42'}|json={\"$serde_json::private::Number\": \"42\"}"
        );

        // MuseGlimmer reads fallback args["reasoning_effort"] under key "reasoning_strength":
        // genuine numbers normalize while caller-owned sentinel-shaped maps survive verbatim.
        let muse_template = concat!(
            "{%- macro render_reasoning() -%}",
            "{%- set rs = reasoning_strength if reasoning_strength is defined and reasoning_strength else 'high' -%}",
            "json={{ rs | tojson }}",
            "{%- endmacro -%}",
            "{{- '\\n\\n' -}}{{- render_reasoning() -}}"
        );
        let muse_config: ChatTemplate =
            serde_json::from_value(json!({ "chat_template": muse_template })).unwrap();
        let PromptFormatter::OAI(muse) =
            PromptFormatter::from_parts(muse_config, ContextMixins::default(), false).unwrap();

        let muse_num = EffortRequest {
            effort: None,
            args: HashMap::from([
                ("emit_default_thinking_effort".into(), json!(false)),
                ("reasoning_effort".into(), json!(32)),
            ]),
        };
        assert_eq!(muse.render(&muse_num).unwrap(), "\n\njson=32");

        let muse_map = EffortRequest {
            effort: None,
            args: HashMap::from([
                ("emit_default_thinking_effort".into(), json!(false)),
                (
                    "reasoning_effort".into(),
                    json!({"$serde_json::private::Number": "42"}),
                ),
            ]),
        };
        assert_eq!(
            muse.render(&muse_map).unwrap(),
            "\n\njson={\"$serde_json::private::Number\": \"42\"}"
        );

        // One-shot adapter: reasoning_effort() is read once, so fallback args["reasoning_effort"]
        // must not overwrite the selected top-level override.
        let one_shot_str = OneShotEffortRequest {
            effort: RefCell::new(Some(Value::from("high"))),
            args: HashMap::from([
                ("emit_default_thinking_effort".into(), json!(false)),
                ("reasoning_effort".into(), json!("low")),
            ]),
        };
        assert_eq!(muse.render(&one_shot_str).unwrap(), "\n\njson=\"high\"");

        let one_shot_num = OneShotEffortRequest {
            effort: RefCell::new(Some(Value::from_serialize(json!(32)))),
            args: HashMap::from([
                ("emit_default_thinking_effort".into(), json!(false)),
                ("reasoning_effort".into(), json!("low")),
            ]),
        };
        assert_eq!(muse.render(&one_shot_num).unwrap(), "\n\njson=32");
    }
}
