// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Load and select prompt formatters from already-local model assets.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};

use crate::{
    ChatTemplate, ChatTemplateValue, ContextMixins, PromptFormatter, kimi_k3_formatter_for,
    mistral::MistralFormatter, native_formatter_for, qwen4_formatter_for,
};

/// A standalone HF template. A custom template can be supplied as either form.
#[derive(Debug, Clone)]
pub enum ChatTemplateFile {
    Jinja(PathBuf),
    Json(PathBuf),
}

impl ChatTemplateFile {
    /// Prefer the standalone Jinja source to the JSON wrapper. An existing
    /// file is selected even if reading or parsing it later fails.
    pub fn discover(directory: &Path) -> Option<Self> {
        let jinja = directory.join("chat_template.jinja");
        if jinja.exists() {
            return Some(Self::Jinja(jinja));
        }
        let json = directory.join("chat_template.json");
        json.exists().then_some(Self::Json(json))
    }

    fn load(&self) -> Result<ChatTemplateValue> {
        let path = match self {
            Self::Jinja(path) | Self::Json(path) => path,
        };
        let text = read_model_file(path)?;
        if matches!(self, Self::Jinja(_)) {
            return Ok(ChatTemplateValue(either::Left(text)));
        }
        let wrapper: serde_json::Value = serde_json::from_str(&text)
            .with_context(|| format!("Failed to parse '{}' as JSON", path.display()))?;
        let template = wrapper.get("chat_template").with_context(|| {
            format!(
                "'{}' does not contain a 'chat_template' field",
                path.display()
            )
        })?;
        serde_json::from_value(template.clone()).with_context(|| {
            format!(
                "Failed to deserialize 'chat_template' in '{}'",
                path.display()
            )
        })
    }
}

/// Load template config and added-token spellings, then apply an explicitly
/// selected standalone template if one was supplied.
pub fn load_hf_template(
    tokenizer_config: &Path,
    tokenizer: Option<&Path>,
    standalone_template: Option<&ChatTemplateFile>,
) -> Result<ChatTemplate> {
    let mut text = read_model_file(tokenizer_config)?;
    let mut config =
        parse_tokenizer_config(&mut text, standalone_template.is_some()).inspect_err(|error| {
            dynamo_tokenizers::log_json_err(&tokenizer_config.display().to_string(), &text, error)
        })?;
    if let Some(path) = tokenizer {
        config = config
            .with_tokenizer_json(&read_model_file(path)?)
            .with_context(|| format!("added_tokens in '{}'", path.display()))?;
    }
    if let Some(template) = standalone_template {
        config.chat_template = Some(template.load()?);
    }
    Ok(config)
}

fn parse_tokenizer_config(
    text: &mut String,
    skip_embedded_template: bool,
) -> serde_json::Result<ChatTemplate> {
    if skip_embedded_template {
        #[derive(serde::Deserialize)]
        struct EmbeddedTemplate<'a> {
            #[serde(borrow)]
            chat_template: Option<&'a serde_json::value::RawValue>,
        }

        if let Some(template) = serde_json::from_str::<EmbeddedTemplate<'_>>(text)?.chat_template {
            // RawValue borrows the exact value from this string. Mask only that
            // slice, then let the normal decoder validate the remaining settings.
            let raw = template.get();
            let start = raw.as_ptr().addr() - text.as_ptr().addr();
            text.replace_range(start..start + raw.len(), "null");
        }
    }
    serde_json::from_str(text)
}

fn read_model_file(path: &Path) -> Result<String> {
    std::fs::read_to_string(path).with_context(|| format!("fs:read_to_string '{}'", path.display()))
}

/// Which path was selected, independent of which parser or tool policy the
/// caller uses. In particular Kimi K3's format can be identified without reading
/// the display name a second time, and Qwen4's without reading the model type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum FormatterKind {
    MistralTekken,
    KimiK3,
    Qwen4,
    Native,
    HuggingFace,
}

/// Shared formatter selection inputs. Asset verification, downloads, and the
/// decision to use a Tekken tokenizer are the caller's responsibility.
#[derive(Default)]
#[non_exhaustive]
pub struct FormatterSelection<'a> {
    pub model_type: Option<&'a str>,
    pub display_name: &'a str,
    pub tekken: Option<(u32, Option<&'a serde_json::Value>)>,
    pub exclude_tools_when_tool_choice_none: bool,
}

impl FormatterSelection<'_> {
    /// Try eligible Tekken, Kimi K3, Qwen4, and the native registry before
    /// reading the fallback HF template. An explicit model type wins over the name.
    /// The native paths never call `load_hf`: a host that accepts a custom
    /// template checks the returned kind and rejects the template itself.
    pub fn select(
        self,
        load_hf: impl FnOnce() -> Result<(ChatTemplate, ContextMixins)>,
    ) -> Result<(PromptFormatter, FormatterKind)> {
        if let Some((version, settings)) = self.tekken {
            return Ok((
                PromptFormatter::OAI(Arc::new(MistralFormatter::new(version, settings)?)),
                FormatterKind::MistralTekken,
            ));
        }
        let model_type = self
            .model_type
            .filter(|s| !s.is_empty())
            .map(str::to_lowercase);
        let display_name = self.display_name.to_lowercase();
        let exclude_tools = self.exclude_tools_when_tool_choice_none;
        if let Some(formatter) = kimi_k3_formatter_for(&model_type, &display_name, exclude_tools) {
            return Ok((formatter, FormatterKind::KimiK3));
        }
        if let Some(formatter) = qwen4_formatter_for(&model_type, exclude_tools) {
            return Ok((formatter, FormatterKind::Qwen4));
        }
        if let Some(formatter) = native_formatter_for(&model_type, &display_name) {
            return Ok((formatter, FormatterKind::Native));
        }
        let (template, context) = load_hf()?;
        Ok((
            PromptFormatter::from_parts(template, context, exclude_tools)?,
            FormatterKind::HuggingFace,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standalone_template_precedence() {
        let dir = tempfile::tempdir().unwrap();
        let files = dir.path();
        let base = files.join("tokenizer_config.json");
        let wrapped = files.join("chat_template.json");
        let jinja = files.join("chat_template.jinja");
        std::fs::write(&base, r#"{"chat_template":"embedded"}"#).unwrap();
        let template = |selected: Option<&ChatTemplateFile>| {
            let output = load_hf_template(&base, None, selected)
                .unwrap()
                .chat_template
                .unwrap();
            output.0.left().unwrap()
        };
        assert_eq!(template(None), "embedded");
        std::fs::write(&wrapped, r#"{"chat_template":"wrapped"}"#).unwrap();
        assert_eq!(
            template(ChatTemplateFile::discover(files).as_ref()),
            "wrapped"
        );
        std::fs::write(&jinja, "standalone").unwrap();
        assert_eq!(
            template(ChatTemplateFile::discover(files).as_ref()),
            "standalone"
        );
        let custom = ChatTemplateFile::Json(wrapped.clone());
        assert_eq!(template(Some(&custom)), "wrapped");
        std::fs::write(wrapped, "{}").unwrap();
        assert!(load_hf_template(&base, None, Some(&custom)).is_err());
    }

    #[test]
    fn standalone_ignores_only_the_unused_embedded_template() {
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("tokenizer_config.json");
        let template = dir.path().join("chat_template.jinja");
        std::fs::write(&template, "standalone").unwrap();
        let standalone = ChatTemplateFile::Jinja(template);
        for invalid_embedded in [serde_json::json!({"default": "old"}), serde_json::json!(42)] {
            let text = serde_json::json!({"bos_token": "<s>", "chat_template": invalid_embedded});
            std::fs::write(&config, text.to_string()).unwrap();
            assert!(load_hf_template(&config, None, None).is_err());
            let chosen = load_hf_template(&config, None, Some(&standalone)).unwrap();
            assert_eq!(chosen.bos_tok().as_deref(), Some("<s>"));
            assert_eq!(
                chosen.chat_template.unwrap().0.left().unwrap(),
                "standalone"
            );
        }

        std::fs::write(&config, r#"{"chat_template":42,"add_bos_token":"invalid"}"#).unwrap();
        assert!(load_hf_template(&config, None, Some(&standalone)).is_err());
    }

    #[test]
    fn standalone_does_not_decode_unrelated_metadata() {
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("tokenizer_config.json");
        let template = dir.path().join("chat_template.jinja");
        std::fs::write(&template, "standalone").unwrap();
        let standalone = ChatTemplateFile::Jinja(template);
        let nested = format!("{}null{}", "[".repeat(130), "]".repeat(130));
        for metadata in [nested.as_str(), "1e999"] {
            let text = format!(
                r#"{{"bos_token":"embedded","chat_template":"embedded","review_metadata":{metadata}}}"#
            );
            std::fs::write(&config, text).unwrap();
            assert!(load_hf_template(&config, None, None).is_ok());
            let chosen = load_hf_template(&config, None, Some(&standalone)).unwrap();
            assert_eq!(chosen.bos_tok().as_deref(), Some("embedded"));
            assert_eq!(
                chosen.chat_template.unwrap().0.left().unwrap(),
                "standalone"
            );
        }
    }

    #[test]
    fn loads_special_token_spellings_from_tokenizer_file() {
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("tokenizer_config.json");
        let tokenizer = dir.path().join("tokenizer.json");
        std::fs::write(&config, r#"{"chat_template":"embedded"}"#).unwrap();
        std::fs::write(
            &tokenizer,
            r#"{"added_tokens":[{"content":"<|asset_only|>","special":true,"lstrip":false,"rstrip":false,"single_word":false,"normalized":false}]}"#,
        )
        .unwrap();
        let config = load_hf_template(&config, Some(&tokenizer), None).unwrap();
        assert_eq!(
            config.added_token_spellings(),
            [("<|asset_only|>".into(), true)]
        );
    }

    #[test]
    fn native_selection_is_lazy_and_model_type_is_authoritative() {
        let skip_hf = || panic!("native formats must not read an HF template");
        let select = FormatterSelection {
            model_type: Some("KIMI_K31"),
            display_name: "other",
            ..Default::default()
        };
        assert_eq!(select.select(skip_hf).unwrap().1, FormatterKind::KimiK3);
        let select = FormatterSelection {
            display_name: "Kimi-K3",
            ..Default::default()
        };
        assert_eq!(select.select(skip_hf).unwrap().1, FormatterKind::KimiK3);
        let select = FormatterSelection {
            model_type: Some("ergo"),
            display_name: "Kimi-K3",
            ..Default::default()
        };
        assert_eq!(select.select(skip_hf).unwrap().1, FormatterKind::Native);
        let select = FormatterSelection {
            model_type: Some("Qwen4_MoE"),
            display_name: "Kimi-K3",
            ..Default::default()
        };
        assert_eq!(select.select(skip_hf).unwrap().1, FormatterKind::Qwen4);
        let select = FormatterSelection {
            model_type: Some("qwen3"),
            display_name: "Kimi-K3",
            ..Default::default()
        };
        assert_eq!(
            select
                .select(|| Ok((
                    serde_json::from_value(serde_json::json!({"chat_template":"hf"}))?,
                    ContextMixins::default(),
                )))
                .unwrap()
                .1,
            FormatterKind::HuggingFace,
        );
        let select = FormatterSelection {
            model_type: Some("kimi_k31"),
            tekken: Some((13, None)),
            ..Default::default()
        };
        assert_eq!(
            select.select(skip_hf).unwrap().1,
            FormatterKind::MistralTekken
        );
    }
}
