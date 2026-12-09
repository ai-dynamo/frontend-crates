// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Re-exports upstream async-openai completion types and defines
// inference-serving extensions.

use std::collections::HashMap;
use std::pin::Pin;

use derive_builder::Builder;
use futures::Stream;
use serde::{Deserialize, Serialize};

use crate::error::OpenAIError;

use super::{
    ChatCompletionStreamOptions, CompletionFinishReason, CompletionUsage, Logprobs, Prompt, Stop,
};

/// Completion choice, carrying Dynamo's token-id extensions.
///
/// Owned rather than re-exported so the single `return_token_ids` request
/// flag can place BOTH token-id fields on the choice. That is where vLLM puts
/// them for `/v1/completions`, and it differs from chat, where
/// `prompt_token_ids` sits at the response root instead. The asymmetry is
/// deliberate: clients such as Speculators set only `return_token_ids` and
/// read `response.choices[0].prompt_token_ids`, so a uniform root placement
/// would break them. Every other field matches upstream
/// `async_openai::types::chat::Choice`.
#[derive(Debug, Deserialize, Serialize, Clone, PartialEq)]
#[cfg_attr(feature = "protocol-schema", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "protocol-schema", schema(as = dynamo_protocols::completion::Choice))]
pub struct Choice {
    pub text: String,
    pub index: u32,
    /// Generated token ids, when the request set `return_token_ids`.
    /// Streaming carries the per-chunk delta, never a running total.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_ids: Option<Vec<u32>>,
    /// Prompt token ids, returned under that same flag: vLLM has no separate
    /// request flag for them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_token_ids: Option<Vec<u32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "protocol-schema", schema(value_type = Option<crate::schema::Logprobs>))]
    pub logprobs: Option<Logprobs>,
    #[serde(skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "protocol-schema", schema(value_type = Option<crate::schema::CompletionFinishReason>))]
    pub finish_reason: Option<CompletionFinishReason>,
}

/// Completion response.
///
/// Owned only because `choices` must hold the extended [`Choice`] above.
/// Field for field identical to upstream
/// `async_openai::types::completions::CreateCompletionResponse`.
#[derive(Debug, Deserialize, Clone, PartialEq, Serialize)]
#[cfg_attr(feature = "protocol-schema", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "protocol-schema", schema(as = dynamo_protocols::completion::CreateCompletionResponse))]
pub struct CreateCompletionResponse {
    /// A unique identifier for the completion.
    pub id: String,
    pub choices: Vec<Choice>,
    /// The Unix timestamp (in seconds) of when the completion was created.
    pub created: u32,
    /// The model used for completion.
    pub model: String,
    /// This fingerprint represents the backend configuration that the model
    /// runs with.
    ///
    /// Can be used in conjunction with the `seed` request parameter to
    /// understand when backend changes have been made that might impact
    /// determinism.
    pub system_fingerprint: Option<String>,
    /// The object type, which is always "text_completion"
    pub object: String,
    #[cfg_attr(feature = "protocol-schema", schema(value_type = Option<crate::schema::CompletionUsage>))]
    pub usage: Option<CompletionUsage>,
}

/// Custom deserializer for the echo parameter that only accepts booleans.
/// Rejects integers and strings with clear error messages.
fn deserialize_echo_bool<'de, D>(deserializer: D) -> Result<Option<bool>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct StrictBoolVisitor;

    impl<'de> serde::de::Visitor<'de> for StrictBoolVisitor {
        type Value = Option<bool>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
            formatter.write_str("echo parameter to be a boolean (true or false) or null")
        }

        fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
        where
            D: serde::Deserializer<'de>,
        {
            deserializer.deserialize_any(BoolOnlyVisitor)
        }

        fn visit_none<E>(self) -> Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            Ok(None)
        }

        fn visit_unit<E>(self) -> Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            Ok(None)
        }
    }

    struct BoolOnlyVisitor;

    impl<'de> serde::de::Visitor<'de> for BoolOnlyVisitor {
        type Value = Option<bool>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
            formatter.write_str("echo parameter to be a boolean (true or false) or null")
        }

        fn visit_bool<E>(self, value: bool) -> Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            Ok(Some(value))
        }

        fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            Err(E::invalid_type(
                serde::de::Unexpected::Str(value),
                &"echo parameter to be a boolean (true or false) or null",
            ))
        }
    }

    deserializer.deserialize_option(StrictBoolVisitor)
}

/// Completion request with inference-serving extensions.
///
/// Extends upstream `CreateCompletionRequest` with:
/// - `prompt_embeds`: base64-encoded PyTorch tensor for pre-computed embeddings
/// - `echo`: strict bool validation (rejects integers/strings)
/// - `stream_options`: uses our extended `ChatCompletionStreamOptions` (with `continuous_usage_stats`)
#[derive(Clone, Serialize, Default, Debug, Builder, PartialEq)]
#[builder(name = "CreateCompletionRequestArgs")]
#[builder(pattern = "mutable")]
#[builder(setter(into, strip_option), default)]
#[builder(derive(Debug))]
#[builder(build_fn(error = "OpenAIError"))]
#[cfg_attr(feature = "protocol-schema", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "protocol-schema", schema(as = dynamo_protocols::completion::CreateCompletionRequest))]
pub struct CreateCompletionRequest {
    pub model: String,
    /// Text or token prompt; omitted input uses an empty prompt for embeds-only requests.
    #[cfg_attr(feature = "protocol-schema", schema(value_type = crate::schema::Prompt, required = false))]
    pub prompt: Prompt,
    /// Base64-encoded PyTorch tensor containing pre-computed embeddings.
    /// At least one of prompt or prompt_embeds is required.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_embeds: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub suffix: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<ChatCompletionStreamOptions>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<u8>,
    /// Echo back the prompt in addition to the completion.
    /// Strict bool validation -- rejects integers and strings.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[serde(default, deserialize_with = "deserialize_echo_bool")]
    pub echo: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<Stop>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub best_of: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logit_bias: Option<HashMap<String, serde_json::Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
}

// Track an omitted prompt separately from an explicit empty or null prompt.
#[derive(Deserialize)]
struct CompletionRequestInput {
    model: String,
    #[serde(default, deserialize_with = "deserialize_present_prompt")]
    prompt: Option<Prompt>,
    prompt_embeds: Option<String>,
    suffix: Option<String>,
    max_tokens: Option<u32>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    n: Option<u8>,
    stream: Option<bool>,
    stream_options: Option<ChatCompletionStreamOptions>,
    logprobs: Option<u8>,
    #[serde(default, deserialize_with = "deserialize_echo_bool")]
    echo: Option<bool>,
    stop: Option<Stop>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    best_of: Option<u8>,
    logit_bias: Option<HashMap<String, serde_json::Value>>,
    user: Option<String>,
    seed: Option<i64>,
}

fn deserialize_present_prompt<'de, D>(deserializer: D) -> Result<Option<Prompt>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Prompt::deserialize(deserializer).map(Some)
}

impl<'de> Deserialize<'de> for CreateCompletionRequest {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let input = CompletionRequestInput::deserialize(deserializer)?;
        let prompt = match input.prompt {
            Some(prompt) => prompt,
            None if input.prompt_embeds.is_some() => Prompt::default(),
            None => return Err(serde::de::Error::missing_field("prompt")),
        };
        Ok(Self {
            prompt,
            model: input.model,
            prompt_embeds: input.prompt_embeds,
            suffix: input.suffix,
            max_tokens: input.max_tokens,
            temperature: input.temperature,
            top_p: input.top_p,
            n: input.n,
            stream: input.stream,
            stream_options: input.stream_options,
            logprobs: input.logprobs,
            echo: input.echo,
            stop: input.stop,
            presence_penalty: input.presence_penalty,
            frequency_penalty: input.frequency_penalty,
            best_of: input.best_of,
            logit_bias: input.logit_bias,
            user: input.user,
            seed: input.seed,
        })
    }
}

/// Parsed server side events stream until an \[DONE\] is received from server.
pub type CompletionResponseStream =
    Pin<Box<dyn Stream<Item = Result<CreateCompletionResponse, OpenAIError>> + Send>>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completion_accepts_prompt_embeds_without_prompt() {
        let json = r#"{"model":"test_model","prompt_embeds":"c3ludGhldGljLWVtYmVkZGluZ3M="}"#;
        let request: CreateCompletionRequest = serde_json::from_str(json).unwrap();

        assert_eq!(request.prompt, Prompt::String(String::new()));
        assert_eq!(
            request.prompt_embeds.as_deref(),
            Some("c3ludGhldGljLWVtYmVkZGluZ3M=")
        );
        let restored: CreateCompletionRequest =
            serde_json::from_value(serde_json::to_value(&request).unwrap()).unwrap();
        assert_eq!(restored, request);
    }

    #[test]
    fn completion_prompt_defaults_match_the_builder() {
        let json = r#"{"model":"test_model","prompt_embeds":"synthetic"}"#;
        let request: CreateCompletionRequest = serde_json::from_str(json).unwrap();
        let built = CreateCompletionRequestArgs::default()
            .model("test_model")
            .prompt_embeds("synthetic")
            .build()
            .unwrap();

        assert_eq!(request, built);
    }

    #[test]
    fn completion_rejects_explicit_null_prompt() {
        let json = r#"{"model":"test_model","prompt":null,"prompt_embeds":"synthetic"}"#;

        assert!(serde_json::from_str::<CreateCompletionRequest>(json).is_err());
    }

    #[test]
    fn completion_requires_prompt_or_prompt_embeds() {
        for json in [
            r#"{"model":"test_model"}"#,
            r#"{"model":"test_model","prompt_embeds":null}"#,
        ] {
            let error = serde_json::from_str::<CreateCompletionRequest>(json).unwrap_err();
            assert!(error.to_string().contains("missing field `prompt`"));
        }

        let json = r#"{"model":"test_model","prompt":""}"#;
        let request: CreateCompletionRequest = serde_json::from_str(json).unwrap();
        assert_eq!(request.prompt, Prompt::String(String::new()));
    }

    #[test]
    fn completion_rejects_duplicate_prompt() {
        let json = r#"{"model":"test_model","prompt":"one","prompt":"two"}"#;
        let error = serde_json::from_str::<CreateCompletionRequest>(json).unwrap_err();
        assert!(error.to_string().contains("duplicate field `prompt`"));
    }

    #[test]
    fn echo_rejects_integer() {
        let json = r#"{"model": "test_model", "prompt": "test", "echo": 1}"#;
        let result: Result<CreateCompletionRequest, _> = serde_json::from_str(json);
        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(err_msg.contains("invalid type"));
        assert!(err_msg.contains("integer"));
        assert!(err_msg.contains("echo parameter"));
    }

    #[test]
    fn echo_rejects_string() {
        let json = r#"{"model": "test_model", "prompt": "test", "echo": "null"}"#;
        let result: Result<CreateCompletionRequest, _> = serde_json::from_str(json);
        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(err_msg.contains("invalid type"));
        assert!(err_msg.contains("string"));
        assert!(err_msg.contains("echo parameter"));
    }

    #[test]
    fn completion_choice_serializes_openai_shape() {
        use crate::types::{Choice, CompletionFinishReason};

        let choice = Choice {
            text: "hello".to_string(),
            index: 0,
            logprobs: None,
            finish_reason: Some(CompletionFinishReason::Stop),
            token_ids: None,
            prompt_token_ids: None,
        };

        let value = serde_json::to_value(choice).expect("serialize choice");

        assert_eq!(value["finish_reason"], "stop");
        assert_eq!(value["text"], "hello");
        for absent in ["token_ids", "prompt_token_ids"] {
            assert!(
                value.get(absent).is_none(),
                "{absent} should be omitted when the request did not opt in"
            );
        }
    }

    /// Both token-id fields sit on the completion choice, which is where vLLM
    /// puts them for `/v1/completions`; chat instead carries `prompt_token_ids`
    /// at the response root.
    #[test]
    fn completion_choice_round_trips_token_ids() {
        use crate::types::{Choice, CompletionFinishReason, CreateCompletionResponse};

        let choice = Choice {
            text: "hello".to_string(),
            index: 0,
            logprobs: None,
            finish_reason: Some(CompletionFinishReason::Stop),
            token_ids: Some(vec![4, 5, 6]),
            prompt_token_ids: Some(vec![1, 2]),
        };
        let response = CreateCompletionResponse {
            id: "cmpl_dummy".to_string(),
            choices: vec![choice],
            created: 0,
            model: "dummy-model".to_string(),
            system_fingerprint: None,
            object: "text_completion".to_string(),
            usage: None,
        };

        let value = serde_json::to_value(&response).expect("serialize response");
        let serialized = &value["choices"][0];
        assert_eq!(serialized["token_ids"], serde_json::json!([4, 5, 6]));
        assert_eq!(serialized["prompt_token_ids"], serde_json::json!([1, 2]));
        assert!(
            value.get("prompt_token_ids").is_none(),
            "completions keep prompt ids on the choice, never at the root"
        );

        let back: CreateCompletionResponse =
            serde_json::from_value(value).expect("deserialize response");
        assert_eq!(back.choices[0].token_ids, Some(vec![4, 5, 6]));
        assert_eq!(back.choices[0].prompt_token_ids, Some(vec![1, 2]));
    }

    #[test]
    fn completion_choice_accepts_payload_without_token_ids() {
        use crate::types::Choice;

        let legacy = serde_json::json!({
            "text": "hello",
            "index": 0,
            "finish_reason": "stop"
        });

        let choice: Choice = serde_json::from_value(legacy).expect("deserialize legacy choice");
        assert!(choice.token_ids.is_none());
        assert!(choice.prompt_token_ids.is_none());
    }

    #[test]
    fn stop_accepts_token_id_array() {
        let json = r#"{"model": "test_model", "prompt": [1, 2, 3], "stop": [32, 34]}"#;
        let request: CreateCompletionRequest = serde_json::from_str(json).unwrap();

        assert_eq!(request.stop, Some(Stop::TokenIdArray(vec![32, 34])));
    }

    #[test]
    fn stop_accepts_string_and_string_array() {
        let one_stop = r#"{"model": "test_model", "prompt": "hello", "stop": " The"}"#;
        let request: CreateCompletionRequest = serde_json::from_str(one_stop).unwrap();

        assert_eq!(request.stop, Some(Stop::String(" The".to_string())));

        let many_stops = r#"{"model": "test_model", "prompt": "hello", "stop": ["A", "B"]}"#;
        let request: CreateCompletionRequest = serde_json::from_str(many_stops).unwrap();

        assert_eq!(
            request.stop,
            Some(Stop::StringArray(vec!["A".to_string(), "B".to_string()]))
        );
    }

    #[test]
    fn stop_token_id_display_string_remains_string_stop() {
        let json = r#"{"model": "test_model", "prompt": [1, 2, 3], "stop": "token_id:576"}"#;
        let request: CreateCompletionRequest = serde_json::from_str(json).unwrap();

        assert_eq!(request.stop, Some(Stop::String("token_id:576".to_string())));

        let json = r#"{"model": "test_model", "prompt": [1, 2, 3], "stop": ["token_id:576"]}"#;
        let request: CreateCompletionRequest = serde_json::from_str(json).unwrap();

        assert_eq!(
            request.stop,
            Some(Stop::StringArray(vec!["token_id:576".to_string()]))
        );
    }

    #[test]
    fn builder_accepts_upstream_stop_configuration() {
        let upstream_stop = async_openai::types::chat::StopConfiguration::String("END".to_string());

        let request = CreateCompletionRequestArgs::default()
            .model("test_model")
            .prompt(Prompt::String("hello".to_string()))
            .stop(upstream_stop)
            .build()
            .unwrap();

        assert_eq!(request.stop, Some(Stop::String("END".to_string())));
    }

    #[test]
    fn stop_rejects_single_token_id() {
        let json = r#"{"model": "test_model", "prompt": [1, 2, 3], "stop": 576}"#;
        let result: Result<CreateCompletionRequest, _> = serde_json::from_str(json);

        assert!(result.is_err());
    }
}
