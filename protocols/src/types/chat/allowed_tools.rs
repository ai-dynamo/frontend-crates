// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fmt;

use serde::de::{self, IntoDeserializer};
use serde::{Deserialize, Serialize};
#[cfg(feature = "protocol-schema")]
use utoipa::{PartialSchema, ToSchema, openapi::RefOr};

use super::{
    ChatCompletionNamedToolChoice, ChatCompletionToolChoiceOption, ChatCompletionToolType,
    CreateChatCompletionRequest, FunctionName,
};

/// Public Chat Completions input with support for `allowed_tools`.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct CreateChatCompletionInput {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ChatCompletionInputToolChoice>,
    #[serde(flatten)]
    request: CreateChatCompletionRequest,
}

impl From<CreateChatCompletionRequest> for CreateChatCompletionInput {
    fn from(mut request: CreateChatCompletionRequest) -> Self {
        let tool_choice = request
            .tool_choice
            .take()
            .map(ChatCompletionInputToolChoice::Standard);
        Self {
            tool_choice,
            request,
        }
    }
}

impl CreateChatCompletionInput {
    /// Restore a standard choice or return the allowed-tools selection separately.
    ///
    /// With a selection, the request retains the full catalog and has no
    /// `tool_choice`. The serving layer must validate and apply the selection
    /// to enforce its mode and tool subset before dispatch.
    #[must_use = "apply any allowed-tools selection before dispatch"]
    pub fn into_parts(
        self,
    ) -> (
        CreateChatCompletionRequest,
        Option<ChatCompletionAllowedToolsSelection>,
    ) {
        let Self {
            tool_choice,
            mut request,
        } = self;
        match tool_choice {
            Some(ChatCompletionInputToolChoice::Allowed(
                ChatCompletionAllowedToolsChoice::AllowedTools { allowed_tools },
            )) => (request, Some(allowed_tools)),
            Some(ChatCompletionInputToolChoice::Standard(choice)) => {
                request.tool_choice = Some(choice);
                (request, None)
            }
            None => (request, None),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
#[cfg_attr(feature = "protocol-schema", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "protocol-schema", schema(as = dynamo_protocols::chat::ChatCompletionInputToolChoice))]
pub enum ChatCompletionInputToolChoice {
    Standard(ChatCompletionToolChoiceOption),
    Allowed(ChatCompletionAllowedToolsChoice),
}

impl<'de> Deserialize<'de> for ChatCompletionInputToolChoice {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ToolChoiceVisitor;

        impl<'de> de::Visitor<'de> for ToolChoiceVisitor {
            type Value = ChatCompletionInputToolChoice;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a tool choice string or a tool choice object with a type")
            }

            fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
                ChatCompletionToolChoiceOption::deserialize(value.into_deserializer())
                    .map(ChatCompletionInputToolChoice::Standard)
            }

            fn visit_map<M: de::MapAccess<'de>>(self, map: M) -> Result<Self::Value, M::Error> {
                #[derive(Deserialize)]
                #[serde(tag = "type", rename_all = "snake_case")]
                enum ObjectChoice {
                    Function {
                        function: FunctionName,
                    },
                    Custom {
                        custom: FunctionName,
                    },
                    AllowedTools {
                        allowed_tools: ChatCompletionAllowedToolsSelection,
                    },
                }

                use ChatCompletionInputToolChoice::{Allowed, Standard};
                use ChatCompletionToolChoiceOption::Named;

                Ok(
                    match ObjectChoice::deserialize(de::value::MapAccessDeserializer::new(map))? {
                        ObjectChoice::Function { function } => {
                            Standard(Named(ChatCompletionNamedToolChoice {
                                r#type: ChatCompletionToolType::Function,
                                function,
                            }))
                        }
                        ObjectChoice::Custom { custom } => {
                            Standard(Named(ChatCompletionNamedToolChoice {
                                r#type: ChatCompletionToolType::Custom,
                                function: custom,
                            }))
                        }
                        ObjectChoice::AllowedTools { allowed_tools } => {
                            Allowed(ChatCompletionAllowedToolsChoice::AllowedTools {
                                allowed_tools,
                            })
                        }
                    },
                )
            }
        }

        deserializer.deserialize_any(ToolChoiceVisitor)
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[cfg_attr(feature = "protocol-schema", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "protocol-schema", schema(as = dynamo_protocols::chat::ChatCompletionAllowedToolsChoice))]
pub enum ChatCompletionAllowedToolsChoice {
    AllowedTools {
        allowed_tools: ChatCompletionAllowedToolsSelection,
    },
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[cfg_attr(feature = "protocol-schema", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "protocol-schema", schema(as = dynamo_protocols::chat::ChatCompletionAllowedToolsSelection))]
pub struct ChatCompletionAllowedToolsSelection {
    pub mode: ChatCompletionAllowedToolsMode,
    /// The serving layer checks that the list is nonempty and is a subset of
    /// the request's tool catalog.
    pub tools: Vec<ChatCompletionAllowedTool>,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "protocol-schema", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "protocol-schema", schema(as = dynamo_protocols::chat::ChatCompletionAllowedToolsMode))]
pub enum ChatCompletionAllowedToolsMode {
    Auto,
    Required,
}

/// A tool reference in Chat Completions `allowed_tools`. This list supports
/// function references only, matching Dynamo's Chat Completions serving path.
#[non_exhaustive]
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[cfg_attr(feature = "protocol-schema", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "protocol-schema", schema(as = dynamo_protocols::chat::ChatCompletionAllowedTool))]
pub enum ChatCompletionAllowedTool {
    Function { function: FunctionName },
}

#[cfg(feature = "protocol-schema")]
impl PartialSchema for CreateChatCompletionInput {
    fn schema() -> RefOr<utoipa::openapi::Schema> {
        use utoipa::openapi::schema::{AnyOfBuilder, ObjectBuilder, Ref, Schema, Type};

        // The flattened request supplies the common fields. Replace its
        // tool_choice property because an intersection would keep the old restriction.
        // This requires CreateChatCompletionRequest to expose a top-level object
        // with its fields inline. Falling back would omit allowed_tools from OpenAPI.
        let RefOr::T(Schema::Object(mut request)) = CreateChatCompletionRequest::schema() else {
            unreachable!("CreateChatCompletionRequest has an object schema");
        };
        request.properties.insert(
            "tool_choice".into(),
            AnyOfBuilder::new()
                .item(Ref::from_schema_name(ChatCompletionInputToolChoice::name()))
                .item(ObjectBuilder::new().schema_type(Type::Null))
                .into(),
        );
        Schema::Object(request).into()
    }
}

#[cfg(feature = "protocol-schema")]
impl ToSchema for CreateChatCompletionInput {
    fn name() -> std::borrow::Cow<'static, str> {
        "dynamo_protocols.chat.CreateChatCompletionInput".into()
    }

    fn schemas(schemas: &mut Vec<(String, RefOr<utoipa::openapi::Schema>)>) {
        CreateChatCompletionRequest::schemas(schemas);
        schemas.push((
            ChatCompletionInputToolChoice::name().into_owned(),
            ChatCompletionInputToolChoice::schema(),
        ));
        ChatCompletionInputToolChoice::schemas(schemas);
    }
}
