// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use dynamo_parsers::tool_calling::jail::{
    Annotated, JailedStream, apply_tool_calling_jail,
    apply_tool_calling_jail_with_guided_streaming, apply_tool_calling_jail_with_reasoning_parser,
};
use dynamo_protocols::types::{
    ChatChoiceStream, ChatCompletionStreamResponseDelta, ChatCompletionToolChoiceOption,
    CompletionUsage, CreateChatCompletionStreamResponse, FinishReason, Role,
};

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_protocols::types::{ChatChoiceLogprobs, ChatCompletionTokenLogprob};
    use futures::StreamExt;
    use futures::stream;

    fn dsml_chunk_with_metadata(
        text: &str,
        reasoning: Option<&str>,
        finish_reason: Option<FinishReason>,
    ) -> Annotated<CreateChatCompletionStreamResponse> {
        let mut chunk = test_utils::create_mock_response_chunk(text.to_string(), 0);
        let choice = &mut chunk.data.as_mut().unwrap().choices[0];
        choice.delta.reasoning_content = reasoning.map(str::to_string);
        choice.finish_reason = finish_reason;
        let token = ChatCompletionTokenLogprob {
            token: text.to_string(),
            logprob: -0.5,
            token_id: Some(42),
            bytes: Some(text.as_bytes().to_vec()),
            top_logprobs: Vec::new(),
        };
        choice.logprobs = Some(ChatChoiceLogprobs {
            content: Some(vec![token.clone()]),
            refusal: Some(vec![token]),
        });
        chunk
    }

    fn assert_logprob_records(expected: &[ChatChoiceLogprobs], choices: &[&ChatChoiceStream]) {
        for is_refusal in [false, true] {
            let actual_tokens: Vec<_> = choices
                .iter()
                .filter_map(|choice| choice.logprobs.as_ref())
                .flat_map(|lp| if is_refusal { &lp.refusal } else { &lp.content })
                .flatten()
                .collect();
            let expected_tokens: Vec<_> = expected
                .iter()
                .flat_map(|lp| if is_refusal { &lp.refusal } else { &lp.content })
                .flatten()
                .collect();
            assert_eq!(actual_tokens, expected_tokens);
        }
    }

    #[tokio::test]
    async fn test_dsml_partial_separator_preserves_logprobs() {
        let chunks: Vec<_> = ["Hello", "\n\n", "world"]
            .into_iter()
            .map(|text| dsml_chunk_with_metadata(text, None, None))
            .collect();
        let expected: Vec<_> = chunks
            .iter()
            .map(|chunk| {
                chunk.data.as_ref().unwrap().choices[0]
                    .logprobs
                    .clone()
                    .unwrap()
            })
            .collect();
        let results: Vec<_> = JailedStream::builder()
            .tool_call_parser("deepseek_v4")
            .build()
            .apply_with_finish_reason(stream::iter(chunks))
            .collect()
            .await;
        let choices: Vec<_> = results
            .iter()
            .flat_map(|chunk| &chunk.data.as_ref().unwrap().choices)
            .collect();
        assert_logprob_records(&expected, &choices);
        assert_eq!(test_utils::reconstruct_content(&results), "Hello\n\nworld");
    }

    #[tokio::test]
    async fn test_dsml_partial_separator_preserves_reasoning_at_eof() {
        let chunks = vec![dsml_chunk_with_metadata(
            "\n\n",
            Some("thinking"),
            Some(FinishReason::Stop),
        )];
        let results: Vec<_> = JailedStream::builder()
            .tool_call_parser("deepseek_v4")
            .build()
            .apply_with_finish_reason(stream::iter(chunks))
            .collect()
            .await;
        assert_eq!(test_utils::reconstruct_content(&results), "\n\n");
        let choices: Vec<_> = results
            .iter()
            .flat_map(|chunk| &chunk.data.as_ref().unwrap().choices)
            .collect();
        assert_eq!(choices.len(), 1);
        assert_eq!(
            choices[0].delta.reasoning_content.as_deref(),
            Some("thinking")
        );
        assert_eq!(choices[0].finish_reason, Some(FinishReason::Stop));
        assert!(choices[0].logprobs.is_some());
    }

    #[tokio::test]
    async fn test_dsml_contentless_metadata_keeps_source_order() {
        for is_jailed in [false, true] {
            for has_followup in [true, false] {
                let mut reasoning = dsml_chunk_with_metadata(
                    "thinking",
                    Some("thinking"),
                    (!has_followup).then_some(FinishReason::Stop),
                );
                reasoning.data.as_mut().unwrap().choices[0].delta.content = None;
                let initial = if is_jailed {
                    "<｜DSML｜tool_calls><｜DSML｜invoke name=\"test\">"
                } else {
                    "\n\n"
                };
                let mut chunks = vec![
                    dsml_chunk_with_metadata(initial, Some("first"), None),
                    reasoning,
                ];
                if has_followup {
                    chunks.push(dsml_chunk_with_metadata(
                        if is_jailed {
                            "</｜DSML｜invoke></｜DSML｜tool_calls>"
                        } else {
                            "world"
                        },
                        None,
                        Some(FinishReason::Stop),
                    ));
                }
                let expected: Vec<_> = chunks
                    .iter()
                    .map(|chunk| {
                        chunk.data.as_ref().unwrap().choices[0]
                            .logprobs
                            .clone()
                            .unwrap()
                    })
                    .collect();
                let results: Vec<_> = JailedStream::builder()
                    .tool_call_parser("deepseek_v4")
                    .build()
                    .apply_with_finish_reason(stream::iter(chunks))
                    .collect()
                    .await;
                let choices: Vec<_> = results
                    .iter()
                    .flat_map(|chunk| &chunk.data.as_ref().unwrap().choices)
                    .collect();
                assert_logprob_records(&expected, &choices);
                assert_eq!(
                    test_utils::reconstruct_content(&results),
                    if is_jailed {
                        ""
                    } else if has_followup {
                        "\n\nworld"
                    } else {
                        "\n\n"
                    }
                );
                assert_eq!(
                    choices
                        .iter()
                        .filter_map(|choice| choice.delta.reasoning_content.as_deref())
                        .collect::<String>(),
                    "firstthinking"
                );
                assert_eq!(
                    choices.last().unwrap().finish_reason,
                    Some(if is_jailed && has_followup {
                        FinishReason::ToolCalls
                    } else {
                        FinishReason::Stop
                    })
                );
                assert!(
                    choices[..choices.len() - 1]
                        .iter()
                        .all(|choice| choice.finish_reason.is_none())
                );
            }
        }
    }

    #[tokio::test]
    async fn test_reserved_partial_marker_terminal_metadata() {
        let marker = "<|close|>mes";
        for finish in [FinishReason::Length, FinishReason::Stop] {
            for has_reasoning in [true, false] {
                let initial = dsml_chunk_with_metadata(marker, None, None);
                let mut terminal = dsml_chunk_with_metadata(
                    "terminal",
                    has_reasoning.then_some("thinking"),
                    Some(finish),
                );
                let choice = &mut terminal.data.as_mut().unwrap().choices[0];
                choice.delta.content = None;
                choice.delta.role = (!has_reasoning).then_some(Role::Assistant);
                let chunks = vec![initial, terminal];
                let expected: Vec<_> = chunks
                    .iter()
                    .skip(usize::from(finish == FinishReason::Length))
                    .map(|chunk| {
                        chunk.data.as_ref().unwrap().choices[0]
                            .logprobs
                            .clone()
                            .unwrap()
                    })
                    .collect();
                let results: Vec<_> = JailedStream::builder()
                    .tool_call_parser("kimi_k3")
                    .build()
                    .apply_with_finish_reason(stream::iter(chunks))
                    .collect()
                    .await;
                let choices: Vec<_> = results
                    .iter()
                    .flat_map(|chunk| &chunk.data.as_ref().unwrap().choices)
                    .collect();
                assert_logprob_records(&expected, &choices);
                assert_eq!(
                    test_utils::reconstruct_content(&results),
                    if finish == FinishReason::Length {
                        ""
                    } else {
                        marker
                    }
                );
                assert_eq!(choices.last().unwrap().finish_reason, Some(finish));
                assert!(
                    choices[..choices.len() - 1]
                        .iter()
                        .all(|choice| choice.finish_reason.is_none())
                );
            }
        }
    }

    #[tokio::test]
    async fn kimi_k3_jail_preserves_text_after_literal_response_frame_in_argument() {
        let input_chunks = [
            "<|open|>tools<|sep|><|open|>call tool=\"lookup\" index=\"1\"<|sep|><",
            "|open|>argument key=\"q\" type=\"string\"<|sep|><|close|>argument<|s",
            "ep|><|open|>response<|sep|>literal<|close|>response<|sep|>after<",
            "|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|>",
        ];
        let input = input_chunks.concat();
        let (direct_calls, direct_text) =
            dynamo_parsers::tool_calling::parsers::detect_and_parse_tool_call_with_recovery(
                &input,
                Some("kimi_k3"),
                None,
            )
            .await
            .unwrap();
        assert!(direct_calls.is_empty());
        assert_eq!(direct_text.as_deref(), Some("literal"));

        let mut chunks: Vec<_> = input_chunks
            .into_iter()
            .map(|text| test_utils::create_mock_response_chunk(text.to_string(), 0))
            .collect();
        chunks.last_mut().unwrap().data.as_mut().unwrap().choices[0].finish_reason =
            Some(FinishReason::Stop);

        let results: Vec<_> = JailedStream::builder()
            .tool_call_parser("kimi_k3")
            .build()
            .apply_with_finish_reason(stream::iter(chunks))
            .collect()
            .await;
        let choices: Vec<_> = results
            .iter()
            .flat_map(|chunk| &chunk.data.as_ref().unwrap().choices)
            .collect();

        assert_eq!(test_utils::reconstruct_content(&results), "literalafter");
        assert!(
            choices
                .iter()
                .all(|choice| choice.delta.tool_calls.is_none())
        );
        assert_eq!(
            choices.last().unwrap().finish_reason,
            Some(FinishReason::Stop)
        );
    }

    #[tokio::test]
    async fn test_reserved_partial_marker_defers_contentless_metadata() {
        let marker = "<|close|>mes";
        for finish in [FinishReason::Length, FinishReason::Stop] {
            for continuation in [None, Some(" world"), Some("sage"), Some("sage<|sep|>")] {
                let mut reasoning = dsml_chunk_with_metadata("thinking", Some("thinking"), None);
                reasoning.data.as_mut().unwrap().choices[0].delta.content = None;
                let mut chunks = vec![dsml_chunk_with_metadata(marker, None, None), reasoning];
                if let Some(text) = continuation {
                    chunks.push(dsml_chunk_with_metadata(text, None, None));
                }
                let mut terminal = dsml_chunk_with_metadata("terminal", None, Some(finish));
                terminal.data.as_mut().unwrap().choices[0].delta.content = None;
                terminal.data.as_mut().unwrap().choices[0].delta.role = None;
                chunks.push(terminal);
                // A limit inside the marker drops its text records, never contentless ones.
                let truncated =
                    finish == FinishReason::Length && matches!(continuation, None | Some("sage"));
                let last = chunks.len() - 1;
                let expected: Vec<_> = chunks
                    .iter()
                    .enumerate()
                    .filter(|(index, _)| !truncated || *index == 1 || *index == last)
                    .map(|(_, chunk)| {
                        chunk.data.as_ref().unwrap().choices[0]
                            .logprobs
                            .clone()
                            .unwrap()
                    })
                    .collect();
                let results: Vec<_> = JailedStream::builder()
                    .tool_call_parser("kimi_k3")
                    .build()
                    .apply_with_finish_reason(stream::iter(chunks))
                    .collect()
                    .await;
                let choices: Vec<_> = results
                    .iter()
                    .flat_map(|chunk| &chunk.data.as_ref().unwrap().choices)
                    .collect();
                assert_logprob_records(&expected, &choices);
                let expected_text = match (continuation, finish) {
                    (Some(" world"), _) => format!("{marker} world"),
                    (None, FinishReason::Stop) => marker.to_string(),
                    (Some("sage"), FinishReason::Stop) => format!("{marker}sage"),
                    _ => String::new(),
                };
                assert_eq!(test_utils::reconstruct_content(&results), expected_text);
                assert_eq!(choices.last().unwrap().finish_reason, Some(finish));
            }
        }
    }

    #[tokio::test]
    async fn test_held_text_records_stay_aligned() {
        let chunk = |text: Option<&str>, tokens: &[&str]| {
            let mut chunk =
                test_utils::create_mock_response_chunk(text.unwrap_or_default().to_string(), 0);
            let choice = &mut chunk.data.as_mut().unwrap().choices[0];
            if text.is_none() {
                choice.delta.role = None;
                choice.delta.content = None;
                choice.delta.reasoning_content = Some("thinking".to_string());
            }
            let records = tokens
                .iter()
                .map(|token| ChatCompletionTokenLogprob {
                    token: token.to_string(),
                    logprob: -0.5,
                    token_id: None,
                    bytes: Some(token.as_bytes().to_vec()),
                    top_logprobs: Vec::new(),
                })
                .collect();
            choice.logprobs = Some(ChatChoiceLogprobs {
                content: Some(records),
                refusal: None,
            });
            chunk
        };
        let k3_last = || {
            let mut last = chunk(Some("x<|close|>mes"), &["x", "<|close|>", "mes"]);
            last.data.as_mut().unwrap().choices[0].finish_reason = Some(FinishReason::Length);
            last
        };
        let k3_call = concat!(
            "<|open|>tools<|sep|><|open|>call tool=\"calc\" index=\"1\"<|sep|>",
            "<|open|>argument key=\"x\" type=\"number\"<|sep|>323<|close|>argument<|sep|>",
            "<|close|>call<|sep|><|close|>tools<|sep|>"
        );
        let call_then_marker = format!("{k3_call}<|close|>mes");
        let cases = [
            (
                "deepseek_v4",
                vec![
                    chunk(Some("A\n\n"), &["A", "\n\n"]),
                    chunk(None, &["r"]),
                    chunk(Some("B\n"), &["B", "\n"]),
                    chunk(Some("C"), &["C"]),
                ],
                vec!["A", "\n\n", "r", "B", "\n", "C"],
            ),
            (
                "kimi_k3",
                vec![
                    chunk(Some("<|close|>mes"), &["<|close|>", "mes"]),
                    chunk(None, &["thinking"]),
                    k3_last(),
                ],
                vec!["<|close|>", "mes", "thinking", "x"],
            ),
            (
                // The completed call's emission already carries its trailing marker's records.
                "kimi_k3",
                vec![
                    chunk(Some(&call_then_marker), &[k3_call, "<|close|>", "mes"]),
                    k3_last(),
                ],
                vec![k3_call, "<|close|>", "mes", "x"],
            ),
        ];
        for (parser, chunks, expected) in cases {
            let results: Vec<_> = JailedStream::builder()
                .tool_call_parser(parser)
                .build()
                .apply_with_finish_reason(stream::iter(chunks))
                .collect()
                .await;
            let choices: Vec<_> = results
                .iter()
                .flat_map(|chunk| &chunk.data.as_ref().unwrap().choices)
                .collect();
            let tokens = |choice: &ChatChoiceStream| -> Vec<String> {
                choice
                    .logprobs
                    .iter()
                    .flat_map(|lp| lp.content.iter().flatten())
                    .map(|record| record.token.clone())
                    .collect()
            };
            let all: Vec<_> = choices.iter().flat_map(|choice| tokens(choice)).collect();
            assert_eq!(all, expected, "parser={parser}");
            // A call emission owns its whole chunk's records; check text emissions.
            for choice in choices
                .iter()
                .filter(|choice| choice.delta.tool_calls.is_none())
            {
                if let Some(dynamo_protocols::types::ChatCompletionMessageContent::Text(text)) =
                    &choice.delta.content
                {
                    // Records may lead held text, but never cover another chunk's text.
                    let covered: String = tokens(choice)
                        .into_iter()
                        .filter(|token| !["r", "thinking"].contains(&token.as_str()))
                        .collect();
                    assert!(text.ends_with(&covered), "parser={parser} text={text:?}");
                }
            }
        }
    }

    #[tokio::test]
    async fn test_dsml_split_metadata_has_one_owner() {
        let invoke = "<｜DSML｜invoke name=\"test\"></｜DSML｜invoke>";
        let end = "</｜DSML｜tool_calls>";
        let complete = format!("Text.\n\n<｜DSML｜tool_calls>{invoke}{end} tail");
        let partial_rest = format!("｜DSML｜tool_calls>{invoke}{end} tail");
        let bare = format!("Text.\n\n{invoke}");
        let cases = vec![
            vec![complete.as_str()],
            vec!["Text.\n\n", "<", partial_rest.as_str()],
            vec!["\n\n", "<", partial_rest.as_str()],
            vec!["Text.\n\n<", "ordinary"],
            vec!["Text.\n\n<"],
            vec!["Text", ".\n\n", "<", partial_rest.as_str()],
            vec![bare.as_str()],
        ];
        for parts in cases {
            let chunks: Vec<_> = parts
                .iter()
                .map(|part| dsml_chunk_with_metadata(part, None, None))
                .collect();
            let expected: Vec<_> = chunks
                .iter()
                .map(|chunk| {
                    chunk.data.as_ref().unwrap().choices[0]
                        .logprobs
                        .clone()
                        .unwrap()
                })
                .collect();
            let mut chunks = chunks;
            let mut terminal = test_utils::create_final_response_chunk(0);
            terminal.data.as_mut().unwrap().choices[0]
                .delta
                .reasoning_content = Some("done".to_string());
            chunks.push(terminal);
            let results: Vec<_> = JailedStream::builder()
                .tool_call_parser("deepseek_v4")
                .build()
                .apply_with_finish_reason(stream::iter(chunks))
                .collect()
                .await;
            let choices: Vec<_> = results
                .iter()
                .flat_map(|chunk| &chunk.data.as_ref().unwrap().choices)
                .collect();
            assert_logprob_records(&expected, &choices);
            let reasoning: String = choices
                .iter()
                .filter_map(|choice| choice.delta.reasoning_content.as_deref())
                .collect();
            assert_eq!(reasoning, "done");
            let terminal_indices: Vec<_> = choices
                .iter()
                .enumerate()
                .filter_map(|(index, choice)| choice.finish_reason.map(|_| index))
                .collect();
            assert_eq!(terminal_indices, vec![choices.len() - 1], "parts={parts:?}");
        }
    }

    #[tokio::test]
    async fn test_dsml_wrapped_and_bare_separator_split_boundaries() {
        for (parser, block) in [
            ("deepseek_v3_2", "function_calls"),
            ("deepseek_v4", "tool_calls"),
        ] {
            for wrapped in [false, true] {
                let open = if wrapped {
                    format!("<｜DSML｜{block}>")
                } else {
                    String::new()
                };
                let body = format!(
                    "{open}<｜DSML｜invoke name=\"test\"></｜DSML｜invoke></｜DSML｜{block}>"
                );
                for (prefix, expected) in
                    [("\n\n\n\n", "\n\n"), (" \tText.\n\n\n\n", " \tText.\n\n")]
                {
                    let input = format!("{prefix}{body}");
                    for split in input.char_indices().map(|(index, _)| index) {
                        let chunks: Vec<_> = [&input[..split], &input[split..]]
                            .into_iter()
                            .map(|text| test_utils::create_mock_response_chunk(text.to_string(), 0))
                            .collect();
                        let results: Vec<_> = JailedStream::builder()
                            .tool_call_parser(parser)
                            .build()
                            .apply_with_finish_reason(stream::iter(chunks))
                            .collect()
                            .await;
                        let names: Vec<_> = results
                            .iter()
                            .flat_map(|chunk| &chunk.data.as_ref().unwrap().choices)
                            .flat_map(|choice| choice.delta.tool_calls.iter().flatten())
                            .filter_map(|call| call.function.as_ref()?.name.as_deref())
                            .collect();
                        assert_eq!(
                            names,
                            vec!["test"],
                            "{parser} wrapped={wrapped} split={split}"
                        );
                        assert_eq!(
                            test_utils::reconstruct_content(&results),
                            expected,
                            "{parser} wrapped={wrapped} split={split}"
                        );
                    }
                }
            }
        }
    }

    // Test utilities module - shared test infrastructure
    pub(crate) mod test_utils {
        use super::*;
        use dynamo_protocols::types::ChatCompletionMessageContent;

        /// Helper to extract text from ChatCompletionMessageContent
        pub fn extract_text(content: &ChatCompletionMessageContent) -> &str {
            match content {
                ChatCompletionMessageContent::Text(text) => text.as_str(),
                ChatCompletionMessageContent::Parts(_) => "",
            }
        }

        /// Helper function to create a mock chat response chunk
        pub fn create_mock_response_chunk(
            content: String,
            index: u32,
        ) -> Annotated<CreateChatCompletionStreamResponse> {
            #[allow(deprecated)]
            let choice = ChatChoiceStream {
                index,
                delta: ChatCompletionStreamResponseDelta {
                    role: Some(Role::Assistant),
                    content: Some(ChatCompletionMessageContent::Text(content)),
                    tool_calls: None,
                    function_call: None,
                    refusal: None,
                    reasoning_content: None,
                },
                finish_reason: None,
                logprobs: None,
                token_ids: None,
            };

            let response = dynamo_protocols::types::CreateChatCompletionStreamResponse {
                id: "test-id".to_string(),
                choices: vec![choice],
                created: 1234567890,
                model: "test-model".to_string(),
                system_fingerprint: Some("test-fingerprint".to_string()),
                object: "chat.completion.chunk".to_string(),
                usage: None,
                service_tier: None,
            };

            Annotated {
                data: Some(response),
                id: None,
                event: None,
                comment: None,
                error: None,
            }
        }

        pub fn with_finish_reason(
            mut response: Annotated<CreateChatCompletionStreamResponse>,
            finish_reason: FinishReason,
        ) -> Annotated<CreateChatCompletionStreamResponse> {
            if let Some(data) = response.data.as_mut() {
                for choice in &mut data.choices {
                    choice.finish_reason = Some(finish_reason);
                }
            }
            response
        }

        /// Helper function to create a final response chunk with finish reason
        pub fn create_final_response_chunk(
            index: u32,
        ) -> Annotated<CreateChatCompletionStreamResponse> {
            #[allow(deprecated)]
            let choice = ChatChoiceStream {
                index,
                delta: ChatCompletionStreamResponseDelta {
                    role: None,
                    content: None,
                    tool_calls: None,
                    function_call: None,
                    refusal: None,
                    reasoning_content: None,
                },
                finish_reason: Some(FinishReason::Stop),
                logprobs: None,
                token_ids: None,
            };

            let response = dynamo_protocols::types::CreateChatCompletionStreamResponse {
                id: "test-id".to_string(),
                choices: vec![choice],
                created: 1234567890,
                model: "test-model".to_string(),
                system_fingerprint: Some("test-fingerprint".to_string()),
                object: "chat.completion.chunk".to_string(),
                usage: None,
                service_tier: None,
            };

            Annotated {
                data: Some(response),
                id: None,
                event: None,
                comment: None,
                error: None,
            }
        }

        /// Helper function to create a mock chat response chunk with metadata
        pub fn create_annotated_chunk(
            content: String,
            index: u32,
            id: Option<String>,
            event: Option<String>,
            comment: Option<Vec<String>>,
        ) -> Annotated<CreateChatCompletionStreamResponse> {
            #[allow(deprecated)]
            let choice = ChatChoiceStream {
                index,
                delta: ChatCompletionStreamResponseDelta {
                    role: Some(Role::Assistant),
                    content: Some(ChatCompletionMessageContent::Text(content)),
                    tool_calls: None,
                    function_call: None,
                    refusal: None,
                    reasoning_content: None,
                },
                finish_reason: None,
                logprobs: None,
                token_ids: None,
            };

            let response = dynamo_protocols::types::CreateChatCompletionStreamResponse {
                id: "test-id".to_string(),
                choices: vec![choice],
                created: 1234567890,
                model: "test-model".to_string(),
                system_fingerprint: Some("test-fingerprint".to_string()),
                object: "chat.completion.chunk".to_string(),
                usage: None,
                service_tier: None,
            };

            Annotated {
                data: Some(response),
                id,
                event,
                comment,
                error: None,
            }
        }

        /// Helper function to create a multi-choice chunk
        pub fn create_multi_choice_chunk(
            choices_content: Vec<(String, u32)>, // (content, index)
        ) -> Annotated<CreateChatCompletionStreamResponse> {
            let choices: Vec<ChatChoiceStream> = choices_content
                .into_iter()
                .map(|(content, index)| {
                    #[allow(deprecated)]
                    ChatChoiceStream {
                        index,
                        delta: ChatCompletionStreamResponseDelta {
                            role: Some(Role::Assistant),
                            content: Some(ChatCompletionMessageContent::Text(content)),
                            tool_calls: None,
                            function_call: None,
                            refusal: None,
                            reasoning_content: None,
                        },
                        finish_reason: None,
                        logprobs: None,
                        token_ids: None,
                    }
                })
                .collect();

            let response = dynamo_protocols::types::CreateChatCompletionStreamResponse {
                id: "test-id".to_string(),
                choices,
                created: 1234567890,
                model: "test-model".to_string(),
                system_fingerprint: Some("test-fingerprint".to_string()),
                object: "chat.completion.chunk".to_string(),
                usage: None,
                service_tier: None,
            };

            Annotated {
                data: Some(response),
                id: None,
                event: None,
                comment: None,
                error: None,
            }
        }

        /// Helper function to create a multi-choice finish_reason chunk
        pub fn create_multi_choice_finish_chunk(
            choice_indices: Vec<u32>,
        ) -> Annotated<CreateChatCompletionStreamResponse> {
            let choices: Vec<ChatChoiceStream> = choice_indices
                .into_iter()
                .map(|index| {
                    #[allow(deprecated)]
                    ChatChoiceStream {
                        index,
                        delta: ChatCompletionStreamResponseDelta {
                            role: None,
                            content: None,
                            tool_calls: None,
                            function_call: None,
                            refusal: None,
                            reasoning_content: None,
                        },
                        finish_reason: Some(FinishReason::Stop),
                        logprobs: None,
                        token_ids: None,
                    }
                })
                .collect();

            let response = dynamo_protocols::types::CreateChatCompletionStreamResponse {
                id: "test-id".to_string(),
                choices,
                created: 1234567890,
                model: "test-model".to_string(),
                system_fingerprint: Some("test-fingerprint".to_string()),
                object: "chat.completion.chunk".to_string(),
                usage: None,
                service_tier: None,
            };

            Annotated {
                data: Some(response),
                id: None,
                event: None,
                comment: None,
                error: None,
            }
        }

        /// Helper to assert content in a result
        pub fn assert_content(
            result: &Annotated<CreateChatCompletionStreamResponse>,
            expected: &str,
        ) {
            let content = result
                .data
                .as_ref()
                .and_then(|d| d.choices.first())
                .and_then(|c| c.delta.content.as_ref())
                .expect("Expected content in result");

            assert_eq!(
                extract_text(content),
                expected,
                "Content mismatch: expected '{}', got '{}'",
                expected,
                extract_text(content)
            );
        }

        /// Helper to assert a tool call in a result
        pub fn assert_tool_call(
            result: &Annotated<CreateChatCompletionStreamResponse>,
            name: &str,
            args: serde_json::Value,
        ) {
            let tool_calls = result
                .data
                .as_ref()
                .and_then(|d| d.choices.first())
                .and_then(|c| c.delta.tool_calls.as_ref())
                .expect("Expected tool calls in result");

            assert!(!tool_calls.is_empty(), "Expected at least one tool call");

            let tool_call = &tool_calls[0];
            let function = tool_call
                .function
                .as_ref()
                .expect("Expected function in tool call");

            assert_eq!(
                function.name.as_deref(),
                Some(name),
                "Tool call name mismatch: expected '{}', got '{:?}'",
                name,
                function.name
            );

            if let Some(arguments_str) = &function.arguments {
                let parsed_args: serde_json::Value = serde_json::from_str(arguments_str)
                    .expect("Tool call arguments should be valid JSON");
                assert_eq!(
                    parsed_args, args,
                    "Tool call arguments mismatch: expected {}, got {}",
                    args, parsed_args
                );
            } else if !args.is_null() {
                panic!("Expected tool call arguments {} but got None", args);
            }
        }

        /// Assert that a stream with tool calls but no upstream finish chunk ends
        /// with the synthesized `ToolCalls` terminal chunk required by strict clients.
        pub fn assert_synthesized_tool_calls_finish(
            results: &[Annotated<CreateChatCompletionStreamResponse>],
            expected_prefix_chunks: usize,
            index: u32,
        ) {
            assert_eq!(
                results.len(),
                expected_prefix_chunks + 1,
                "expected {expected_prefix_chunks} content/tool-call chunks followed by one synthesized terminal chunk"
            );

            let choice = results
                .last()
                .and_then(|result| result.data.as_ref())
                .and_then(|data| data.choices.first())
                .expect("expected a synthesized terminal choice");
            assert_eq!(choice.index, index, "terminal choice index mismatch");
            assert_eq!(
                choice.finish_reason,
                Some(FinishReason::ToolCalls),
                "missing synthesized ToolCalls finish reason"
            );
            assert!(
                choice.delta.content.is_none(),
                "synthesized terminal chunk must not contain content"
            );
            assert!(
                choice.delta.tool_calls.is_none(),
                "synthesized terminal chunk must not repeat tool calls"
            );
        }

        /// Helper to assert no content or tool calls (for accumulated chunks)
        #[allow(dead_code)]
        pub fn assert_empty_emission(result: &Annotated<CreateChatCompletionStreamResponse>) {
            if let Some(data) = &result.data
                && let Some(choice) = data.choices.first()
            {
                assert!(
                    choice.delta.content.is_none()
                        || choice.delta.content.as_ref().is_none_or(|c| match c {
                            dynamo_protocols::types::ChatCompletionMessageContent::Text(t) =>
                                t.is_empty(),
                            _ => false,
                        }),
                    "Expected no content but got: {:?}",
                    choice.delta.content
                );
                assert!(
                    choice.delta.tool_calls.is_none()
                        || choice.delta.tool_calls.as_ref().unwrap().is_empty(),
                    "Expected no tool calls but got: {:?}",
                    choice.delta.tool_calls
                );
            }
        }

        /// Helper to reconstruct all content from results
        pub fn reconstruct_content(
            results: &[Annotated<CreateChatCompletionStreamResponse>],
        ) -> String {
            results
                .iter()
                .filter_map(|r| {
                    r.data
                        .as_ref()
                        .and_then(|d| d.choices.first())
                        .and_then(|c| c.delta.content.as_ref())
                })
                .map(extract_text)
                .collect::<Vec<_>>()
                .join("")
        }

        /// Helper to extract content from a single result (for negative assertions)
        pub fn extract_content(result: &Annotated<CreateChatCompletionStreamResponse>) -> String {
            result
                .data
                .as_ref()
                .and_then(|d| d.choices.first())
                .and_then(|c| c.delta.content.as_ref())
                .and_then(|content| match content {
                    ChatCompletionMessageContent::Text(text) => Some(text.clone()),
                    ChatCompletionMessageContent::Parts(_) => None,
                })
                .unwrap_or_default()
        }

        /// Helper to check if result contains a tool call
        pub fn has_tool_call(result: &Annotated<CreateChatCompletionStreamResponse>) -> bool {
            result
                .data
                .as_ref()
                .and_then(|d| d.choices.first())
                .and_then(|c| c.delta.tool_calls.as_ref())
                .map(|tc| !tc.is_empty())
                .unwrap_or(false)
        }

        /// Helper to check if result contains content
        #[allow(dead_code)]
        pub fn has_content(result: &Annotated<CreateChatCompletionStreamResponse>) -> bool {
            result
                .data
                .as_ref()
                .and_then(|d| d.choices.first())
                .and_then(|c| c.delta.content.as_ref())
                .map(|content| !extract_text(content).is_empty())
                .unwrap_or(false)
        }
    }

    use serde_json::json;
    use test_utils::*;

    #[tokio::test]
    async fn minimax_literal_markers_survive_every_utf8_split() {
        let value = "  Montréal &amp; a</invoke>b</minimax:tool_call>c<minimax:tool_call><invoke name=\"fake\"><parameter name=\"later\">literal\n  ";
        let input = format!(
            "<minimax:tool_call><invoke name=\"echo\"><parameter name=\"text\">{value}</parameter><parameter name=\"later\">ok</parameter></invoke></minimax:tool_call>"
        );
        for copies in [1, 2] {
            let input = input.repeat(copies);
            for split in (0..=input.len()).filter(|&at| input.is_char_boundary(at)) {
                let chunks = vec![
                    create_mock_response_chunk(input[..split].to_string(), 0),
                    create_mock_response_chunk(input[split..].to_string(), 0),
                    create_final_response_chunk(0),
                ];
                let jail = JailedStream::builder()
                    .tool_call_parser("minimax_m2")
                    .build();
                let results: Vec<_> = jail
                    .apply_with_finish_reason(stream::iter(chunks))
                    .collect()
                    .await;
                let calls: Vec<_> = results
                    .iter()
                    .filter_map(|result| result.data.as_ref())
                    .flat_map(|data| &data.choices)
                    .filter_map(|choice| choice.delta.tool_calls.as_ref())
                    .flatten()
                    .collect();
                assert_eq!(calls.len(), copies, "split {split}");
                for call in calls {
                    let function = call.function.as_ref().unwrap();
                    assert_eq!(function.name.as_deref(), Some("echo"));
                    let arguments: serde_json::Value =
                        serde_json::from_str(function.arguments.as_deref().unwrap()).unwrap();
                    assert_eq!(
                        arguments,
                        serde_json::json!({"text": value.trim(), "later": "ok"})
                    );
                }
                assert_eq!(
                    test_utils::reconstruct_content(&results),
                    "",
                    "split {split}"
                );
            }
        }
    }

    #[tokio::test]
    async fn test_jailed_stream_with_start_end_sequences() {
        // Create chunks with jail start/end markers
        let chunks = vec![
            create_mock_response_chunk("Hello ".to_string(), 0),
            create_mock_response_chunk("<jail>".to_string(), 0),
            create_mock_response_chunk("This is jailed ".to_string(), 0),
            create_mock_response_chunk("content".to_string(), 0),
            create_mock_response_chunk("</jail>".to_string(), 0),
            create_mock_response_chunk(" World".to_string(), 0),
        ];

        let input_stream = stream::iter(chunks);

        // Create JailedStream with start/end sequences
        let jail = JailedStream::builder()
            .jail_start_sequence("<jail>")
            .jail_end_sequence("</jail>")
            .build();

        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        // We should only get 3 chunks now:
        // 1. "Hello " (before jail)
        // 2. Accumulated jailed content when jail ends
        // 3. " World" (after jail)
        assert_eq!(results.len(), 3);

        // First chunk should pass through
        assert_eq!(
            results[0].data.as_ref().unwrap().choices[0]
                .delta
                .content
                .as_ref()
                .map(extract_text),
            Some("Hello ")
        );

        // When jail ends, accumulated content should be released
        let unjailed_content = &results[1].data.as_ref().unwrap().choices[0].delta.content;
        assert!(unjailed_content.is_some());
        assert!(
            extract_text(unjailed_content.as_ref().unwrap())
                .contains("<jail>This is jailed content</jail>")
        );

        // Last chunk should pass through normally
        assert_eq!(
            results[2].data.as_ref().unwrap().choices[0]
                .delta
                .content
                .as_ref()
                .map(extract_text),
            Some(" World")
        );
    }

    #[tokio::test]
    async fn xml_bare_call_does_not_enable_quoted_function_recovery() {
        let input = "<function=lookup_weather><parameter=city>Oslo</parameter></function></tool_call> Quoted `<function=...>` and `<parameter=city>` are examples. <tool_call><function=lookup_weather><parameter=city>Paris</parameter></function></tool_call>";
        let (calls, _) =
            dynamo_parsers::detect_and_parse_tool_call(input, Some("qwen3_coder"), None)
                .await
                .unwrap();
        assert_eq!(calls.len(), 2);
        for (call, city) in calls.iter().zip(["Oslo", "Paris"]) {
            assert_eq!(call.function.name, "lookup_weather");
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(&call.function.arguments).unwrap(),
                serde_json::json!({"city":city})
            );
        }
    }

    #[tokio::test]
    async fn xml_outer_close_cannot_complete_an_unterminated_argument() {
        // An outer wrapper alone is not evidence that an inner argument ended.
        // Keep the following complete call, but do not manufacture an argument
        // out of prose containing protocol fragments.
        let input = "<tool_call> wrapper containing <function=lookup_weather> with a <parameter=city> example value and </tool_call>. <tool_call><function=lookup_weather><parameter=city>Paris</parameter></function></tool_call>";
        for family in ["qwen3_coder", "nemotron_nano"] {
            let (calls, _) = dynamo_parsers::detect_and_parse_tool_call(input, Some(family), None)
                .await
                .unwrap();
            assert_eq!(calls.len(), 1, "{family} batch");
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(&calls[0].function.arguments).unwrap(),
                json!({"city": "Paris"})
            );
            for width in [1, 7, 64, 4096] {
                let mut chunks: Vec<_> = input
                    .as_bytes()
                    .chunks(width)
                    .map(|c| create_mock_response_chunk(String::from_utf8(c.to_vec()).unwrap(), 0))
                    .collect();
                chunks.push(create_final_response_chunk(0));
                let results: Vec<_> = JailedStream::builder()
                    .tool_call_parser(family)
                    .build()
                    .apply_with_finish_reason(stream::iter(chunks))
                    .collect()
                    .await;
                let mut calls = Vec::new();
                for result in results {
                    assert!(result.error.is_none());
                    for choice in result.data.unwrap().choices {
                        calls.extend(choice.delta.tool_calls.unwrap_or_default());
                    }
                }
                assert_eq!(calls.len(), 1, "{family} width {width}");
                let function = calls[0].function.as_ref().unwrap();
                assert_eq!(function.name.as_deref(), Some("lookup_weather"));
                assert_eq!(
                    serde_json::from_str::<serde_json::Value>(
                        function.arguments.as_deref().unwrap()
                    )
                    .unwrap(),
                    json!({"city": "Paris"})
                );
            }
        }
    }

    #[tokio::test]
    async fn xml_inline_examples_preserve_the_following_real_call() {
        for family in ["qwen3_coder", "nemotron_nano"] {
            for leading in [
                "",
                "<tool_call><function=lookup_weather><parameter=city>Rome</parameter></function></tool_call>",
            ] {
                let call_count = if leading.is_empty() { 1 } else { 2 };
                for quoted in [
                    "Example opening `<tool_call><function=lookup_weather>`, parameter `<parameter=city>Oslo</parameter>`, closing `</tool_call>`.",
                    "Example:\n```xml\n<tool_call><function=lookup_weather><parameter=city>Oslo</parameter></function></tool_call>\n```\n",
                    "Example:\n~~~xml\n<tool_call><function=lookup_weather><parameter=city>Oslo</parameter></function></tool_call>\n~~~\n",
                    "Example ``literal ` <tool_call><function=lookup_weather><parameter=city>Oslo</parameter></function></tool_call> ``.",
                    "Example ```<tool_call><function=lookup_weather><parameter=city>Oslo</parameter></function></tool_call>```.",
                    "    ```<tool_call><function=lookup_weather><parameter=city>Oslo</parameter></function></tool_call>```.",
                    "Example:\n   ```xml\n<tool_call><function=lookup_weather><parameter=city>Oslo</parameter></function></tool_call>\n   ```\n",
                    "Example ````<tool_call><function=lookup_weather><parameter=city>Oslo</parameter></function></tool_call>````.",
                    "Unmatched `",
                    "Escaped \\` before example `<tool_call><function=lookup_weather><parameter=city>Oslo</parameter></function></tool_call>`.",
                    "Even escape \\\\`<tool_call><function=lookup_weather><parameter=city>Oslo</parameter></function></tool_call>`.",
                    "Trailing escape \\",
                    "Unicode café 東京 ```<tool_call><function=lookup_weather><parameter=city>Oslo</parameter></function></tool_call>```.",
                ] {
                    let input = format!(
                        "{leading}{quoted}<tool_call><function=lookup_weather><parameter=city>Paris</parameter></function></tool_call>"
                    );
                    let (calls, content) =
                        dynamo_parsers::detect_and_parse_tool_call(&input, Some(family), None)
                            .await
                            .unwrap();
                    // The batch API deliberately drops prose after the first call;
                    // the jail still must not execute examples in that prose.
                    assert_eq!(
                        content.as_deref(),
                        Some(if leading.is_empty() { quoted } else { "" })
                    );
                    assert_eq!(calls.len(), call_count);
                    assert_eq!(
                        serde_json::from_str::<serde_json::Value>(
                            &calls.last().unwrap().function.arguments
                        )
                        .unwrap(),
                        serde_json::json!({"city": "Paris"})
                    );
                    let splits = (0..=input.len())
                        .filter(|&split| input.is_char_boundary(split))
                        .map(|split| vec![input[..split].to_string(), input[split..].to_string()]);
                    let widths = [1, 7, 64, 4096].into_iter().map(|width| {
                        input
                            .chars()
                            .collect::<Vec<_>>()
                            .chunks(width)
                            .map(|c| c.iter().collect::<String>())
                            .collect::<Vec<_>>()
                    });
                    for (partition, pieces) in splits.chain(widths).enumerate() {
                        let mut chunks: Vec<_> = pieces
                            .into_iter()
                            .map(|c| create_mock_response_chunk(c, 0))
                            .collect();
                        chunks.push(create_final_response_chunk(0));
                        let results: Vec<_> = JailedStream::builder()
                            .tool_call_parser(family)
                            .build()
                            .apply_with_finish_reason(stream::iter(chunks))
                            .collect()
                            .await;
                        let mut content = String::new();
                        let mut calls = Vec::new();
                        for result in results {
                            assert!(result.error.is_none());
                            for choice in result.data.unwrap().choices {
                                if let Some(text) = choice.delta.content {
                                    content.push_str(test_utils::extract_text(&text));
                                }
                                calls.extend(choice.delta.tool_calls.unwrap_or_default());
                            }
                        }
                        assert_eq!(content, quoted, "partition {partition}");
                        assert_eq!(calls.len(), call_count, "partition {partition}");
                        if !leading.is_empty() {
                            let first = calls[0].function.as_ref().unwrap();
                            assert_eq!(first.name.as_deref(), Some("lookup_weather"));
                            assert_eq!(
                                serde_json::from_str::<serde_json::Value>(
                                    first.arguments.as_deref().unwrap()
                                )
                                .unwrap(),
                                json!({"city": "Rome"})
                            );
                        }
                        let function = calls.last().unwrap().function.as_ref().unwrap();
                        assert_eq!(function.name.as_deref(), Some("lookup_weather"));
                        assert_eq!(
                            serde_json::from_str::<serde_json::Value>(
                                function.arguments.as_deref().unwrap()
                            )
                            .unwrap(),
                            serde_json::json!({"city": "Paris"})
                        );
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn nemotron_captured_reasoning_examples_do_not_execute() {
        use dynamo_parsers::ReasoningParser;
        // Captured Super NVFP4 output, not a reconstructed tool-call example.
        // The model transport EOS is not part of the parser's decoded input.
        let input = include_str!("common/nemotron_reasoning_example.txt")
            .trim_end()
            .strip_suffix("<|im_end|>")
            .unwrap();
        let expected_reasoning = input.split_once("</think>").unwrap().0;
        for alias in ["nemotron3", "nemotron_v3"] {
            let mut batch_parser =
                dynamo_parsers::ReasoningParserType::get_reasoning_parser_from_name(alias);
            let batch = batch_parser.detect_and_parse_reasoning(input, &[]);
            assert_eq!(batch.reasoning_text, expected_reasoning);
            let (batch_calls, _) = dynamo_parsers::detect_and_parse_tool_call(
                &batch.normal_text,
                Some("qwen3_coder"),
                None,
            )
            .await
            .unwrap();
            assert_eq!(batch_calls.len(), 2);
            let mut partitions: Vec<Vec<&str>> = (0..=input.len())
                .filter(|i| input.is_char_boundary(*i))
                .map(|split| vec![&input[..split], &input[split..]])
                .collect();
            partitions.push(
                input
                    .char_indices()
                    .map(|(i, c)| &input[i..i + c.len_utf8()])
                    .collect(),
            );
            for partition in partitions {
                let mut parser =
                    dynamo_parsers::ReasoningParserType::get_reasoning_parser_from_name(alias);
                let mut chunks = Vec::new();
                let mut reasoning = String::new();
                for text in partition {
                    let parsed = parser.parse_reasoning_streaming_incremental(text, &[]);
                    reasoning.push_str(&parsed.reasoning_text);
                    chunks.push(create_mock_response_chunk(parsed.normal_text, 0));
                }
                let tail = parser.finish_reasoning_stream();
                reasoning.push_str(&tail.reasoning_text);
                chunks.push(create_mock_response_chunk(tail.normal_text, 0));
                chunks.push(create_final_response_chunk(0));
                let jail = JailedStream::builder()
                    .tool_call_parser("qwen3_coder")
                    .build();
                let results: Vec<_> = jail
                    .apply_with_finish_reason(stream::iter(chunks))
                    .collect()
                    .await;
                let mut content = String::new();
                let mut calls = Vec::new();
                for result in results {
                    assert!(result.error.is_none());
                    if let Some(response) = result.data {
                        for choice in response.choices {
                            if let Some(text) = choice.delta.content {
                                content.push_str(test_utils::extract_text(&text));
                            }
                            calls.extend(choice.delta.tool_calls.unwrap_or_default());
                        }
                    }
                }
                assert_eq!(reasoning, expected_reasoning);
                assert!(content.trim().is_empty(), "reasoning leaked: {content:?}");
                assert_eq!(calls.len(), 2);
                for (call, name) in calls.iter().zip(["lookup_weather", "lookup_time"]) {
                    let function = call.function.as_ref().unwrap();
                    assert_eq!(function.name.as_deref(), Some(name));
                    let args: serde_json::Value =
                        serde_json::from_str(function.arguments.as_deref().unwrap()).unwrap();
                    assert_eq!(args, serde_json::json!({"city":"Paris"}));
                }
            }
        }
    }

    #[tokio::test]
    async fn nemotron_missing_parameter_close_preserves_private_reasoning() {
        use dynamo_parsers::ReasoningParser;
        for alias in ["nemotron3", "nemotron_v3"] {
            let mut parser =
                dynamo_parsers::ReasoningParserType::get_reasoning_parser_from_name(alias);
            let mut chunks = Vec::new();
            let mut reasoning = String::new();
            for text in [
                "<think>inspect</think>",
                "<tool_call><function=read><parameter=path>a.txt</function></tool_call>",
                "<think>private reasoning</think>",
                "done",
            ] {
                let parsed = parser.parse_reasoning_streaming_incremental(text, &[]);
                reasoning.push_str(&parsed.reasoning_text);
                chunks.push(create_mock_response_chunk(parsed.normal_text, 0));
            }
            let tail = parser.finish_reasoning_stream();
            reasoning.push_str(&tail.reasoning_text);
            chunks.push(create_mock_response_chunk(tail.normal_text, 0));
            chunks.push(create_final_response_chunk(0));
            let jail = JailedStream::builder()
                .tool_call_parser("qwen3_coder")
                .build();
            let results: Vec<_> = jail
                .apply_with_finish_reason(stream::iter(chunks))
                .collect()
                .await;
            let mut content = String::new();
            let mut calls = Vec::new();
            for result in results {
                assert!(result.error.is_none());
                if let Some(response) = result.data {
                    for choice in response.choices {
                        if let Some(text) = choice.delta.content {
                            content.push_str(test_utils::extract_text(&text));
                        }
                        calls.extend(choice.delta.tool_calls.unwrap_or_default());
                    }
                }
            }
            assert_eq!(reasoning, "inspectprivate reasoning");
            assert_eq!(content, "done");
            assert_eq!(calls.len(), 1);
            let function = calls[0].function.as_ref().unwrap();
            assert_eq!(function.name.as_deref(), Some("read"));
            let args: serde_json::Value =
                serde_json::from_str(function.arguments.as_deref().unwrap()).unwrap();
            assert_eq!(args["path"], "a.txt");
        }
    }

    #[tokio::test]
    async fn test_jailed_stream_with_tool_calls() {
        // Create chunks representing a tool call
        let chunks = vec![
            create_mock_response_chunk("<TOOLCALL>".to_string(), 0),
            create_mock_response_chunk(
                "[{\"name\": \"get_weather\", \"arguments\": {\"location\": \"SF\"}}]".to_string(),
                0,
            ),
            create_mock_response_chunk("</TOOLCALL>".to_string(), 0),
        ];

        let input_stream = stream::iter(chunks);

        // Create JailedStream with tool call parser
        let jail = JailedStream::builder()
            .tool_call_parser("nemotron_deci")
            .build();

        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        // Should have jailed the content and parsed tool calls at the end
        assert!(!results.is_empty());

        // Check if tool calls were parsed
        if let Some(last_result) = results.last()
            && let Some(ref response_data) = last_result.data
            && let Some(ref tool_calls) = response_data.choices[0].delta.tool_calls
        {
            assert!(!tool_calls.as_slice().is_empty());
            assert_eq!(
                tool_calls[0].function.as_ref().unwrap().name.as_deref(),
                Some("get_weather")
            );
        }
    }

    #[tokio::test]
    async fn test_jailed_stream_dual_entry_paths() {
        // Test that BOTH sequence AND tool call detection can trigger jail
        let chunks = vec![
            create_mock_response_chunk("Normal text ".to_string(), 0),
            create_mock_response_chunk("<jail><TOOLCALL>".to_string(), 0), // Both triggers
            create_mock_response_chunk("Jailed content".to_string(), 0),
            create_mock_response_chunk("</jail>".to_string(), 0),
        ];

        let input_stream = stream::iter(chunks);

        // Configure with both sequences AND tool call parser
        let jail = JailedStream::builder()
            .jail_start_sequence("<jail>")
            .jail_end_sequence("</jail>")
            .tool_call_parser("nemotron_deci")
            .build();

        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        // We should get 2 chunks:
        // 1. "Normal text " (before jail)
        // 2. Accumulated jailed content when jail ends via </jail>
        assert_eq!(results.len(), 2);

        // First chunk should pass through
        assert_eq!(
            results[0].data.as_ref().unwrap().choices[0]
                .delta
                .content
                .as_ref()
                .map(extract_text),
            Some("Normal text ")
        );

        // Second chunk should contain the accumulated jailed content
        let jailed = results[1].data.as_ref().unwrap().choices[0]
            .delta
            .content
            .as_ref()
            .expect("Expected accumulated jailed content");
        assert!(extract_text(jailed).contains("<jail><TOOLCALL>Jailed content</jail>"));
    }

    #[tokio::test]
    async fn test_jailed_stream_early_exit() {
        // Tests detection of complete tool call with unjail in same chunk as the end marker
        // Input: "<TOOLCALL>" + "[{\"name\": \"test\", " + "\"arguments\": {}}]" + "</TOOLCALL>More text"
        // Expected output: 3 chunks [ToolCall(), Content(), Finish(ToolCalls)]
        let chunks = vec![
            create_mock_response_chunk("<TOOLCALL>".to_string(), 0),
            create_mock_response_chunk("[{\"name\": \"test\", ".to_string(), 0),
            create_mock_response_chunk("\"arguments\": {}}]".to_string(), 0),
            create_mock_response_chunk("</TOOLCALL>More text".to_string(), 0),
        ];

        let input_stream = stream::iter(chunks);

        let jail = JailedStream::builder()
            .tool_call_parser("nemotron_deci")
            .build();

        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        assert_synthesized_tool_calls_finish(&results, 2, 0);

        // Verify the non-terminal prefix: [ToolCall(), Content()]
        test_utils::assert_tool_call(&results[0], "test", serde_json::json!({}));
        test_utils::assert_content(&results[1], "More text");

        // Verify content reconstruction excludes tool calls
        let reconstructed = test_utils::reconstruct_content(&results);
        assert_eq!(reconstructed, "More text");
    }

    #[tokio::test]
    async fn test_jailed_stream_no_jailing() {
        // Input chunks:
        // [0] "Hello "
        // [1] "World"
        // [2] [final chunk]
        //
        // Expected output (pass-through):
        // [0] Content("Hello ")
        // [1] Content("World")
        // [2] [final chunk]
        let chunks = vec![
            create_mock_response_chunk("Hello ".to_string(), 0),
            create_mock_response_chunk("World".to_string(), 0),
            create_final_response_chunk(0),
        ];

        let input_stream = stream::iter(chunks);

        // Create JailedStream with sequences that won't match
        let jail = JailedStream::builder()
            .jail_start_sequence("<NOTPRESENT>")
            .build();

        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        // === Verify chunk count ===
        assert_eq!(
            results.len(),
            3,
            "Should pass through all 3 chunks unchanged"
        );

        // === Verify individual chunks ===
        assert_content(&results[0], "Hello ");
        assert_content(&results[1], "World");
        // results[2] is the final chunk - no content to verify

        // === Verify negative assertions ===
        for (i, result) in results.iter().take(2).enumerate() {
            assert!(
                !has_tool_call(result),
                "Chunk {} should not contain tool calls when no patterns match",
                i
            );
        }

        // === Verify content reconstruction ===
        assert_eq!(
            reconstruct_content(&results),
            "Hello World",
            "Content should pass through unchanged when no jailing occurs"
        );
    }

    #[tokio::test]
    async fn test_jailed_stream_hermes_parser() {
        // Tests Hermes format tool call parsing with <tool_call> markers
        // Input: "I'll help you with that. " + "<tool_call>{\"name\": \"search_web\", \"arguments\": {\"query\": \"weather today\"}}</tool_call>" + " Let me search for that."
        // Expected output: 4 chunks [Content(), ToolCall(), Content(), Finish(ToolCalls)]
        let chunks = vec![
            create_mock_response_chunk("I'll help you with that. ".to_string(), 0),
            create_mock_response_chunk("<tool_call>".to_string(), 0),
            create_mock_response_chunk("{\"name\": \"search_web\", ".to_string(), 0),
            create_mock_response_chunk(
                "\"arguments\": {\"query\": \"weather today\"}}".to_string(),
                0,
            ),
            create_mock_response_chunk("</tool_call>".to_string(), 0),
            create_mock_response_chunk(" Let me search for that.".to_string(), 0),
        ];

        let input_stream = stream::iter(chunks);

        // Create JailedStream with Hermes parser
        let jail = JailedStream::builder().tool_call_parser("hermes").build();

        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        assert_synthesized_tool_calls_finish(&results, 3, 0);

        // Verify the non-terminal prefix: [Content(), ToolCall(), Content()]
        test_utils::assert_content(&results[0], "I'll help you with that. ");
        test_utils::assert_tool_call(
            &results[1],
            "search_web",
            serde_json::json!({"query": "weather today"}),
        );
        test_utils::assert_content(&results[2], " Let me search for that.");

        // Verify content reconstruction excludes tool calls
        let reconstructed = test_utils::reconstruct_content(&results);
        assert_eq!(
            reconstructed,
            "I'll help you with that.  Let me search for that."
        );
    }

    #[tokio::test]
    async fn test_inkling_end_marker_inside_json_string_does_not_end_jail() {
        let chunks = vec![
            create_mock_response_chunk(
                r#"<|message_model|>echo<|content_invoke_tool_json|>{"name":"echo","args":{"text":"a"#
                    .to_string(),
                0,
            ),
            // This is argument data, not the outer fence.
            create_mock_response_chunk("<|end_message|>".to_string(), 0),
            create_mock_response_chunk(r#"b"}}"#.to_string(), 0),
            // Only this marker closes the tool block.
            create_mock_response_chunk("<|end_message|>".to_string(), 0),
        ];

        let jail = JailedStream::builder().tool_call_parser("inkling").build();
        let results: Vec<_> = jail
            .apply_with_finish_reason(stream::iter(chunks))
            .collect()
            .await;

        let tool_chunk = results
            .iter()
            .find(|result| test_utils::has_tool_call(result))
            .expect("Inkling call should be emitted after the real outer fence");
        test_utils::assert_tool_call(
            tool_chunk,
            "echo",
            serde_json::json!({"text": "a<|end_message|>b"}),
        );
        assert_eq!(test_utils::reconstruct_content(&results), "");
    }

    #[tokio::test]
    async fn test_inkling_inner_marker_without_outer_fence_waits_for_finalize() {
        let chunks = vec![
            create_mock_response_chunk(
                r#"<|message_model|>echo<|content_invoke_tool_json|>{"name":"echo","args":{"text":"a"#
                    .to_string(),
                0,
            ),
            create_mock_response_chunk("<|end_message|>".to_string(), 0),
            create_mock_response_chunk(r#"b"}}"#.to_string(), 0),
            create_final_response_chunk(0),
        ];

        let jail = JailedStream::builder().tool_call_parser("inkling").build();
        let results: Vec<_> = jail
            .apply_with_finish_reason(stream::iter(chunks))
            .collect()
            .await;

        let tool_chunk = results
            .iter()
            .find(|result| test_utils::has_tool_call(result))
            .expect("complete JSON should recover only when the stream finalizes");
        test_utils::assert_tool_call(
            tool_chunk,
            "echo",
            serde_json::json!({"text": "a<|end_message|>b"}),
        );
        assert_eq!(test_utils::reconstruct_content(&results), "");
    }

    #[tokio::test]
    async fn test_inkling_orphan_end_marker_split_is_stripped() {
        let chunks = vec![
            create_mock_response_chunk("prefix ".to_string(), 0),
            create_mock_response_chunk("<|end_".to_string(), 0),
            create_mock_response_chunk("message|>".to_string(), 0),
            create_mock_response_chunk(" suffix".to_string(), 0),
            create_final_response_chunk(0),
        ];

        let jail = JailedStream::builder().tool_call_parser("inkling").build();
        let results: Vec<_> = jail
            .apply_with_finish_reason(stream::iter(chunks))
            .collect()
            .await;

        assert_eq!(test_utils::reconstruct_content(&results), "prefix suffix");
        assert!(!test_utils::reconstruct_content(&results).contains("<|end_message|>"));
    }

    #[tokio::test]
    async fn test_inkling_every_single_split_boundary_emits_the_same_call() {
        let input = r#"<|message_model|>echo<|content_invoke_tool_json|>{"name":"echo","args":{"text":"a<|end_message|>b"}}<|end_message|>"#;

        for split in input
            .char_indices()
            .map(|(idx, _)| idx)
            .skip(1)
            .chain(std::iter::once(input.len()))
        {
            let chunks = vec![
                create_mock_response_chunk(input[..split].to_string(), 0),
                create_mock_response_chunk(input[split..].to_string(), 0),
                create_final_response_chunk(0),
            ];
            let jail = JailedStream::builder().tool_call_parser("inkling").build();
            let results: Vec<_> = jail
                .apply_with_finish_reason(stream::iter(chunks))
                .collect()
                .await;

            let tool_chunk = results
                .iter()
                .find(|result| test_utils::has_tool_call(result))
                .unwrap_or_else(|| panic!("no tool call when split at byte {split}"));
            test_utils::assert_tool_call(
                tool_chunk,
                "echo",
                serde_json::json!({"text": "a<|end_message|>b"}),
            );
            assert_eq!(
                test_utils::reconstruct_content(&results),
                "",
                "unexpected content when split at byte {split}"
            );
        }
    }

    #[tokio::test]
    async fn test_inkling_partial_opener_mismatch_releases_plain_text() {
        let chunks = vec![
            create_mock_response_chunk("plain <".to_string(), 0),
            create_mock_response_chunk("not-a-marker".to_string(), 0),
            create_final_response_chunk(0),
        ];
        let jail = JailedStream::builder().tool_call_parser("inkling").build();
        let results: Vec<_> = jail
            .apply_with_finish_reason(stream::iter(chunks))
            .collect()
            .await;

        assert_eq!(
            test_utils::reconstruct_content(&results),
            "plain <not-a-marker"
        );
        assert!(!results.iter().any(test_utils::has_tool_call));
    }

    #[tokio::test]
    async fn test_jailed_stream_mistral_parser() {
        // Tests Mistral format tool call parsing with [{ pattern
        // Input: "Sure, I can help. " + "[{\"name\": \"calculate\", \"arguments\": {\"expression\": \"2+2\"}}]" + " The calculation is done."
        // Expected output: 4 chunks [Content(), ToolCall(), Content(), Finish(ToolCalls)]
        let chunks = vec![
            create_mock_response_chunk("Sure, I can help. ".to_string(), 0),
            create_mock_response_chunk("[{".to_string(), 0),
            create_mock_response_chunk("\"name\": \"calculate\", ".to_string(), 0),
            create_mock_response_chunk("\"arguments\": {\"expression\": \"2+2\"}".to_string(), 0),
            create_mock_response_chunk("}]".to_string(), 0),
            create_mock_response_chunk(" The calculation is done.".to_string(), 0),
        ];

        let input_stream = stream::iter(chunks);

        // Create JailedStream with Mistral parser
        let jail = JailedStream::builder().tool_call_parser("mistral").build();

        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        assert_synthesized_tool_calls_finish(&results, 3, 0);

        // Verify the non-terminal prefix: [Content(), ToolCall(), Content()]
        test_utils::assert_content(&results[0], "Sure, I can help. ");
        test_utils::assert_tool_call(
            &results[1],
            "calculate",
            serde_json::json!({"expression": "2+2"}),
        );
        test_utils::assert_content(&results[2], " The calculation is done.");

        // Verify content reconstruction excludes tool calls
        let reconstructed = test_utils::reconstruct_content(&results);
        assert_eq!(reconstructed, "Sure, I can help.  The calculation is done.");
    }

    #[tokio::test]
    async fn test_jailed_stream_mistral_parser_with_tool_calls_marker() {
        // Tests Mistral format tool call parsing with explicit [TOOL_CALLS] marker
        // Input: "Let me check that for you. " + "[TOOL_CALLS][{\"name\": \"get_time\", \"arguments\": {\"timezone\": \"UTC\"}}]" + " Here's the time."
        // Expected output: 4 chunks [Content(), ToolCall(), Content(), Finish(ToolCalls)]
        let chunks = vec![
            create_mock_response_chunk("Let me check that for you. ".to_string(), 0),
            create_mock_response_chunk("[TOOL_CALLS]".to_string(), 0),
            create_mock_response_chunk("[{\"name\": \"get_time\", ".to_string(), 0),
            create_mock_response_chunk("\"arguments\": {\"timezone\": \"UTC\"}}]".to_string(), 0),
            create_mock_response_chunk(" Here's the time.".to_string(), 0),
        ];

        let input_stream = stream::iter(chunks);

        // Create JailedStream with Mistral parser
        let jail = JailedStream::builder().tool_call_parser("mistral").build();

        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        assert_synthesized_tool_calls_finish(&results, 3, 0);

        // Verify the non-terminal prefix: [Content(), ToolCall(), Content()]
        test_utils::assert_content(&results[0], "Let me check that for you. ");
        test_utils::assert_tool_call(
            &results[1],
            "get_time",
            serde_json::json!({"timezone": "UTC"}),
        );
        test_utils::assert_content(&results[2], " Here's the time.");

        // Verify content reconstruction excludes tool calls
        let reconstructed = test_utils::reconstruct_content(&results);
        assert_eq!(
            reconstructed,
            "Let me check that for you.  Here's the time."
        );
    }

    #[tokio::test]
    async fn test_jailed_stream_mistral_parser_repeated_close_markers() {
        // Framed Mistral call immediately followed by consecutive [/TOOL_CALLS]
        // close markers. The jail must consume through ALL adjacent closers so
        // none leak into trailing content. Regression for the streaming
        // end-position only advancing past the first close marker.
        // Input: "[TOOL_CALLS][{...}][/TOOL_CALLS][/TOOL_CALLS]" + " All set."
        let chunks = vec![
            create_mock_response_chunk("[TOOL_CALLS]".to_string(), 0),
            create_mock_response_chunk("[{\"name\": \"get_time\", ".to_string(), 0),
            create_mock_response_chunk("\"arguments\": {\"timezone\": \"UTC\"}}]".to_string(), 0),
            create_mock_response_chunk("[/TOOL_CALLS][/TOOL_CALLS]".to_string(), 0),
            create_mock_response_chunk(" All set.".to_string(), 0),
        ];

        let input_stream = stream::iter(chunks);

        let jail = JailedStream::builder().tool_call_parser("mistral").build();

        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        // Exactly one tool call; no [/TOOL_CALLS] marker leaks into content.
        let reconstructed = test_utils::reconstruct_content(&results);
        assert!(
            !reconstructed.contains("[/TOOL_CALLS]"),
            "repeated close markers must not leak into normal_text, got: {reconstructed:?}"
        );
        assert_eq!(
            reconstructed.trim(),
            "All set.",
            "only the trailing prose should remain as content"
        );
        let tool_calls: Vec<_> = results
            .iter()
            .filter(|r| {
                r.data
                    .as_ref()
                    .and_then(|d| d.choices.first())
                    .and_then(|c| c.delta.tool_calls.as_ref())
                    .is_some_and(|tc| !tc.is_empty())
            })
            .collect();
        assert_eq!(tool_calls.len(), 1, "should emit exactly one tool call");
        test_utils::assert_tool_call(
            tool_calls[0],
            "get_time",
            serde_json::json!({"timezone": "UTC"}),
        );
    }

    #[tokio::test]
    async fn test_jailed_stream_phi4_parser() {
        // Tests Phi4 format tool call parsing with functools[ pattern
        // Input: "I'll analyze this data. " + "functools[{\"name\": \"analyze_data\", \"arguments\": {\"dataset\": \"sales_data\"}}]" + " Analysis complete."
        // Expected output: 4 chunks [Content(), ToolCall(), Content(), Finish(ToolCalls)]
        let chunks = vec![
            create_mock_response_chunk("I'll analyze this data. ".to_string(), 0),
            create_mock_response_chunk("functools[".to_string(), 0),
            create_mock_response_chunk("{\"name\": \"analyze_data\", ".to_string(), 0),
            create_mock_response_chunk(
                "\"arguments\": {\"dataset\": \"sales_data\"}}".to_string(),
                0,
            ),
            create_mock_response_chunk("]".to_string(), 0),
            create_mock_response_chunk(" Analysis complete.".to_string(), 0),
        ];

        let input_stream = stream::iter(chunks);

        // Create JailedStream with Phi4 parser
        let jail = JailedStream::builder().tool_call_parser("phi4").build();

        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        assert_synthesized_tool_calls_finish(&results, 3, 0);

        // Verify the non-terminal prefix: [Content(), ToolCall(), Content()]
        test_utils::assert_content(&results[0], "I'll analyze this data. ");
        test_utils::assert_tool_call(
            &results[1],
            "analyze_data",
            serde_json::json!({"dataset": "sales_data"}),
        );
        test_utils::assert_content(&results[2], " Analysis complete.");

        // Verify content reconstruction excludes tool calls
        let reconstructed = test_utils::reconstruct_content(&results);
        assert_eq!(reconstructed, "I'll analyze this data.  Analysis complete.");
    }

    #[tokio::test]
    async fn test_jailed_stream_llama3_json_parser() {
        // Tests Llama3 JSON format tool call parsing with <|python_tag|> pattern
        // Input: "Let me run some code. " + "<|python_tag|>{\"name\": \"execute_code\", \"arguments\": {\"code\": \"print('Hello')\"}}" + " Done executing."
        // Expected output: 4 chunks [Content(), ToolCall(), Content(), Finish(ToolCalls)]
        let chunks = vec![
            create_mock_response_chunk("Let me run some code. ".to_string(), 0),
            create_mock_response_chunk("<|python_tag|>".to_string(), 0),
            create_mock_response_chunk("{\"name\": \"execute_code\", ".to_string(), 0),
            create_mock_response_chunk(
                "\"arguments\": {\"code\": \"print('Hello')\"}}".to_string(),
                0,
            ),
            create_mock_response_chunk(" Done executing.".to_string(), 0),
        ];

        let input_stream = stream::iter(chunks);

        // Create JailedStream with llama3_json parser
        let jail = JailedStream::builder()
            .tool_call_parser("llama3_json")
            .build();

        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        assert_synthesized_tool_calls_finish(&results, 3, 0);

        // Verify the non-terminal prefix: [Content(), ToolCall(), Content()]
        test_utils::assert_content(&results[0], "Let me run some code. ");
        test_utils::assert_tool_call(
            &results[1],
            "execute_code",
            serde_json::json!({"code": "print('Hello')"}),
        );
        test_utils::assert_content(&results[2], " Done executing.");

        // Verify content reconstruction excludes tool calls
        let reconstructed = test_utils::reconstruct_content(&results);
        assert_eq!(reconstructed, "Let me run some code.  Done executing.");
    }

    #[tokio::test]
    async fn test_jailed_stream_false_positive_json() {
        // Tests that JSON-like content doesn't trigger false positive tool call detection
        // Input: "I can explain JSON format. " + "Here's an example: { \"key\": \"value\" }" + " is a simple JSON object. " + "Hope that helps!"
        // Expected output: 4 chunks [Content(), Content(), Content(), Content()] - no jailing
        let chunks = vec![
            create_mock_response_chunk("I can explain JSON format. ".to_string(), 0),
            create_mock_response_chunk("Here's an example: { \"key\": \"value\" }".to_string(), 0),
            create_mock_response_chunk(" is a simple JSON object. ".to_string(), 0),
            create_mock_response_chunk("Hope that helps!".to_string(), 0),
        ];

        let input_stream = stream::iter(chunks);

        // Create JailedStream with mistral parser (which specifically looks for [{ or [TOOL_CALLS] patterns)
        let jail = JailedStream::builder().tool_call_parser("mistral").build();

        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        // The "{" pattern triggers jailing, so some chunks get combined
        assert_eq!(results.len(), 2);

        // Verify exact output structure: content chunks
        test_utils::assert_content(&results[0], "I can explain JSON format. ");
        test_utils::assert_content(
            &results[1],
            "Here's an example: { \"key\": \"value\" } is a simple JSON object. Hope that helps!",
        );

        // Verify no tool calls were detected and all content preserved
        let reconstructed = test_utils::reconstruct_content(&results);
        assert_eq!(
            reconstructed,
            "I can explain JSON format. Here's an example: { \"key\": \"value\" } is a simple JSON object. Hope that helps!"
        );
    }

    #[tokio::test]
    async fn test_jailed_stream_malformed_tool_call() {
        // Tests graceful handling of malformed JSON within tool call markers
        // Input: "Let me call a function. " + "<TOOLCALL>[{\"name\": \"broken_func\", \"arguments\": {\"param\": incomplete</TOOLCALL>" + " Function call attempt finished."
        // Expected output: 3 chunks [Content(), Content(malformed), Content()] - parser fails gracefully
        let chunks = vec![
            create_mock_response_chunk("Let me call a function. ".to_string(), 0),
            create_mock_response_chunk("<TOOLCALL>".to_string(), 0),
            create_mock_response_chunk("[{\"name\": \"broken_func\", ".to_string(), 0),
            create_mock_response_chunk("\"arguments\": {\"param\": incomplete".to_string(), 0), // Malformed JSON
            create_mock_response_chunk("</TOOLCALL>".to_string(), 0),
            create_mock_response_chunk(" Function call attempt finished.".to_string(), 0),
        ];

        let input_stream = stream::iter(chunks);

        // Create JailedStream with nemotron_deci parser
        let jail = JailedStream::builder()
            .tool_call_parser("nemotron_deci")
            .build();

        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        // Jailing combines the tool call content into fewer chunks
        assert_eq!(
            results.len(),
            3,
            "Should handle malformed JSON gracefully and jail appropriately"
        );

        // Verify exact output structure: [Content(), Content(complete jailed content)]
        test_utils::assert_content(&results[0], "Let me call a function. ");
        test_utils::assert_content(
            &results[1],
            "<TOOLCALL>[{\"name\": \"broken_func\", \"arguments\": {\"param\": incomplete</TOOLCALL>",
        );

        // Verify malformed content is preserved as text (including markers when parsing fails)
        let reconstructed = test_utils::reconstruct_content(&results);
        assert_eq!(
            reconstructed,
            "Let me call a function. <TOOLCALL>[{\"name\": \"broken_func\", \"arguments\": {\"param\": incomplete</TOOLCALL> Function call attempt finished."
        );
    }

    #[tokio::test]
    async fn test_jailed_stream_partial_tool_call() {
        // Tests handling of incomplete tool call when stream ends abruptly.
        // After PR #8888, finalize() runs `try_tool_call_parse_aggregate_finalize`
        // which enables EOF recovery — the parser balances the unclosed braces
        // and surfaces the call (with whatever args were captured) instead of
        // dropping it as plain text. Streaming early-exit still requires the
        // end-token to actually arrive, so this only fires at stream end.
        //
        // Input: "Starting function call. " + "<TOOLCALL>[{\"name\": \"incomplete_func\", \"arguments\": {" (no end marker)
        // Expected output: 3 chunks
        // [Content(), ToolCall(incomplete_func, {}), Finish(ToolCalls)]
        let chunks = vec![
            create_mock_response_chunk("Starting function call. ".to_string(), 0),
            create_mock_response_chunk("<TOOLCALL>".to_string(), 0),
            create_mock_response_chunk("[{\"name\": \"incomplete_func\", ".to_string(), 0),
            create_mock_response_chunk("\"arguments\": {".to_string(), 0),
            // Stream ends abruptly without closing the tool call
        ];

        let input_stream = stream::iter(chunks);

        // Create JailedStream with nemotron_deci parser
        let jail = JailedStream::builder()
            .tool_call_parser("nemotron_deci")
            .build();

        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        assert_synthesized_tool_calls_finish(&results, 2, 0);

        test_utils::assert_content(&results[0], "Starting function call. ");
        test_utils::assert_tool_call(&results[1], "incomplete_func", serde_json::json!({}));
    }

    #[tokio::test]
    async fn test_jailed_stream_empty_stream() {
        // Input chunks: []
        //
        // Expected output: []
        let chunks: Vec<Annotated<CreateChatCompletionStreamResponse>> = vec![];
        let input_stream = stream::iter(chunks);

        // Create JailedStream
        let jail = JailedStream::builder()
            .tool_call_parser("nemotron_deci")
            .jail_start_sequence("<jail>")
            .jail_end_sequence("</jail>")
            .build();

        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        // === Verify chunk count ===
        assert_eq!(
            results.len(),
            0,
            "Empty stream should produce exactly 0 results"
        );

        // === Verify content reconstruction ===
        assert_eq!(
            reconstruct_content(&results),
            "",
            "Empty stream should reconstruct to empty string"
        );
    }

    #[tokio::test]
    async fn test_jailed_stream_multiple_tool_calls() {
        // Input chunks: 9 chunks for 2 tool calls with content between
        //
        // Expected output:
        // [0] Content("I'll help with multiple tasks. ")
        // [1] ToolCall("get_weather", {"city": "NYC"})
        // [2] Content(" Now let me get the time. ")
        // [3] ToolCall("get_time", {"timezone": "EST"})
        // [4] Content(" Both tasks completed!")
        // [5] Finish(ToolCalls)
        let chunks = vec![
            create_mock_response_chunk("I'll help with multiple tasks. ".to_string(), 0),
            // First tool call
            create_mock_response_chunk("<TOOLCALL>".to_string(), 0),
            create_mock_response_chunk(
                "[{\"name\": \"get_weather\", \"arguments\": {\"city\": \"NYC\"}}]".to_string(),
                0,
            ),
            create_mock_response_chunk("</TOOLCALL>".to_string(), 0),
            create_mock_response_chunk(" Now let me get the time. ".to_string(), 0),
            // Second tool call
            create_mock_response_chunk("<TOOLCALL>".to_string(), 0),
            create_mock_response_chunk(
                "[{\"name\": \"get_time\", \"arguments\": {\"timezone\": \"EST\"}}]".to_string(),
                0,
            ),
            create_mock_response_chunk("</TOOLCALL>".to_string(), 0),
            create_mock_response_chunk(" Both tasks completed!".to_string(), 0),
        ];

        let input_stream = stream::iter(chunks);

        // Create JailedStream
        let jail = JailedStream::builder()
            .tool_call_parser("nemotron_deci")
            .build();

        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        assert_synthesized_tool_calls_finish(&results, 5, 0);

        // === Verify individual chunks ===
        assert_content(&results[0], "I'll help with multiple tasks. ");
        assert_tool_call(&results[1], "get_weather", json!({"city": "NYC"}));
        assert_content(&results[2], " Now let me get the time. ");
        assert_tool_call(&results[3], "get_time", json!({"timezone": "EST"}));
        assert_content(&results[4], " Both tasks completed!");

        // === Verify content reconstruction ===
        let expected_content =
            "I'll help with multiple tasks.  Now let me get the time.  Both tasks completed!";
        assert_eq!(
            reconstruct_content(&results),
            expected_content,
            "Content reconstruction should exclude tool calls and preserve text flow"
        );
    }

    #[tokio::test]
    async fn test_jailed_stream_tool_call_across_many_chunks() {
        // Tests extreme fragmentation: tool call split across 65 individual character chunks
        // Input: "I'll process your request. " + "<TOOLCALL>[{"name": "process_data", "arguments": {}}]</TOOLCALL>" + " Processing complete!"
        // Expected output: 4 chunks [Content(), ToolCall(), Content(), Finish(ToolCalls)]
        let chunks = vec![
            create_mock_response_chunk("I'll process your request. ".to_string(), 0),
            create_mock_response_chunk("<".to_string(), 0),
            create_mock_response_chunk("T".to_string(), 0),
            create_mock_response_chunk("O".to_string(), 0),
            create_mock_response_chunk("O".to_string(), 0),
            create_mock_response_chunk("L".to_string(), 0),
            create_mock_response_chunk("C".to_string(), 0),
            create_mock_response_chunk("A".to_string(), 0),
            create_mock_response_chunk("L".to_string(), 0),
            create_mock_response_chunk("L".to_string(), 0),
            create_mock_response_chunk(">".to_string(), 0),
            create_mock_response_chunk("[".to_string(), 0),
            create_mock_response_chunk("{".to_string(), 0),
            create_mock_response_chunk("\"".to_string(), 0),
            create_mock_response_chunk("n".to_string(), 0),
            create_mock_response_chunk("a".to_string(), 0),
            create_mock_response_chunk("m".to_string(), 0),
            create_mock_response_chunk("e".to_string(), 0),
            create_mock_response_chunk("\"".to_string(), 0),
            create_mock_response_chunk(":".to_string(), 0),
            create_mock_response_chunk(" ".to_string(), 0),
            create_mock_response_chunk("\"".to_string(), 0),
            create_mock_response_chunk("p".to_string(), 0),
            create_mock_response_chunk("r".to_string(), 0),
            create_mock_response_chunk("o".to_string(), 0),
            create_mock_response_chunk("c".to_string(), 0),
            create_mock_response_chunk("e".to_string(), 0),
            create_mock_response_chunk("s".to_string(), 0),
            create_mock_response_chunk("s".to_string(), 0),
            create_mock_response_chunk("_".to_string(), 0),
            create_mock_response_chunk("d".to_string(), 0),
            create_mock_response_chunk("a".to_string(), 0),
            create_mock_response_chunk("t".to_string(), 0),
            create_mock_response_chunk("a".to_string(), 0),
            create_mock_response_chunk("\"".to_string(), 0),
            create_mock_response_chunk(",".to_string(), 0),
            create_mock_response_chunk(" ".to_string(), 0),
            create_mock_response_chunk("\"".to_string(), 0),
            create_mock_response_chunk("a".to_string(), 0),
            create_mock_response_chunk("r".to_string(), 0),
            create_mock_response_chunk("g".to_string(), 0),
            create_mock_response_chunk("u".to_string(), 0),
            create_mock_response_chunk("m".to_string(), 0),
            create_mock_response_chunk("e".to_string(), 0),
            create_mock_response_chunk("n".to_string(), 0),
            create_mock_response_chunk("t".to_string(), 0),
            create_mock_response_chunk("s".to_string(), 0),
            create_mock_response_chunk("\"".to_string(), 0),
            create_mock_response_chunk(":".to_string(), 0),
            create_mock_response_chunk(" ".to_string(), 0),
            create_mock_response_chunk("{".to_string(), 0),
            create_mock_response_chunk("}".to_string(), 0),
            create_mock_response_chunk("}".to_string(), 0),
            create_mock_response_chunk("]".to_string(), 0),
            create_mock_response_chunk("<".to_string(), 0),
            create_mock_response_chunk("/".to_string(), 0),
            create_mock_response_chunk("T".to_string(), 0),
            create_mock_response_chunk("O".to_string(), 0),
            create_mock_response_chunk("O".to_string(), 0),
            create_mock_response_chunk("L".to_string(), 0),
            create_mock_response_chunk("C".to_string(), 0),
            create_mock_response_chunk("A".to_string(), 0),
            create_mock_response_chunk("L".to_string(), 0),
            create_mock_response_chunk("L".to_string(), 0),
            create_mock_response_chunk(">".to_string(), 0),
            create_mock_response_chunk(" Processing complete!".to_string(), 0),
        ];

        let input_stream = stream::iter(chunks);

        // Create JailedStream
        let jail = JailedStream::builder()
            .tool_call_parser("nemotron_deci")
            .build();

        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        // Should consolidate extreme fragmentation into 3 clean chunks
        // Input: "I'll process your request. " + 54-char tool call + " Processing complete!"
        // Expected output: [Content(), ToolCall(), Content(), Finish(ToolCalls)]
        assert_synthesized_tool_calls_finish(&results, 3, 0);

        // Verify the non-terminal prefix.
        test_utils::assert_content(&results[0], "I'll process your request. ");
        test_utils::assert_tool_call(&results[1], "process_data", serde_json::json!({}));
        test_utils::assert_content(&results[2], " Processing complete!");

        // Verify content reconstruction excludes tool calls
        let reconstructed = test_utils::reconstruct_content(&results);
        assert_eq!(
            reconstructed,
            "I'll process your request.  Processing complete!"
        );
    }

    #[tokio::test]
    async fn test_jailed_stream_preserves_metadata() {
        // Test metadata preservation through jail processing
        let test_id = Some("correlation-id-123".to_string());
        let test_event = Some("request-processing".to_string());
        let test_comment = Some(vec![
            "upstream-correlation".to_string(),
            "debug-info".to_string(),
        ]);

        // Create chunks with specific metadata for the jail trigger
        let chunks = vec![
            create_annotated_chunk(
                "I'll help you with that. ".to_string(),
                0,
                None, // No metadata on first chunk
                None,
                None,
            ),
            create_annotated_chunk(
                "<tool_call>".to_string(),
                0,
                test_id.clone(), // Metadata on jail trigger chunk
                test_event.clone(),
                test_comment.clone(),
            ),
            create_mock_response_chunk("{\"name\": \"search_web\", ".to_string(), 0),
            create_mock_response_chunk("\"arguments\": {\"query\": \"test\"}}".to_string(), 0),
            create_mock_response_chunk("</tool_call>".to_string(), 0),
            create_mock_response_chunk(" Processing complete.".to_string(), 0),
            test_utils::create_final_response_chunk(0), // Backend finish_reason chunk
        ];

        let input_stream = stream::iter(chunks);

        // Create JailedStream with Hermes parser
        let jail = JailedStream::builder().tool_call_parser("hermes").build();

        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        // Should get 3 chunks: before jail, tool call response, after jail
        assert!(
            results.len() >= 3,
            "Should have at least 3 chunks, got {}",
            results.len()
        );

        // Find the tool call chunk (the one with tool_calls, not the finish_reason chunk)
        let tool_call_chunk = results
            .iter()
            .find(|r| {
                r.data
                    .as_ref()
                    .and_then(|d| d.choices.first())
                    .map(|c| c.delta.tool_calls.is_some())
                    .unwrap_or(false)
            })
            .expect("Should have a tool call response chunk");

        // Verify metadata is preserved
        assert_eq!(
            tool_call_chunk.id, test_id,
            "ID should be preserved from jail trigger chunk"
        );
        assert_eq!(
            tool_call_chunk.event, test_event,
            "Event should be preserved from jail trigger chunk"
        );
        assert_eq!(
            tool_call_chunk.comment, test_comment,
            "Comment should be preserved from jail trigger chunk"
        );

        // Verify tool call was parsed correctly
        let tool_calls = &tool_call_chunk.data.as_ref().unwrap().choices[0]
            .delta
            .tool_calls;
        assert!(tool_calls.is_some(), "Should have tool calls");
        let tool_calls = tool_calls.as_ref().unwrap();
        assert_eq!(tool_calls.len(), 1, "Should have exactly one tool call");
        assert_eq!(
            tool_calls[0]
                .function
                .as_ref()
                .unwrap()
                .name
                .as_ref()
                .unwrap(),
            "search_web"
        );
    }

    #[tokio::test]
    async fn test_jailed_stream_preserves_metadata_on_stream_end() {
        // Test metadata preservation when stream ends while jailed
        let test_id = Some("end-correlation-456".to_string());
        let test_event = Some("stream-termination".to_string());
        let test_comment = Some(vec!["incomplete-processing".to_string()]);

        // Create chunks that end while jailed (no explicit end marker)
        let chunks = vec![
            create_mock_response_chunk("Starting function call: ".to_string(), 0),
            create_annotated_chunk(
                "<tool_call>".to_string(), // This chunk triggers jail and has metadata
                0,
                test_id.clone(),
                test_event.clone(),
                test_comment.clone(),
            ),
            create_mock_response_chunk(
                "{\"name\": \"incomplete_call\"".to_string(), // No closing brace
                0,
            ),
        ];

        let input_stream = stream::iter(chunks);

        // Create JailedStream with Hermes parser
        let jail = JailedStream::builder().tool_call_parser("hermes").build();

        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        // The first chunk passes through, stream end releases the accumulated tool
        // call, and the finish-reason postprocessor adds its terminal chunk.
        assert_synthesized_tool_calls_finish(&results, 2, 0);

        // The second chunk is the accumulated content released when stream ended
        let accumulated_chunk = &results[1];

        // Verify metadata is preserved from the jail trigger
        assert_eq!(
            accumulated_chunk.id, test_id,
            "ID should be preserved when stream ends while jailed"
        );
        assert_eq!(
            accumulated_chunk.event, test_event,
            "Event should be preserved when stream ends while jailed"
        );
        assert_eq!(
            accumulated_chunk.comment, test_comment,
            "Comment should be preserved when stream ends while jailed"
        );

        // Verify inner response metadata carries forward real stream values (not placeholders)
        let inner = accumulated_chunk.data.as_ref().unwrap();
        assert_eq!(
            inner.id, "test-id",
            "Inner response id should carry forward from real stream chunks, not be 'stream-end'"
        );
        assert_eq!(
            inner.model, "test-model",
            "Inner response model should carry forward from real stream chunks, not be 'unknown'"
        );
        assert_eq!(
            inner.created, 1234567890,
            "Inner response created should carry forward from real stream chunks, not be 0"
        );

        // The hermes parser (dynamo-parsers 2.0.1, PR #63) never surfaces tool-call
        // markup to the client: a call truncated at stream end is recovered as a real
        // tool call and the raw `<tool_call>` markup is stripped, rather than leaking
        // the buffer as text. So the released chunk carries the recovered call with
        // empty content (the metadata-preservation checks above are the test's subject).
        let content = &inner.choices[0].delta.content;
        assert_eq!(
            content.as_ref().map(test_utils::extract_text),
            Some(""),
            "Released chunk must not leak raw tool-call markup as content"
        );
        let tool_calls = inner.choices[0].delta.tool_calls.as_ref();
        assert_eq!(
            tool_calls.map(|tc| tc.len()),
            Some(1),
            "Truncated call must be recovered as a tool call, not leaked as text"
        );
        assert_eq!(
            tool_calls.unwrap()[0]
                .function
                .as_ref()
                .and_then(|f| f.name.as_deref()),
            Some("incomplete_call"),
            "Recovered tool call should carry the parsed function name"
        );
    }

    #[tokio::test]
    async fn test_jailed_stream_metadata_edge_cases() {
        // Test edge cases: empty metadata, partial metadata, etc.
        let chunks = vec![
            create_annotated_chunk(
                "Text with ".to_string(),
                0,
                Some("".to_string()), // Empty string ID
                None,                 // No event
                Some(vec![]),         // Empty comment vector
            ),
            create_annotated_chunk(
                "<tool_call>".to_string(),
                0,
                None,                                 // No ID
                Some("partial-metadata".to_string()), // Only event
                None,                                 // No comment
            ),
            create_mock_response_chunk("{\"name\": \"test\", \"arguments\": {}}".to_string(), 0),
            create_mock_response_chunk("</tool_call>".to_string(), 0),
            test_utils::create_final_response_chunk(0), // Backend finish_reason chunk
        ];

        let input_stream = stream::iter(chunks);

        let jail = JailedStream::builder().tool_call_parser("hermes").build();

        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        // Find the tool call chunk (the one with tool_calls, not the finish_reason chunk)
        let tool_call_chunk = results
            .iter()
            .find(|r| {
                r.data
                    .as_ref()
                    .and_then(|d| d.choices.first())
                    .map(|c| c.delta.tool_calls.is_some())
                    .unwrap_or(false)
            })
            .expect("Should have a tool call response chunk");

        // Verify partial metadata is preserved correctly
        assert_eq!(tool_call_chunk.id, None, "Should preserve None ID");
        assert_eq!(
            tool_call_chunk.event,
            Some("partial-metadata".to_string()),
            "Should preserve event"
        );
        assert_eq!(
            tool_call_chunk.comment, None,
            "Should preserve None comment"
        );
    }

    #[tokio::test]
    async fn test_jailed_stream_trailing_content_same_chunk() {
        // Input chunks:
        // [0] "I'll help you. "
        // [1] "<tool_call>"
        // [2] "{\"name\": \"search\", \"arguments\": {}}"
        // [3] "</tool_call>trailing text that should not be lost"
        //
        // Expected output:
        // [0] Content("I'll help you. ")
        // [1] ToolCall("search", {})
        // [2] Content("trailing text that should not be lost")
        // [3] Finish(ToolCalls)
        let chunks = vec![
            create_mock_response_chunk("I'll help you. ".to_string(), 0),
            create_mock_response_chunk("<tool_call>".to_string(), 0),
            create_mock_response_chunk("{\"name\": \"search\", \"arguments\": {}}".to_string(), 0),
            // This chunk contains both the end marker AND trailing content
            create_mock_response_chunk(
                "</tool_call>trailing text that should not be lost".to_string(),
                0,
            ),
        ];

        let input_stream = stream::iter(chunks);

        let jail = JailedStream::builder().tool_call_parser("hermes").build();

        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        assert_synthesized_tool_calls_finish(&results, 3, 0);

        // === Verify individual chunks ===
        assert_content(&results[0], "I'll help you. ");
        assert_tool_call(&results[1], "search", json!({}));
        assert_content(&results[2], "trailing text that should not be lost");

        // === Verify content reconstruction ===
        let expected_content = "I'll help you. trailing text that should not be lost";
        assert_eq!(
            reconstruct_content(&results),
            expected_content,
            "Content reconstruction should preserve initial and trailing text"
        );
    }

    #[tokio::test]
    async fn test_jailed_stream_early_exit_with_trailing() {
        // Tests early exit when complete tool call is detected in chunk that also contains trailing content
        // Input: "Starting task: " + "<tool_call>{\"name\": \"complete_task\", \"arguments\": {}}" + "</tool_call> Task completed successfully."
        // Expected output: 4 chunks [Content(), ToolCall(), Content(), Finish(ToolCalls)]
        let chunks = vec![
            create_mock_response_chunk("Starting task: ".to_string(), 0),
            create_mock_response_chunk(
                "<tool_call>{\"name\": \"complete_task\", \"arguments\": {}}".to_string(),
                0,
            ),
            // Early exit should happen here, but we also have trailing content
            create_mock_response_chunk("</tool_call> Task completed successfully.".to_string(), 0),
        ];

        let input_stream = stream::iter(chunks);

        let jail = JailedStream::builder().tool_call_parser("hermes").build();

        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        assert_synthesized_tool_calls_finish(&results, 3, 0);

        // Verify the non-terminal prefix: [Content(), ToolCall(), Content()]
        test_utils::assert_content(&results[0], "Starting task: ");
        test_utils::assert_tool_call(&results[1], "complete_task", serde_json::json!({}));
        test_utils::assert_content(&results[2], " Task completed successfully.");

        // Verify content reconstruction excludes tool calls but preserves trailing
        let reconstructed = test_utils::reconstruct_content(&results);
        assert_eq!(
            reconstructed,
            "Starting task:  Task completed successfully."
        );
    }

    #[tokio::test]
    async fn test_multiple_choices_independent_jailing() {
        // Test that different choices can jail and unjail independently
        // This test will FAIL with the current HashMap-based implementation
        let chunks = vec![
            // Chunk 1: All choices start normally
            create_multi_choice_chunk(vec![
                ("Starting task A. ".to_string(), 0),
                ("Starting task B. ".to_string(), 1),
                ("Starting task C. ".to_string(), 2),
            ]),
            // Chunk 2: Choice 0 starts tool call (gets jailed), others continue
            create_multi_choice_chunk(vec![
                ("<tool_call>".to_string(), 0),    // Choice 0 jailed
                ("Continuing B. ".to_string(), 1), // Choice 1 continues
                ("Continuing C. ".to_string(), 2), // Choice 2 continues
            ]),
            // Chunk 3: Choice 0 still jailed, Choice 2 starts tool call
            create_multi_choice_chunk(vec![
                ("{\"name\": \"tool_a\"".to_string(), 0), // Choice 0 still jailed
                ("More B content. ".to_string(), 1),      // Choice 1 continues
                ("<tool_call>".to_string(), 2),           // Choice 2 now jailed
            ]),
            // Chunk 4: Choice 0 finishes tool call, Choice 2 continues tool call
            create_multi_choice_chunk(vec![
                (", \"arguments\": {}}</tool_call>".to_string(), 0), // Choice 0 unjails
                ("Final B. ".to_string(), 1),                        // Choice 1 continues
                ("{\"name\": \"tool_c\", \"arguments\": {}}".to_string(), 2), // Choice 2 still jailed
            ]),
            // Chunk 5: Choice 2 finishes tool call
            create_multi_choice_chunk(vec![
                ("After tool A. ".to_string(), 0), // Choice 0 continues after unjail
                ("Done with B. ".to_string(), 1),  // Choice 1 continues
                ("</tool_call>".to_string(), 2),   // Choice 2 unjails
            ]),
            // Chunk 6: Backend finish_reason chunks for all choices
            test_utils::create_multi_choice_finish_chunk(vec![0, 1, 2]),
        ];

        let input_stream = stream::iter(chunks);

        let jail = JailedStream::builder().tool_call_parser("hermes").build();

        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        // EXPECTED BEHAVIOR (will fail with current implementation):
        // - Choice 1 should stream continuously (never jailed)
        // - Choice 0 should jail from chunk 2 until chunk 4
        // - Choice 2 should jail from chunk 3 until chunk 5
        // - Each choice should emit independently

        // Verify choice 1 was never interrupted (should have ~5 chunks of content)
        let choice_1_chunks: Vec<_> = results
            .iter()
            .filter_map(|r| r.data.as_ref())
            .flat_map(|d| &d.choices)
            .filter(|c| c.index == 1 && c.delta.content.is_some())
            .collect();

        assert!(
            choice_1_chunks.len() >= 4,
            "Choice 1 should have multiple continuous chunks, got {}",
            choice_1_chunks.len()
        );

        // Verify choice 0 has a tool call response
        let choice_0_tool_calls: Vec<_> = results
            .iter()
            .filter_map(|r| r.data.as_ref())
            .flat_map(|d| &d.choices)
            .filter(|c| c.index == 0 && c.finish_reason == Some(FinishReason::ToolCalls))
            .collect();

        assert!(
            !choice_0_tool_calls.is_empty(),
            "Choice 0 should have tool call response"
        );

        // Verify choice 2 has a tool call response
        let choice_2_tool_calls: Vec<_> = results
            .iter()
            .filter_map(|r| r.data.as_ref())
            .flat_map(|d| &d.choices)
            .filter(|c| c.index == 2 && c.finish_reason == Some(FinishReason::ToolCalls))
            .collect();

        assert!(
            !choice_2_tool_calls.is_empty(),
            "Choice 2 should have tool call response"
        );
    }

    #[tokio::test]
    async fn test_deterministic_choice_ordering() {
        // Test that choices are processed in deterministic order (0, 1, 2...)
        // This test will FAIL with the current HashMap implementation
        let chunks = vec![
            // All choices have tool calls that complete at the same time
            create_multi_choice_chunk(vec![
                (
                    "<tool_call>{\"name\": \"tool_0\", \"arguments\": {}}</tool_call>".to_string(),
                    0,
                ),
                (
                    "<tool_call>{\"name\": \"tool_1\", \"arguments\": {}}</tool_call>".to_string(),
                    1,
                ),
                (
                    "<tool_call>{\"name\": \"tool_2\", \"arguments\": {}}</tool_call>".to_string(),
                    2,
                ),
            ]),
            test_utils::create_multi_choice_finish_chunk(vec![0, 1, 2]),
        ];

        let input_stream = stream::iter(chunks);

        let jail = JailedStream::builder().tool_call_parser("hermes").build();

        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        // Find all tool call responses
        let mut tool_call_responses: Vec<_> = results
            .iter()
            .filter_map(|r| r.data.as_ref())
            .flat_map(|d| &d.choices)
            .filter(|c| c.finish_reason == Some(FinishReason::ToolCalls))
            .collect();

        // Sort by the order they appear in the results
        // With HashMap, this order will be non-deterministic
        // With Vec, this should always be [0, 1, 2]
        tool_call_responses.sort_by_key(|c| c.index);

        assert_eq!(
            tool_call_responses.len(),
            3,
            "Should have 3 tool call responses"
        );

        // Run this test multiple times to verify determinism
        for run in 0..5 {
            let chunks = vec![
                create_multi_choice_chunk(vec![
                    (
                        "<tool_call>{\"name\": \"tool_0\", \"arguments\": {}}</tool_call>"
                            .to_string(),
                        0,
                    ),
                    (
                        "<tool_call>{\"name\": \"tool_1\", \"arguments\": {}}</tool_call>"
                            .to_string(),
                        1,
                    ),
                    (
                        "<tool_call>{\"name\": \"tool_2\", \"arguments\": {}}</tool_call>"
                            .to_string(),
                        2,
                    ),
                ]),
                test_utils::create_multi_choice_finish_chunk(vec![0, 1, 2]),
            ];

            let input_stream = stream::iter(chunks);
            let jail = JailedStream::builder().tool_call_parser("hermes").build();
            let run_results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

            let run_responses: Vec<_> = run_results
                .iter()
                .filter_map(|r| r.data.as_ref())
                .flat_map(|d| &d.choices)
                .filter(|c| c.finish_reason == Some(FinishReason::ToolCalls))
                .collect();

            // The order should be consistent across runs
            // This will fail with HashMap due to non-deterministic iteration
            let indices: Vec<u32> = run_responses.iter().map(|c| c.index).collect();
            assert_eq!(
                indices,
                vec![0, 1, 2],
                "Choice processing order should be deterministic on run {}",
                run
            );
        }
    }

    #[tokio::test]
    async fn test_usage_chunk_preserved() {
        // Create one chunk with choices (content) and one chunk with only usage/no choices.
        let content_chunk = create_mock_response_chunk("Hello, world!".to_string(), 0);
        let mut usage_chunk = content_chunk.clone();

        // Modify the inner data to be a usage-only chunk
        if let Some(ref mut data) = usage_chunk.data {
            data.choices.clear();
            data.usage = Some(CompletionUsage {
                prompt_tokens: 11,
                completion_tokens: 3,
                total_tokens: 14,
                prompt_tokens_details: None,
                completion_tokens_details: None,
            });
        }

        let input_chunks = vec![content_chunk, usage_chunk];
        let input_stream = stream::iter(input_chunks);
        let jail = JailedStream::builder().build();

        let results: Vec<_> = jail.apply(input_stream).collect().await;

        // Validate we have exactly 2 chunks
        assert_eq!(results.len(), 2, "Should have exactly 2 chunks");

        // First chunk should be content chunk
        let content = results[0].data.as_ref().unwrap().choices[0]
            .delta
            .content
            .as_ref()
            .unwrap();
        assert_eq!(
            extract_text(content),
            "Hello, world!",
            "Content chunk should have 'Hello, world!'"
        );

        // Second chunk should be usage-only chunk
        assert!(
            results[1].data.as_ref().unwrap().choices.is_empty(),
            "Usage chunk should have no choices"
        );
        let usage = results[1].data.as_ref().unwrap().usage.as_ref().unwrap();
        assert_eq!(usage.prompt_tokens, 11);
        assert_eq!(usage.completion_tokens, 3);
        assert_eq!(usage.total_tokens, 14);
    }

    #[tokio::test]
    async fn test_multiple_choices_usage_aggregation() {
        // Test that usage is correctly aggregated across multiple choices
        // This test demonstrates how usage should work with n>1

        // For now, this test just documents expected behavior
        // It will need to be expanded once usage aggregation is implemented

        let chunks = vec![create_multi_choice_chunk(vec![
            ("Response A with many tokens".to_string(), 0), // ~5 tokens
            ("Response B".to_string(), 1),                  // ~2 tokens
            ("Response C has even more tokens than A".to_string(), 2), // ~8 tokens
        ])];

        let input_stream = stream::iter(chunks);

        let jail = JailedStream::builder().build();

        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        // TODO: Once usage aggregation is implemented, verify:
        // - Usage chunk has choices: [] (empty array)
        // - completion_tokens = sum of all choices (~15 total)
        // - prompt_tokens counted once
        // - total_tokens = prompt_tokens + completion_tokens

        // For now, just verify we got some results
        assert!(!results.is_empty(), "Should have some results");
    }

    #[tokio::test]
    async fn test_partial_matching_false_positive_prevention() {
        // Input chunks:
        // [0] "n "
        // [1] "<"
        // [2] " 5"
        //
        // Expected output:
        // [0] Content("n ")
        // [1] Content("< 5")  // "<" held as partial, then combined with " 5" when pattern doesn't match
        let chunks = vec![
            create_mock_response_chunk("n ".to_string(), 0),
            create_mock_response_chunk("<".to_string(), 0),
            create_mock_response_chunk(" 5".to_string(), 0),
        ];

        let input_stream = stream::iter(chunks);

        // Use nemotron parser which has <TOOLCALL> as a pattern
        let jail = JailedStream::builder()
            .tool_call_parser("nemotron_deci")
            .build();

        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        // === Verify chunk count ===
        assert_eq!(
            results.len(),
            2,
            "Should emit exactly 2 chunks: 'n ' and '< 5'"
        );

        // === Verify individual chunks ===
        assert_content(&results[0], "n ");
        assert_content(&results[1], "< 5");

        // === Verify negative assertions ===
        // Verify NO tool calls were detected
        for (i, result) in results.iter().enumerate() {
            assert!(
                !has_tool_call(result),
                "Chunk {} should not contain tool calls in mathematical expression",
                i
            );
        }

        // === Verify content reconstruction ===
        assert_eq!(
            reconstruct_content(&results),
            "n < 5",
            "Content reconstruction should preserve the complete mathematical expression"
        );
    }

    #[tokio::test]
    async fn test_partial_matching_suffix_detection() {
        // Input chunks:
        // [0] "text<TO"
        // [1] "OLCALL>[{\"name\": \"test\", \"arguments\": {}}]</TOOLCALL>"
        //
        // Expected output:
        // [0] Content("text")  // "<TO" held as partial
        // [1] ToolCall("test", {})
        // [2] Finish(ToolCalls)
        let chunks = vec![
            create_mock_response_chunk("text<TO".to_string(), 0),
            create_mock_response_chunk(
                "OLCALL>[{\"name\": \"test\", \"arguments\": {}}]</TOOLCALL>".to_string(),
                0,
            ),
        ];

        let input_stream = stream::iter(chunks);

        let jail = JailedStream::builder()
            .tool_call_parser("nemotron_deci")
            .jail_end_sequence("</TOOLCALL>")
            .build();

        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        assert_synthesized_tool_calls_finish(&results, 2, 0);

        // === Verify individual chunks ===
        assert_content(&results[0], "text");
        assert_tool_call(&results[1], "test", json!({}));

        // === Verify negative assertions ===
        // Verify '<' was not emitted in first chunk (held as partial)
        let first_content = extract_content(&results[0]);
        assert!(
            !first_content.contains('<'),
            "First chunk should not contain '<' as it's part of partial match '<TO'"
        );

        // === Verify content reconstruction ===
        assert_eq!(
            reconstruct_content(&results),
            "text",
            "Content reconstruction should only include 'text' (tool call parsed separately)"
        );
    }

    #[tokio::test]
    async fn test_jailed_stream_harmony_parser() {
        // With only the Harmony tool parser configured, analysis is internal
        // reasoning and must not be exposed as normal content.
        let chunks = vec![
            create_mock_response_chunk(
                "<|channel|>analysis<|message|>Need to use function get_current_weather.<|end|>"
                    .to_string(),
                0,
            ),
            create_mock_response_chunk("<|start|>".to_string(), 0),
            create_mock_response_chunk("assistant".to_string(), 0),
            create_mock_response_chunk("<|channel|>".to_string(), 0),
            create_mock_response_chunk(
                "commentary to=functions.get_current_weather <|constrain|>json".to_string(),
                0,
            ),
            create_mock_response_chunk(
                "<|message|>{\"location\":\"San Francisco\"}<|call|>".to_string(),
                0,
            ),
        ];

        let input_stream = stream::iter(chunks);

        let jail = JailedStream::builder().tool_call_parser("harmony").build();
        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        // Should have at least one output containing the parsed tool call.
        assert!(!results.is_empty());

        let content = test_utils::reconstruct_content(&results);
        assert_eq!(content, "");

        // Verify a tool call was parsed with expected name and args
        let tool_call_idx = results
            .iter()
            .position(test_utils::has_tool_call)
            .expect("Should have a tool call result");
        test_utils::assert_tool_call(
            &results[tool_call_idx],
            "get_current_weather",
            json!({"location": "San Francisco"}),
        );
    }

    #[tokio::test]
    async fn test_jailed_stream_harmony_bare_commentary_marker_split() {
        // TOOLCALLING.stream.3: gpt-oss may start a tool call directly at the
        // commentary channel marker, and the marker can split across chunks.
        let chunks = vec![
            create_mock_response_chunk("<|".to_string(), 0),
            create_mock_response_chunk("cha".to_string(), 0),
            create_mock_response_chunk("nnel|".to_string(), 0),
            create_mock_response_chunk(">commentary".to_string(), 0),
            create_mock_response_chunk(" to=functions.get_w".to_string(), 0),
            create_mock_response_chunk("ea".to_string(), 0),
            create_mock_response_chunk("the".to_string(), 0),
            create_mock_response_chunk("r <|c".to_string(), 0),
            create_mock_response_chunk("onstrain|>j".to_string(), 0),
            create_mock_response_chunk("son<|message|>{\"loc".to_string(), 0),
            create_mock_response_chunk("at".to_string(), 0),
            create_mock_response_chunk("ion".to_string(), 0),
            create_mock_response_chunk("\":\"NY".to_string(), 0),
            create_mock_response_chunk("C\"}<|call|>".to_string(), 0),
        ];

        let input_stream = stream::iter(chunks);
        let jail = JailedStream::builder().tool_call_parser("harmony").build();
        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        let content = test_utils::reconstruct_content(&results);
        assert_eq!(content, "");
        assert!(!content.contains("<|channel|>"));
        let tool_call_idx = results
            .iter()
            .position(test_utils::has_tool_call)
            .expect("Should have a tool call result");
        test_utils::assert_tool_call(
            &results[tool_call_idx],
            "get_weather",
            json!({"location": "NYC"}),
        );
    }

    #[tokio::test]
    async fn test_jailed_stream_harmony_analysis_only_drops_content() {
        let chunks = vec![create_mock_response_chunk(
            "<|channel|>analysis<|message|>Need to inspect the request.<|end|>".to_string(),
            0,
        )];

        let input_stream = stream::iter(chunks);
        let jail = JailedStream::builder().tool_call_parser("harmony").build();
        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        let content = test_utils::reconstruct_content(&results);
        assert_eq!(content, "");
        assert!(!content.contains("<|channel|>"));
        assert!(!results.iter().any(test_utils::has_tool_call));
    }

    #[tokio::test]
    async fn test_jailed_stream_harmony_truncated_call_drops_analysis_without_marker_leak() {
        let chunks = vec![create_mock_response_chunk(
            r#"<|channel|>analysis<|message|>Need current weather.<|end|><|start|>assistant<|channel|>commentary to=functions.get_current_weather <|constrain|>json<|message|>{"location":"Hidden City"}"#.to_string(),
            0,
        )];

        let input_stream = stream::iter(chunks);
        let jail = JailedStream::builder().tool_call_parser("harmony").build();
        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        let content = test_utils::reconstruct_content(&results);
        assert_eq!(content, "");
        assert!(!content.contains("<|channel|>"));
        assert!(!content.contains("Need current weather."));
        assert!(!content.contains("Hidden City"));
        assert!(!results.iter().any(test_utils::has_tool_call));
    }

    #[tokio::test]
    async fn test_jailed_stream_harmony_drops_directed_non_function_commentary() {
        let chunks = vec![create_mock_response_chunk(
            r#"<|start|>assistant<|channel|>commentary to=browser.search <|constrain|>json<|message|>{"query":"secret weather"}<|call|>"#.to_string(),
            0,
        )];

        let input_stream = stream::iter(chunks);
        let jail = JailedStream::builder().tool_call_parser("harmony").build();
        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        let content = test_utils::reconstruct_content(&results);
        assert_eq!(content, "");
        assert!(!content.contains("secret weather"));
        assert!(!content.contains("<|channel|>"));
        assert!(!results.iter().any(test_utils::has_tool_call));
    }

    #[tokio::test]
    async fn test_jailed_stream_harmony_drops_recipientless_tool_call_payload() {
        let chunks = vec![create_mock_response_chunk(
            r#"<|start|>assistant<|channel|>commentary <|constrain|>json<|message|>{"location":"NYC"}<|call|>"#.to_string(),
            0,
        )];

        let input_stream = stream::iter(chunks);
        let jail = JailedStream::builder().tool_call_parser("harmony").build();
        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        let content = test_utils::reconstruct_content(&results);
        assert_eq!(content, "");
        assert!(!content.contains("NYC"));
        assert!(!content.contains("<|channel|>"));
        assert!(!results.iter().any(test_utils::has_tool_call));
    }

    #[tokio::test]
    async fn test_deepseek_v3_1() {
        // DeepSeek v3.1 format with two tool calls encoded in special tags
        let text = r#"<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_current_weather<｜tool▁sep｜>{"location": "Berlin", "units": "metric"}<｜tool▁call▁end｜><｜tool▁call▁begin｜>get_weather_forecast<｜tool▁sep｜>{"location": "Berlin", "days": 7, "units": "imperial"}<｜tool▁call▁end｜><｜tool▁call▁begin｜>get_air_quality<｜tool▁sep｜>{"location": "Berlin", "radius": 50}<｜tool▁call▁end｜><｜tool▁calls▁end｜><｜end▁of▁sentence｜>"#;

        let chunks = vec![create_mock_response_chunk(text.to_string(), 0)];

        let input_stream = stream::iter(chunks);

        let jail = JailedStream::builder()
            .tool_call_parser("deepseek_v3_1")
            .build();
        let jailed_stream = jail.apply_with_finish_reason(input_stream);
        let results: Vec<_> = jailed_stream.collect().await;

        // Should have at least one output containing both analysis text and parsed tool call
        assert!(!results.is_empty());

        // Verify a tool call was parsed with expected name and args
        let tool_call_idx = results
            .iter()
            .position(test_utils::has_tool_call)
            .expect("Should have a tool call result");
        test_utils::assert_tool_call(
            &results[tool_call_idx],
            "get_current_weather",
            json!({"location": "Berlin", "units": "metric"}),
        );
        for result in results {
            let Some(data) = result.data else {
                continue;
            };
            for choice in data.choices {
                if let Some(content) = choice.delta.content {
                    assert!(
                        !test_utils::extract_text(&content).contains("<｜tool▁calls▁end｜>"),
                        "Should not contain deepseek special tokens in content"
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn test_deepseek_v3_1_chunk() {
        // DeepSeek v3.1 format with two tool calls encoded in special tags
        let text = r#"<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_current_weather<｜tool▁sep｜>{"location": "Berlin", "units": "metric"}<｜tool▁call▁end｜><｜tool▁call▁begin｜>get_weather_forecast<｜tool▁sep｜>{"location": "Berlin", "days": 7, "units": "imperial"}<｜tool▁call▁end｜><｜tool▁call▁begin｜>get_air_quality<｜tool▁sep｜>{"location": "Berlin", "radius": 50}<｜tool▁call▁end｜><｜tool▁calls▁end｜><｜end▁of▁sentence｜>"#;

        // Split text into words, treating angle-bracketed tokens as one word
        let mut words = Vec::new();
        let mut i = 0;
        let chars: Vec<char> = text.chars().collect();
        while i < chars.len() {
            if chars[i] == '<' {
                // Find the next '>'
                if let Some(end) = chars[i..].iter().position(|&c| c == '>') {
                    let word: String = chars[i..=i + end].iter().collect();
                    words.push(word);
                    i += end + 1;
                } else {
                    // Malformed, just push the rest
                    words.push(chars[i..].iter().collect());
                    break;
                }
            } else if chars[i].is_whitespace() {
                i += 1;
            } else {
                // Collect until next whitespace or '<'
                let start = i;
                while i < chars.len() && !chars[i].is_whitespace() && chars[i] != '<' {
                    i += 1;
                }
                words.push(chars[start..i].iter().collect());
            }
        }

        let chunks = words
            .into_iter()
            .map(|word| create_mock_response_chunk(word, 0))
            .collect::<Vec<_>>();

        let input_stream = stream::iter(chunks);

        let jail = JailedStream::builder()
            .tool_call_parser("deepseek_v3_1")
            .build();
        let jailed_stream = jail.apply_with_finish_reason(input_stream);
        let results: Vec<_> = jailed_stream.collect().await;

        // Should have at least one output containing both analysis text and parsed tool call
        assert!(!results.is_empty());

        // Verify a tool call was parsed with expected name and args
        let tool_call_idx = results
            .iter()
            .position(test_utils::has_tool_call)
            .expect("Should have a tool call result");
        test_utils::assert_tool_call(
            &results[tool_call_idx],
            "get_current_weather",
            json!({"location": "Berlin", "units": "metric"}),
        );
        for result in results {
            let Some(data) = result.data else {
                continue;
            };
            for choice in data.choices {
                if let Some(content) = choice.delta.content {
                    assert!(
                        !test_utils::extract_text(&content).contains("<｜tool▁calls▁end｜>"),
                        "Should not contain deepseek special tokens in content"
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn test_jailed_stream_qwen3_coder_parser() {
        // Input:
        // "I'll call a function. "
        // + "<tool_call><function=get_weather><parameter=location>San Francisco</parameter><parameter=unit>celsius</parameter></function></tool_call>"
        // + " Done."
        // Expected output: 4 chunks [Content(), ToolCall(), Content(), Finish(ToolCalls)]
        let chunks = vec![
            create_mock_response_chunk("I'll call a function. ".to_string(), 0),
            create_mock_response_chunk("<tool_call>".to_string(), 0),
            create_mock_response_chunk("<function=get_weather>".to_string(), 0),
            create_mock_response_chunk(
                "<parameter=location>San Francisco</parameter>".to_string(),
                0,
            ),
            create_mock_response_chunk("<parameter=unit>celsius</parameter>".to_string(), 0),
            create_mock_response_chunk("</function>".to_string(), 0),
            create_mock_response_chunk("</tool_call>".to_string(), 0),
            create_mock_response_chunk(" Done.".to_string(), 0),
        ];

        let input_stream = stream::iter(chunks);

        let jail = JailedStream::builder()
            .tool_call_parser("qwen3_coder")
            .build();

        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        assert_synthesized_tool_calls_finish(&results, 3, 0);

        // Verify the non-terminal prefix: [Content(), ToolCall(), Content()].
        test_utils::assert_content(&results[0], "I'll call a function. ");
        test_utils::assert_tool_call(
            &results[1],
            "get_weather",
            serde_json::json!({"location": "San Francisco", "unit": "celsius"}),
        );
        test_utils::assert_content(&results[2], " Done.");

        // Verify content reconstruction excludes tool calls.
        let reconstructed = test_utils::reconstruct_content(&results);
        assert_eq!(reconstructed, "I'll call a function.  Done.");
    }

    const QWEN3_CODER_SEARCH_CALL: &str =
        "<tool_call><function=search><parameter=query>Rust</parameter></function></tool_call>";

    #[tokio::test]
    async fn test_terminal_tool_call_drops_trailing_newline_across_jail_modes() {
        let cases = vec![
            (
                "qwen3_coder",
                JailedStream::builder()
                    .tool_call_parser("qwen3_coder")
                    .build(),
                format!("{QWEN3_CODER_SEARCH_CALL}\n"),
                FinishReason::Stop,
                FinishReason::ToolCalls,
            ),
            (
                "qwen3_coder length",
                JailedStream::builder()
                    .tool_call_parser("qwen3_coder")
                    .build(),
                format!("{QWEN3_CODER_SEARCH_CALL}\n"),
                FinishReason::Length,
                FinishReason::Length,
            ),
            (
                "hermes",
                JailedStream::builder().tool_call_parser("hermes").build(),
                "<tool_call>{\"name\":\"search\",\"arguments\":{\"query\":\"Rust\"}}</tool_call>\n"
                    .to_string(),
                FinishReason::Stop,
                FinishReason::ToolCalls,
            ),
            (
                "immediate",
                JailedStream::builder().tool_choice_required().build(),
                "[{\"name\":\"search\",\"parameters\":{\"query\":\"Rust\"}}]\n".to_string(),
                FinishReason::Stop,
                FinishReason::ToolCalls,
            ),
        ];

        for (case, jail, content, upstream_finish, expected_finish) in cases {
            let input = with_finish_reason(create_mock_response_chunk(content, 0), upstream_finish);
            let results: Vec<_> = jail
                .apply_with_finish_reason(stream::iter([input]))
                .collect()
                .await;

            assert_eq!(results.len(), 1, "case: {case}");
            assert_tool_call(&results[0], "search", json!({"query": "Rust"}));
            assert_eq!(reconstruct_content(&results), "", "case: {case}");
            let choice = results[0].data.as_ref().unwrap().choices.first().unwrap();
            assert_eq!(choice.finish_reason, Some(expected_finish), "case: {case}");
        }
    }

    #[tokio::test]
    async fn test_qwen3_coder_terminal_prefix_and_suffix_keep_stream_order() {
        let input = with_finish_reason(
            create_mock_response_chunk(
                format!("Starting search. {QWEN3_CODER_SEARCH_CALL} Search started."),
                0,
            ),
            FinishReason::Stop,
        );
        let jail = JailedStream::builder()
            .tool_call_parser("qwen3_coder")
            .build();

        let results: Vec<_> = jail
            .apply_with_finish_reason(stream::iter([input]))
            .collect()
            .await;

        assert_eq!(results.len(), 3);
        assert_content(&results[0], "Starting search. ");
        assert_tool_call(&results[1], "search", json!({"query": "Rust"}));
        assert_content(&results[2], " Search started.");
        assert_eq!(
            reconstruct_content(&results),
            "Starting search.  Search started."
        );

        let finish_reasons: Vec<_> = results
            .iter()
            .flat_map(|result| result.data.as_ref().unwrap().choices.iter())
            .filter_map(|choice| choice.finish_reason)
            .collect();
        assert_eq!(finish_reasons, [FinishReason::ToolCalls]);
    }

    #[tokio::test]
    async fn test_qwen3_coder_separate_terminal_newline_is_suppressed() {
        for (upstream_finish, expected_finish) in [
            (FinishReason::Stop, FinishReason::ToolCalls),
            (FinishReason::Length, FinishReason::Length),
        ] {
            let terminal_newline = with_finish_reason(
                create_mock_response_chunk("\n".to_string(), 0),
                upstream_finish,
            );
            let jail = JailedStream::builder()
                .tool_call_parser("qwen3_coder")
                .build();
            let results: Vec<_> = jail
                .apply_with_finish_reason(stream::iter([
                    create_mock_response_chunk(QWEN3_CODER_SEARCH_CALL.to_string(), 0),
                    terminal_newline,
                ]))
                .collect()
                .await;

            assert_eq!(results.len(), 2);
            assert_tool_call(&results[0], "search", json!({"query": "Rust"}));
            assert_eq!(reconstruct_content(&results), "");
            let terminal = results[1].data.as_ref().unwrap().choices.first().unwrap();
            assert_eq!(terminal.finish_reason, Some(expected_finish));
            assert!(terminal.delta.content.is_none());
            assert!(terminal.delta.tool_calls.is_none());
        }
    }

    #[tokio::test]
    async fn test_qwen3_coder_terminal_whitespace_is_choice_local() {
        let input = with_finish_reason(
            create_multi_choice_chunk(vec![
                (format!("{QWEN3_CODER_SEARCH_CALL}\n"), 0),
                ("plain response".to_string(), 1),
            ]),
            FinishReason::Stop,
        );
        let jail = JailedStream::builder()
            .tool_call_parser("qwen3_coder")
            .build();

        let results: Vec<_> = jail
            .apply_with_finish_reason(stream::iter([input]))
            .collect()
            .await;
        let choices: Vec<_> = results
            .iter()
            .filter_map(|result| result.data.as_ref())
            .flat_map(|data| data.choices.iter())
            .collect();
        assert_eq!(choices.len(), 2);
        let choice_0 = choices.iter().find(|choice| choice.index == 0).unwrap();
        let choice_1 = choices.iter().find(|choice| choice.index == 1).unwrap();

        assert!(choice_0.delta.tool_calls.is_some());
        assert_eq!(choice_0.finish_reason, Some(FinishReason::ToolCalls));
        assert_eq!(
            choice_0
                .delta
                .content
                .as_ref()
                .map(extract_text)
                .unwrap_or_default(),
            ""
        );

        assert_eq!(choice_1.finish_reason, Some(FinishReason::Stop));
        assert!(choice_1.delta.tool_calls.is_none());
        assert_eq!(
            choice_1.delta.content.as_ref().map(extract_text),
            Some("plain response")
        );
    }

    #[tokio::test]
    async fn test_terminal_newline_without_tool_call_is_preserved() {
        let input = with_finish_reason(
            create_mock_response_chunk("\n".to_string(), 0),
            FinishReason::Stop,
        );
        let jail = JailedStream::builder()
            .tool_call_parser("qwen3_coder")
            .build();

        let results: Vec<_> = jail
            .apply_with_finish_reason(stream::iter([input]))
            .collect()
            .await;

        assert_eq!(results.len(), 1);
        assert_content(&results[0], "\n");
        let choice = results[0].data.as_ref().unwrap().choices.first().unwrap();
        assert_eq!(choice.finish_reason, Some(FinishReason::Stop));
    }

    #[tokio::test]
    async fn test_qwen3_coder_nonterminal_whitespace_after_tool_call_is_preserved() {
        let final_content = with_finish_reason(
            create_mock_response_chunk("Search started.".to_string(), 0),
            FinishReason::Stop,
        );
        let jail = JailedStream::builder()
            .tool_call_parser("qwen3_coder")
            .build();

        let results: Vec<_> = jail
            .apply_with_finish_reason(stream::iter([
                create_mock_response_chunk(QWEN3_CODER_SEARCH_CALL.to_string(), 0),
                create_mock_response_chunk("\n".to_string(), 0),
                final_content,
            ]))
            .collect()
            .await;

        assert_eq!(results.len(), 3);
        assert_tool_call(&results[0], "search", json!({"query": "Rust"}));
        assert_eq!(reconstruct_content(&results), "\nSearch started.");
        let final_choice = results[2].data.as_ref().unwrap().choices.first().unwrap();
        assert_eq!(final_choice.finish_reason, Some(FinishReason::ToolCalls));
    }

    // Nemotron frames each qwen3_coder call with a newline on both sides.
    const NEMOTRON_DIGIT_CALL: &str = "<tool_call>\n<function=enter_digit>\n<parameter=digit>\n1\n</parameter>\n</function>\n</tool_call>";

    /// The parser pair Nemotron V3 is served with, which holds blank content (#406).
    async fn apply_nemotron(
        chunks: Vec<Annotated<CreateChatCompletionStreamResponse>>,
    ) -> Vec<Annotated<CreateChatCompletionStreamResponse>> {
        JailedStream::builder()
            .tool_call_parser("qwen3_coder")
            .reasoning_parser("nemotron_v3")
            .build()
            .apply_with_finish_reason(stream::iter(chunks))
            .collect()
            .await
    }

    fn finish_reasons(
        results: &[Annotated<CreateChatCompletionStreamResponse>],
    ) -> Vec<FinishReason> {
        results
            .iter()
            .filter_map(|result| result.data.as_ref())
            .flat_map(|data| data.choices.iter())
            .filter_map(|choice| choice.finish_reason)
            .collect()
    }

    fn digit_calls(results: &[Annotated<CreateChatCompletionStreamResponse>]) -> usize {
        results
            .iter()
            .filter(|result| has_tool_call(result))
            .count()
    }

    #[tokio::test]
    async fn test_nemotron_tool_only_turn_drops_framing_newlines() {
        let results = apply_nemotron(vec![
            create_mock_response_chunk("\n".to_string(), 0),
            create_mock_response_chunk(
                "<tool_call>\n<function=enter_digit>\n<parameter=digit>\n".to_string(),
                0,
            ),
            create_mock_response_chunk("1\n</parameter>\n</function>\n</tool_call>".to_string(), 0),
            create_mock_response_chunk("\n".to_string(), 0),
            create_final_response_chunk(0),
        ])
        .await;

        assert_eq!(reconstruct_content(&results), "");
        assert_eq!(digit_calls(&results), 1);
        let call = results.iter().find(|result| has_tool_call(result)).unwrap();
        assert_tool_call(call, "enter_digit", json!({"digit": "1"}));
        assert_eq!(finish_reasons(&results), [FinishReason::ToolCalls]);
    }

    #[tokio::test]
    async fn test_nemotron_tool_only_turn_drops_newlines_at_every_split() {
        let turn = format!("\n{NEMOTRON_DIGIT_CALL}\n");
        for split in (1..turn.len()).filter(|&split| turn.is_char_boundary(split)) {
            let results = apply_nemotron(vec![
                create_mock_response_chunk(turn[..split].to_string(), 0),
                create_mock_response_chunk(turn[split..].to_string(), 0),
                create_final_response_chunk(0),
            ])
            .await;

            assert_eq!(reconstruct_content(&results), "", "split: {split}");
            assert_eq!(digit_calls(&results), 1, "split: {split}");
            assert_eq!(
                finish_reasons(&results),
                [FinishReason::ToolCalls],
                "split: {split}"
            );
        }
    }

    #[tokio::test]
    async fn test_nemotron_held_whitespace_returns_before_visible_text() {
        let results = apply_nemotron(vec![
            create_mock_response_chunk("\n\n".to_string(), 0),
            create_mock_response_chunk("Pressing it now.\n\n".to_string(), 0),
            create_mock_response_chunk(NEMOTRON_DIGIT_CALL.to_string(), 0),
            create_final_response_chunk(0),
        ])
        .await;

        assert_eq!(reconstruct_content(&results), "\n\nPressing it now.\n\n");
        assert_eq!(digit_calls(&results), 1);
        assert_eq!(finish_reasons(&results), [FinishReason::ToolCalls]);
    }

    // DSML parsers own their call framing (#405). The parser consumes one "\n\n"
    // separator; the rest is content and must survive. The hold never applies.
    const DSML_RUN_CALL: &str = "<｜DSML｜tool_calls><｜DSML｜invoke name=\"run\"><｜DSML｜parameter name=\"value\" string=\"true\">Paris</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>";

    #[tokio::test]
    async fn test_dsml_content_whitespace_is_kept() {
        let turn = format!("\n\n\n\n{DSML_RUN_CALL}");
        let mut deliveries: Vec<Vec<Annotated<CreateChatCompletionStreamResponse>>> = vec![
            vec![
                create_mock_response_chunk(turn.clone(), 0),
                create_final_response_chunk(0),
            ],
            vec![with_finish_reason(
                create_mock_response_chunk(turn.clone(), 0),
                FinishReason::Stop,
            )],
        ];
        for split in (1..turn.len()).filter(|&split| turn.is_char_boundary(split)) {
            deliveries.push(vec![
                create_mock_response_chunk(turn[..split].to_string(), 0),
                create_mock_response_chunk(turn[split..].to_string(), 0),
                create_final_response_chunk(0),
            ]);
            deliveries.push(vec![
                create_mock_response_chunk(turn[..split].to_string(), 0),
                with_finish_reason(
                    create_mock_response_chunk(turn[split..].to_string(), 0),
                    FinishReason::Stop,
                ),
            ]);
        }
        for (case, chunks) in deliveries.into_iter().enumerate() {
            let results: Vec<_> = JailedStream::builder()
                .tool_call_parser("deepseek_v4")
                .build()
                .apply_with_finish_reason(stream::iter(chunks))
                .collect()
                .await;
            assert_eq!(reconstruct_content(&results), "\n\n", "case {case}");
            assert_eq!(digit_calls(&results), 1, "case {case}");
            assert_eq!(
                finish_reasons(&results),
                [FinishReason::ToolCalls],
                "case {case}"
            );
        }
    }

    // Only the Nemotron V3 pair holds whitespace. qwen3_coder with any other
    // reasoning parser, or none, and other tool parsers keep the framing as before.
    #[tokio::test]
    async fn test_blank_hold_is_scoped_to_the_nemotron_parser_pair() {
        let qwen3_coder_turn = format!("\n{NEMOTRON_DIGIT_CALL}\n");
        let hermes_turn = "\n<tool_call>{\"name\": \"enter_digit\", \"arguments\": {\"digit\": \"1\"}}</tool_call>\n";
        let cases: [(&str, Option<&str>, &str); 5] = [
            ("qwen3_coder", None, &qwen3_coder_turn),
            ("qwen3_coder", Some("qwen3"), &qwen3_coder_turn),
            ("qwen3_coder", Some("deepseek_r1"), &qwen3_coder_turn),
            ("nemotron_nano", Some("nemotron_v3"), &qwen3_coder_turn),
            ("hermes", Some("nemotron_v3"), hermes_turn),
        ];
        for (tool_parser, reasoning_parser, turn) in cases {
            let mut builder = JailedStream::builder().tool_call_parser(tool_parser);
            if let Some(reasoning_parser) = reasoning_parser {
                builder = builder.reasoning_parser(reasoning_parser);
            }
            let results: Vec<_> = builder
                .build()
                .apply_with_finish_reason(stream::iter(vec![
                    create_mock_response_chunk(turn.to_string(), 0),
                    create_final_response_chunk(0),
                ]))
                .collect()
                .await;
            let case = format!("{tool_parser} + {reasoning_parser:?}");
            assert_eq!(reconstruct_content(&results), "\n\n", "{case}");
            assert_eq!(digit_calls(&results), 1, "{case}");
        }

        for reasoning_parser in ["nemotron_v3", "nemotron3", "Nemotron_V3"] {
            let results: Vec<_> = JailedStream::builder()
                .tool_call_parser("qwen3_coder")
                .reasoning_parser(reasoning_parser)
                .build()
                .apply_with_finish_reason(stream::iter(vec![
                    create_mock_response_chunk(qwen3_coder_turn.clone(), 0),
                    create_final_response_chunk(0),
                ]))
                .collect()
                .await;
            assert_eq!(reconstruct_content(&results), "", "{reasoning_parser}");
            assert_eq!(digit_calls(&results), 1, "{reasoning_parser}");
        }
    }

    async fn assert_kimi_k3_regression_chunks(
        input: &str,
        expected_text: &str,
        expected_calls: &[(&str, &str)],
    ) {
        let one_char_chunks = input
            .char_indices()
            .map(|(start, ch)| &input[start..start + ch.len_utf8()])
            .collect();
        let split_chunks = input
            .char_indices()
            .skip(1)
            .map(|(split, _)| vec![&input[..split], &input[split..]]);
        let mut mismatches = Vec::new();
        let mut markup_leaks = 0;
        let mut chunking_count = 0;
        for (index, chunks) in [vec![input], one_char_chunks]
            .into_iter()
            .chain(split_chunks)
            .enumerate()
        {
            let stream = chunks
                .into_iter()
                .map(|chunk| create_mock_response_chunk(chunk.into(), 0))
                .chain([create_final_response_chunk(0)])
                .collect::<Vec<_>>();
            let results: Vec<_> = JailedStream::builder()
                .tool_call_parser("kimi_k3")
                .build()
                .apply_with_finish_reason(stream::iter(stream))
                .collect()
                .await;
            let calls: Vec<_> = results
                .iter()
                .filter_map(|result| result.data.as_ref())
                .flat_map(|data| &data.choices)
                .filter_map(|choice| choice.delta.tool_calls.as_ref())
                .flatten()
                .filter_map(|call| {
                    Some((
                        call.function.as_ref()?.name.as_deref()?,
                        call.function.as_ref()?.arguments.as_deref()?,
                    ))
                })
                .collect();
            let output_text = reconstruct_content(&results);
            markup_leaks += usize::from(output_text.contains("<|open|>"));
            let calls_match = calls == expected_calls;
            let text_matches = output_text == expected_text;
            let finish_reason = if expected_calls.is_empty() {
                FinishReason::Stop
            } else {
                FinishReason::ToolCalls
            };
            let finish_matches = finish_reasons(&results) == [finish_reason];
            if !calls_match || !text_matches || !finish_matches {
                mismatches.push(format!(
                    "chunking {index}: calls={calls:?}, text={output_text:?}, finish={:?}",
                    finish_reasons(&results)
                ));
            }
            chunking_count += 1;
        }
        assert!(
            mismatches.is_empty(),
            "{markup_leaks} markup leaks and {} mismatches in {chunking_count} Kimi K3 jail chunkings; first: {}",
            mismatches.len(),
            mismatches.first().map(String::as_str).unwrap_or("none")
        );
    }

    #[tokio::test]
    async fn test_kimi_k3_quoted_bare_call_opener_is_structural() {
        let input = "The literal \"<|open|>call\" marker is part of the explanation.";
        let (calls, text) =
            dynamo_parsers::tool_calling::parsers::detect_and_parse_tool_call_with_recovery(
                input,
                Some("kimi_k3"),
                None,
            )
            .await
            .unwrap();
        assert!(calls.is_empty());
        assert_eq!(text.as_deref(), Some("The literal \""));
    }

    #[tokio::test]
    async fn test_kimi_k3_quoted_bare_call_opener_is_structural_in_jail() {
        let input = "The literal \"<|open|>call\" marker is part of the explanation.";
        assert_kimi_k3_regression_chunks(input, "The literal \"", &[]).await;
    }

    #[tokio::test]
    async fn test_kimi_k3_incomplete_bare_call_header_is_structural() {
        let input = "Sure.<|open|>call tool=\"get_weather\"";
        let (calls, text) =
            dynamo_parsers::tool_calling::parsers::detect_and_parse_tool_call_with_recovery(
                input,
                Some("kimi_k3"),
                None,
            )
            .await
            .unwrap();
        assert!(calls.is_empty());
        assert_eq!(text.as_deref(), Some("Sure."));
    }

    #[tokio::test]
    async fn test_kimi_k3_incomplete_bare_call_header_is_structural_in_jail() {
        let input = "Sure.<|open|>call tool=\"get_weather\"";
        assert_kimi_k3_regression_chunks(input, "Sure.", &[]).await;
    }

    #[tokio::test]
    async fn test_kimi_k3_regression_literal_call_opener_with_close_marker_keeps_prefix() {
        let input = "To show syntax, print `<|open|>call` and `<|close|>call<|sep|>` as written.";
        assert_kimi_k3_regression_chunks(input, "To show syntax, print `", &[]).await;
    }

    #[tokio::test]
    async fn test_kimi_k3_regression_argument_response_closer_does_not_finish_tools() {
        for input in [
            concat!(
                "<|open|>tools<|sep|><|open|>call tool=\"echo\"<|sep|>",
                "<|open|>argument key=\"x\"<|sep|>a<|close|>response<|sep|>b"
            ),
            concat!(
                "<|open|>tools<|sep|><|open|>call tool=\"echo\" index=\"1\"<|sep|>",
                "<|open|>argument key=\"message\" type=\"string\"<|sep|>",
                "literal <|close|>response<|sep|> here"
            ),
        ] {
            assert_kimi_k3_regression_chunks(input, "", &[]).await;
        }
    }

    #[tokio::test]
    async fn test_kimi_k3_call_without_call_close_recovers_at_eof() {
        let input = concat!(
            "<|open|>call tool=\"calc\" index=\"1\"<|sep|>",
            "<|open|>argument key=\"x\" type=\"number\"<|sep|>1",
            "<|close|>argument<|sep|>"
        );
        assert_kimi_k3_regression_chunks(input, "", &[("calc", r#"{"x":1}"#)]).await;
    }

    #[tokio::test]
    async fn test_kimi_k3_abandoned_call_preserves_response_at_eof() {
        let input = concat!(
            "<|open|>call tool=\"calc\" index=\"1\"<|sep|>",
            "<|open|>argument key=\"x\" type=\"number\"<|sep|>1",
            "<|open|>response<|sep|>The answer is 42."
        );
        assert_kimi_k3_regression_chunks(input, "The answer is 42.", &[]).await;
    }

    #[tokio::test]
    async fn test_kimi_k3_incomplete_retry_after_response() {
        let input = concat!(
            r#"<|open|>tools<|sep|>"#,
            r#"<|open|>call tool="a" index="1"<|sep|>"#,
            r#"<|open|>argument key="x" type="number"<|sep|>1<|close|>argument<|sep|>"#,
            r#"<|open|>response<|sep|>Let me answer directly.<|close|>response<|sep|>"#,
            r#"<|open|>tools<|sep|>"#,
            r#"<|open|>call tool="a" index="1"<|sep|>"#,
            r#"<|open|>argument key="x" type="number"<|sep|>2<|close|>argument<|sep|>"#,
            r#"<|open|>argument key="y" type="string"<|sep|>hel"#,
        );
        assert_kimi_k3_regression_chunks(input, "Let me answer directly.", &[]).await;
    }

    #[tokio::test]
    async fn test_kimi_k3_abandoned_call_keeps_only_the_retry() {
        const PREFIX: &str = concat!(
            "<|open|>response<|sep|>Visible text<|close|>response<|sep|>",
            "<|open|>tools<|sep|><|open|>call tool=\"bash\" index=\"1\"<|sep|>",
            "<|open|>argument key=\"command\" type=\"string\"<|sep|>echo first",
            "<|close|>response<|sep|>"
        );
        const RETRY: &str = concat!(
            "<|open|>call tool=\"bash\" index=\"1\"<|sep|>",
            "<|open|>argument key=\"command\" type=\"string\"<|sep|>echo retry",
            "<|close|>argument<|sep|><|close|>call<|sep|>"
        );
        let single_retry = format!("<|open|>tools<|sep|>{RETRY}<|close|>tools<|sep|>");
        let second_call = RETRY.replace("echo retry", "echo again");
        let two_retries =
            format!("<|open|>tools<|sep|>\n {RETRY}\n{second_call}\n<|close|>tools<|sep|>");
        let false_restart = format!(
            "<|open|>tools<|sep|><|open|>call garbage<|close|>response<|sep|>{single_retry}"
        );
        for (retry, expected) in [
            ("", &[][..]),
            (false_restart.as_str(), &[r#"{"command":"echo retry"}"#][..]),
            (single_retry.as_str(), &[r#"{"command":"echo retry"}"#][..]),
            (
                two_retries.as_str(),
                &[r#"{"command":"echo retry"}"#, r#"{"command":"echo again"}"#][..],
            ),
        ] {
            let input = format!("{PREFIX}{retry}<|close|>message<|sep|><|end_of_msg|>");
            for split in 0..=input.len() {
                let chunks = [
                    create_mock_response_chunk(input[..split].into(), 0),
                    create_mock_response_chunk(input[split..].into(), 0),
                    create_final_response_chunk(0),
                ];
                let results: Vec<_> = JailedStream::builder()
                    .tool_call_parser("kimi_k3")
                    .build()
                    .apply_with_finish_reason(stream::iter(chunks))
                    .collect()
                    .await;

                assert_eq!(
                    reconstruct_content(&results),
                    "Visible text",
                    "split {split}"
                );
                let arguments: Vec<_> = results
                    .iter()
                    .flat_map(|result| &result.data.as_ref().unwrap().choices)
                    .filter_map(|choice| choice.delta.tool_calls.as_ref())
                    .flatten()
                    .filter_map(|call| call.function.as_ref()?.arguments.as_deref())
                    .collect();
                assert_eq!(arguments, expected, "split {split}");
            }
        }
    }

    #[tokio::test]
    async fn test_kimi_k3_response_close_keeps_completed_call_before_abandoned_call() {
        let input = concat!(
            "<|open|>response<|sep|>Visible text<|close|>response<|sep|>",
            "<|open|>tools<|sep|>",
            "<|open|>call tool=\"bash\" index=\"1\"<|sep|>",
            "<|open|>argument key=\"command\" type=\"string\"<|sep|>ls",
            "<|close|>argument<|sep|><|close|>call<|sep|>",
            "<|open|>call tool=\"bash\" index=\"2\"<|sep|>",
            "<|open|>argument key=\"command\" type=\"string\"<|sep|>echo first",
            "<|close|>response<|sep|>"
        );

        for split in 0..=input.len() {
            let chunks = [
                create_mock_response_chunk(input[..split].into(), 0),
                create_mock_response_chunk(input[split..].into(), 0),
                create_final_response_chunk(0),
            ];
            let results: Vec<_> = JailedStream::builder()
                .tool_call_parser("kimi_k3")
                .build()
                .apply_with_finish_reason(stream::iter(chunks))
                .collect()
                .await;

            assert_eq!(
                reconstruct_content(&results),
                "Visible text",
                "split {split}"
            );
            let arguments: Vec<_> = results
                .iter()
                .flat_map(|result| &result.data.as_ref().unwrap().choices)
                .filter_map(|choice| choice.delta.tool_calls.as_ref())
                .flatten()
                .filter_map(|call| call.function.as_ref()?.arguments.as_deref())
                .collect();
            assert_eq!(arguments, [r#"{"command":"ls"}"#], "split {split}");
        }
    }

    // Review finding: the Nemotron change must not touch any other parser's chunk
    // sequence. After a Kimi K3 call, a terminal prefix of the orphan suffix is held
    // by `hold_terminal_suffix`, which leaves an empty delta that main emits.
    // Content-level checks cannot see that chunk, so pin the sequence itself.
    #[tokio::test]
    async fn test_kimi_k3_held_suffix_keeps_main_chunk_sequence() {
        const K3_CALL: &str = concat!(
            "<|open|>tools<|sep|>",
            "<|open|>call tool=\"kvv_walle_case\" index=\"1\"<|sep|>",
            "<|open|>argument key=\"value\" type=\"object\"<|sep|>{}",
            "<|close|>argument<|sep|>",
            "<|close|>call<|sep|>",
            "<|close|>tools<|sep|>"
        );
        // Engines send `role` only on the first delta, and logprobs only on request.
        let bare = |mut chunk: Annotated<CreateChatCompletionStreamResponse>| {
            let choice = &mut chunk.data.as_mut().unwrap().choices[0];
            choice.delta.role = None;
            choice.logprobs = None;
            chunk
        };
        for reasoning_parser in [None, Some("nemotron_v3")] {
            let mut builder = JailedStream::builder().tool_call_parser("kimi_k3");
            if let Some(reasoning_parser) = reasoning_parser {
                builder = builder.reasoning_parser(reasoning_parser);
            }
            let results: Vec<_> = builder
                .build()
                .apply_with_finish_reason(stream::iter(vec![
                    bare(create_mock_response_chunk(K3_CALL.to_string(), 0)),
                    bare(with_finish_reason(
                        create_mock_response_chunk("message".to_string(), 0),
                        FinishReason::Stop,
                    )),
                ]))
                .collect()
                .await;
            let choices: Vec<_> = results
                .iter()
                .flat_map(|result| &result.data.as_ref().unwrap().choices)
                .collect();
            assert_eq!(choices.len(), 3, "{reasoning_parser:?}");
            assert!(
                choices[0].delta.tool_calls.is_some(),
                "{reasoning_parser:?}"
            );
            assert!(
                choices[1].delta.content.is_none()
                    && choices[1].delta.tool_calls.is_none()
                    && choices[1].finish_reason.is_none(),
                "{reasoning_parser:?}: the empty delta survives"
            );
            assert_eq!(
                reconstruct_content(&results),
                "message",
                "{reasoning_parser:?}"
            );
            assert_eq!(choices[2].finish_reason, Some(FinishReason::ToolCalls));
        }
    }

    // A reasoning parser outside the Nemotron pair leaves the whole chunk sequence
    // (deltas, roles, logprobs, finishes) as it is without one, not just the text.
    #[tokio::test]
    async fn test_non_nemotron_pairs_keep_the_chunk_sequence() {
        let qwen3_coder_turn = format!("\n{NEMOTRON_DIGIT_CALL}\n");
        let hermes_turn = "\n<tool_call>{\"name\": \"enter_digit\", \"arguments\": {\"digit\": \"1\"}}</tool_call>\n";
        let cases: [(&str, &str, &str); 4] = [
            ("qwen3_coder", "qwen3", &qwen3_coder_turn),
            ("qwen3_coder", "deepseek_r1", &qwen3_coder_turn),
            ("nemotron_nano", "nemotron_v3", &qwen3_coder_turn),
            ("hermes", "nemotron_v3", hermes_turn),
        ];
        // Role on the first delta only, as engines send it; logprobs on every chunk.
        let chunks = |turn: &str| {
            let (head, tail) = turn.split_at(1);
            let mut middle = create_mock_response_chunk(tail[..tail.len() - 1].to_string(), 0);
            middle.data.as_mut().unwrap().choices[0].delta.role = None;
            let mut last = with_finish_reason(
                create_mock_response_chunk("\n".to_string(), 0),
                FinishReason::Stop,
            );
            last.data.as_mut().unwrap().choices[0].delta.role = None;
            vec![
                create_mock_response_chunk(head.to_string(), 0),
                middle,
                last,
            ]
        };
        let normalized = |results: Vec<Annotated<CreateChatCompletionStreamResponse>>| {
            let mut value = serde_json::to_value(
                results
                    .into_iter()
                    .map(|result| result.data)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            for chunk in value.as_array_mut().unwrap() {
                for choice in chunk["choices"].as_array_mut().unwrap() {
                    for call in choice["delta"]["tool_calls"]
                        .as_array_mut()
                        .into_iter()
                        .flatten()
                    {
                        call["id"] = serde_json::Value::Null;
                    }
                }
            }
            value
        };
        for (tool_parser, reasoning_parser, turn) in cases {
            let plain: Vec<_> = JailedStream::builder()
                .tool_call_parser(tool_parser)
                .build()
                .apply_with_finish_reason(stream::iter(chunks(turn)))
                .collect()
                .await;
            let named: Vec<_> = JailedStream::builder()
                .tool_call_parser(tool_parser)
                .reasoning_parser(reasoning_parser)
                .build()
                .apply_with_finish_reason(stream::iter(chunks(turn)))
                .collect()
                .await;
            assert_eq!(digit_calls(&plain), 1, "{tool_parser} + {reasoning_parser}");
            assert_eq!(
                normalized(plain),
                normalized(named),
                "{tool_parser} + {reasoning_parser}"
            );
        }
    }

    // The public entry points: only the one told the reasoning parser applies the
    // Nemotron rule; `apply_tool_calling_jail` keeps its output for every caller.
    #[tokio::test]
    async fn test_reasoning_parser_entry_point_applies_the_nemotron_rule() {
        let chunks = || {
            stream::iter(vec![
                create_mock_response_chunk("\n".to_string(), 0),
                create_mock_response_chunk(NEMOTRON_DIGIT_CALL.to_string(), 0),
                create_mock_response_chunk("\n".to_string(), 0),
                create_final_response_chunk(0),
            ])
        };
        let plain: Vec<_> =
            apply_tool_calling_jail(Some("qwen3_coder".into()), None, None, false, chunks())
                .collect()
                .await;
        assert_eq!(reconstruct_content(&plain), "\n\n");
        assert_eq!(digit_calls(&plain), 1);

        for guided_streaming in [false, true] {
            let nemotron: Vec<_> = apply_tool_calling_jail_with_reasoning_parser(
                Some("qwen3_coder".into()),
                Some("nemotron_v3".into()),
                None,
                None,
                false,
                guided_streaming,
                chunks(),
            )
            .collect()
            .await;
            assert_eq!(reconstruct_content(&nemotron), "", "{guided_streaming}");
            assert_eq!(digit_calls(&nemotron), 1, "{guided_streaming}");
            assert_eq!(finish_reasons(&nemotron), [FinishReason::ToolCalls]);
        }
    }

    // Review finding: only a successful finish (`stop`, rewritten to `tool_calls`)
    // drops held whitespace. Truncation and filtering release it unchanged.
    #[tokio::test]
    async fn test_held_whitespace_is_released_on_length_and_content_filter() {
        let truncated_second = "<tool_call>\n<function=enter_digit>\n<parameter=digit>\n2";
        for finish in [FinishReason::Length, FinishReason::ContentFilter] {
            let contentless = apply_nemotron(vec![
                create_mock_response_chunk("\n".to_string(), 0),
                create_mock_response_chunk(NEMOTRON_DIGIT_CALL.to_string(), 0),
                create_mock_response_chunk("\n".to_string(), 0),
                with_finish_reason(create_final_response_chunk(0), finish),
            ])
            .await;
            assert_eq!(reconstruct_content(&contentless), "\n\n", "{finish:?}");
            assert_eq!(digit_calls(&contentless), 1, "{finish:?}");
            assert_eq!(finish_reasons(&contentless), [finish], "{finish:?}");

            // The terminal filter still drops whitespace after a call in the
            // terminal chunk itself, as before; the held leading newline returns.
            let inline = apply_nemotron(vec![
                create_mock_response_chunk("\n".to_string(), 0),
                create_mock_response_chunk(NEMOTRON_DIGIT_CALL.to_string(), 0),
                with_finish_reason(create_mock_response_chunk("\n".to_string(), 0), finish),
            ])
            .await;
            assert_eq!(reconstruct_content(&inline), "\n", "{finish:?}");
            assert_eq!(finish_reasons(&inline), [finish], "{finish:?}");

            let second_truncated = apply_nemotron(vec![
                create_mock_response_chunk("\n".to_string(), 0),
                create_mock_response_chunk(NEMOTRON_DIGIT_CALL.to_string(), 0),
                create_mock_response_chunk("\n".to_string(), 0),
                create_mock_response_chunk(truncated_second.to_string(), 0),
                with_finish_reason(create_final_response_chunk(0), finish),
            ])
            .await;
            assert!(
                reconstruct_content(&second_truncated).starts_with("\n\n"),
                "{finish:?}: {:?}",
                reconstruct_content(&second_truncated)
            );
            assert_eq!(finish_reasons(&second_truncated), [finish], "{finish:?}");
        }
    }

    #[tokio::test]
    async fn test_whitespace_without_tool_call_is_released_on_any_finish() {
        for finish in [FinishReason::Stop, FinishReason::Length] {
            let results = apply_nemotron(vec![
                create_mock_response_chunk("\n".to_string(), 0),
                with_finish_reason(create_final_response_chunk(0), finish),
            ])
            .await;

            assert_eq!(reconstruct_content(&results), "\n", "finish: {finish:?}");
            assert_eq!(finish_reasons(&results), [finish], "finish: {finish:?}");
        }

        // Without a finish reason, held whitespace is released at end of stream.
        let results = apply_nemotron(vec![create_mock_response_chunk("\n".to_string(), 0)]).await;
        assert_eq!(reconstruct_content(&results), "\n");
    }

    #[tokio::test]
    async fn test_nemotron_held_whitespace_preserves_response_metadata() {
        for annotation in [
            "usage",
            "id",
            "event",
            "comment",
            "error",
            "service_tier",
            "system_fingerprint",
        ] {
            let mut blank = create_mock_response_chunk("\n".to_string(), 0);
            blank.data.as_mut().unwrap().choices[0].delta.role = None;
            blank.data.as_mut().unwrap().system_fingerprint = None;
            match annotation {
                "usage" => {
                    blank.data.as_mut().unwrap().usage = Some(CompletionUsage {
                        prompt_tokens: 11,
                        completion_tokens: 3,
                        total_tokens: 14,
                        prompt_tokens_details: None,
                        completion_tokens_details: None,
                    });
                }
                "id" => blank.id = Some("blank-frame".to_string()),
                "event" => blank.event = Some("message".to_string()),
                "comment" => blank.comment = Some(vec!["keepalive".to_string()]),
                "error" => blank.error = Some("upstream error".to_string()),
                "service_tier" => {
                    blank.data.as_mut().unwrap().service_tier =
                        Some(serde_json::from_value(serde_json::json!("default")).unwrap())
                }
                "system_fingerprint" => {
                    blank.data.as_mut().unwrap().system_fingerprint =
                        Some("fingerprint".to_string())
                }
                _ => unreachable!(),
            }
            let mut expected = blank.clone();
            expected.data.as_mut().unwrap().choices[0].delta.content = None;
            let results = apply_nemotron(vec![
                blank,
                create_mock_response_chunk(NEMOTRON_DIGIT_CALL.to_string(), 0),
                create_final_response_chunk(0),
            ])
            .await;

            assert_eq!(reconstruct_content(&results), "", "{annotation}");
            assert_eq!(digit_calls(&results), 1, "{annotation}");
            assert_eq!(
                serde_json::to_value(&results[0]).unwrap(),
                serde_json::to_value(expected).unwrap(),
                "{annotation}",
            );
        }
    }

    #[tokio::test]
    async fn test_nemotron_held_metadata_after_call_does_not_finish_the_turn() {
        for finish in [
            FinishReason::Length,
            FinishReason::ContentFilter,
            FinishReason::Stop,
        ] {
            let mut blank = create_mock_response_chunk("\n".to_string(), 0);
            blank.data.as_mut().unwrap().choices[0].delta.role = None;
            blank.event = Some("message".to_string());
            let results = apply_nemotron(vec![
                create_mock_response_chunk(NEMOTRON_DIGIT_CALL.to_string(), 0),
                blank,
                create_mock_response_chunk("Done.".to_string(), 0),
                with_finish_reason(create_final_response_chunk(0), finish),
            ])
            .await;

            assert_eq!(reconstruct_content(&results), "\nDone.");
            let expected_finish = if finish == FinishReason::Stop {
                FinishReason::ToolCalls
            } else {
                finish
            };
            assert_eq!(finish_reasons(&results), [expected_finish]);
            let metadata = results
                .iter()
                .find(|result| result.event.as_deref() == Some("message"))
                .unwrap();
            let choices = &metadata.data.as_ref().unwrap().choices;
            assert_eq!(choices.len(), 1);
            assert_eq!(choices[0].index, 0);
            assert_eq!(choices[0].finish_reason, None);
            assert_eq!(choices[0].delta.content, None);
            let terminal_position = results
                .iter()
                .position(|result| {
                    result.data.as_ref().is_some_and(|data| {
                        data.choices
                            .iter()
                            .any(|choice| choice.finish_reason.is_some())
                    })
                })
                .unwrap();
            let prose_position = results
                .iter()
                .position(|result| {
                    result.data.as_ref().is_some_and(|data| {
                        data.choices
                            .iter()
                            .any(|choice| choice.delta.content.is_some())
                    })
                })
                .unwrap();
            assert!(terminal_position > prose_position);
        }
    }

    #[tokio::test]
    async fn test_nemotron_dropped_whitespace_keeps_its_logprobs() {
        let token = |text: &str| dynamo_protocols::types::ChatCompletionTokenLogprob {
            token: text.to_string(),
            logprob: -0.5,
            token_id: None,
            bytes: Some(text.as_bytes().to_vec()),
            top_logprobs: Vec::new(),
        };
        let with_logprobs = |mut chunk: Annotated<CreateChatCompletionStreamResponse>,
                             tokens: Vec<&str>| {
            let choice = &mut chunk.data.as_mut().unwrap().choices[0];
            choice.logprobs = Some(dynamo_protocols::types::ChatChoiceLogprobs {
                content: Some(tokens.into_iter().map(token).collect()),
                refusal: None,
            });
            chunk
        };
        let results = apply_nemotron(vec![
            with_logprobs(create_mock_response_chunk("\n".to_string(), 0), vec!["\n"]),
            with_logprobs(
                create_mock_response_chunk(NEMOTRON_DIGIT_CALL.to_string(), 0),
                vec![NEMOTRON_DIGIT_CALL],
            ),
            with_logprobs(create_mock_response_chunk("\n".to_string(), 0), vec!["\n"]),
            create_final_response_chunk(0),
        ])
        .await;

        assert_eq!(reconstruct_content(&results), "");
        let tokens: Vec<_> = results
            .iter()
            .filter_map(|result| result.data.as_ref())
            .flat_map(|data| data.choices.iter())
            .filter_map(|choice| choice.logprobs.as_ref()?.content.as_ref())
            .flatten()
            .map(|entry| entry.token.as_str())
            .collect();
        assert_eq!(tokens, ["\n", NEMOTRON_DIGIT_CALL, "\n"]);
    }

    #[tokio::test]
    async fn test_nemotron_blank_content_hold_is_choice_local() {
        let results = apply_nemotron(vec![
            create_multi_choice_chunk(vec![("\n".to_string(), 0), ("\n".to_string(), 1)]),
            create_multi_choice_chunk(vec![
                (NEMOTRON_DIGIT_CALL.to_string(), 0),
                ("plain response".to_string(), 1),
            ]),
            create_multi_choice_finish_chunk(vec![0, 1]),
        ])
        .await;

        let content = |index| {
            results
                .iter()
                .filter_map(|result| result.data.as_ref())
                .flat_map(|data| data.choices.iter())
                .filter(|choice| choice.index == index)
                .filter_map(|choice| choice.delta.content.as_ref())
                .map(extract_text)
                .collect::<String>()
        };
        assert_eq!(content(0), "");
        assert_eq!(content(1), "\nplain response");
    }

    #[tokio::test]
    async fn test_nemotron_held_whitespace_does_not_strand_reasoning() {
        // A mid-stream chunk: reasoning tail plus a newline, no role.
        let mut thinking = create_mock_response_chunk("\n".to_string(), 0);
        let delta = &mut thinking.data.as_mut().unwrap().choices[0].delta;
        delta.role = None;
        delta.reasoning_content = Some("plan".to_string());
        let results = apply_nemotron(vec![
            create_mock_response_chunk(String::new(), 0),
            thinking,
            create_final_response_chunk(0),
        ])
        .await;

        let reasoning: String = results
            .iter()
            .filter_map(|result| result.data.as_ref())
            .flat_map(|data| data.choices.iter())
            .filter_map(|choice| choice.delta.reasoning_content.as_deref())
            .collect();
        assert_eq!(reasoning, "plan");
        assert_eq!(reconstruct_content(&results), "\n");
        assert_eq!(finish_reasons(&results), [FinishReason::Stop]);
    }

    #[tokio::test]
    async fn test_nemotron_whitespace_hold_releases_at_its_limit() {
        let results = apply_nemotron(vec![
            create_mock_response_chunk(" ".repeat(4096), 0),
            create_mock_response_chunk(" ".to_string(), 0),
            create_mock_response_chunk(NEMOTRON_DIGIT_CALL.to_string(), 0),
            create_final_response_chunk(0),
        ])
        .await;

        assert_eq!(reconstruct_content(&results), " ".repeat(4097));
        assert_eq!(digit_calls(&results), 1);
        assert_eq!(finish_reasons(&results), [FinishReason::ToolCalls]);
    }

    #[tokio::test]
    async fn test_nemotron_finish_while_jailed_settles_held_whitespace() {
        // Truncated inside the call: unchanged from before, the newline survives.
        let results = apply_nemotron(vec![
            create_mock_response_chunk("\n".to_string(), 0),
            with_finish_reason(
                create_mock_response_chunk(
                    "<tool_call>\n<function=enter_digit>\n<parameter=digit>\n".to_string(),
                    0,
                ),
                FinishReason::Length,
            ),
        ])
        .await;
        assert_eq!(reconstruct_content(&results), "\n");
        assert_eq!(digit_calls(&results), 0);
        assert_eq!(finish_reasons(&results), [FinishReason::Length]);

        // A call recovered at end of stream still drops the framing newline.
        let results = apply_nemotron(vec![
            create_mock_response_chunk("\n".to_string(), 0),
            with_finish_reason(
                create_mock_response_chunk(
                    "<tool_call>\n<function=enter_digit>\n<parameter=digit>\n1\n</parameter>\n</function>"
                        .to_string(),
                    0,
                ),
                FinishReason::Stop,
            ),
        ])
        .await;
        assert_eq!(reconstruct_content(&results), "");
        assert_eq!(digit_calls(&results), 1);
        assert_eq!(finish_reasons(&results), [FinishReason::ToolCalls]);
    }

    #[tokio::test]
    async fn test_jailed_stream_qwen3_coder_multiple_params() {
        use dynamo_parsers::tool_calling::ToolDefinition;

        let chunks = vec![
            create_mock_response_chunk("Let me search for that. ".to_string(), 0),
            create_mock_response_chunk(
                "<tool_call><function=web_search><parameter=query>Rust programming</parameter><parameter=max_results>10</parameter><parameter=filter>recent</parameter></function></tool_call>".to_string(),
                0,
            ),
            create_mock_response_chunk(" Searching now.".to_string(), 0),
        ];

        // Define the web_search tool with its parameters
        let tool_defs = vec![ToolDefinition {
            name: "web_search".to_string(),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer"},
                    "filter": {"type": "string"},
                },
            })),
            strict: None,
        }];

        let input_stream = stream::iter(chunks);
        let jail = JailedStream::builder()
            .tool_call_parser("qwen3_coder")
            .tool_definitions(tool_defs)
            .build();

        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        assert_synthesized_tool_calls_finish(&results, 3, 0);

        test_utils::assert_content(&results[0], "Let me search for that. ");
        test_utils::assert_tool_call(
            &results[1],
            "web_search",
            serde_json::json!({
                "query": "Rust programming",
                "max_results": 10,
                "filter": "recent"
            }),
        );
        test_utils::assert_content(&results[2], " Searching now.");
    }

    #[tokio::test]
    async fn test_jailed_stream_xml_parser_config_tokens_auto_population() {
        // Tests that parser config tokens are auto-populated when using `.tool_call_parser()`.
        // This verifies the jail system reads `tool_call_start_token` and `tool_call_end_token`
        // from the `qwen3_coder` parser config.
        let chunks = vec![
            create_mock_response_chunk("Before tool call. ".to_string(), 0),
            create_mock_response_chunk("<tool_call>".to_string(), 0), // Default qwen3_coder token
            create_mock_response_chunk("<function=get_weather>".to_string(), 0),
            create_mock_response_chunk("<parameter=city>Seattle</parameter>".to_string(), 0),
            create_mock_response_chunk("</function>".to_string(), 0),
            create_mock_response_chunk("</tool_call>".to_string(), 0), // Default qwen3_coder token
            create_mock_response_chunk(" After tool call.".to_string(), 0),
        ];

        let input_stream = stream::iter(chunks);

        // Create JailedStream using ONLY `.tool_call_parser()`.
        // This should auto-populate jail sequences from the qwen3_coder config
        let jail = JailedStream::builder()
            .tool_call_parser("qwen3_coder")
            .build();

        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        assert_synthesized_tool_calls_finish(&results, 3, 0);

        test_utils::assert_content(&results[0], "Before tool call. ");
        test_utils::assert_tool_call(
            &results[1],
            "get_weather",
            serde_json::json!({"city": "Seattle"}),
        );
        test_utils::assert_content(&results[2], " After tool call.");

        let reconstructed = test_utils::reconstruct_content(&results);
        assert_eq!(reconstructed, "Before tool call.  After tool call.");
    }

    #[tokio::test]
    async fn test_jailed_stream_xml_manual_sequences_prevent_auto_population() {
        // Tests that manually setting jail sequences prevents auto-population.
        // This verifies the builder respects manual configuration over auto-population.
        //
        // When custom sequences are set, the default parser tokens (<tool_call>) should
        // NOT trigger jailing and should pass through as regular content.
        let chunks = vec![
            create_mock_response_chunk("Text with ".to_string(), 0),
            // Default qwen3_coder token - should NOT trigger jailing.
            create_mock_response_chunk("<tool_call>".to_string(), 0),
            create_mock_response_chunk("should not jail".to_string(), 0),
            create_mock_response_chunk("</tool_call>".to_string(), 0),
            create_mock_response_chunk(" because custom ".to_string(), 0),
            // Custom marker - this SHOULD trigger jailing since we register it below.
            create_mock_response_chunk("[[START]]".to_string(), 0),
            create_mock_response_chunk("jailed content".to_string(), 0),
            create_mock_response_chunk("[[END]]".to_string(), 0),
            create_mock_response_chunk(" text.".to_string(), 0),
        ];

        let input_stream = stream::iter(chunks);

        // Set custom jail sequences - this should prevent auto-population.
        // The default <tool_call> tokens should NOT trigger jailing.
        let jail = JailedStream::builder()
            .jail_start_sequence("[[START]]")
            .jail_end_sequence("[[END]]")
            .tool_call_parser("qwen3_coder")
            .build();

        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        // The exact number of chunks depends on emission mode (packed vs single-choice-per-chunk)
        // but we can verify the key behaviors:
        // 1. Default <tool_call> tokens pass through as content (not jailed)
        // 2. Custom [[START]]/[[END]] markers trigger jailing
        // 3. No tool calls are extracted (because jailed content isn't valid XML)

        // Find chunk(s) containing the default tokens that passed through.
        let default_token_chunks: Vec<_> = results
            .iter()
            .filter_map(|r| {
                r.data
                    .as_ref()
                    .and_then(|d| d.choices.first())
                    .and_then(|c| c.delta.content.as_ref())
            })
            .filter(|content| {
                test_utils::extract_text(content).contains("<tool_call>")
                    || test_utils::extract_text(content).contains("should not jail")
            })
            .collect();

        assert!(
            !default_token_chunks.is_empty(),
            "Default <tool_call> should pass through as content when manual sequences are set"
        );

        // Find chunk containing the jailed content that was released.
        let jailed_chunk = results
            .iter()
            .filter_map(|r| {
                r.data
                    .as_ref()
                    .and_then(|d| d.choices.first())
                    .and_then(|c| c.delta.content.as_ref())
            })
            .find(|content| {
                test_utils::extract_text(content).contains("[[START]]")
                    && test_utils::extract_text(content).contains("jailed content")
            });

        assert!(
            jailed_chunk.is_some(),
            "Custom markers should trigger jailing and accumulated content should be released"
        );

        // Since the custom markers include non-XML content, the parser should not extract tool calls.
        // The accumulated content "[[START]]jailed content[[END]]", although compatible with the
        // way we configured `jail` above, is not consistent with what `qwen_coder` expects, and
        // there is (at time of writing) no way to pass a parser instance - only a string that
        // internally gets mapped to default way of instantiating a particular parser.
        let tool_call_count = results
            .iter()
            .filter(|r| {
                r.data
                    .as_ref()
                    .and_then(|d| d.choices.first())
                    .and_then(|c| c.delta.tool_calls.as_ref())
                    .map(|tc| !tc.is_empty())
                    .unwrap_or(false)
            })
            .count();

        assert_eq!(
            tool_call_count, 0,
            "Should have 0 tool calls because jailed content doesn't match XML format"
        );

        // Verify content reconstruction - all original content should be preserved.
        let reconstructed = test_utils::reconstruct_content(&results);
        assert!(
            reconstructed.contains("<tool_call>") && reconstructed.contains("should not jail"),
            "Reconstructed content should include default tokens that passed through"
        );
        assert!(
            reconstructed.contains("[[START]]") && reconstructed.contains("jailed content"),
            "Reconstructed content should include jailed content with custom markers"
        );
    }

    #[tokio::test]
    async fn test_jailed_stream_mistral_false_positive_curly() {
        // Curly brace in normal text should not trigger tool call detection for mistral
        let chunks = vec![
            create_mock_response_chunk("Hey How".to_string(), 0),
            create_mock_response_chunk("are { you? ".to_string(), 0),
            create_final_response_chunk(0),
        ];

        let input_stream = stream::iter(chunks);
        let jail = JailedStream::builder().tool_call_parser("mistral").build();
        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        assert!(results.len() >= 2);
        assert_content(&results[0], "Hey How");
        assert!(
            results.iter().any(|r| extract_content(r) == "are { you? "),
            "Should preserve the literal text with curly brace"
        );
        for (i, r) in results.iter().enumerate() {
            assert!(
                !has_tool_call(r),
                "Result {} should not contain tool calls for false-positive text",
                i
            );
        }
    }

    #[tokio::test]
    #[ignore]
    // TODO: This needs to be fixed in parser library. P1 priority.
    async fn test_jailed_stream_mistral_false_positive_then_tool_calls_marker() {
        // Normal text with curly brace followed by explicit [TOOL_CALLS] marker should parse tool call
        let chunks = vec![
            create_mock_response_chunk("Hey How".to_string(), 0),
            create_mock_response_chunk("are { you? ".to_string(), 0),
            create_mock_response_chunk("[TOOL_CALLS]".to_string(), 0),
            create_mock_response_chunk(
                "[{\"name\": \"get_weather\", \"arguments\": {\"location\": \"San Francisco\", \"unit\": \"fahrenheit\"}}]"
                    .to_string(),
                0,
            ),
        ];

        let input_stream = stream::iter(chunks);
        let jail = JailedStream::builder().tool_call_parser("mistral").build();
        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        // Should preserve earlier content and also produce a tool call
        assert!(results.len() >= 2);

        assert!(
            results.iter().any(|r| extract_content(r) == "Hey How"),
            "Should include initial content"
        );
        assert!(
            results.iter().any(|r| extract_content(r) == "{ you? "),
            "Should include content preceding the marker"
        );

        let tool_call_idx = results
            .iter()
            .position(test_utils::has_tool_call)
            .expect("Should have a tool call result");
        test_utils::assert_tool_call(
            &results[tool_call_idx],
            "get_weather",
            json!({"location": "San Francisco", "unit": "fahrenheit"}),
        );
    }
}

// Comprehensive parallel tool calling jail tests
#[cfg(test)]
mod parallel_jail_tests {
    use super::tests::test_utils;
    use super::*;
    use dynamo_protocols::types::ChatCompletionMessageContent;
    use futures::StreamExt;
    use futures::stream;
    use serde_json::json;

    /// Helper function to create a mock response chunk with multiple choices
    fn create_multi_choice_response_chunk(
        contents: Vec<String>,
    ) -> Annotated<CreateChatCompletionStreamResponse> {
        let choices: Vec<ChatChoiceStream> = contents
            .into_iter()
            .enumerate()
            .map(|(i, content)| {
                #[allow(deprecated)]
                ChatChoiceStream {
                    index: i as u32,
                    delta: ChatCompletionStreamResponseDelta {
                        role: Some(Role::Assistant),
                        content: Some(ChatCompletionMessageContent::Text(content)),
                        tool_calls: None,
                        function_call: None,
                        refusal: None,
                        reasoning_content: None,
                    },
                    finish_reason: None,
                    logprobs: None,
                    token_ids: None,
                }
            })
            .collect();

        let response = dynamo_protocols::types::CreateChatCompletionStreamResponse {
            id: "test-id".to_string(),
            choices,
            created: 1234567890,
            model: "test-model".to_string(),
            system_fingerprint: Some("test-fingerprint".to_string()),
            object: "chat.completion.chunk".to_string(),
            usage: None,
            service_tier: None,
        };

        Annotated {
            data: Some(response),
            id: None,
            event: None,
            comment: None,
            error: None,
        }
    }

    /// Helper function to validate parallel tool call results in streaming format
    fn validate_parallel_streaming_tool_calls(
        results: &[Annotated<CreateChatCompletionStreamResponse>],
        expected_tool_calls: &[(&str, serde_json::Value)],
    ) {
        // Find results with tool calls
        let tool_call_results: Vec<_> = results
            .iter()
            .filter(|r| {
                r.data
                    .as_ref()
                    .is_some_and(|d| d.choices.iter().any(|c| c.delta.tool_calls.is_some()))
            })
            .collect();

        assert!(
            !tool_call_results.is_empty(),
            "Should have at least one tool call result"
        );

        // Collect all tool calls from all results
        let mut all_tool_calls = Vec::new();
        for result in &tool_call_results {
            if let Some(ref data) = result.data {
                for choice in &data.choices {
                    if let Some(ref tool_calls) = choice.delta.tool_calls {
                        all_tool_calls.extend(tool_calls.iter());
                    }
                }
            }
        }

        assert_eq!(
            all_tool_calls.len(),
            expected_tool_calls.len(),
            "Expected {} tool calls, got {}",
            expected_tool_calls.len(),
            all_tool_calls.len()
        );

        // Validate each tool call
        for (i, (expected_name, expected_args)) in expected_tool_calls.iter().enumerate() {
            let tool_call = &all_tool_calls[i];
            assert!(tool_call.id.is_some(), "Tool call {} should have an ID", i);

            assert_eq!(
                tool_call.index, i as u32,
                "Tool call {} should have index {}, got {}",
                i, i, tool_call.index
            );

            assert_eq!(
                tool_call.r#type,
                Some(dynamo_protocols::types::FunctionType::Function),
                "Tool call {} should be of type 'function'",
                i
            );

            if let Some(ref function) = tool_call.function {
                assert_eq!(
                    function.name.as_deref(),
                    Some(*expected_name),
                    "Tool call {} name should be {}",
                    i,
                    expected_name
                );

                if let Some(ref args_str) = function.arguments {
                    let parsed_args: serde_json::Value =
                        serde_json::from_str(args_str).expect("Arguments should be valid JSON");
                    assert_eq!(
                        parsed_args, *expected_args,
                        "Tool call {} arguments should match expected",
                        i
                    );
                }
            }
        }
    }

    // =============================================================================
    // 1. PARALLEL TOOL CALLS IN SINGLE CHUNK
    // =============================================================================

    #[tokio::test]
    async fn test_parallel_tool_calls_single_chunk_nemotron() {
        let jail = JailedStream::builder()
            .tool_call_parser("nemotron_deci")
            .build();

        let input_chunks = vec![
            test_utils::create_mock_response_chunk(
                r#"<TOOLCALL>[
    {"name": "get_current_weather", "arguments": {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}},
    {"name": "get_current_weather", "arguments": {"city": "Orlando", "state": "FL", "unit": "fahrenheit"}}
]</TOOLCALL>"#.to_string(),
                0,
            ),
        ];

        let input_stream = stream::iter(input_chunks);
        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        // Should have tool call results
        assert!(!results.is_empty(), "Should have results");

        let expected_calls = [
            (
                "get_current_weather",
                json!({"city": "Dallas", "state": "TX", "unit": "fahrenheit"}),
            ),
            (
                "get_current_weather",
                json!({"city": "Orlando", "state": "FL", "unit": "fahrenheit"}),
            ),
        ];

        validate_parallel_streaming_tool_calls(&results, &expected_calls);
    }

    #[tokio::test]
    async fn test_parallel_tool_calls_single_chunk_mistral() {
        let jail = JailedStream::builder().tool_call_parser("mistral").build();

        let input_chunks = vec![
            test_utils::create_mock_response_chunk(
                r#"[TOOL_CALLS][{"name": "get_current_weather", "arguments": {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}}, {"name": "get_current_weather", "arguments": {"city": "Orlando", "state": "FL", "unit": "fahrenheit"}}][/TOOL_CALLS]"#.to_string(),
                0,
            ),
        ];

        let input_stream = stream::iter(input_chunks);
        let results: Vec<_> = jail.apply(input_stream).collect().await;

        assert!(!results.is_empty(), "Should have results");

        let expected_calls = [
            (
                "get_current_weather",
                json!({"city": "Dallas", "state": "TX", "unit": "fahrenheit"}),
            ),
            (
                "get_current_weather",
                json!({"city": "Orlando", "state": "FL", "unit": "fahrenheit"}),
            ),
        ];

        validate_parallel_streaming_tool_calls(&results, &expected_calls);
    }

    /// Regression test for issue #6822:
    /// Hermes-style parallel tool calls in a single chunk must produce N tool call
    /// results, not 1 call + trailing raw XML text.
    #[tokio::test]
    async fn test_parallel_tool_calls_single_chunk_hermes() {
        let jail = JailedStream::builder().tool_call_parser("hermes").build();

        // Two parallel calls arrive in one streaming chunk (hermes uses JSON inside tags).
        let input_chunks = vec![test_utils::create_mock_response_chunk(
            "<tool_call>\n\
{\"name\": \"get_current_weather\", \"arguments\": {\"city\": \"Dallas\", \"state\": \"TX\"}}\n\
</tool_call>\n\
<tool_call>\n\
{\"name\": \"get_current_weather\", \"arguments\": {\"city\": \"Orlando\", \"state\": \"FL\"}}\n\
</tool_call>"
                .to_string(),
            0,
        )];

        let input_stream = stream::iter(input_chunks);
        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        assert!(!results.is_empty(), "Should have results");

        let expected_calls = [
            (
                "get_current_weather",
                json!({"city": "Dallas", "state": "TX"}),
            ),
            (
                "get_current_weather",
                json!({"city": "Orlando", "state": "FL"}),
            ),
        ];

        validate_parallel_streaming_tool_calls(&results, &expected_calls);

        // Verify that raw XML does not leak as text content (the original bug).
        for result in &results {
            if let Some(ref data) = result.data {
                for choice in &data.choices {
                    if let Some(ref content) = choice.delta.content {
                        let text = test_utils::extract_text(content);
                        assert!(
                            !text.contains("<tool_call>"),
                            "Raw XML must not leak as text content, got: {text:?}"
                        );
                    }
                }
            }
        }
    }

    /// Regression test for issue #6822:
    /// Qwen3Coder-style parallel tool calls in a single chunk must produce N tool
    /// call results (identical format to hermes, different parser name).
    #[tokio::test]
    async fn test_parallel_tool_calls_single_chunk_qwen3_coder() {
        let jail = JailedStream::builder()
            .tool_call_parser("qwen3_coder")
            .build();

        let input_chunks = vec![test_utils::create_mock_response_chunk(
            "<tool_call>\n\
<function=search>\n\
<parameter=query>Rust async</parameter>\n\
</function>\n\
</tool_call>\n\
<tool_call>\n\
<function=search>\n\
<parameter=query>Python async</parameter>\n\
</function>\n\
</tool_call>"
                .to_string(),
            0,
        )];

        let input_stream = stream::iter(input_chunks);
        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        assert!(!results.is_empty(), "Should have results");

        let expected_calls = [
            ("search", json!({"query": "Rust async"})),
            ("search", json!({"query": "Python async"})),
        ];

        validate_parallel_streaming_tool_calls(&results, &expected_calls);
    }

    /// GLM-4.7 parallel tool calls in a single chunk. GLM uses a distinct
    /// `<tool_call>func<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`
    /// wire format with its own `find_tool_call_end_position_glm47`.
    /// Regression test: the old single-find end-position function exited after the
    /// first `</tool_call>`, leaking subsequent calls as raw XML into content.
    #[tokio::test]
    async fn test_parallel_tool_calls_single_chunk_glm47() {
        let jail = JailedStream::builder().tool_call_parser("glm47").build();

        let input_chunks = vec![test_utils::create_mock_response_chunk(
            "<tool_call>get_weather\
<arg_key>location</arg_key><arg_value>Boston</arg_value>\
</tool_call>\
<tool_call>get_weather\
<arg_key>location</arg_key><arg_value>New York</arg_value>\
</tool_call>"
                .to_string(),
            0,
        )];

        let input_stream = stream::iter(input_chunks);
        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        assert!(!results.is_empty(), "Should have results");

        let expected_calls = [
            ("get_weather", json!({"location": "Boston"})),
            ("get_weather", json!({"location": "New York"})),
        ];

        validate_parallel_streaming_tool_calls(&results, &expected_calls);

        for result in &results {
            if let Some(ref data) = result.data {
                for choice in &data.choices {
                    if let Some(ref content) = choice.delta.content {
                        let text = test_utils::extract_text(content);
                        assert!(
                            !text.contains("<tool_call>"),
                            "Raw XML must not leak as text content, got: {text:?}"
                        );
                    }
                }
            }
        }
    }

    // =============================================================================
    // 2. PARALLEL TOOL CALLS ACROSS MULTIPLE CHUNKS (STREAMING)
    // =============================================================================

    #[tokio::test]
    async fn test_parallel_tool_calls_streaming_chunks() {
        let jail = JailedStream::builder()
            .tool_call_parser("nemotron_deci")
            .build();

        let input_chunks = vec![
            test_utils::create_mock_response_chunk("<TOOLCALL>[".to_string(), 0),
            test_utils::create_mock_response_chunk(
                r#"    {"name": "get_current_weather", "arguments": {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}},"#.to_string(),
                0,
            ),
            test_utils::create_mock_response_chunk(
                r#"    {"name": "get_current_weather", "arguments": {"city": "Orlando", "state": "FL", "unit": "fahrenheit"}}"#.to_string(),
                0,
            ),
            test_utils::create_mock_response_chunk("]</TOOLCALL>".to_string(), 0),
        ];

        let input_stream = stream::iter(input_chunks);
        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        assert!(!results.is_empty(), "Should have results");

        let expected_calls = [
            (
                "get_current_weather",
                json!({"city": "Dallas", "state": "TX", "unit": "fahrenheit"}),
            ),
            (
                "get_current_weather",
                json!({"city": "Orlando", "state": "FL", "unit": "fahrenheit"}),
            ),
        ];

        validate_parallel_streaming_tool_calls(&results, &expected_calls);
    }

    #[tokio::test]
    async fn test_parallel_tool_calls_with_normal_text_before_and_after() {
        let jail = JailedStream::builder()
            .tool_call_parser("nemotron_deci")
            .build();

        let input_chunks = vec![
            test_utils::create_mock_response_chunk("I'll check the weather for both cities. ".to_string(), 0),
            test_utils::create_mock_response_chunk(
                r#"<TOOLCALL>[
    {"name": "get_current_weather", "arguments": {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}},
    {"name": "get_current_weather", "arguments": {"city": "Orlando", "state": "FL", "unit": "fahrenheit"}}
]</TOOLCALL>"#.to_string(),
                0,
            ),
            test_utils::create_mock_response_chunk(" Let me get that information for you.".to_string(), 0),
        ];

        let input_stream = stream::iter(input_chunks);
        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        assert!(!results.is_empty(), "Should have results");

        // Should have normal text before tool calls
        let normal_text_before = results.iter().find(|r| {
            r.data.as_ref().is_some_and(|d| {
                d.choices.iter().any(|c| {
                    c.delta.content.as_ref().is_some_and(|content| {
                        test_utils::extract_text(content).contains("I'll check the weather")
                    })
                })
            })
        });
        assert!(
            normal_text_before.is_some(),
            "Should have normal text before tool calls"
        );

        // Should have tool calls
        let expected_calls = [
            (
                "get_current_weather",
                json!({"city": "Dallas", "state": "TX", "unit": "fahrenheit"}),
            ),
            (
                "get_current_weather",
                json!({"city": "Orlando", "state": "FL", "unit": "fahrenheit"}),
            ),
        ];

        validate_parallel_streaming_tool_calls(&results, &expected_calls);

        // Should have normal text after tool calls
        let normal_text_after = results.iter().find(|r| {
            r.data.as_ref().is_some_and(|d| {
                d.choices.iter().any(|c| {
                    c.delta.content.as_ref().is_some_and(|content| {
                        test_utils::extract_text(content).contains("Let me get that information")
                    })
                })
            })
        });
        assert!(
            normal_text_after.is_some(),
            "Should have normal text after tool calls"
        );
    }

    // =============================================================================
    // 3. MULTIPLE CHOICES WITH PARALLEL TOOL CALLS
    // =============================================================================

    #[tokio::test]
    async fn test_multiple_choices_with_parallel_tool_calls() {
        let jail = JailedStream::builder()
            .tool_call_parser("nemotron_deci")
            .emission_mode(dynamo_parsers::tool_calling::jail::EmissionMode::SingleChoicePerChunk)
            .build();

        let input_chunks = vec![
            create_multi_choice_response_chunk(vec![
                r#"<TOOLCALL>[{"name": "get_current_weather", "arguments": {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}}]</TOOLCALL>"#.to_string(),
                r#"<TOOLCALL>[{"name": "get_current_weather", "arguments": {"city": "Orlando", "state": "FL", "unit": "fahrenheit"}}]</TOOLCALL>"#.to_string(),
            ]),
        ];

        let input_stream = stream::iter(input_chunks);
        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        assert!(!results.is_empty(), "Should have results");

        // Should have tool calls from both choices
        let tool_call_count = results
            .iter()
            .map(|r| {
                r.data.as_ref().map_or(0, |d| {
                    d.choices
                        .iter()
                        .map(|c| c.delta.tool_calls.as_ref().map_or(0, |tc| tc.len()))
                        .sum::<usize>()
                })
            })
            .sum::<usize>();

        assert!(
            tool_call_count >= 2,
            "Should have at least 2 tool calls from different choices"
        );
    }

    // =============================================================================
    // 4. MIXED TOOL TYPES IN PARALLEL CALLS
    // =============================================================================

    #[tokio::test]
    async fn test_parallel_mixed_tool_types_streaming() {
        let jail = JailedStream::builder()
            .tool_call_parser("nemotron_deci")
            .build();

        let input_chunks = vec![
            test_utils::create_mock_response_chunk(
                r#"<TOOLCALL>[
    {"name": "get_current_weather", "arguments": {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}},
    {"name": "web_search", "arguments": {"query": "Orlando Florida attractions", "max_results": 5}},
    {"name": "get_user_location", "arguments": {"ip_address": "192.168.1.1"}}
]</TOOLCALL>"#.to_string(),
                0,
            ),
        ];

        let input_stream = stream::iter(input_chunks);
        let results: Vec<_> = jail.apply(input_stream).collect().await;

        assert!(!results.is_empty(), "Should have results");

        let expected_calls = [
            (
                "get_current_weather",
                json!({"city": "Dallas", "state": "TX", "unit": "fahrenheit"}),
            ),
            (
                "web_search",
                json!({"query": "Orlando Florida attractions", "max_results": 5}),
            ),
            ("get_user_location", json!({"ip_address": "192.168.1.1"})),
        ];

        validate_parallel_streaming_tool_calls(&results, &expected_calls);
    }

    // =============================================================================
    // 5. LARGE SCALE PARALLEL CALLS (5+ TOOLS)
    // =============================================================================

    #[tokio::test]
    async fn test_large_scale_parallel_tool_calls() {
        let jail = JailedStream::builder()
            .tool_call_parser("nemotron_deci")
            .build();

        let input_chunks = vec![
            test_utils::create_mock_response_chunk(
                r#"<TOOLCALL>[
    {"name": "get_current_weather", "arguments": {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}},
    {"name": "get_current_weather", "arguments": {"city": "Orlando", "state": "FL", "unit": "fahrenheit"}},
    {"name": "get_current_weather", "arguments": {"city": "Seattle", "state": "WA", "unit": "fahrenheit"}},
    {"name": "get_current_weather", "arguments": {"city": "Denver", "state": "CO", "unit": "fahrenheit"}},
    {"name": "get_current_weather", "arguments": {"city": "Miami", "state": "FL", "unit": "fahrenheit"}},
    {"name": "get_current_weather", "arguments": {"city": "Phoenix", "state": "AZ", "unit": "fahrenheit"}},
    {"name": "get_current_weather", "arguments": {"city": "Chicago", "state": "IL", "unit": "fahrenheit"}}
]</TOOLCALL>"#.to_string(),
                0,
            ),
        ];

        let input_stream = stream::iter(input_chunks);
        let results: Vec<_> = jail.apply(input_stream).collect().await;

        assert!(!results.is_empty(), "Should have results");

        // Should have 7 tool calls
        let tool_call_count = results
            .iter()
            .map(|r| {
                r.data.as_ref().map_or(0, |d| {
                    d.choices
                        .iter()
                        .map(|c| c.delta.tool_calls.as_ref().map_or(0, |tc| tc.len()))
                        .sum::<usize>()
                })
            })
            .sum::<usize>();

        assert_eq!(tool_call_count, 7, "Should have exactly 7 tool calls");
    }

    // =============================================================================
    // 6. COMPLEX NESTED ARGUMENTS IN PARALLEL CALLS
    // =============================================================================

    #[tokio::test]
    async fn test_parallel_complex_nested_arguments() {
        let jail = JailedStream::builder()
            .tool_call_parser("nemotron_deci")
            .build();

        let input_chunks = vec![test_utils::create_mock_response_chunk(
            r#"<TOOLCALL>[
    {
        "name": "get_weather_forecast",
        "arguments": {
            "location": {
                "city": "Dallas",
                "state": "TX",
                "country": "USA",
                "coordinates": {"lat": 32.7767, "lon": -96.7970}
            },
            "options": {
                "days": 7,
                "units": "fahrenheit",
                "include_hourly": true,
                "include_alerts": true,
                "metrics": ["temperature", "humidity", "wind_speed", "precipitation"]
            }
        }
    },
    {
        "name": "get_air_quality_data",
        "arguments": {
            "location": {
                "coordinates": {"lat": 32.7767, "lon": -96.7970},
                "radius_km": 25
            },
            "pollutants": ["pm2.5", "pm10", "ozone", "no2", "so2", "co"],
            "time_range": {
                "start": "2024-01-01T00:00:00Z",
                "end": "2024-01-07T23:59:59Z"
            }
        }
    }
]</TOOLCALL>"#
                .to_string(),
            0,
        )];

        let input_stream = stream::iter(input_chunks);
        let results: Vec<_> = jail.apply(input_stream).collect().await;

        assert!(!results.is_empty(), "Should have results");

        // Should have 2 tool calls with complex nested arguments
        let tool_call_count = results
            .iter()
            .map(|r| {
                r.data.as_ref().map_or(0, |d| {
                    d.choices
                        .iter()
                        .map(|c| c.delta.tool_calls.as_ref().map_or(0, |tc| tc.len()))
                        .sum::<usize>()
                })
            })
            .sum::<usize>();

        assert_eq!(tool_call_count, 2, "Should have exactly 2 tool calls");

        // Validate that complex nested structures are preserved
        let tool_call_results: Vec<_> = results
            .iter()
            .filter(|r| {
                r.data
                    .as_ref()
                    .is_some_and(|d| d.choices.iter().any(|c| c.delta.tool_calls.is_some()))
            })
            .collect();

        if let Some(result) = tool_call_results.first()
            && let Some(ref data) = result.data
        {
            for choice in &data.choices {
                if let Some(ref tool_calls) = choice.delta.tool_calls {
                    for tool_call in tool_calls {
                        if let Some(ref function) = tool_call.function
                            && let Some(args_str) = &function.arguments
                        {
                            let parsed_args: serde_json::Value = serde_json::from_str(args_str)
                                .expect("Arguments should be valid JSON");

                            // Verify nested structure is preserved
                            if function.name.as_deref() == Some("get_weather_forecast") {
                                assert!(parsed_args["location"]["coordinates"]["lat"].is_number());
                                assert!(parsed_args["options"]["metrics"].is_array());
                            } else if function.name.as_deref() == Some("get_air_quality_data") {
                                assert!(parsed_args["pollutants"].is_array());
                                assert!(parsed_args["time_range"]["start"].is_string());
                            }
                        }
                    }
                }
            }
        }
    }

    // =============================================================================
    // 7. ERROR HANDLING AND EDGE CASES
    // =============================================================================

    #[tokio::test]
    async fn test_parallel_partial_malformed_calls() {
        let jail = JailedStream::builder()
            .tool_call_parser("nemotron_deci")
            .build();

        let input_chunks = vec![
            test_utils::create_mock_response_chunk(
                r#"<TOOLCALL>[
    {"name": "get_current_weather", "arguments": {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}},
    {"invalid": "malformed_call"},
    {"name": "get_current_weather", "arguments": {"city": "Orlando", "state": "FL", "unit": "fahrenheit"}}
]</TOOLCALL>"#.to_string(),
                0,
            ),
        ];

        let input_stream = stream::iter(input_chunks);
        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        assert!(!results.is_empty(), "Should have results");

        // Should still parse the valid tool calls despite the malformed one
        let tool_call_count = results
            .iter()
            .map(|r| {
                r.data.as_ref().map_or(0, |d| {
                    d.choices
                        .iter()
                        .map(|c| c.delta.tool_calls.as_ref().map_or(0, |tc| tc.len()))
                        .sum::<usize>()
                })
            })
            .sum::<usize>();

        // Should have at least the valid tool calls
        assert!(
            tool_call_count >= 1,
            "Should have at least 1 valid tool call"
        );
    }

    #[tokio::test]
    async fn test_parallel_streaming_interrupted() {
        let jail = JailedStream::builder()
            .tool_call_parser("nemotron_deci")
            .build();

        // Simulate a stream that gets cut off mid-tool-call
        let input_chunks = vec![
            test_utils::create_mock_response_chunk("<TOOLCALL>[".to_string(), 0),
            test_utils::create_mock_response_chunk(
                r#"    {"name": "get_current_weather", "arguments": {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}},"#.to_string(),
                0,
            ),
            test_utils::create_mock_response_chunk(
                r#"    {"name": "get_current_weather", "arguments": {"city": "Orlando""#.to_string(),
                0,
            ),
            // Stream ends abruptly without closing the JSON array or TOOLCALL tag
        ];

        let input_stream = stream::iter(input_chunks);
        let results: Vec<_> = jail.apply_with_finish_reason(input_stream).collect().await;

        // Should still handle the incomplete stream gracefully
        assert!(
            !results.is_empty(),
            "Should have results even with incomplete stream"
        );

        // Should try to parse whatever content was accumulated
        let has_some_content = results.iter().any(|r| {
            r.data.as_ref().is_some_and(|d| {
                d.choices
                    .iter()
                    .any(|c| c.delta.content.is_some() || c.delta.tool_calls.is_some())
            })
        });

        assert!(
            has_some_content,
            "Should have some content despite incomplete stream"
        );
    }

    #[tokio::test]
    async fn test_parallel_empty_tool_calls_array() {
        let jail = JailedStream::builder()
            .tool_call_parser("nemotron_deci")
            .build();

        let input_chunks = vec![
            test_utils::create_mock_response_chunk("I'll help you with that. ".to_string(), 0),
            test_utils::create_mock_response_chunk("<TOOLCALL>[]</TOOLCALL>".to_string(), 0),
            test_utils::create_mock_response_chunk(
                " Actually, I don't need any tools for this.".to_string(),
                0,
            ),
        ];

        let input_stream = stream::iter(input_chunks);
        let results: Vec<_> = jail.apply(input_stream).collect().await;

        assert!(!results.is_empty(), "Should have results");

        // Should have normal text content but no tool calls
        let has_normal_text = results.iter().any(|r| {
            r.data.as_ref().is_some_and(|d| {
                d.choices.iter().any(|c| {
                    c.delta.content.as_ref().is_some_and(|content| {
                        test_utils::extract_text(content).contains("I'll help you")
                            || test_utils::extract_text(content).contains("don't need any tools")
                    })
                })
            })
        });

        assert!(has_normal_text, "Should have normal text content");

        let tool_call_count = results
            .iter()
            .map(|r| {
                r.data.as_ref().map_or(0, |d| {
                    d.choices
                        .iter()
                        .map(|c| c.delta.tool_calls.as_ref().map_or(0, |tc| tc.len()))
                        .sum::<usize>()
                })
            })
            .sum::<usize>();

        assert_eq!(
            tool_call_count, 0,
            "Should have no tool calls for empty array"
        );
    }

    /// Regression test for #6821: tool_choice=required with qwen3_coder parser.
    ///
    /// When tool_choice=required AND a tool_call_parser (e.g. qwen3_coder) is
    /// configured, the jail must use marker-based mode so the parser handles the
    /// XML output.  Previously this fell through to Immediate JSON mode which
    /// could not parse qwen3_coder XML, causing raw XML to leak as content.
    #[tokio::test]
    async fn test_tool_choice_required_with_qwen3_coder_parser() {
        // Simulate qwen3_coder XML output for a single tool call
        let xml_output = r#"<tool_call>
<function=get_weather>
<parameter=city>
San Francisco
</parameter>
<parameter=unit>
fahrenheit
</parameter>
</function>
</tool_call>"#;

        let input_chunks = vec![test_utils::create_mock_response_chunk(
            xml_output.to_string(),
            0,
        )];

        let input_stream = stream::iter(input_chunks);
        let results: Vec<_> = apply_tool_calling_jail(
            Some("qwen3_coder".to_string()),
            Some(ChatCompletionToolChoiceOption::Required),
            None,
            false,
            input_stream,
        )
        .collect()
        .await;

        // Should have parsed a tool call, not leaked raw XML as content
        let tool_call_count: usize = results
            .iter()
            .map(|r| {
                r.data.as_ref().map_or(0, |d| {
                    d.choices
                        .iter()
                        .map(|c: &ChatChoiceStream| {
                            c.delta.tool_calls.as_ref().map_or(0, |tc| tc.len())
                        })
                        .sum::<usize>()
                })
            })
            .sum();

        assert!(
            tool_call_count >= 1,
            "tool_choice=required with qwen3_coder should produce at least one tool call, got {}",
            tool_call_count
        );

        // Verify the tool call was parsed correctly
        for r in &results {
            if let Some(data) = &r.data {
                for choice in &data.choices {
                    if let Some(tool_calls) = &choice.delta.tool_calls {
                        for tc in tool_calls {
                            assert_eq!(
                                tc.function.as_ref().unwrap().name.as_deref(),
                                Some("get_weather"),
                                "Tool call name should be 'get_weather'"
                            );
                        }
                    }
                    // Content should be empty, not raw XML
                    if let Some(content) = &choice.delta.content {
                        let text = test_utils::extract_text(content);
                        assert!(
                            !text.contains("<tool_call>"),
                            "Raw XML should not leak as content, got: {}",
                            text
                        );
                    }
                }
            }
        }
    }

    /// Test for tool_choice=named with qwen3_coder parser and named_tool_filter.
    ///
    /// When tool_choice=named is used with a specific tool_name, the
    /// preprocessor decision logic should apply the named_tool_filter to ensure
    /// only the requested tool is parsed, even if the model emits other tools.
    #[tokio::test]
    async fn test_tool_choice_named_with_qwen3_coder_parser() {
        // Simulate qwen3_coder XML output for a single tool call
        let xml_output = r#"<tool_call>
<function=get_weather>
<parameter=city>
San Francisco
</parameter>
<parameter=unit>
fahrenheit
</parameter>
</function>
</tool_call>"#;

        let input_chunks = vec![
            test_utils::create_mock_response_chunk(xml_output.to_string(), 0),
            test_utils::create_final_response_chunk(0),
        ];

        let input_stream = stream::iter(input_chunks);

        // Apply tool_choice=named for get_weather
        let results: Vec<_> = apply_tool_calling_jail(
            Some("qwen3_coder".to_string()),
            Some(ChatCompletionToolChoiceOption::Named(
                "get_weather".to_string().into(),
            )),
            None,
            false,
            input_stream,
        )
        .collect()
        .await;

        // Should have parsed the named tool call
        let tool_call_count: usize = results
            .iter()
            .map(|r| {
                r.data.as_ref().map_or(0, |d| {
                    d.choices
                        .iter()
                        .map(|c: &ChatChoiceStream| {
                            c.delta.tool_calls.as_ref().map_or(0, |tc| tc.len())
                        })
                        .sum::<usize>()
                })
            })
            .sum();

        assert!(
            tool_call_count >= 1,
            "tool_choice=named with qwen3_coder should produce at least one tool call, got {}",
            tool_call_count
        );

        // Verify the tool call was parsed correctly and matches the named tool
        for r in &results {
            if let Some(data) = &r.data {
                for choice in &data.choices {
                    if let Some(tool_calls) = &choice.delta.tool_calls {
                        for tc in tool_calls {
                            assert_eq!(
                                tc.function.as_ref().unwrap().name.as_deref(),
                                Some("get_weather"),
                                "Tool call name should match the named tool choice"
                            );
                        }
                    }
                    // Content should be empty, not raw XML
                    if let Some(content) = &choice.delta.content {
                        let text = test_utils::extract_text(content);
                        assert!(
                            !text.contains("<tool_call>"),
                            "Raw XML should not leak as content, got: {}",
                            text
                        );
                    }
                }
            }
        }

        // OpenAI spec: whenever tool_calls are emitted, finish_reason must be
        // ToolCalls — regardless of whether tool_choice was auto, required, or named.
        let finish_reasons: Vec<_> = results
            .iter()
            .filter_map(|r| {
                r.data
                    .as_ref()
                    .and_then(|d| d.choices.first().and_then(|c| c.finish_reason))
            })
            .collect();

        assert!(
            finish_reasons.contains(&FinishReason::ToolCalls),
            "tool_choice=named with emitted tool_calls should have ToolCalls finish reason, got {:?}",
            finish_reasons
        );
    }

    /// tool_choice=required + parser configured + backend applied guided
    /// decoding → model emits a bare JSON array of tool calls.
    ///
    /// This is the minimax/SGLang-after-PR-#6620 regression: previously we
    /// fell through to the marker-based parser (looking for `<minimax:
    /// tool_call>` etc.) which cannot parse unmarked JSON, so tool_calls
    /// were empty and the JSON leaked into content/reasoning_content.
    /// The Immediate branch now routes through base_json_parser first.
    #[tokio::test]
    async fn test_tool_choice_required_with_parser_bare_json() {
        let bare_json = r#"[{"name":"get_weather","parameters":{"location":"San Francisco"}}]"#;

        let input_chunks = vec![
            test_utils::create_mock_response_chunk(bare_json.to_string(), 0),
            test_utils::create_final_response_chunk(0),
        ];

        let results: Vec<_> = apply_tool_calling_jail(
            Some("minimax_m2".to_string()),
            Some(ChatCompletionToolChoiceOption::Required),
            None,
            false,
            stream::iter(input_chunks),
        )
        .collect()
        .await;

        let tool_calls: Vec<_> = results
            .iter()
            .flat_map(|r| {
                r.data
                    .as_ref()
                    .into_iter()
                    .flat_map(|d| d.choices.iter())
                    .flat_map(|c| c.delta.tool_calls.iter().flatten())
            })
            .cloned()
            .collect();

        assert_eq!(
            tool_calls.len(),
            1,
            "bare JSON array must be parsed by base_json_parser even when parser is set"
        );
        assert_eq!(
            tool_calls[0].function.as_ref().unwrap().name.as_deref(),
            Some("get_weather")
        );

        // finish_reason should be rewritten to ToolCalls (required path).
        let finish_reasons: Vec<_> = results
            .iter()
            .filter_map(|r| {
                r.data
                    .as_ref()
                    .and_then(|d| d.choices.first().and_then(|c| c.finish_reason))
            })
            .collect();
        assert!(
            finish_reasons.contains(&FinishReason::ToolCalls),
            "tool_choice=required with tool_calls emitted should have ToolCalls finish_reason"
        );

        // No raw JSON leaked as content.
        for r in &results {
            if let Some(data) = &r.data {
                for choice in &data.choices {
                    if let Some(content) = &choice.delta.content {
                        let text = test_utils::extract_text(content);
                        assert!(
                            !text.contains("get_weather"),
                            "tool call JSON should not leak as content, got: {}",
                            text
                        );
                    }
                }
            }
        }
    }

    /// MiniMax recovers complete inner invokes even when the outer wrapper is
    /// damaged. Incomplete paired XML fences still do not recover a call, and
    /// the jail must not surface raw MiniMax protocol markers as content.
    #[tokio::test]
    async fn test_minimax_m2_stream_finalize_recovers_complete_inner_invokes() {
        // These are jail/finalize regression checks for existing parser parity cases:
        // the first and prefix-preservation rows cover TOOLCALLING.stream.4.a, and
        // the mid-call body truncation row covers TOOLCALLING.stream.4.b.
        let cases = [
            (
                "complete body without outer close",
                "<minimax:tool_call>\n\
                 <invoke name=\"get_weather\">\n\
                 <parameter name=\"location\">NYC</parameter>\n\
                 </invoke>",
                "",
                1,
            ),
            (
                "mid-call body truncation",
                "<minimax:tool_call>\n\
                 <invoke name=\"get_weather\">\n\
                 <parameter name=\"location\">NY",
                "",
                0,
            ),
            (
                "pre-marker prose before truncated call",
                "I will check that. <minimax:tool_call>\n\
                 <invoke name=\"get_weather\">\n\
                 <parameter name=\"location\">NYC</parameter>\n\
                 </invoke>",
                "I will check that. ",
                1,
            ),
        ];

        for (label, partial_tool_call, expected_content, expected_tool_call_count) in cases {
            let input_chunks = vec![
                test_utils::create_mock_response_chunk(partial_tool_call.to_string(), 0),
                test_utils::create_final_response_chunk(0),
            ];

            let results: Vec<_> = apply_tool_calling_jail(
                Some("minimax_m2".to_string()),
                None,
                None,
                false,
                stream::iter(input_chunks),
            )
            .collect()
            .await;

            let tool_call_count: usize = results
                .iter()
                .map(|r| {
                    r.data.as_ref().map_or(0, |d| {
                        d.choices
                            .iter()
                            .map(|c| c.delta.tool_calls.as_ref().map_or(0, |tc| tc.len()))
                            .sum::<usize>()
                    })
                })
                .sum();
            assert_eq!(
                tool_call_count, expected_tool_call_count,
                "{label}: unexpected recovered MiniMax tool call count"
            );

            let content = test_utils::reconstruct_content(&results);
            assert!(
                !content.contains("<minimax:tool_call>") && !content.contains("<invoke"),
                "{label}: MiniMax protocol markup leaked into content: {content:?}"
            );
            assert_eq!(
                content, expected_content,
                "{label}: unexpected residual content"
            );
        }
    }

    fn tool_call_names(results: &[Annotated<CreateChatCompletionStreamResponse>]) -> Vec<String> {
        results
            .iter()
            .flat_map(|r| r.data.as_ref().into_iter())
            .flat_map(|d| d.choices.iter())
            .flat_map(|c| c.delta.tool_calls.iter().flatten())
            .filter_map(|tc| {
                tc.function
                    .as_ref()
                    .and_then(|function| function.name.clone())
            })
            .collect()
    }

    /// Chunks follow the model's tokenization, where ".\n\n" is one token.
    #[tokio::test]
    async fn test_dsml_block_separator_is_not_content() {
        let call = "\n<｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter name=\"location\" string=\"true\">NYC</｜DSML｜parameter>\n</｜DSML｜invoke>\n";
        let cases = [
            (
                "deepseek_v4",
                "tool_calls",
                vec!["\n\n", "<", "｜DSML｜", "tool_calls>"],
                "",
            ),
            (
                "deepseek_v4",
                "tool_calls",
                vec!["I will", " check", ".\n\n", "<", "｜DSML｜tool_calls>"],
                "I will check.",
            ),
            (
                "deepseek_v4",
                "tool_calls",
                vec!["I will check.\n\n\n\n", "<｜DSML｜tool_calls>"],
                "I will check.\n\n",
            ),
            (
                "deepseek_v3_2",
                "function_calls",
                vec!["I will check.\n\n", "<｜DSML｜function_calls>"],
                "I will check.",
            ),
        ];
        for (parser, block, chunks, expected) in cases {
            let label = format!("{parser} {chunks:?}");
            let end = format!("{call}</｜DSML｜{block}>");
            let input_chunks: Vec<_> = chunks
                .into_iter()
                .chain([end.as_str()])
                .map(|chunk| test_utils::create_mock_response_chunk(chunk.to_string(), 0))
                .collect();
            let jail = JailedStream::builder().tool_call_parser(parser).build();
            let results: Vec<_> = jail
                .apply_with_finish_reason(stream::iter(input_chunks))
                .collect()
                .await;
            assert_eq!(
                tool_call_names(&results),
                vec!["get_weather".to_string()],
                "{label}"
            );
            assert_eq!(
                test_utils::reconstruct_content(&results),
                expected,
                "{label}"
            );
        }

        let input_chunks = ["First.\n\n", "Second."]
            .into_iter()
            .map(|chunk| test_utils::create_mock_response_chunk(chunk.to_string(), 0));
        let jail = JailedStream::builder()
            .tool_call_parser("deepseek_v4")
            .build();
        let results: Vec<_> = jail
            .apply_with_finish_reason(stream::iter(input_chunks))
            .collect()
            .await;
        assert!(tool_call_names(&results).is_empty());
        assert_eq!(
            test_utils::reconstruct_content(&results),
            "First.\n\nSecond."
        );
    }

    fn assert_content_omits_markers(
        label: &str,
        results: &[Annotated<CreateChatCompletionStreamResponse>],
        markers: &[&str],
    ) {
        let content = test_utils::reconstruct_content(results);
        for marker in markers {
            assert!(
                !content.contains(marker),
                "{label}: marker {marker:?} leaked into content: {content:?}"
            );
        }
    }

    /// Bare-body recovery must also work when the recovery marker itself is
    /// split across stream chunks. Otherwise the jail emits protocol bytes as
    /// normal content before the aggregate parser gets a chance to recover.
    #[tokio::test]
    async fn test_partial_marker_buffer_flushes_at_stream_end() {
        for suffix in ["c", "ca", "cal", "call"] {
            let expected = format!("I will {suffix}");
            let input_chunks = vec![test_utils::create_mock_response_chunk(expected.clone(), 0)];
            let jail = JailedStream::builder().tool_call_parser("gemma4").build();
            let results: Vec<_> = jail
                .apply_with_finish_reason(stream::iter(input_chunks))
                .collect()
                .await;

            assert_eq!(test_utils::reconstruct_content(&results), expected);
            assert!(tool_call_names(&results).is_empty());
        }

        let expected = "I will call";
        let input_chunks = vec![
            test_utils::create_mock_response_chunk(expected.to_string(), 0),
            test_utils::create_final_response_chunk(0),
        ];
        let jail = JailedStream::builder().tool_call_parser("gemma4").build();
        let results: Vec<_> = jail
            .apply_with_finish_reason(stream::iter(input_chunks))
            .collect()
            .await;

        assert_eq!(test_utils::reconstruct_content(&results), expected);
        let finish_chunks: Vec<_> = results
            .iter()
            .filter_map(|result| result.data.as_ref())
            .flat_map(|data| data.choices.iter())
            .filter(|choice| choice.finish_reason.is_some())
            .collect();
        assert_eq!(finish_chunks.len(), 1);
        let content = finish_chunks[0]
            .delta
            .content
            .as_ref()
            .expect("partial marker buffer should flush with the final finish chunk");
        assert_eq!(test_utils::extract_text(content), "call");

        let mut terminal_content_chunk =
            test_utils::create_mock_response_chunk(expected.to_string(), 0);
        terminal_content_chunk.data.as_mut().unwrap().choices[0].finish_reason =
            Some(FinishReason::Stop);
        let jail = JailedStream::builder().tool_call_parser("gemma4").build();
        let results: Vec<_> = jail
            .apply_with_finish_reason(stream::iter(vec![terminal_content_chunk]))
            .collect()
            .await;
        let content_chunks: Vec<_> = results
            .iter()
            .filter_map(|result| result.data.as_ref())
            .flat_map(|data| data.choices.iter())
            .filter_map(|choice| {
                choice
                    .delta
                    .content
                    .as_ref()
                    .map(|content| (test_utils::extract_text(content), choice.finish_reason))
            })
            .collect();
        assert_eq!(
            content_chunks,
            vec![("I will ", None), ("call", Some(FinishReason::Stop))]
        );
    }

    #[tokio::test]
    async fn test_gemma4_call_prefix_prose_passes_without_waiting_for_eof() {
        let expected = "I will call: you tomorrow";
        let cases = [
            vec![expected],
            vec!["I will ca", "ll: you tomorrow"],
            vec!["I will call:", " you tomorrow"],
        ];

        for chunks in cases {
            let input_chunks = chunks
                .into_iter()
                .map(|chunk| test_utils::create_mock_response_chunk(chunk.to_string(), 0))
                .chain(std::iter::once(test_utils::create_final_response_chunk(0)));
            let jail = JailedStream::builder().tool_call_parser("gemma4").build();
            let results: Vec<_> = jail
                .apply_with_finish_reason(stream::iter(input_chunks))
                .collect()
                .await;

            assert_eq!(test_utils::reconstruct_content(&results), expected);
            let content_before_finish: String = results
                .iter()
                .filter_map(|result| result.data.as_ref())
                .flat_map(|data| data.choices.iter())
                .filter(|choice| choice.finish_reason.is_none())
                .filter_map(|choice| choice.delta.content.as_ref())
                .map(test_utils::extract_text)
                .collect();
            assert_eq!(content_before_finish, expected);
        }
    }

    #[tokio::test]
    async fn test_gemma4_trailing_partial_after_unjail_is_buffered() {
        let input_chunks = vec![
            test_utils::create_mock_response_chunk(
                "<|tool_call>call:get_weather{location:<|\"|>NYC<|\"|>}<tool_call|> ca".to_string(),
                0,
            ),
            test_utils::create_mock_response_chunk(
                "ll:get_weather{location:<|\"|>Boston<|\"|>}<tool_call|>".to_string(),
                0,
            ),
        ];
        let jail = JailedStream::builder().tool_call_parser("gemma4").build();
        let results: Vec<_> = jail
            .apply_with_finish_reason(stream::iter(input_chunks))
            .collect()
            .await;

        assert_eq!(
            tool_call_names(&results),
            vec!["get_weather".to_string(), "get_weather".to_string()]
        );
        let content = test_utils::reconstruct_content(&results);
        assert_eq!(content, " ");
        assert_content_omits_markers(
            "Gemma 4 trailing partial",
            &results,
            &["call:get_weather", "ca", "ll:get_weather", "<tool_call|>"],
        );
    }

    /// A multi-token delta (e.g. under speculative decoding) can close one
    /// call and carry the full start marker of the next. The trailing content
    /// must be re-jailed from that marker instead of emitting it as content.
    #[tokio::test]
    async fn test_gemma4_next_call_start_marker_in_trailing_content_is_jailed() {
        async fn run(chunks: Vec<String>) -> Vec<Annotated<CreateChatCompletionStreamResponse>> {
            let input_chunks = chunks
                .into_iter()
                .map(|chunk| test_utils::create_mock_response_chunk(chunk, 0))
                .chain(std::iter::once(test_utils::create_final_response_chunk(0)));
            let jail = JailedStream::builder().tool_call_parser("gemma4").build();
            jail.apply_with_finish_reason(stream::iter(input_chunks))
                .collect()
                .await
        }

        // ai-dynamo/dynamo#16383: the 4th delta ends call `f` and starts call `g`.
        let results = run([
            "<|tool_call>call",
            ":f{",
            "a:<|\"|>1<|\"|>",
            "}<tool_call|><|tool_call>ca",
            "ll:g{",
            "b:",
            "<|\"|>2<|\"|>}<tool_call|>",
        ]
        .map(str::to_string)
        .to_vec())
        .await;
        assert_eq!(
            tool_call_names(&results),
            vec!["f".to_string(), "g".to_string()]
        );
        assert_eq!(test_utils::reconstruct_content(&results), "");

        // Every chunking whose middle delta straddles the end of call `g` and the
        // start of call `h` must parse all three calls and leak no markup.
        let call = |name: &str, arg: &str| {
            format!("<|tool_call>call:{name}{{x:<|\"|>{arg}<|\"|>}}<tool_call|>")
        };
        let text = format!("{}{}{}", call("f", "1"), call("g", "2"), call("h", "3"));
        let g_end = text.find("}<tool_call|><|tool_call>call:h").unwrap();
        let h_start = g_end + "}<tool_call|>".len();
        for first_cut in g_end.saturating_sub(4)..h_start {
            for second_cut in h_start + 1..=h_start + "<|tool_call>call:h{".len() {
                let chunks = vec![
                    text[..first_cut].to_string(),
                    text[first_cut..second_cut].to_string(),
                    text[second_cut..].to_string(),
                ];
                let results = run(chunks.clone()).await;
                assert_eq!(
                    tool_call_names(&results),
                    vec!["f".to_string(), "g".to_string(), "h".to_string()],
                    "chunks: {chunks:?}"
                );
                assert_eq!(
                    test_utils::reconstruct_content(&results),
                    "",
                    "chunks: {chunks:?}"
                );
            }
        }
    }

    #[tokio::test]
    async fn test_split_bare_recovery_markers_are_jailed() {
        let cases = [
            (
                "minimax_m2",
                "MiniMax",
                vec![
                    "I will check that. <inv",
                    "oke name=\"get_weather\">\n<parameter name=\"location\">NYC</parameter>\n</invoke>\n</minimax:tool_call>",
                ],
                &["<invoke", "</minimax:tool_call>"][..],
            ),
            (
                "minimax_m2",
                "MiniMax delayed outer close",
                vec![
                    "I will check that. <invoke name=\"get_weather\">\n<parameter name=\"location\">NYC</parameter>\n",
                    "</invoke>",
                    "\n</minimax:tool_call>",
                ],
                &["<invoke", "</minimax:tool_call>"][..],
            ),
            (
                "qwen3_coder",
                "Qwen3-Coder delayed outer close",
                vec![
                    "I will check that. <function=get_weather>\n<parameter=location>NYC</parameter>\n",
                    "</function>",
                    "\n</tool_call>",
                ],
                &["<function=", "</tool_call>"][..],
            ),
            (
                "deepseek_v3_2",
                "DeepSeek V3.2",
                vec![
                    "I will check that. <｜DSML｜inv",
                    "oke name=\"get_weather\">\n<｜DSML｜parameter name=\"location\" string=\"true\">NYC</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>",
                ],
                &["<｜DSML｜invoke", "</｜DSML｜function_calls>"][..],
            ),
            (
                "deepseek_v3_2",
                "DeepSeek V3.2 delayed outer close",
                vec![
                    "I will check that. <｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter name=\"location\" string=\"true\">NYC</｜DSML｜parameter>\n",
                    "</｜DSML｜invoke>",
                    "\n</｜DSML｜function_calls>",
                ],
                &["<｜DSML｜invoke", "</｜DSML｜function_calls>"][..],
            ),
            (
                "deepseek_v4",
                "DeepSeek V4",
                vec![
                    "I will check that. <｜DSML｜inv",
                    "oke name=\"get_weather\">\n<｜DSML｜parameter name=\"location\" string=\"true\">NYC</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
                ],
                &["<｜DSML｜invoke", "</｜DSML｜tool_calls>"][..],
            ),
            (
                "deepseek_v4",
                "DeepSeek V4 delayed outer close",
                vec![
                    "I will check that. <｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter name=\"location\" string=\"true\">NYC</｜DSML｜parameter>\n",
                    "</｜DSML｜invoke>",
                    "\n</｜DSML｜tool_calls>",
                ],
                &["<｜DSML｜invoke", "</｜DSML｜tool_calls>"][..],
            ),
            (
                "kimi_k2",
                "Kimi K2",
                vec![
                    "I will check that. <|tool_call_beg",
                    "in|>functions.get_weather:0<|tool_call_argument_begin|>{\"location\":\"NYC\"}<|tool_call_end|><|tool_calls_section_end|>",
                ],
                &["<|tool_call_begin|>", "<|tool_calls_section_end|>"][..],
            ),
            (
                "gemma4",
                "Gemma 4",
                vec![
                    "I will check that. ca",
                    "ll:get_weather{location:<|\"|>NYC<|\"|>}<tool_call|>",
                ],
                &["call:get_weather", "<tool_call|>"][..],
            ),
            (
                "gemma4",
                "Gemma 4 split after call prefix",
                vec![
                    "I will check that. call:",
                    "get_weather{location:<|\"|>NYC<|\"|>}<tool_call|>",
                ],
                &["call:get_weather", "<tool_call|>"][..],
            ),
        ];

        for (parser, label, chunks, markers) in cases {
            let input_chunks = chunks
                .into_iter()
                .map(|chunk| test_utils::create_mock_response_chunk(chunk.to_string(), 0));
            let jail = JailedStream::builder().tool_call_parser(parser).build();
            let results: Vec<_> = jail
                .apply_with_finish_reason(stream::iter(input_chunks))
                .collect()
                .await;

            assert_eq!(
                tool_call_names(&results),
                vec!["get_weather".to_string()],
                "{label}: expected recovered get_weather call"
            );
            assert_eq!(
                test_utils::reconstruct_content(&results),
                "I will check that. ",
                "{label}: expected only prefix prose as content"
            );
            assert_content_omits_markers(label, &results, markers);
        }
    }

    /// GLM-4.7's bare-call marker starts at `<arg_key>`, after the function
    /// name. The stream jail therefore needs parser-aware tool-name patterns
    /// so a split between the function name and `<arg_key>` does not leak the
    /// function name as user-visible content.
    #[tokio::test]
    async fn test_glm47_split_bare_call_jails_function_name_suffix() {
        use dynamo_parsers::tool_calling::ToolDefinition;

        let tool_defs = vec![ToolDefinition {
            name: "get_weather".to_string(),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": {
                    "location": {"type": "string"},
                },
            })),
            strict: None,
        }];

        let input_chunks = vec![
            test_utils::create_mock_response_chunk("I will check that. get_weat".to_string(), 0),
            test_utils::create_mock_response_chunk(
                "her<arg_key>location</arg_key><arg_value>NYC</arg_value></tool_call>".to_string(),
                0,
            ),
        ];

        let jail = JailedStream::builder()
            .tool_call_parser("glm47")
            .tool_definitions(tool_defs)
            .build();
        let results: Vec<_> = jail
            .apply_with_finish_reason(stream::iter(input_chunks))
            .collect()
            .await;

        assert_eq!(tool_call_names(&results), vec!["get_weather".to_string()]);
        assert_eq!(
            test_utils::reconstruct_content(&results),
            "I will check that. "
        );
        assert_content_omits_markers(
            "GLM-4.7",
            &results,
            &["get_weather<arg_key>", "<arg_value>", "</tool_call>"],
        );
    }

    #[tokio::test]
    async fn test_glm47_trailing_split_bare_call_stays_jailed() {
        use dynamo_parsers::tool_calling::ToolDefinition;

        let tool_defs = vec![ToolDefinition {
            name: "get_weather".to_string(),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": {
                    "location": {"type": "string"},
                },
            })),
            strict: None,
        }];

        let input_chunks = vec![
            test_utils::create_mock_response_chunk(
                "get_weather<arg_key>location</arg_key><arg_value>NYC</arg_value></tool_call>get_weat"
                    .to_string(),
                0,
            ),
            test_utils::create_mock_response_chunk(
                "her<arg_key>location</arg_key><arg_value>Boston</arg_value></tool_call>"
                    .to_string(),
                0,
            ),
        ];

        let jail = JailedStream::builder()
            .tool_call_parser("glm47")
            .tool_definitions(tool_defs)
            .build();
        let results: Vec<_> = jail
            .apply_with_finish_reason(stream::iter(input_chunks))
            .collect()
            .await;

        assert_eq!(
            tool_call_names(&results),
            vec!["get_weather".to_string(), "get_weather".to_string()]
        );
        assert_eq!(test_utils::reconstruct_content(&results), "");
        assert_content_omits_markers(
            "GLM-4.7 trailing split",
            &results,
            &["get_weat", "her<arg_key>", "<arg_value>", "</tool_call>"],
        );
    }

    /// tool_choice=required with the alternate `arguments` key (SGLang's
    /// JsonArrayParser and some vLLM paths emit this variant).  The
    /// base_json_parser accepts either `parameters` or `arguments`.
    #[tokio::test]
    async fn test_tool_choice_required_bare_json_with_arguments_key() {
        let bare_json = r#"[{"name":"get_weather","arguments":{"location":"Paris"}}]"#;

        let input_chunks = vec![
            test_utils::create_mock_response_chunk(bare_json.to_string(), 0),
            test_utils::create_final_response_chunk(0),
        ];

        let results: Vec<_> = apply_tool_calling_jail(
            Some("hermes".to_string()),
            Some(ChatCompletionToolChoiceOption::Required),
            None,
            false,
            stream::iter(input_chunks),
        )
        .collect()
        .await;

        let tool_calls: Vec<_> = results
            .iter()
            .flat_map(|r| {
                r.data
                    .as_ref()
                    .into_iter()
                    .flat_map(|d| d.choices.iter())
                    .flat_map(|c| c.delta.tool_calls.iter().flatten())
            })
            .cloned()
            .collect();

        assert_eq!(
            tool_calls.len(),
            1,
            "base_json_parser must accept the `arguments` key variant"
        );
        let args = tool_calls[0]
            .function
            .as_ref()
            .and_then(|f| f.arguments.as_deref())
            .unwrap_or_default();
        assert!(
            args.contains("Paris"),
            "arguments should carry the parameters payload, got: {}",
            args
        );
    }

    /// tool_choice=named + parser configured + bare JSON array from guided
    /// decoding.  The call must be parsed (by base_json_parser) and the
    /// named-tool filter must accept a matching name; finish_reason stays
    /// Stop per OpenAI spec for named tool_choice.
    #[tokio::test]
    async fn test_tool_choice_named_with_parser_bare_json() {
        let bare_json = r#"[{"name":"get_weather","parameters":{"location":"Tokyo"}}]"#;

        let input_chunks = vec![
            test_utils::create_mock_response_chunk(bare_json.to_string(), 0),
            test_utils::create_final_response_chunk(0),
        ];

        let results: Vec<_> = apply_tool_calling_jail(
            Some("minimax_m2".to_string()),
            Some(ChatCompletionToolChoiceOption::Named(
                "get_weather".to_string().into(),
            )),
            None,
            false,
            stream::iter(input_chunks),
        )
        .collect()
        .await;

        let tool_calls: Vec<_> = results
            .iter()
            .flat_map(|r| {
                r.data
                    .as_ref()
                    .into_iter()
                    .flat_map(|d| d.choices.iter())
                    .flat_map(|c| c.delta.tool_calls.iter().flatten())
            })
            .cloned()
            .collect();

        assert_eq!(tool_calls.len(), 1);
        assert_eq!(
            tool_calls[0].function.as_ref().unwrap().name.as_deref(),
            Some("get_weather")
        );

        // OpenAI spec: whenever tool_calls are emitted, finish_reason must be
        // ToolCalls — regardless of whether tool_choice was auto, required, or named.
        let finish_reasons: Vec<_> = results
            .iter()
            .filter_map(|r| {
                r.data
                    .as_ref()
                    .and_then(|d| d.choices.first().and_then(|c| c.finish_reason))
            })
            .collect();
        assert!(
            finish_reasons.contains(&FinishReason::ToolCalls),
            "tool_choice=named with emitted tool_calls should be rewritten to ToolCalls, got {:?}",
            finish_reasons
        );
    }

    /// tool_choice=named + parser + bare JSON where the model emits a
    /// different tool than requested.  The named_tool_filter must drop
    /// the mismatched call so nothing is emitted as a tool call.
    #[tokio::test]
    async fn test_tool_choice_named_bare_json_wrong_tool_filtered() {
        let bare_json = r#"[{"name":"search","parameters":{"q":"foo"}}]"#;

        let input_chunks = vec![
            test_utils::create_mock_response_chunk(bare_json.to_string(), 0),
            test_utils::create_final_response_chunk(0),
        ];

        let results: Vec<_> = apply_tool_calling_jail(
            Some("minimax_m2".to_string()),
            Some(ChatCompletionToolChoiceOption::Named(
                "get_weather".to_string().into(),
            )),
            None,
            false,
            stream::iter(input_chunks),
        )
        .collect()
        .await;

        let tool_call_count: usize = results
            .iter()
            .map(|r| {
                r.data.as_ref().map_or(0, |d| {
                    d.choices
                        .iter()
                        .map(|c: &ChatChoiceStream| {
                            c.delta.tool_calls.as_ref().map_or(0, |tc| tc.len())
                        })
                        .sum::<usize>()
                })
            })
            .sum();

        assert_eq!(
            tool_call_count, 0,
            "named_tool_filter must drop tool calls whose name doesn't match the requested tool"
        );
    }

    #[tokio::test]
    async fn test_tool_choice_named_filter_compacts_surviving_call_indices() {
        let bare_json = r#"[{"name":"search","parameters":{"q":"foo"}},{"name":"get_weather","parameters":{"location":"Tokyo"}}]"#;

        for guided_streaming in [false, true] {
            let input_chunks = vec![
                test_utils::create_mock_response_chunk(bare_json.to_string(), 0),
                test_utils::create_final_response_chunk(0),
            ];
            let tool_choice = Some(ChatCompletionToolChoiceOption::Named(
                "get_weather".to_string().into(),
            ));
            let results: Vec<_> = if guided_streaming {
                apply_tool_calling_jail_with_guided_streaming(
                    None,
                    tool_choice,
                    None,
                    false,
                    stream::iter(input_chunks),
                )
                .collect()
                .await
            } else {
                apply_tool_calling_jail(None, tool_choice, None, false, stream::iter(input_chunks))
                    .collect()
                    .await
            };

            let tool_calls: Vec<_> = results
                .iter()
                .flat_map(|result| {
                    result
                        .data
                        .as_ref()
                        .into_iter()
                        .flat_map(|data| data.choices.iter())
                        .flat_map(|choice| choice.delta.tool_calls.iter().flatten())
                })
                .collect();

            assert_eq!(tool_calls.len(), 1, "guided_streaming={guided_streaming}");
            assert_eq!(
                tool_calls[0].index, 0,
                "the named filter left a gap when guided_streaming={guided_streaming}"
            );
            assert_eq!(
                tool_calls[0]
                    .function
                    .as_ref()
                    .and_then(|function| function.name.as_deref()),
                Some("get_weather")
            );
        }
    }

    #[tokio::test]
    async fn test_tool_choice_named_no_parser_bare_json_wrong_tool_filtered() {
        // Regression: with tool_choice=Named and NO parser, the base-JSON
        // parser (step 1 in create_tool_call_choice) can now parse arbitrary
        // JSON arrays. The named filter must still apply or a mismatched
        // tool name would leak to the client.
        let bare_json = r#"[{"name":"search","parameters":{"q":"foo"}}]"#;

        let input_chunks = vec![
            test_utils::create_mock_response_chunk(bare_json.to_string(), 0),
            test_utils::create_final_response_chunk(0),
        ];

        let results: Vec<_> = apply_tool_calling_jail(
            None,
            Some(ChatCompletionToolChoiceOption::Named(
                "get_weather".to_string().into(),
            )),
            None,
            false,
            stream::iter(input_chunks),
        )
        .collect()
        .await;

        let tool_call_count: usize = results
            .iter()
            .map(|r| {
                r.data.as_ref().map_or(0, |d| {
                    d.choices
                        .iter()
                        .map(|c: &ChatChoiceStream| {
                            c.delta.tool_calls.as_ref().map_or(0, |tc| tc.len())
                        })
                        .sum::<usize>()
                })
            })
            .sum();

        assert_eq!(
            tool_call_count, 0,
            "Named + no-parser: wrong-name tool call must be filtered"
        );

        // The filtered-out tool JSON must not leak as assistant content.
        let emitted_text: String = results
            .iter()
            .flat_map(|r| r.data.as_ref().map(|d| &d.choices).into_iter())
            .flatten()
            .filter_map(|c| match c.delta.content.as_ref()? {
                ChatCompletionMessageContent::Text(t) => Some(t.as_str()),
                _ => None,
            })
            .collect();
        assert!(
            !emitted_text.contains("search"),
            "wrong-tool JSON leaked to content: {emitted_text:?}"
        );
    }
}
