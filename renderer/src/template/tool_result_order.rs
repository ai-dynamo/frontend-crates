// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Call-order normalization for templates that read tool-result IDs.
//!
//! Media-bearing runs are pre-sorted before rendering and media collection.
//! The hook also reports call order for text-only runs, conservatively letting
//! callers reject continuation when the final result may move in the template.

use std::collections::HashSet;

use serde_json::Value;

use crate::OAIChatLikeRequest;

enum Message<'a> {
    Assistant(Vec<Option<&'a str>>),
    Tool {
        id: Option<&'a str>,
        packed: bool,
        media: bool,
    },
    Other,
}

#[derive(Clone, Copy)]
enum OrderMode {
    MediaOnly,
    IncludeText,
}

/// Call-order indices for eligible runs, including text-only runs for the
/// continuation guard. Prompt pre-sort intentionally leaves text-only runs
/// untouched; those slots cannot affect media collection. Typed requests borrow
/// content variants without serializing or copying any media payload.
pub(super) fn media_order(req: &dyn OAIChatLikeRequest) -> Option<Vec<usize>> {
    use dynamo_protocols::types::ChatCompletionRequestMessage as Typed;
    if let Some(messages) = req.typed_messages() {
        if !messages
            .iter()
            .any(|message| matches!(message, Typed::Tool(_)))
        {
            return None;
        }
        return Some(typed_order(messages, OrderMode::IncludeText));
    }
    let messages = crate::messages_to_json(req).ok()?;
    let messages = messages.as_array()?;
    if !messages.iter().any(|message| message["role"] == "tool") {
        return None;
    }
    Some(json_order(messages, OrderMode::IncludeText))
}

fn typed_order(
    messages: &[dynamo_protocols::types::ChatCompletionRequestMessage],
    mode: OrderMode,
) -> Vec<usize> {
    use dynamo_protocols::types::ChatCompletionRequestMessage as Typed;

    order(
        &messages
            .iter()
            .map(|message| match message {
                Typed::Assistant(assistant) => Message::Assistant(
                    assistant
                        .tool_calls
                        .iter()
                        .flatten()
                        .map(|call| non_empty(&call.id))
                        .collect(),
                ),
                Typed::Tool(tool) => Message::Tool {
                    id: non_empty(&tool.tool_call_id),
                    packed: false,
                    media: typed_tool_has_media(&tool.content),
                },
                _ => Message::Other,
            })
            .collect::<Vec<_>>(),
        mode,
    )
}

fn typed_tool_has_media(
    content: &dynamo_protocols::types::ChatCompletionRequestToolMessageContent,
) -> bool {
    use dynamo_protocols::types::{
        ChatCompletionRequestToolMessageContent as Content,
        ChatCompletionRequestToolMessageContentPart as Part,
    };

    match content {
        Content::Text(_) => false,
        Content::Array(parts) => parts.iter().any(|part| {
            matches!(
                part,
                Part::ImageUrl(_) | Part::VideoUrl(_) | Part::AudioUrl(_)
            )
        }),
    }
}

/// Pre-sort media-bearing runs before shielding can change ID comparisons in
/// the template. Text-only runs retain their original prompt semantics.
pub(super) fn presort(messages: &mut Value) {
    let Some(messages) = messages.as_array_mut() else {
        return;
    };
    let indices = json_order(messages, OrderMode::MediaOnly);
    if indices.iter().copied().eq(0..messages.len()) {
        return;
    }
    let reordered = indices
        .into_iter()
        .map(|index| messages[index].take())
        .collect();
    *messages = reordered;
}

/// Whether a media-bearing run needs the prompt's call-order pre-sort.
pub(super) fn needs_presort(messages: &Value) -> bool {
    messages.as_array().is_some_and(|messages| {
        !json_order(messages, OrderMode::MediaOnly)
            .iter()
            .copied()
            .eq(0..messages.len())
    })
}

fn json_order(messages: &[Value], mode: OrderMode) -> Vec<usize> {
    order(
        &messages
            .iter()
            .map(|message| match message["role"].as_str() {
                Some("assistant") => Message::Assistant(
                    message["tool_calls"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .map(raw_id)
                        .collect(),
                ),
                Some("tool") => Message::Tool {
                    id: raw_id(message),
                    // The template's `is_list_of_outputs`.
                    packed: message["content"]
                        .get(0)
                        .is_some_and(|entry| entry.get("output").is_some()),
                    media: message["content"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .any(|part| {
                            matches!(
                                part["type"].as_str(),
                                Some(
                                    "image_url"
                                        | "video_url"
                                        | "audio_url"
                                        | "input_audio"
                                        | "image"
                                        | "video"
                                        | "audio"
                                )
                            )
                        }),
                },
                _ => Message::Other,
            })
            .collect::<Vec<_>>(),
        mode,
    )
}

fn non_empty(id: &str) -> Option<&str> {
    (!id.is_empty()).then_some(id)
}

/// The template's `id_of`: `tool_call_id`, else `id`, when non-empty.
fn raw_id(value: &Value) -> Option<&str> {
    ["tool_call_id", "id"]
        .into_iter()
        .find_map(|key| value[key].as_str().and_then(non_empty))
}

fn order(messages: &[Message], mode: OrderMode) -> Vec<usize> {
    let mut output = Vec::with_capacity(messages.len());
    let mut start = 0;
    while start < messages.len() {
        let is_tool = |index: &usize| matches!(messages[*index], Message::Tool { .. });
        if !is_tool(&start) {
            output.push(start);
            start += 1;
            continue;
        }
        let end = (start..messages.len())
            .find(|index| !is_tool(index))
            .unwrap_or(messages.len());
        let mut run: Vec<usize> = (start..end).collect();
        let eligible_media = matches!(mode, OrderMode::IncludeText)
            || messages[start..end]
                .iter()
                .any(|message| matches!(message, Message::Tool { media: true, .. }));
        if eligible_media && let Some(keys) = call_positions(messages, start, end) {
            run.sort_by_key(|&index| keys[index - start]);
        }
        output.extend(run);
        start = end;
    }
    output
}

/// Call position of each result in `messages[start..end]`, or `None` when the
/// template's `can_sort` check fails and the run keeps arrival order.
fn call_positions(messages: &[Message], start: usize, end: usize) -> Option<Vec<usize>> {
    // The run must directly follow the assistant message with the calls.
    let Message::Assistant(calls) = &messages[start.checked_sub(1)?] else {
        return None;
    };
    let calls: Vec<&str> = calls.iter().copied().collect::<Option<_>>()?;
    let mut unique = HashSet::new();
    if calls.is_empty() || !calls.iter().all(|id| unique.insert(id)) {
        return None;
    }
    let mut seen = HashSet::new();
    messages[start..end]
        .iter()
        .map(|message| match message {
            // ponytail: packed `{id, output}` results sort inside one message,
            // which a message order can't express; keep arrival order.
            Message::Tool { packed: true, .. } => None,
            Message::Tool { id: Some(id), .. } if seen.insert(*id) => {
                calls.iter().position(|call| call == id)
            }
            _ => None,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_protocols::types::ChatCompletionRequestMessage as Typed;
    use serde_json::json;

    fn messages(part: Value) -> Value {
        json!([
            {"role": "user", "content": "Compare results"},
            {"role": "assistant", "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "lookup", "arguments": "{}"}},
                {"id": "b", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "b", "content": "B"},
            {"role": "tool", "tool_call_id": "a", "content": [part]}
        ])
    }

    struct TypedOnly(Vec<Typed>);

    impl OAIChatLikeRequest for TypedOnly {
        fn model(&self) -> String {
            "test".to_owned()
        }

        fn messages(&self) -> minijinja::Value {
            panic!("typed metadata ordering must not convert messages")
        }

        fn typed_messages(&self) -> Option<&[Typed]> {
            Some(&self.0)
        }

        fn should_add_generation_prompt(&self) -> bool {
            true
        }
    }

    #[test]
    fn prompt_presort_recognizes_raw_media_types_only() {
        for kind in [
            "image_url",
            "video_url",
            "audio_url",
            "input_audio",
            "image",
            "video",
            "audio",
            "text",
            "custom",
        ] {
            let mut source = messages(json!({"type": kind, "text": "A"}));
            let media = !matches!(kind, "text" | "custom");
            assert_eq!(needs_presort(&source), media, "{kind}");
            let expected = if media { "a" } else { "b" };
            presort(&mut source);
            assert_eq!(source[2]["tool_call_id"], expected, "{kind}");
        }
    }

    #[test]
    fn typed_projection_borrows_content_and_matches_raw_modes() {
        for part in [
            json!({"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{}", "A".repeat(256 * 1024))}}),
            json!({"type": "video_url", "video_url": {"url": "https://example.com/video.mp4"}}),
            json!({"type": "audio_url", "audio_url": {"url": "https://example.com/audio.wav"}}),
            json!({"type": "text", "text": "A"}),
            json!({"type": "custom", "kind": "sensor", "fields": {"payload": "A"}}),
        ] {
            let source = messages(part);
            let raw = source.as_array().unwrap();
            let typed: Vec<Typed> = serde_json::from_value(source.clone()).unwrap();
            for mode in [OrderMode::MediaOnly, OrderMode::IncludeText] {
                assert_eq!(typed_order(&typed, mode), json_order(raw, mode));
            }
            // This entry point receives only borrowed typed content; its JSON
            // fallback panics, including for the large inline image payload.
            assert_eq!(media_order(&TypedOnly(typed)), Some(vec![0, 1, 3, 2]));
        }
    }

    #[test]
    fn prompt_and_hook_modes_differ_only_for_text_only_runs() {
        let mut source = messages(
            json!({"type": "image_url", "image_url": {"url": "https://example.com/image.png"}}),
        );
        let text = messages(json!({"type": "text", "text": "A"}));
        source
            .as_array_mut()
            .unwrap()
            .extend(text.as_array().unwrap().iter().cloned());
        let raw = source.as_array().unwrap();
        assert_eq!(
            json_order(raw, OrderMode::MediaOnly),
            [0, 1, 3, 2, 4, 5, 6, 7]
        );
        assert_eq!(
            json_order(raw, OrderMode::IncludeText),
            [0, 1, 3, 2, 4, 5, 7, 6]
        );
        let typed: Vec<Typed> = serde_json::from_value(source.clone()).unwrap();
        assert_eq!(
            media_order(&TypedOnly(typed)),
            Some(vec![0, 1, 3, 2, 4, 5, 7, 6])
        );
        presort(&mut source);
        assert_eq!(source[2]["tool_call_id"], "a");
        assert_eq!(source[6]["tool_call_id"], "b");
        assert!(!needs_presort(&source));
    }

    #[test]
    fn invalid_or_packed_runs_keep_arrival_order() {
        let base = messages(json!({"type": "image_url", "image_url": {"url": "image"}}));
        let mut invalid = Vec::new();
        let mut missing = base.clone();
        missing[2]["tool_call_id"] = json!("");
        invalid.push(missing);
        let mut duplicate_calls = base.clone();
        duplicate_calls[1]["tool_calls"][1]["id"] = json!("a");
        invalid.push(duplicate_calls);
        let mut duplicate_results = base.clone();
        duplicate_results[3]["tool_call_id"] = json!("b");
        invalid.push(duplicate_results);
        let mut unmatched = base.clone();
        unmatched[2]["tool_call_id"] = json!("unknown");
        invalid.push(unmatched);
        let mut no_preceding_assistant = base.clone();
        no_preceding_assistant.as_array_mut().unwrap().swap(0, 1);
        invalid.push(no_preceding_assistant);
        let mut packed = base;
        packed[2]["content"] = json!([{"id": "b", "output": "B"}]);
        invalid.push(packed);
        for mut source in invalid {
            let before = source.clone();
            for mode in [OrderMode::MediaOnly, OrderMode::IncludeText] {
                assert_eq!(json_order(source.as_array().unwrap(), mode), [0, 1, 2, 3]);
            }
            assert!(!needs_presort(&source));
            presort(&mut source);
            assert_eq!(source, before);
        }
    }
}
