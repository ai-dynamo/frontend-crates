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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CommonOrderShape {
    Sort,
    GroupBy,
    MapSortLookup,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CommonOrderLayout {
    ToolsOnly,
    NonToolsThenTools,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct CommonOrderPlan {
    pub shape: CommonOrderShape,
    pub sort_reverse: Option<bool>,
    pub case_sensitive: Option<bool>,
    pub reverse_sequence: bool,
    pub layout: CommonOrderLayout,
}

/// Resolve only the closed, load-checked ID-ordering grammar. Everything else
/// retains the arrival-order policy required when installing a common plan.
pub(super) fn common_order(
    plan: CommonOrderPlan,
    req: &dyn OAIChatLikeRequest,
    state: &minijinja::State<'_, '_>,
    id_needs_protection: impl Fn(&str) -> bool,
) -> Result<Vec<usize>, &'static str> {
    with_projection(req, true, |messages| {
        resolve_common_order(plan, messages, state, &id_needs_protection)
    })?
}

fn resolve_common_order(
    plan: CommonOrderPlan,
    messages: &[Message<'_>],
    state: &minijinja::State<'_, '_>,
    id_needs_protection: &impl Fn(&str) -> bool,
) -> Result<Vec<usize>, &'static str> {
    use minijinja::{Value as JinjaValue, filters, value::Kwargs};

    if messages.iter().any(|message| message.content.unsupported) {
        return Err("unsupported_content");
    }
    if !messages.iter().any(|message| message.content.image) {
        return Err("no_images");
    }
    let mut tools = Vec::new();
    let mut non_tools = Vec::new();
    for (index, message) in messages.iter().enumerate() {
        if let MessageKind::Tool { string_id, .. } = message.kind {
            let id = string_id.ok_or("invalid_tool_id")?;
            if id.contains('\0') || id_needs_protection(id) {
                return Err("unsafe_tool_id");
            }
            tools.push((index, id));
        } else {
            if message.content.image && plan.layout == CommonOrderLayout::ToolsOnly {
                return Err("omitted_non_tool_image");
            }
            non_tools.push(index);
        }
    }

    if plan.shape == CommonOrderShape::MapSortLookup
        && tools
            .iter()
            .map(|&(_, id)| id)
            .collect::<HashSet<_>>()
            .len()
            != tools.len()
    {
        return Err("duplicate_tool_ids");
    }

    let mut kwargs = vec![("attribute", JinjaValue::from("tool_call_id"))];
    if let Some(case_sensitive) = plan.case_sensitive {
        kwargs.push(("case_sensitive", JinjaValue::from(case_sensitive)));
    }
    if let Some(reverse) = plan.sort_reverse {
        kwargs.push(("reverse", JinjaValue::from(reverse)));
    }
    let native_order = (|| -> Result<Vec<usize>, minijinja::Error> {
        let items = JinjaValue::from_iter(tools.iter().map(|&(index, id)| {
            minijinja::context! { tool_call_id => id, i => index }
        }));
        // Flattened groups and unique mapped-ID lookup preserve this same
        // stable key order. Keep comparison semantics owned by MiniJinja.
        let sorted = filters::sort(state, items, Kwargs::from_iter(kwargs))?;
        let sorted = if plan.reverse_sequence {
            filters::reverse(&sorted)?
        } else {
            sorted
        };
        sorted
            .try_iter()?
            .map(|item| {
                item.get_attr("i")?
                    .as_usize()
                    .ok_or_else(|| minijinja::Error::from(minijinja::ErrorKind::InvalidOperation))
            })
            .collect()
    })()
    .map_err(|_| "native_filter_error")?;

    non_tools.extend(native_order);
    let mut seen = vec![false; messages.len()];
    if non_tools.len() != seen.len()
        || non_tools.iter().any(|&index| {
            seen.get_mut(index)
                .is_none_or(|seen| std::mem::replace(seen, true))
        })
    {
        return Err("invalid_permutation");
    }
    Ok(non_tools)
}

struct Message<'a> {
    kind: MessageKind<'a>,
    content: ContentFacts,
}

enum MessageKind<'a> {
    Assistant(Vec<Option<&'a str>>),
    Tool {
        id: Option<&'a str>,
        string_id: Option<&'a str>,
        packed: bool,
    },
    Other,
}

#[derive(Default)]
struct ContentFacts {
    image: bool,
    media: bool,
    unsupported: bool,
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
    with_projection(req, false, projected_media_order)
        .ok()
        .flatten()
}

fn projected_media_order(messages: &[Message<'_>]) -> Option<Vec<usize>> {
    messages
        .iter()
        .any(|message| matches!(message.kind, MessageKind::Tool { .. }))
        .then(|| order(messages, OrderMode::IncludeText))
}

fn with_projection<R>(
    req: &dyn OAIChatLikeRequest,
    inspect_common: bool,
    resolve: impl FnOnce(&[Message<'_>]) -> R,
) -> Result<R, &'static str> {
    if let Some(messages) = req.typed_messages() {
        if !messages.iter().any(|message| {
            matches!(
                message,
                dynamo_protocols::types::ChatCompletionRequestMessage::Tool(_)
            )
        }) {
            return Ok(resolve(&[]));
        }
        // Preserve the legacy typed-first hook policy even when replay metadata
        // exists. A common plan is ineligible for those overrides.
        if inspect_common && req.template_messages_json_override().is_some() {
            return Err("message_override");
        }
        return Ok(resolve(&typed_projection(messages, inspect_common)));
    }
    let override_messages = req.template_messages_json_override();
    if inspect_common && override_messages.is_some() {
        return Err("message_override");
    }
    let messages = match override_messages {
        Some(messages) => messages,
        None => crate::python::template_json(req.messages()).map_err(|_| "invalid_messages")?,
    };
    let messages = messages.as_array().ok_or("invalid_messages")?;
    if !messages.iter().any(|message| message["role"] == "tool") {
        return Ok(resolve(&[]));
    }
    Ok(resolve(&json_projection(messages, inspect_common)))
}

fn typed_projection(
    messages: &[dynamo_protocols::types::ChatCompletionRequestMessage],
    inspect_common: bool,
) -> Vec<Message<'_>> {
    use dynamo_protocols::types::{
        ChatCompletionRequestMessage as Typed, ChatCompletionRequestToolMessageContent as Tool,
        ChatCompletionRequestToolMessageContentPart as ToolPart,
        ChatCompletionRequestUserMessageContent as User,
        ChatCompletionRequestUserMessageContentPart as UserPart,
    };

    messages
        .iter()
        .map(|message| {
            let mut content = ContentFacts::default();
            let kind = match message {
                Typed::Assistant(assistant) => {
                    content.unsupported = inspect_common && assistant.audio.is_some();
                    MessageKind::Assistant(
                        assistant
                            .tool_calls
                            .iter()
                            .flatten()
                            .map(|call| non_empty(&call.id))
                            .collect(),
                    )
                }
                Typed::Tool(tool) => {
                    if let Tool::Array(parts) = &tool.content {
                        for part in parts {
                            match part {
                                ToolPart::Text(_) => {}
                                ToolPart::ImageUrl(_) => content.image = true,
                                ToolPart::VideoUrl(_) | ToolPart::AudioUrl(_) => {
                                    content.media = true;
                                    content.unsupported = true;
                                }
                                ToolPart::Custom(_) => content.unsupported = true,
                            }
                            content.media |= content.image;
                            if !inspect_common && content.media {
                                break;
                            }
                        }
                    }
                    MessageKind::Tool {
                        id: non_empty(&tool.tool_call_id),
                        string_id: Some(&tool.tool_call_id),
                        packed: false,
                    }
                }
                Typed::User(user) if inspect_common => {
                    if let User::Array(parts) = &user.content {
                        for part in parts {
                            match part {
                                UserPart::Text(_) => {}
                                UserPart::ImageUrl(_) => content.image = true,
                                _ => content.unsupported = true,
                            }
                        }
                    }
                    MessageKind::Other
                }
                _ => MessageKind::Other,
            };
            Message { kind, content }
        })
        .collect()
}

fn json_projection(messages: &[Value], inspect_common: bool) -> Vec<Message<'_>> {
    messages
        .iter()
        .map(|message| {
            let mut content = ContentFacts::default();
            let is_tool = message["role"] == "tool";
            if inspect_common || is_tool {
                content.unsupported = !message["audio"].is_null();
                if let Some(parts) = message["content"].as_array() {
                    for part in parts {
                        // URL conversion handles URL-shaped objects only. The
                        // projection also sees normalized image/video/audio and
                        // input_audio. Custom/unknown content is never legacy
                        // presort media, and is ineligible for a common plan.
                        let kind = part["type"].as_str().unwrap_or_default();
                        let kind = super::oai::DEFAULT_MEDIA_TYPE_CONVERSIONS
                            .iter()
                            .find_map(|&(from, to)| (from == kind).then_some(to))
                            .unwrap_or(kind);
                        match kind {
                            "text" => {}
                            "image" => content.image = true,
                            "video" | "audio" | "input_audio" => {
                                content.media = true;
                                content.unsupported = true;
                            }
                            _ => content.unsupported = true,
                        }
                        content.media |= content.image;
                        if !inspect_common && content.media {
                            break;
                        }
                    }
                } else if !message["content"].is_null() && !message["content"].is_string() {
                    content.unsupported = true;
                }
            }
            let kind = match message["role"].as_str() {
                Some("assistant") => MessageKind::Assistant(
                    message["tool_calls"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .map(raw_id)
                        .collect(),
                ),
                Some("tool") => MessageKind::Tool {
                    id: raw_id(message),
                    string_id: message["tool_call_id"].as_str(),
                    packed: message["content"]
                        .get(0)
                        .is_some_and(|entry| entry.get("output").is_some()),
                },
                _ => MessageKind::Other,
            };
            Message { kind, content }
        })
        .collect()
}

/// Pre-sort media-bearing runs before shielding can change ID comparisons in
/// the template. Text-only runs retain their original prompt semantics.
pub(super) fn presort(messages: &mut Value) -> bool {
    let Some(messages) = messages.as_array_mut() else {
        return false;
    };
    let indices = json_order(messages, OrderMode::MediaOnly);
    if indices.iter().copied().eq(0..messages.len()) {
        return false;
    }
    let reordered = indices
        .into_iter()
        .map(|index| messages[index].take())
        .collect();
    *messages = reordered;
    true
}

fn json_order(messages: &[Value], mode: OrderMode) -> Vec<usize> {
    order(&json_projection(messages, false), mode)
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
        let is_tool = |index: &usize| matches!(messages[*index].kind, MessageKind::Tool { .. });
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
                .any(|message| message.content.media);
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
    let MessageKind::Assistant(calls) = &messages[start.checked_sub(1)?].kind else {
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
        .map(|message| match &message.kind {
            // ponytail: packed `{id, output}` results sort inside one message,
            // which a message order can't express; keep arrival order.
            MessageKind::Tool { packed: true, .. } => None,
            MessageKind::Tool { id: Some(id), .. } if seen.insert(*id) => {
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
            let expected = if media { "a" } else { "b" };
            assert_eq!(presort(&mut source), media, "{kind}");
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
                assert_eq!(
                    order(&typed_projection(&typed, false), mode),
                    json_order(raw, mode)
                );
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
        assert!(presort(&mut source));
        assert_eq!(source[2]["tool_call_id"], "a");
        assert_eq!(source[6]["tool_call_id"], "b");
        assert!(!presort(&mut source));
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
            assert!(!presort(&mut source));
            assert_eq!(source, before);
        }
    }
}
