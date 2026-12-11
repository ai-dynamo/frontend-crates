// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use anyhow::Result;

use crate::{RenderedPrompt, RenderedSegment};

/// Emulate continuation for a formatter that does not leave the final turn open.
#[derive(Default)]
pub struct Continuation<'a> {
    boundary: Option<(&'a str, FinalMessageTags)>,
}

impl<'a> Continuation<'a> {
    /// Also locate a protocol header before the final message body. Use a fresh
    /// nonce for each request. The returned offset is in the finalized prompt.
    pub fn track_header(header: &'a str, nonce: &str) -> Self {
        Self {
            boundary: Some((header, FinalMessageTags::new(nonce))),
        }
    }

    /// Mark the last text part before rendering.
    pub fn prepare(&self, messages: &mut serde_json::Value) -> Result<()> {
        append_continue_final_message_tag(messages, self.boundary.as_ref().map(|(_, tags)| tags))
    }

    /// End the rendered prompt at the marked body, preserving trust segments.
    /// Returns the optional byte offset immediately after the protocol header.
    pub fn finish(&self, prompt: RenderedPrompt) -> Result<(RenderedPrompt, Option<usize>)> {
        let prompt = apply_continue_final_message(prompt)?;
        match &self.boundary {
            Some((header, tags)) => {
                let (prompt, end) = resolve_final_message_boundary(prompt, tags, header)?;
                Ok((prompt, Some(end)))
            }
            None => Ok((prompt, None)),
        }
    }
}

const CONTINUE_FINAL_MESSAGE_NOT_FOUND: &str =
    "Unable to continue the final message because it was not found in the rendered chat template.";

/// HuggingFace `render_jinja_template` marker. Appended to last-message content
/// before render so truncation uniquely identifies the final turn even when the
/// template rewrites or repeats earlier text.
const CONTINUE_FINAL_MESSAGE_TAG: &str = "CONTINUE_FINAL_MESSAGE_TAG ";

struct FinalMessageTags {
    pub start: String,
    pub end: String,
}

impl FinalMessageTags {
    fn new(nonce: &str) -> Self {
        Self {
            start: format!("DYNAMO_FINAL_MESSAGE_{nonce}_BEGIN"),
            end: format!("DYNAMO_FINAL_MESSAGE_{nonce}_END"),
        }
    }
}

/// Append [`CONTINUE_FINAL_MESSAGE_TAG`] to the last message's text content.
/// Array content uses the last non-empty `text` part, matching Transformers.
fn append_continue_final_message_tag(
    messages: &mut serde_json::Value,
    tags: Option<&FinalMessageTags>,
) -> Result<()> {
    let Some(last) = messages.as_array_mut().and_then(|arr| arr.last_mut()) else {
        anyhow::bail!(CONTINUE_FINAL_MESSAGE_NOT_FOUND);
    };
    match last.get_mut("content") {
        Some(serde_json::Value::String(text)) if !text.is_empty() => {
            if let Some(tags) = tags {
                text.insert_str(text.len() - text.trim_start().len(), &tags.start);
                text.push_str(&tags.end);
            }
            text.push_str(CONTINUE_FINAL_MESSAGE_TAG);
            Ok(())
        }
        Some(serde_json::Value::Array(parts)) => {
            if let Some(tags) = tags {
                for part in parts.iter_mut() {
                    if let Some(serde_json::Value::String(text)) = part.get_mut("text")
                        && !text.is_empty()
                    {
                        text.insert_str(text.len() - text.trim_start().len(), &tags.start);
                        break;
                    }
                }
            }
            for part in parts.iter_mut().rev() {
                if let Some(serde_json::Value::String(text)) = part.get_mut("text") {
                    if text.is_empty() {
                        continue;
                    }
                    if let Some(tags) = tags {
                        text.push_str(&tags.end);
                    }
                    text.push_str(CONTINUE_FINAL_MESSAGE_TAG);
                    return Ok(());
                }
            }
            anyhow::bail!(CONTINUE_FINAL_MESSAGE_NOT_FOUND);
        }
        _ => anyhow::bail!(CONTINUE_FINAL_MESSAGE_NOT_FOUND),
    }
}

/// HuggingFace `apply_chat_template(continue_final_message=True)`: after render,
/// drop the marker and any tokens after it so the prompt ends at the last
/// message text.
///
/// The renderer must have seen [`CONTINUE_FINAL_MESSAGE_TAG`] in the last
/// message. Searching for the raw last-message string cannot prove the match
/// belongs to the final turn (a template may rewrite or repeat earlier copies).
///
/// When the renderer returned segment boundaries (Kimi K3 XTML), keep them so
/// tokenization still uses `encode_segments` instead of flattening to plain text.
/// Missing marker, empty content, or a template that dropped the marker is an
/// invalid request rather than silently returning the closed prompt.
fn apply_continue_final_message(prompt: RenderedPrompt) -> Result<RenderedPrompt> {
    let rendered = prompt.as_str();
    let tag = CONTINUE_FINAL_MESSAGE_TAG;
    let tag_name = tag.trim_end();
    let Some(tag_loc) = rendered.rfind(tag_name) else {
        anyhow::bail!(CONTINUE_FINAL_MESSAGE_NOT_FOUND);
    };
    // Transformers: if the full tag (including trailing space) survived, cut
    // at the tag. If the template trimmed that space, also rstrip the prefix.
    let end = if rendered[tag_loc..].starts_with(tag) {
        tag_loc
    } else {
        rendered[..tag_loc].trim_end().len()
    };
    Ok(truncate_rendered_prompt(prompt, end))
}

/// Recover the rendered content boundary without interpreting marker-looking body data.
/// Preserve tokenization trust segments when removing the temporary render marker.
fn resolve_final_message_boundary(
    prompt: RenderedPrompt,
    tags: &FinalMessageTags,
    header_marker: &str,
) -> Result<(RenderedPrompt, usize)> {
    let rendered = prompt.as_str();
    let mut bodies = Vec::new();
    let mut removals = Vec::new();
    for (start, _) in rendered.match_indices(&tags.start) {
        let body_start = start + tags.start.len();
        let end = body_start
            + rendered[body_start..]
                .find(&tags.end)
                .ok_or_else(|| anyhow::anyhow!(CONTINUE_FINAL_MESSAGE_NOT_FOUND))?;
        anyhow::ensure!(
            !rendered[body_start..end].contains(&tags.start),
            "Final-message markers were reordered by the chat template"
        );
        bodies.push(start..end + tags.end.len());
        removals.push(start..body_start);
        let mut end_marker_end = end + tags.end.len();
        if rendered[end_marker_end..].starts_with(CONTINUE_FINAL_MESSAGE_TAG) {
            end_marker_end += CONTINUE_FINAL_MESSAGE_TAG.len();
        } else if rendered[end_marker_end..].starts_with(CONTINUE_FINAL_MESSAGE_TAG.trim_end()) {
            end_marker_end += CONTINUE_FINAL_MESSAGE_TAG.trim_end().len();
        }
        removals.push(end..end_marker_end);
    }
    let last_body = bodies
        .last()
        .ok_or_else(|| anyhow::anyhow!(CONTINUE_FINAL_MESSAGE_NOT_FOUND))?;
    // A template may repeat content before or within the final turn. Only controls
    // outside all marked content copies can identify its actual rendered header.
    let header_end = rendered[..last_body.start]
        .rmatch_indices(header_marker)
        .find(|(at, _)| !bodies.iter().any(|body| body.contains(at)))
        .map(|(at, _)| at + header_marker.len())
        .unwrap_or(0);
    let header_end = header_end
        - removals
            .iter()
            .filter(|range| range.end <= header_end)
            .map(|range| range.len())
            .sum::<usize>();
    removals.sort_by_key(|range| range.start);
    let remove_from = |text: &str, offset: usize| {
        let mut text = text.to_string();
        for range in removals.iter().rev() {
            let from = range.start.saturating_sub(offset).min(text.len());
            let to = range.end.saturating_sub(offset).min(text.len());
            if from < to {
                text.replace_range(from..to, "");
            }
        }
        text
    };
    let rendered = if let Some(segments) = prompt.segments() {
        let mut offset = 0;
        let segments = segments
            .iter()
            .filter_map(|segment| {
                let text = remove_from(&segment.text, offset);
                offset += segment.text.len();
                (!text.is_empty()).then_some(RenderedSegment {
                    text,
                    allow_special: segment.allow_special,
                })
            })
            .collect();
        RenderedPrompt::segmented(segments)
    } else {
        RenderedPrompt::text(remove_from(prompt.as_str(), 0))
    };
    Ok((rendered, header_end))
}

/// Truncate `prompt` to the first `end` bytes of `as_str()`, preserving
/// `RenderedSegment` trust boundaries when they are present.
fn truncate_rendered_prompt(prompt: RenderedPrompt, end: usize) -> RenderedPrompt {
    let Some(segments) = prompt.segments() else {
        return RenderedPrompt::text(prompt.as_str()[..end].to_string());
    };
    let mut out = Vec::new();
    let mut offset = 0usize;
    for seg in segments {
        let next = offset + seg.text.len();
        if next <= end {
            if !seg.text.is_empty() {
                out.push(seg.clone());
            }
            offset = next;
            if offset == end {
                break;
            }
            continue;
        }
        if offset < end {
            let keep = end - offset;
            if keep > 0 && keep <= seg.text.len() && seg.text.is_char_boundary(keep) {
                out.push(RenderedSegment {
                    text: seg.text[..keep].to_string(),
                    allow_special: seg.allow_special,
                });
            }
        }
        break;
    }
    if out.is_empty() {
        RenderedPrompt::text(String::new())
    } else {
        RenderedPrompt::segmented(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn final_message_start_removal_preserves_segments_and_repeated_content() {
        let tags = super::FinalMessageTags {
            start: "BEGIN".into(),
            end: "FINISH".into(),
        };
        let prompt = RenderedPrompt::segmented(vec![
            RenderedSegment {
                text: "éHEADERBE".into(),
                allow_special: true,
            },
            RenderedSegment {
                text: "GINfirstFINISHCONTINUE_FINAL_MESSAGE_TAG BEGINsecondFINISH".into(),
                allow_special: false,
            },
        ]);
        let (prompt, header_end) =
            super::resolve_final_message_boundary(prompt, &tags, "HEADER").unwrap();
        assert_eq!(header_end, "éHEADER".len());
        assert_eq!(prompt.as_str(), "éHEADERfirstsecond");
        let segments = prompt.segments().unwrap();
        assert!(segments[0].allow_special);
        assert!(!segments[1].allow_special);
        assert!(super::resolve_final_message_boundary(prompt, &tags, "HEADER").is_err());
        for malformed in ["HEADERBEGINunfinished", "HEADERBEGINBEGINnestedFINISH"] {
            assert!(
                super::resolve_final_message_boundary(
                    RenderedPrompt::text(malformed.into()),
                    &tags,
                    "HEADER"
                )
                .is_err()
            );
        }
    }

    fn continue_rendered(prompt: crate::RenderedPrompt) -> crate::RenderedPrompt {
        super::apply_continue_final_message(prompt).unwrap()
    }

    #[test]
    fn continue_final_message_truncates_after_last_assistant_text() {
        let rendered = continue_rendered(RenderedPrompt::text(format!(
            "user text<|im_end|>LLM-Native Interaction{}<|im_end|><|im_start|>assistant",
            super::CONTINUE_FINAL_MESSAGE_TAG
        )));
        assert_eq!(
            rendered.as_str(),
            "user text<|im_end|>LLM-Native Interaction"
        );
    }

    #[test]
    fn continue_final_message_rstrips_when_template_trims_tag_space() {
        // Transformers: if the template drops the marker's trailing space, also
        // rstrip the prefix (the template likely trimmed message trailing space).
        let rendered = continue_rendered(RenderedPrompt::text(format!(
            "hello world{}extra",
            super::CONTINUE_FINAL_MESSAGE_TAG.trim_end()
        )));
        assert_eq!(rendered.as_str(), "hello world");
    }

    #[test]
    fn continue_final_message_marker_survives_repeated_last_text() {
        let rendered = continue_rendered(RenderedPrompt::text(format!(
            "LLM-Native Interaction in the user turn. LLM-Native Interaction{}<|im_end|>",
            super::CONTINUE_FINAL_MESSAGE_TAG
        )));
        assert_eq!(
            rendered.as_str(),
            "LLM-Native Interaction in the user turn. LLM-Native Interaction"
        );
    }

    #[test]
    fn continue_final_message_appends_tag_to_last_array_text_part() {
        let mut messages = serde_json::json!([{
            "role": "assistant",
            "content": [
                {"type": "text", "text": "ignored"},
                {"type": "text", "text": "Design"}
            ]
        }]);
        super::append_continue_final_message_tag(&mut messages, None).unwrap();
        assert_eq!(
            messages[0]["content"][1]["text"].as_str().unwrap(),
            format!("Design{}", super::CONTINUE_FINAL_MESSAGE_TAG)
        );
        assert_eq!(messages[0]["content"][0]["text"], "ignored");
    }

    #[test]
    fn continue_final_message_appends_tag_to_developer_array_text_part() {
        let mut messages = serde_json::json!([{
            "role": "developer",
            "content": [
                {"type": "text", "text": "ignored"},
                {"type": "text", "text": "Design"}
            ]
        }]);
        super::append_continue_final_message_tag(&mut messages, None).unwrap();
        assert_eq!(
            messages[0]["content"][1]["text"].as_str().unwrap(),
            format!("Design{}", super::CONTINUE_FINAL_MESSAGE_TAG)
        );
    }

    #[test]
    fn continue_final_message_continues_final_user_message() {
        let rendered = continue_rendered(RenderedPrompt::text(format!(
            "hello world{}extra",
            super::CONTINUE_FINAL_MESSAGE_TAG
        )));
        assert_eq!(rendered.as_str(), "hello world");
    }

    /// Raw turns `same / previous / same`; rendered last turn is `SAME`.
    /// Searching for `same` would cut at the first copy.
    #[test]
    fn continue_final_message_marker_survives_rewritten_final_turn() {
        let rendered = continue_rendered(RenderedPrompt::text(format!(
            "same|PREVIOUS|SAME{}|closed",
            super::CONTINUE_FINAL_MESSAGE_TAG
        )));
        assert_eq!(rendered.as_str(), "same|PREVIOUS|SAME");
    }

    /// Whitespace-only last content must not match earlier structural spaces.
    #[test]
    fn continue_final_message_whitespace_only_does_not_match_structural_spaces() {
        let mut messages = serde_json::json!([
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "   "}
        ]);
        super::append_continue_final_message_tag(&mut messages, None).unwrap();
        assert_eq!(
            messages[1]["content"].as_str().unwrap(),
            format!("   {}", super::CONTINUE_FINAL_MESSAGE_TAG)
        );

        let rendered = continue_rendered(RenderedPrompt::text(format!(
            "hello   world   {}extra",
            super::CONTINUE_FINAL_MESSAGE_TAG
        )));
        assert_eq!(rendered.as_str(), "hello   world   ");
    }

    #[test]
    fn continue_final_message_errors_when_marker_is_missing() {
        let err =
            super::apply_continue_final_message(RenderedPrompt::text("unchanged".to_string()))
                .unwrap_err();
        assert!(
            err.to_string()
                .contains("not found in the rendered chat template"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn continue_final_message_errors_when_final_content_is_empty() {
        let mut messages = serde_json::json!([{"role": "assistant", "content": ""}]);
        let err = super::append_continue_final_message_tag(&mut messages, None).unwrap_err();
        assert!(
            err.to_string()
                .contains("not found in the rendered chat template"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn continue_final_message_preserves_segment_boundaries() {
        let rendered = continue_rendered(RenderedPrompt::segmented(vec![
            RenderedSegment {
                text: "<|im_start|>assistant\n".to_string(),
                allow_special: true,
            },
            RenderedSegment {
                text: format!(
                    "LLM-Native Interaction{}",
                    super::CONTINUE_FINAL_MESSAGE_TAG
                ),
                allow_special: false,
            },
            RenderedSegment {
                text: "<|im_end|>".to_string(),
                allow_special: true,
            },
            RenderedSegment {
                text: "<|im_start|>assistant\n".to_string(),
                allow_special: true,
            },
        ]));
        assert_eq!(
            rendered.as_str(),
            "<|im_start|>assistant\nLLM-Native Interaction"
        );
        let segments = rendered
            .segments()
            .expect("Kimi-style prompts must keep segment boundaries");
        assert_eq!(segments.len(), 2);
        assert!(segments[0].allow_special);
        assert_eq!(segments[0].text, "<|im_start|>assistant\n");
        assert!(!segments[1].allow_special);
        assert_eq!(segments[1].text, "LLM-Native Interaction");
    }

    #[test]
    fn continue_final_message_truncates_inside_an_ordinary_segment() {
        let rendered = continue_rendered(RenderedPrompt::segmented(vec![
            RenderedSegment {
                text: "<ctrl>".to_string(),
                allow_special: true,
            },
            RenderedSegment {
                text: format!("hello world{}extra", super::CONTINUE_FINAL_MESSAGE_TAG),
                allow_special: false,
            },
        ]));
        assert_eq!(rendered.as_str(), "<ctrl>hello world");
        let segments = rendered
            .segments()
            .expect("truncated prompt stays segmented");
        assert_eq!(segments.len(), 2);
        assert!(segments[0].allow_special);
        assert_eq!(segments[1].text, "hello world");
        assert!(!segments[1].allow_special);
    }
}
