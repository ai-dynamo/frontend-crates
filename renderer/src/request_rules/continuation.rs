// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use anyhow::Result;

use crate::{RenderedPrompt, RenderedSegment};

/// Emulate continuation for a formatter that does not leave the final turn open.
pub struct Continuation<'a> {
    marker: String,
    boundary: Option<(&'a str, FinalMessageTags)>,
}

impl<'a> Continuation<'a> {
    /// Use a fresh, server-generated nonce for each request so an older
    /// message cannot be mistaken for the marked final turn.
    pub fn new(nonce: &str) -> Self {
        // Uppercase keeps the marker recognizable in templates that uppercase
        // the last message, just as with the fixed Transformers marker.
        Self {
            marker: format!("CONTINUE_FINAL_MESSAGE_{}_TAG ", nonce.to_ascii_uppercase()),
            boundary: None,
        }
    }

    /// Also locate a protocol header before the final message body. The caller
    /// supplies a fresh server-generated nonce. The offset is in the final prompt.
    pub fn track_header(header: &'a str, nonce: &str) -> Self {
        let mut continuation = Self::new(nonce);
        continuation.boundary = Some((header, FinalMessageTags::new(&nonce.to_ascii_uppercase())));
        continuation
    }

    /// Mark the last text part before rendering.
    pub fn prepare(&self, messages: &mut serde_json::Value) -> Result<()> {
        // A refusal must be in `content` before the marker is added to it.
        crate::normalize_refusals(messages);
        append_continue_final_message_tag(
            messages,
            &self.marker,
            self.boundary.as_ref().map(|(_, tags)| tags),
        )
    }

    /// End the rendered prompt at the marked body, preserving trust segments.
    /// Returns the optional byte offset immediately after the protocol header.
    pub fn finish(&self, prompt: RenderedPrompt) -> Result<(RenderedPrompt, Option<usize>)> {
        let rendered = prompt.as_str();
        let at = rendered
            .rfind(self.marker.trim_end())
            .ok_or_else(|| anyhow::anyhow!(CONTINUE_FINAL_MESSAGE_NOT_FOUND))?;
        let trimmed_marker = !rendered[at..].starts_with(&self.marker);
        if let Some((header, tags)) = &self.boundary {
            let prompt = truncate_rendered_prompt(prompt, at);
            let (prompt, header_end) =
                resolve_final_message_boundary(prompt, tags, header, &self.marker)?;
            // A tracking end marker can sit between the body's whitespace and
            // the continuation marker. Trim only after removing tracking tags.
            if trimmed_marker {
                let end = prompt.as_str().trim_end().len();
                return Ok((
                    truncate_rendered_prompt(prompt, end),
                    Some(header_end.min(end)),
                ));
            }
            Ok((prompt, Some(header_end)))
        } else {
            let end = if trimmed_marker {
                rendered[..at].trim_end().len()
            } else {
                at
            };
            Ok((truncate_rendered_prompt(prompt, end), None))
        }
    }
}

const CONTINUE_FINAL_MESSAGE_NOT_FOUND: &str =
    "Unable to continue the final message because it was not found in the rendered chat template.";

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

/// Append the request-local continuation marker to the final text.
/// Array content uses the last non-empty `text` part, matching Transformers.
fn append_continue_final_message_tag(
    messages: &mut serde_json::Value,
    marker: &str,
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
            text.push_str(marker);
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
                    text.push_str(marker);
                    return Ok(());
                }
            }
            anyhow::bail!(CONTINUE_FINAL_MESSAGE_NOT_FOUND);
        }
        _ => anyhow::bail!(CONTINUE_FINAL_MESSAGE_NOT_FOUND),
    }
}

/// Recover the rendered content boundary without interpreting marker-looking body data.
/// Preserve tokenization trust segments when removing the temporary render marker.
fn resolve_final_message_boundary(
    prompt: RenderedPrompt,
    tags: &FinalMessageTags,
    header_marker: &str,
    marker: &str,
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
        if rendered[end_marker_end..].starts_with(marker) {
            end_marker_end += marker.len();
        } else if rendered[end_marker_end..].starts_with(marker.trim_end()) {
            end_marker_end += marker.trim_end().len();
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

    const TEST_MARKER: &str = "CONTINUE_FINAL_MESSAGE_TEST_TAG ";
    const OLD_MARKER: &str = "CONTINUE_FINAL_MESSAGE_TAG ";

    #[test]
    fn continuation_ignores_the_old_marker_in_earlier_text() {
        let continuation = Continuation::new("test");
        let output = RenderedPrompt::text(format!(
            "Earlier {OLD_MARKER}then the final truncated text."
        ));
        assert!(continuation.finish(output).is_err());
    }

    #[test]
    fn header_tracking_preserves_trimmed_body_and_trust_segments() {
        let continuation = Continuation::track_header("HEADER", "test");
        let mut messages = serde_json::json!([{"role":"assistant","content":"hello   "}]);
        continuation.prepare(&mut messages).unwrap();
        let body = messages[0]["content"].as_str().unwrap().trim();
        let output = RenderedPrompt::segmented(vec![
            RenderedSegment::new("HEADER", true),
            RenderedSegment::new(body, false),
        ]);
        let (prompt, end) = continuation.finish(output).unwrap();
        assert_eq!(prompt.as_str(), "HEADERhello");
        assert_eq!(end, Some("HEADER".len()));
        assert_eq!(
            prompt.segments().unwrap(),
            [
                RenderedSegment::new("HEADER", true),
                RenderedSegment::new("hello", false)
            ]
        );
    }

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
                text: format!("GINfirstFINISH{TEST_MARKER}BEGINsecondFINISH"),
                allow_special: false,
            },
        ]);
        let (prompt, header_end) =
            super::resolve_final_message_boundary(prompt, &tags, "HEADER", TEST_MARKER).unwrap();
        assert_eq!(header_end, "éHEADER".len());
        assert_eq!(prompt.as_str(), "éHEADERfirstsecond");
        let segments = prompt.segments().unwrap();
        assert!(segments[0].allow_special);
        assert!(!segments[1].allow_special);
        assert!(
            super::resolve_final_message_boundary(prompt, &tags, "HEADER", TEST_MARKER).is_err()
        );
        for malformed in ["HEADERBEGINunfinished", "HEADERBEGINBEGINnestedFINISH"] {
            assert!(
                super::resolve_final_message_boundary(
                    RenderedPrompt::text(malformed.into()),
                    &tags,
                    "HEADER",
                    TEST_MARKER
                )
                .is_err()
            );
        }
    }

    fn continue_rendered(prompt: crate::RenderedPrompt) -> crate::RenderedPrompt {
        Continuation::new("test").finish(prompt).unwrap().0
    }

    #[test]
    fn continue_final_message_truncates_after_last_assistant_text() {
        let rendered = continue_rendered(RenderedPrompt::text(format!(
            "user text<|im_end|>LLM-Native Interaction{}<|im_end|><|im_start|>assistant",
            TEST_MARKER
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
            "hello world   {}extra",
            TEST_MARKER.trim_end()
        )));
        assert_eq!(rendered.as_str(), "hello world");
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
        Continuation::new("test").prepare(&mut messages).unwrap();
        assert_eq!(
            messages[0]["content"][1]["text"].as_str().unwrap(),
            format!("Design{}", TEST_MARKER)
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
        Continuation::new("test").prepare(&mut messages).unwrap();
        assert_eq!(
            messages[0]["content"][1]["text"].as_str().unwrap(),
            format!("Design{}", TEST_MARKER)
        );
    }

    #[test]
    fn continue_final_message_treats_refusal_like_content() {
        for (refused, content) in [
            (
                serde_json::json!({"role": "assistant", "content": null, "refusal": "I can't"}),
                serde_json::json!("I can't"),
            ),
            (
                serde_json::json!({"role": "assistant", "content": [
                    {"type": "text", "text": "Sorry. "},
                    {"type": "refusal", "refusal": "I can't", "lang": "en"},
                ]}),
                // Extension fields stay on the part.
                serde_json::json!([
                    {"type": "text", "text": "Sorry. "},
                    {"type": "text", "text": "I can't", "lang": "en"},
                ]),
            ),
        ] {
            let continuation = Continuation::track_header("HEADER", "test");
            let mut refused = serde_json::json!([refused]);
            let mut expected = serde_json::json!([{"role": "assistant", "content": content}]);
            continuation.prepare(&mut refused).unwrap();
            continuation.prepare(&mut expected).unwrap();
            assert_eq!(refused, expected);
        }
    }

    #[test]
    fn continue_final_message_continues_final_user_message() {
        let continuation = Continuation::new("test");
        let mut messages = serde_json::json!([{"role": "user", "content": "hello world"}]);
        continuation.prepare(&mut messages).unwrap();

        let output = minijinja::Environment::new()
            .render_str(
                "{{ messages[0].content }}<|im_end|>",
                minijinja::context!(messages => messages),
            )
            .unwrap();
        let (prompt, _) = continuation.finish(RenderedPrompt::text(output)).unwrap();
        assert_eq!(prompt.as_str(), "hello world");
    }

    #[test]
    fn continue_final_message_whitespace_only_does_not_match_structural_spaces() {
        let mut messages = serde_json::json!([
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "   "}
        ]);
        Continuation::new("test").prepare(&mut messages).unwrap();
        assert_eq!(
            messages[1]["content"].as_str().unwrap(),
            format!("   {}", TEST_MARKER)
        );

        let rendered = continue_rendered(RenderedPrompt::text(format!(
            "hello   world   {}extra",
            TEST_MARKER
        )));
        assert_eq!(rendered.as_str(), "hello   world   ");
    }

    #[test]
    fn continue_final_message_errors_when_marker_is_missing() {
        let err = Continuation::new("test")
            .finish(RenderedPrompt::text("unchanged".to_string()))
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
        let err = Continuation::new("test")
            .prepare(&mut messages)
            .unwrap_err();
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
                text: format!("LLM-Native Interaction{}", TEST_MARKER),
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
                text: format!("hello world{}extra", TEST_MARKER),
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
