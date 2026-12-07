// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde::Deserialize;
use std::sync::atomic::{AtomicUsize, Ordering};

static NEXT_REPORT_ID: AtomicUsize = AtomicUsize::new(0);

/// Keep oracle disagreements visible even when the test runner hides successful output.
pub fn report_comparison(
    suite: &str,
    family: Option<&str>,
    checked: usize,
    differences: &[String],
    blocking: bool,
) {
    let level = if blocking { "ERROR" } else { "WARNING" };
    for difference in differences {
        eprintln!("{level}: {suite}: {difference}");
    }
    if let Some(directory) = std::env::var_os("CONFORMANCE_CAPTURE_REPORT_DIR") {
        let directory = std::path::PathBuf::from(directory);
        std::fs::create_dir_all(&directory).expect("create capture verification report directory");
        let mut report = serde_json::json!({
            "schema": 1, "suite": suite, "checked": checked,
            "blocking": blocking, "differences": differences,
            "revision": std::env::var("GITHUB_SHA").ok(),
            "candidate_tree": std::env::var("CONFORMANCE_CANDIDATE_TREE").ok(),
        });
        if let Some(family) = family {
            report["family"] = serde_json::json!(family);
        }
        let suffix = family.map(|name| format!(".{name}")).unwrap_or_default();
        let output = directory.join(format!("{suite}{suffix}.json"));
        let nonce = NEXT_REPORT_ID.fetch_add(1, Ordering::Relaxed);
        let temporary = directory.join(format!(
            "{suite}{suffix}.{}.{nonce}.tmp",
            std::process::id()
        ));
        std::fs::write(&temporary, serde_json::to_vec_pretty(&report).unwrap())
            .expect("write capture verification report");
        std::fs::rename(temporary, output).expect("install capture verification report");
    }
}

#[derive(Debug)]
pub enum CaptureFailure {
    Unavailable(String),
    Error(String),
}

pub fn capture_step<T, E: std::fmt::Display>(
    result: Result<T, E>,
    stage: &str,
) -> Result<T, CaptureFailure> {
    result.map_err(|error| CaptureFailure::Error(format!("{stage}: {error:#}")))
}

/// Tokenize an input into streaming chunks: each control marker (`<...>`, incl.
/// `<|...|>` / `<|"|>`) is its own chunk, and each run of text between markers is
/// a chunk. Generic across the gemma4 / qwen3 / kimi grammars.
pub fn chunk_input(input: &str) -> Vec<String> {
    let bytes = input.as_bytes();
    let mut chunks = Vec::new();
    let mut i = 0;
    let mut text_start = 0;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            // flush any pending text run
            if text_start < i {
                chunks.push(input[text_start..i].to_string());
            }
            // consume through the matching '>'
            let mut j = i + 1;
            while j < bytes.len() && bytes[j] != b'>' {
                j += 1;
            }
            let end = (j + 1).min(bytes.len());
            chunks.push(input[i..end].to_string());
            i = end;
            text_start = i;
        } else {
            i += 1;
        }
    }
    if text_start < bytes.len() {
        chunks.push(input[text_start..].to_string());
    }
    chunks
}

pub fn input_chunks(input: &str, authored: Option<&[String]>) -> Vec<String> {
    match authored {
        Some(chunks) => {
            assert_eq!(
                chunks.concat(),
                input,
                "authored input_chunks must reproduce input"
            );
            chunks.to_vec()
        }
        None => chunk_input(input),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InputChunk {
    pub delta_text: String,
}

pub fn replay_chunks(input: &str, recorded: Option<&[InputChunk]>) -> Vec<String> {
    match recorded {
        None => input_chunks(input, None),
        Some(rows) => {
            let mut chunks: Vec<_> = rows.iter().map(|row| row.delta_text.clone()).collect();
            // A finish display row is optional; the same text can be literal input.
            if chunks.last().map(String::as_str) == Some("‹finish›")
                && chunks[..chunks.len() - 1].concat() == input
            {
                chunks.pop();
            }
            input_chunks(input, Some(&chunks))
        }
    }
}

#[cfg(all(not(conformance_split_only), conformance_legacy_delta))]
pub type NativeEvent = dynamo_parsers_v2::UnifiedDelta;
#[cfg(all(not(conformance_split_only), not(conformance_legacy_delta)))]
pub type NativeEvent = dynamo_parsers_v2::UnifiedParserEvent;

#[cfg(not(conformance_split_only))]
pub fn native_capture(
    parser: &mut Box<dyn dynamo_parsers_v2::UnifiedParser>,
    chunks: &[String],
) -> Result<Vec<Vec<NativeEvent>>, CaptureFailure> {
    #[cfg(not(conformance_legacy_delta))]
    use dynamo_parsers_v2::UnifiedParserExt;
    let mut rows = Vec::new();
    for chunk in chunks {
        rows.push(capture_step(parser.push(chunk), "native push")?);
    }
    rows.push(
        capture_step(parser.finish(), "native finish")?
            .into_iter()
            .collect(),
    );
    Ok(rows)
}

/// Validate API identity separately from the parser's assembled-event contract.
#[cfg(not(conformance_split_only))]
pub fn check_tool_call_ids(
    parser: &dyn dynamo_parsers_v2::UnifiedParser,
    rows: &[Vec<NativeEvent>],
) -> Result<(), CaptureFailure> {
    let mut ids = std::collections::BTreeMap::new();
    for (row_index, events) in rows.iter().enumerate() {
        for event in events {
            if let NativeEvent::ToolCall(call) = event
                // None delegates API ID generation to the serving layer.
                && let Some(id) = parser.tool_call_id(call.tool_index)
                && let Some(previous) = ids.insert(id.to_string(), call.tool_index)
                && previous != call.tool_index
            {
                let stage = if row_index + 1 == rows.len() {
                    "native finish"
                } else {
                    "native push"
                };
                return Err(CaptureFailure::Error(format!(
                    "{stage}: duplicate parser-supplied tool-call ID for indices {previous} and {}",
                    call.tool_index
                )));
            }
        }
    }
    Ok(())
}

/// One raw argument projection for current capture production and report replay.
#[cfg(not(conformance_split_only))]
pub fn assembled_native_capture(
    deltas: &[NativeEvent],
) -> (
    Vec<serde_yaml::Value>,
    std::collections::BTreeMap<usize, String>,
) {
    #[cfg(any(conformance_legacy_indexed_assembly, conformance_legacy_delta))]
    {
        return (
            dynamo_parsers_v2::assemble(deltas)
                .iter()
                .map(super::unified_event_to_yaml_value)
                .collect(),
            std::collections::BTreeMap::new(),
        );
    }
    #[cfg(not(any(conformance_legacy_indexed_assembly, conformance_legacy_delta)))]
    {
        let raw = dynamo_parsers_v2::tool_arguments_raw(deltas);
        let events = dynamo_parsers_v2::assemble_with_tool_indices(deltas)
            .into_iter()
            .map(|(index, event)| {
                let mut yaml = super::unified_event_to_yaml_value(&event);
                if let Some(index) = index
                    && let dynamo_parsers_v2::UnifiedEvent::ToolCall { arguments, .. } = &event
                {
                    let raw = raw.get(&index).expect("assembled call has raw arguments");
                    yaml["arguments"] =
                        serde_yaml::Value::String(captured_arguments(arguments, raw));
                }
                yaml
            })
            .collect();
        (events, raw)
    }
}

#[cfg(all(
    not(conformance_split_only),
    not(conformance_legacy_indexed_assembly),
    not(conformance_legacy_delta)
))]
fn captured_arguments(projected: &serde_json::Value, raw: &str) -> String {
    if serde_json::value::RawValue::from_string(raw.to_owned()).is_ok()
        && raw_matches_projection(projected, raw.trim())
    {
        raw.to_owned()
    } else {
        serde_json::to_string(projected).expect("assembled arguments serialize")
    }
}

#[cfg(all(
    not(conformance_split_only),
    not(conformance_legacy_indexed_assembly),
    not(conformance_legacy_delta)
))]
fn raw_matches_projection(projected: &serde_json::Value, raw: &str) -> bool {
    use serde_json::Value;
    use serde_json::value::RawValue;
    match (raw.as_bytes().first(), projected) {
        (Some(b'{'), Value::Object(actual)) => {
            let fields: std::collections::BTreeMap<String, Box<RawValue>> =
                serde_json::from_str(raw).expect("validated object arguments");
            actual.len() == fields.len()
                && fields.iter().all(|(key, value)| {
                    actual
                        .get(key)
                        .is_some_and(|actual| raw_matches_projection(actual, value.get()))
                })
        }
        (Some(b'['), Value::Array(actual)) => {
            let items: Vec<Box<RawValue>> =
                serde_json::from_str(raw).expect("validated array arguments");
            actual.len() == items.len()
                && actual
                    .iter()
                    .zip(items.iter())
                    .all(|(actual, value)| raw_matches_projection(actual, value.get()))
        }
        (Some(b'-' | b'0'..=b'9'), _) => match serde_json::from_str::<Value>(raw) {
            Ok(value) => value == *projected,
            // Raw reconstruction may restore an overflow token, but never an
            // object or sibling field discarded by the typed assembler.
            Err(_) => projected.as_str() == Some(raw),
        },
        _ => serde_json::from_str::<Value>(raw).is_ok_and(|value| value == *projected),
    }
}

#[cfg(all(
    not(conformance_split_only),
    not(conformance_legacy_indexed_assembly),
    not(conformance_legacy_delta)
))]
#[test]
fn capture_preserves_projected_field_loss_and_scalar_changes() {
    for (raw, projected) in [
        (r#"{"city":"Paris","value":1e400}"#, serde_json::json!({})),
        (
            r#"{"nested":{"city":"Paris","value":1e400}}"#,
            serde_json::json!({"nested":{}}),
        ),
        (
            r#"{"items":[1e400,"Paris"]}"#,
            serde_json::json!({"items":["1e400"]}),
        ),
        (
            r#"{"city":"Paris","value":1e400}"#,
            serde_json::json!({"city":"London","value":"1e400"}),
        ),
        (r#"{"value":1.5}"#, serde_json::json!({"value":42})),
        (
            r#"{"city":"Paris","value":1e400}"#,
            serde_json::Value::String(r#"{"city":"Paris","value":1e400}"#.into()),
        ),
        ("[1e400]", serde_json::Value::String("[1e400]".into())),
    ] {
        assert_eq!(captured_arguments(&projected, raw), projected.to_string());
    }
    for raw in [
        r#"{"city":"Paris","value":1e400}"#,
        r#"{"city":"Paris","value":1.5}"#,
    ] {
        let projected = serde_json::from_str(raw)
            .unwrap_or_else(|_| serde_json::json!({"city":"Paris","value":"1e400"}));
        assert_eq!(captured_arguments(&projected, raw), raw);
    }
}

#[cfg(all(
    not(conformance_split_only),
    not(conformance_legacy_indexed_assembly),
    not(conformance_legacy_delta)
))]
#[test]
fn native_assembly_keeps_raw_numbers_and_sparse_surviving_indices() {
    let call = |tool_index, name: Option<&str>, arguments: &str, complete| {
        NativeEvent::ToolCall(dynamo_parsers_v2::ToolCallDelta {
            tool_index,
            name: name.map(str::to_owned),
            arguments: arguments.into(),
            complete,
        })
    };
    let raw = r#"{"fraction":9007199254740992.5,"tiny":1e-400,"huge":1e400}"#;
    let (events, arguments) = assembled_native_capture(&[
        call(2, Some("drop"), "{", false),
        call(9, Some("inspect"), raw, true),
        NativeEvent::Text("between".into()),
        call(5, Some("other"), r#"{"n":9007199254740993}"#, true),
        call(7, Some("malformed"), "{bad}", true),
    ]);
    assert_eq!(arguments.get(&9).map(String::as_str), Some(raw));
    assert_eq!(events.len(), 4);
    assert_eq!(events[0]["name"].as_str(), Some("inspect"));
    assert_eq!(events[0]["arguments"].as_str(), Some(raw));
    assert_eq!(events[1]["kind"].as_str(), Some("text"));
    assert_eq!(events[1]["text"].as_str(), Some("between"));
    assert_eq!(events[2]["name"].as_str(), Some("other"));
    assert_eq!(
        events[2]["arguments"].as_str(),
        Some(r#"{"n":9007199254740993}"#)
    );
    assert_eq!(events[3]["name"].as_str(), Some("malformed"));
    assert_eq!(events[3]["arguments"].as_str(), Some("{}"));
}

#[test]
fn authored_and_recorded_schedules_preserve_utf8_and_empty_chunks() {
    let input = "<call>éCafé</call>";
    let authored = vec![input.to_string(), String::new()];
    assert_eq!(input_chunks(input, Some(&authored)), authored);
    let mut rows: Vec<_> = authored
        .iter()
        .map(|s| InputChunk {
            delta_text: s.clone(),
        })
        .collect();
    rows.push(InputChunk {
        delta_text: "‹finish›".into(),
    });
    assert_eq!(replay_chunks(input, Some(&rows)), authored);
    assert_eq!(
        replay_chunks(input, Some(&rows[..rows.len() - 1])),
        authored
    );
    assert_eq!(input_chunks(input, None), chunk_input(input));
    assert!(std::panic::catch_unwind(|| input_chunks(input, Some(&["wrong".into()]))).is_err());
    assert_eq!(replay_chunks(input, Some(&rows[..1])), vec![input]);
}

#[test]
fn recorded_schedules_accept_text_only_and_disambiguate_literal_finish() {
    for input in ["", "éCafé", "‹finish›", "éCafé‹finish›"] {
        let text_only = vec![InputChunk {
            delta_text: input.into(),
        }];
        assert_eq!(replay_chunks(input, Some(&text_only)), vec![input]);
        let mut terminal = text_only;
        terminal.push(InputChunk {
            delta_text: "‹finish›".into(),
        });
        assert_eq!(replay_chunks(input, Some(&terminal)), vec![input]);
    }
    assert!(replay_chunks("", Some(&[])).is_empty());
    let wrong = vec![InputChunk {
        delta_text: "different".into(),
    }];
    assert!(std::panic::catch_unwind(|| replay_chunks("expected", Some(&wrong))).is_err());
}
