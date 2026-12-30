// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde::{Deserialize, Serialize};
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
    MalformedToolCall(String),
}

pub const MALFORMED_TOOL_CALL: &str = "malformed_tool_call";

impl CaptureFailure {
    pub fn error_observation(&self) -> Option<serde_json::Value> {
        match self {
            Self::Unavailable(_) => None,
            Self::Error(detail) => Some(serde_json::json!(detail)),
            Self::MalformedToolCall(detail) => Some(serde_json::json!({
                "code": MALFORMED_TOOL_CALL,
                "detail": detail,
            })),
        }
    }

    pub fn into_detail(self) -> String {
        match self {
            Self::Unavailable(detail) | Self::Error(detail) | Self::MalformedToolCall(detail) => {
                detail
            }
        }
    }
}

pub fn capture_step<T, E: std::fmt::Display>(
    result: Result<T, E>,
    stage: &str,
) -> Result<T, CaptureFailure> {
    result.map_err(|error| CaptureFailure::Error(format!("{stage}: {error:#}")))
}

#[cfg(not(conformance_split_only))]
fn native_step<T>(result: anyhow::Result<T>, stage: &str) -> Result<T, CaptureFailure> {
    result.map_err(|error| {
        let detail = format!("{stage}: {error:#}");
        #[cfg(not(conformance_no_native_tool_policy))]
        if error.is::<dynamo_parsers_v2::MalformedToolCall>() {
            return CaptureFailure::MalformedToolCall(detail);
        }
        CaptureFailure::Error(detail)
    })
}

/// Split a text-native input into streaming chunks: each marker (`<...>`, incl.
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

/// Context owned by a token-native model. Ordinary IDs in these synthetic
/// fixtures are opaque: only the explicit protocol IDs carry control meaning.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ModelContext {
    pub kind: String,
    pub input_mode: String,
    pub protocol: TokenProtocol,
    pub parse_tool_calls: bool,
}

/// `None` means an absent key, never an explicitly null token/context field.
pub fn present<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    T::deserialize(deserializer).map(Some)
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct TokenProtocol {
    pub interaction_open: u32,
    pub interaction_close: u32,
    pub reasoning_open: u32,
    pub reasoning_close: u32,
    pub tool_call_open: u32,
    pub tool_call_close: u32,
    pub eos: u32,
}

impl ModelContext {
    pub fn validate(&self, family: &str, init: &super::Init) -> Result<(), CaptureFailure> {
        let fail = |reason: &str| CaptureFailure::Error(format!("model context: {reason}"));
        if family != "ergo" || self.kind != "ergo" || self.input_mode != "admitted_pieces" {
            return Err(fail(
                "requires family/kind ergo and input_mode admitted_pieces",
            ));
        }
        if !matches!(init.tool_output_mode.as_str(), "" | "Native") || init.named_tool.is_some() {
            return Err(fail(
                "admitted pieces require Native tool output without named_tool",
            ));
        }
        let p = &self.protocol;
        let ids = [
            p.interaction_open,
            p.interaction_close,
            p.reasoning_open,
            p.reasoning_close,
            p.tool_call_open,
            p.tool_call_close,
            p.eos,
        ];
        if ids
            .into_iter()
            .collect::<std::collections::BTreeSet<_>>()
            .len()
            != ids.len()
        {
            return Err(fail("protocol IDs must be distinct"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct InputChunk {
    pub delta_text: String,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    pub token_ids: Option<Vec<u32>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    pub admitted_pieces: Option<Vec<Option<String>>>,
}

impl From<String> for InputChunk {
    fn from(delta_text: String) -> Self {
        Self {
            delta_text,
            token_ids: None,
            admitted_pieces: None,
        }
    }
}

impl From<&str> for InputChunk {
    fn from(text: &str) -> Self {
        text.to_owned().into()
    }
}

/// Authored text shorthand remains valid; token cases use the same mapping as
/// capture requests so identity, live execution and replay retain every piece.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(untagged)]
pub enum AuthoredChunk {
    Text(String),
    Chunk(InputChunk),
}

pub fn request_chunks(input: &str, authored: Option<&[AuthoredChunk]>) -> Vec<InputChunk> {
    let chunks = authored.map(|rows| {
        rows.iter()
            .map(|row| match row {
                AuthoredChunk::Text(text) => text.clone().into(),
                AuthoredChunk::Chunk(chunk) => chunk.clone(),
            })
            .collect::<Vec<_>>()
    });
    replay_chunks(input, chunks.as_deref())
}

pub fn replay_chunks(input: &str, recorded: Option<&[InputChunk]>) -> Vec<InputChunk> {
    let Some(rows) = recorded else {
        return chunk_input(input).into_iter().map(Into::into).collect();
    };
    let mut chunks = rows.to_vec();
    // Only a metadata-free display sentinel is EOF. An admitted literal with
    // this spelling is still real input, including when its bytes are empty.
    if chunks
        .last()
        .is_some_and(|row| row == &InputChunk::from("‹finish›"))
        && chunks[..chunks.len() - 1]
            .iter()
            .map(|row| row.delta_text.as_str())
            .collect::<String>()
            == input
    {
        chunks.pop();
    }
    assert_eq!(
        chunks
            .iter()
            .map(|row| row.delta_text.as_str())
            .collect::<String>(),
        input,
        "authored input_chunks must reproduce input"
    );
    chunks
}

pub fn validate_chunks(init: &super::Init, chunks: &[InputChunk]) -> Result<(), CaptureFailure> {
    for chunk in chunks {
        match (&init.model_context, &chunk.token_ids, &chunk.admitted_pieces) {
            (None, None, None) => {}
            (Some(_), Some(ids), Some(pieces)) if !ids.is_empty() && ids.len() == pieces.len() => {
                if pieces.iter().filter_map(Option::as_deref).collect::<String>() != chunk.delta_text {
                    return Err(CaptureFailure::Error("token chunk delta_text differs from admitted_pieces".into()));
                }
            }
            _ => return Err(CaptureFailure::Error("chunks must match the request's text/admitted-pieces input mode with nonempty aligned arrays".into())),
        }
    }
    Ok(())
}

/// Re-group admitted pairs without inventing CONTROL IDs from printable text or
/// re-decoding bytes already filtered by a serving decoder.
pub fn token_schedules(chunks: &[InputChunk]) -> Vec<(String, Vec<InputChunk>)> {
    let pairs: Vec<_> = chunks
        .iter()
        .flat_map(|row| {
            row.token_ids
                .as_ref()
                .expect("token IDs")
                .iter()
                .copied()
                .zip(
                    row.admitted_pieces
                        .as_ref()
                        .expect("admitted pieces")
                        .iter()
                        .cloned(),
                )
        })
        .collect();
    let group = |pairs: &[(u32, Option<String>)]| InputChunk {
        delta_text: pairs
            .iter()
            .filter_map(|(_, piece)| piece.as_deref())
            .collect(),
        token_ids: Some(pairs.iter().map(|(id, _)| *id).collect()),
        admitted_pieces: Some(pairs.iter().map(|(_, piece)| piece.clone()).collect()),
    };
    let mut schedules = vec![("authored".into(), chunks.to_vec())];
    for n in [pairs.len().max(1), 1, 3, 7] {
        schedules.push((format!("{n}-pieces"), pairs.chunks(n).map(group).collect()));
    }
    for split in 1..pairs.len() {
        schedules.push((
            format!("piece-split@{split}"),
            vec![group(&pairs[..split]), group(&pairs[split..])],
        ));
    }
    schedules
}

#[cfg(all(not(conformance_split_only), conformance_legacy_delta))]
pub type NativeEvent = dynamo_parsers_v2::UnifiedDelta;
#[cfg(all(not(conformance_split_only), not(conformance_legacy_delta)))]
pub type NativeEvent = dynamo_parsers_v2::UnifiedParserEvent;

/// Use the parser selector for a published corpus family.
pub fn native_parser_selector(family: &str) -> &str {
    match family {
        "nemotron_shortcut" => "nemotron_v4",
        _ => family,
    }
}

pub fn native_family_registered(family: &str) -> bool {
    #[cfg(not(conformance_split_only))]
    {
        if dynamo_parsers_v2::REGISTERED_UNIFIED_FAMILIES.contains(&native_parser_selector(family))
        {
            return true;
        }
        #[cfg(not(conformance_no_ergo_tokens))]
        if family == "ergo" {
            return true;
        }
    }
    let _ = family;
    false
}

/// One request-bound native parser for production, replay and invariant checks.
/// The context-free registry deliberately cannot instantiate a model-bound
/// token parser; this adapter is the sole harness owner of that distinction.
#[cfg(not(conformance_split_only))]
pub enum NativeParser {
    Text(Box<dyn dynamo_parsers_v2::UnifiedParser>),
    #[cfg(not(any(
        conformance_no_ergo_tokens,
        conformance_legacy_delta,
        conformance_legacy_init
    )))]
    Ergo(dynamo_parsers_v2::unified::ergo::ErgoParser),
}

#[cfg(not(conformance_split_only))]
impl NativeParser {
    pub fn new(
        family: &str,
        tools: &[dynamo_parsers_v2::Tool],
        init: &super::Init,
    ) -> Result<Self, CaptureFailure> {
        if let Some(context) = &init.model_context {
            context.validate(family, init)?;
            #[cfg(any(
                conformance_no_ergo_tokens,
                conformance_legacy_delta,
                conformance_legacy_init
            ))]
            return Err(CaptureFailure::Unavailable(
                "this build has no model-bound admitted-pieces API".into(),
            ));
            #[cfg(not(any(
                conformance_no_ergo_tokens,
                conformance_legacy_delta,
                conformance_legacy_init
            )))]
            {
                use dynamo_parsers_v2::unified::ergo::{ErgoParser, ErgoProtocol};
                let p = &context.protocol;
                let parser = capture_step(
                    ErgoParser::from_decoded_pieces(
                        ErgoProtocol {
                            interaction_open: p.interaction_open,
                            interaction_close: p.interaction_close,
                            reasoning_open: p.reasoning_open,
                            reasoning_close: p.reasoning_close,
                            tool_call_open: p.tool_call_open,
                            tool_call_close: p.tool_call_close,
                            eos: p.eos,
                        },
                        context.parse_tool_calls,
                    ),
                    "native model context",
                )?;
                let mut parser = Self::Ergo(parser);
                parser.initialize(init)?;
                return Ok(parser);
            }
        }
        let parser = dynamo_parsers_v2::create_unified_parser_for_family(
            native_parser_selector(family),
            tools,
        )
        .map_err(|error| {
            let reason = format!("native parser construction: {error:#}");
            if native_family_registered(family) {
                CaptureFailure::Error(reason)
            } else {
                CaptureFailure::Unavailable(reason)
            }
        })?;
        let mut parser = Self::Text(parser);
        parser.initialize(init)?;
        Ok(parser)
    }

    pub fn parser(&self) -> &dyn dynamo_parsers_v2::UnifiedParser {
        match self {
            Self::Text(parser) => parser.as_ref(),
            #[cfg(not(any(
                conformance_no_ergo_tokens,
                conformance_legacy_delta,
                conformance_legacy_init
            )))]
            Self::Ergo(parser) => parser,
        }
    }

    pub fn parser_mut(&mut self) -> &mut dyn dynamo_parsers_v2::UnifiedParser {
        match self {
            Self::Text(parser) => parser.as_mut(),
            #[cfg(not(any(
                conformance_no_ergo_tokens,
                conformance_legacy_delta,
                conformance_legacy_init
            )))]
            Self::Ergo(parser) => parser,
        }
    }

    pub fn initialize(&mut self, init: &super::Init) -> Result<(), CaptureFailure> {
        #[cfg(any(conformance_legacy_init, conformance_no_native_tool_policy))]
        if init.reject_malformed_tool_calls || init.finish_at_eos {
            return Err(CaptureFailure::Unavailable(
                "this build cannot apply the requested native tool-call policy or EOS".into(),
            ));
        }
        #[cfg(not(conformance_legacy_init))]
        {
            let applied = init.try_apply_to(self.parser_mut());
            #[cfg(conformance_versioned_capture)]
            if init.reject_malformed_tool_calls
                && let Err(ref error) = applied
            {
                return Err(CaptureFailure::Unavailable(format!(
                    "this released parser cannot apply the native tool-call policy: {error:#}"
                )));
            }
            capture_step(applied, "initialize_request")
        }
        #[cfg(conformance_legacy_init)]
        {
            if !matches!(init.starting_state.as_str(), "" | "None")
                || !matches!(init.tool_output_mode.as_str(), "" | "Native")
                || init.named_tool.is_some()
                || init.structural_tag.is_some()
                || init.model_context.is_some()
            {
                return Err(CaptureFailure::Unavailable(
                    "this build cannot apply the requested initialization".into(),
                ));
            }
            Ok(())
        }
    }

    pub fn push(&mut self, chunk: &InputChunk) -> Result<Vec<NativeEvent>, CaptureFailure> {
        #[cfg(not(conformance_legacy_delta))]
        use dynamo_parsers_v2::UnifiedParserExt;
        match self {
            Self::Text(parser) => {
                if chunk.token_ids.is_some() || chunk.admitted_pieces.is_some() {
                    return Err(CaptureFailure::Error(
                        "text parser received token metadata without model context".into(),
                    ));
                }
                native_step(parser.push(&chunk.delta_text), "native push")
            }
            #[cfg(not(any(
                conformance_no_ergo_tokens,
                conformance_legacy_delta,
                conformance_legacy_init
            )))]
            Self::Ergo(parser) => {
                let (Some(ids), Some(pieces)) = (&chunk.token_ids, &chunk.admitted_pieces) else {
                    return Err(CaptureFailure::Error(
                        "admitted-pieces parser received a text-only chunk".into(),
                    ));
                };
                if ids.is_empty()
                    || ids.len() != pieces.len()
                    || pieces
                        .iter()
                        .filter_map(Option::as_deref)
                        .collect::<String>()
                        != chunk.delta_text
                {
                    return Err(CaptureFailure::Error(
                        "invalid admitted-pieces chunk".into(),
                    ));
                }
                let mut out = dynamo_parsers_v2::UnifiedParserOutput::default();
                for (&id, piece) in ids.iter().zip(pieces) {
                    capture_step(
                        parser.parse_token_piece_into(id, piece.as_deref(), &mut out),
                        "native push",
                    )?;
                }
                Ok(out.events)
            }
        }
    }

    pub fn finish(&mut self) -> Result<Vec<NativeEvent>, CaptureFailure> {
        self.finish_request(false)
    }

    pub fn finish_request(
        &mut self,
        confirmed_eos: bool,
    ) -> Result<Vec<NativeEvent>, CaptureFailure> {
        #[cfg(not(conformance_no_native_tool_policy))]
        if confirmed_eos {
            return Ok(
                native_step(self.parser_mut().finish_at_eos(), "native finish_at_eos")?
                    .into_iter()
                    .collect(),
            );
        }
        #[cfg(conformance_no_native_tool_policy)]
        assert!(
            !confirmed_eos,
            "EOS was not supported during initialization"
        );
        Ok(native_step(self.parser_mut().finish(), "native finish")?
            .into_iter()
            .collect())
    }

    pub fn capture(
        &mut self,
        chunks: &[InputChunk],
        confirmed_eos: bool,
    ) -> Result<Vec<Vec<NativeEvent>>, CaptureFailure> {
        let mut rows = chunks
            .iter()
            .map(|chunk| self.push(chunk))
            .collect::<Result<Vec<_>, _>>()?;
        rows.push(self.finish_request(confirmed_eos)?);
        Ok(rows)
    }
}

#[cfg(not(conformance_split_only))]
pub fn capture_request(
    family: &str,
    init: &super::Init,
    tools: &[dynamo_parsers_v2::Tool],
    chunks: &[InputChunk],
) -> Result<(NativeParser, Vec<Vec<NativeEvent>>), CaptureFailure> {
    validate_chunks(init, chunks)?;
    let mut parser = NativeParser::new(family, tools, init)?;
    #[cfg(not(conformance_legacy_init))]
    init.validate_capture(
        family,
        tools,
        &chunks
            .iter()
            .map(|row| row.delta_text.clone())
            .collect::<Vec<_>>(),
    )
    .map_err(|error| CaptureFailure::Unavailable(format!("structural tag: {error:#}")))?;
    let rows = parser.capture(chunks, init.finish_at_eos)?;
    check_tool_call_ids(parser.parser(), &rows)?;
    Ok((parser, rows))
}

#[cfg(not(conformance_split_only))]
pub fn native_capture(
    parser: &mut Box<dyn dynamo_parsers_v2::UnifiedParser>,
    chunks: &[String],
) -> Result<Vec<Vec<NativeEvent>>, CaptureFailure> {
    #[cfg(not(conformance_legacy_delta))]
    use dynamo_parsers_v2::UnifiedParserExt;
    let mut rows = Vec::new();
    for chunk in chunks {
        rows.push(native_step(parser.push(chunk), "native push")?);
    }
    rows.push(
        native_step(parser.finish(), "native finish")?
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
        .map(|s| InputChunk::from(s.clone()))
        .collect();
    rows.push("‹finish›".into());
    let typed: Vec<InputChunk> = authored.iter().cloned().map(Into::into).collect();
    assert_eq!(replay_chunks(input, Some(&rows)), typed);
    assert_eq!(replay_chunks(input, Some(&rows[..rows.len() - 1])), typed);
    assert_eq!(input_chunks(input, None), chunk_input(input));
    assert!(std::panic::catch_unwind(|| input_chunks(input, Some(&["wrong".into()]))).is_err());
    assert_eq!(
        replay_chunks(input, Some(&rows[..1])),
        vec![InputChunk::from(input)]
    );
}

#[test]
fn recorded_schedules_accept_text_only_and_disambiguate_literal_finish() {
    for input in ["", "éCafé", "‹finish›", "éCafé‹finish›"] {
        let text_only = vec![InputChunk::from(input)];
        assert_eq!(
            replay_chunks(input, Some(&text_only)),
            vec![InputChunk::from(input)]
        );
        let mut terminal = text_only;
        terminal.push("‹finish›".into());
        assert_eq!(
            replay_chunks(input, Some(&terminal)),
            vec![InputChunk::from(input)]
        );
    }
    assert!(replay_chunks("", Some(&[])).is_empty());
    let wrong = vec!["different".into()];
    assert!(std::panic::catch_unwind(|| replay_chunks("expected", Some(&wrong))).is_err());
}

#[cfg(test)]
fn token_test_init() -> super::Init {
    serde_json::from_value(serde_json::json!({
        "starting_state":"Response", "model_context": {
            "kind":"ergo", "input_mode":"admitted_pieces", "parse_tool_calls":true,
            "protocol": {"interaction_open":7,"interaction_close":248,"reasoning_open":8,
                "reasoning_close":9,"tool_call_open":10,"tool_call_close":11,"eos":1}
        }
    }))
    .unwrap()
}

#[test]
fn admitted_piece_request_rejects_mixed_modes_and_inexact_ids() {
    let init = token_test_init();
    let valid: InputChunk = serde_json::from_value(serde_json::json!({
        "delta_text":"x", "token_ids":[1000,9], "admitted_pieces":["x",null]
    }))
    .unwrap();
    validate_chunks(&init, std::slice::from_ref(&valid)).unwrap();
    assert!(validate_chunks(&super::Init::default(), std::slice::from_ref(&valid)).is_err());
    assert!(validate_chunks(&init, &["x".into()]).is_err());
    for row in [
        serde_json::json!({"delta_text":"", "token_ids":[], "admitted_pieces":[]}),
        serde_json::json!({"delta_text":"x", "token_ids":[1000], "admitted_pieces":[null]}),
        serde_json::json!({"delta_text":"", "token_ids":[1000], "admitted_pieces":[null,""]}),
        serde_json::json!({"delta_text":"", "token_ids":[1000]}),
    ] {
        assert!(validate_chunks(&init, &[serde_json::from_value(row).unwrap()]).is_err());
    }
    for id in [
        serde_json::json!(true),
        serde_json::json!(1.0),
        serde_json::json!(-1),
        serde_json::json!(4294967296_u64),
    ] {
        assert!(
            serde_json::from_value::<InputChunk>(serde_json::json!({
                "delta_text":"", "token_ids":[id], "admitted_pieces":[null]
            }))
            .is_err()
        );
    }
    for row in [
        serde_json::json!({"delta_text":"", "token_ids":null}),
        serde_json::json!({"delta_text":"", "admitted_pieces":null}),
        serde_json::json!({"delta_text":"", "finish_reason":"stop"}),
    ] {
        assert!(serde_json::from_value::<InputChunk>(row).is_err());
    }
    let mut invalid = init.clone();
    invalid.model_context.as_mut().unwrap().protocol.eos = 7;
    assert!(
        invalid
            .model_context
            .as_ref()
            .unwrap()
            .validate("ergo", &invalid)
            .is_err()
    );
    assert!(
        init.model_context
            .as_ref()
            .unwrap()
            .validate("qwen3", &init)
            .is_err()
    );
    assert!(
        super::Init::default()
            .applied()
            .get("model_context")
            .is_none()
    );
    assert_eq!(
        serde_json::to_value(InputChunk::from("text")).unwrap(),
        serde_json::json!({"delta_text":"text"})
    );
}

#[test]
fn admitted_piece_schedules_preserve_null_empty_and_literal_finish() {
    let rows: Vec<InputChunk> = serde_json::from_value(serde_json::json!([
        {"delta_text":"‹finish›", "token_ids":[1000,9], "admitted_pieces":["‹finish›",null]},
        {"delta_text":"", "token_ids":[1001], "admitted_pieces":[""]},
        {"delta_text":"‹finish›"}
    ]))
    .unwrap();
    let chunks = replay_chunks("‹finish›", Some(&rows));
    assert_eq!(chunks, rows[..2]);
    let original: Vec<_> = chunks
        .iter()
        .flat_map(|row| {
            row.token_ids
                .as_ref()
                .unwrap()
                .iter()
                .zip(row.admitted_pieces.as_ref().unwrap())
        })
        .map(|(id, piece)| (*id, piece.clone()))
        .collect();
    for (_, schedule) in token_schedules(&chunks) {
        validate_chunks(&token_test_init(), &schedule).unwrap();
        let pairs: Vec<_> = schedule
            .iter()
            .flat_map(|row| {
                row.token_ids
                    .as_ref()
                    .unwrap()
                    .iter()
                    .zip(row.admitted_pieces.as_ref().unwrap())
            })
            .map(|(id, piece)| (*id, piece.clone()))
            .collect();
        assert_eq!(pairs, original);
    }
}

#[test]
#[cfg(all(
    not(conformance_split_only),
    not(conformance_legacy_delta),
    not(conformance_legacy_init),
    not(conformance_no_ergo_tokens)
))]
fn admitted_piece_capture_uses_control_identity_and_preboundary_bytes() {
    let mut immediate = NativeParser::new("ergo", &[], &token_test_init()).unwrap();
    let replacement: InputChunk = serde_json::from_value(serde_json::json!({
        "delta_text":"�", "token_ids":[1000], "admitted_pieces":["�"]
    }))
    .unwrap();
    assert!(matches!(immediate.push(&replacement).unwrap().as_slice(),
        [NativeEvent::Text(text)] if text == "�"));
    assert!(immediate.finish().unwrap().is_empty());
    let mut init = token_test_init();
    init.starting_state = "Reasoning".into();
    let rows: Vec<InputChunk> = serde_json::from_value(serde_json::json!([
        {"delta_text":"held", "token_ids":[9], "admitted_pieces":["held"]},
        {"delta_text":"<ctrl1>�b", "token_ids":[1000,35791], "admitted_pieces":["<ctrl1>�","b"]},
        {"delta_text":"{\"name\":\"f\",\"arguments\":{\"n\":18446744073709551616}}", "token_ids":[10,1001,11,248],
            "admitted_pieces":[null,"{\"name\":\"f\",\"arguments\":{\"n\":18446744073709551616}}",null,null]}
    ])).unwrap();
    let expected = serde_json::json!([
        {"kind":"reasoning", "text":"held"},
        {"kind":"text", "text":"<ctrl1>�b"},
        {"kind":"tool_call", "name":"f", "arguments":"{\"n\":18446744073709551616}"}
    ]);
    for (_, chunks) in token_schedules(&rows) {
        let (_, events) = capture_request("ergo", &init, &[], &chunks).unwrap();
        let (actual, _) =
            assembled_native_capture(&events.into_iter().flatten().collect::<Vec<_>>());
        assert_eq!(serde_json::to_value(actual).unwrap(), expected);
    }
}
