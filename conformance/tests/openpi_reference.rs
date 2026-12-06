// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Differential test of `dynamo_protocols::experimental::openpi` against vLLM-Omni.
//!
//! `fixtures-openpi/inputs.jsonl` holds authored request frames and
//! `fixtures-openpi/vllm_omni.jsonl` what vLLM-Omni's own connection and serving code did
//! with each one: ignore it, answer `Invalid request payload` or `Internal inference
//! error`, reset, or hand an inference request to the engine with a resolved session id,
//! seed and sampling parameters. Every frame is replayed through the Rust decoder and must
//! reproduce that observation, except for the cases listed with a reason in
//! `fixtures-openpi/known-differences.yaml`. That list is checked in both directions: an
//! unlisted difference fails, and a listed case that no longer differs fails.
//!
//! Outcomes decided below the serving layer (the deployed policy rejecting `n = 2` or a
//! missing prompt) are not part of the comparison. Where the capture recorded a live
//! server's reply it is carried as `live` and only read for the `interpreter_limit` class.
//!
//! `fixtures-openpi/server-frames.jsonl` holds frames a live vLLM-Omni server sent; they
//! must decode, and re-encode to the same bytes.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufWriter, Write};

use dynamo_protocols::experimental::openpi::{
    Actions, DTypeKind, Endpoint, Error, ErrorReply, PolicyServerConfig, Rejection,
    RequestEnvelope, ResetReply, Scalar, ServerMessage, Value,
};
use serde::Deserialize;
use serde_json::{Value as Json, json};

const INPUTS: &str = include_str!("../fixtures-openpi/inputs.jsonl");
const OBSERVED: &str = include_str!("../fixtures-openpi/vllm_omni.jsonl");
const KNOWN: &str = include_str!("../fixtures-openpi/known-differences.yaml");
const SERVER_FRAMES: &str = include_str!("../fixtures-openpi/server-frames.jsonl");

/// The session a primed connection is already using; see the capture script.
const PRIMED_SESSION: &str = "prev";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    id: String,
    #[serde(default)]
    frame: Option<String>,
    #[serde(default)]
    frame_spec: Option<Json>,
    #[serde(default)]
    note: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct KnownDifference {
    class: String,
    /// What the Rust decoder reports, pinned so a different mismatch still fails.
    rust: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct KnownDifferences {
    /// Class name to justification.
    classes: BTreeMap<String, String>,
    cases: BTreeMap<String, KnownDifference>,
}

fn unhex(text: &str) -> Vec<u8> {
    assert!(text.len().is_multiple_of(2), "odd hex length");
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).expect("hex digit"))
        .collect()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn frame(input: &Input) -> Vec<u8> {
    if let Some(frame) = &input.frame {
        return unhex(frame);
    }
    let spec = input.frame_spec.as_ref().expect("frame or frame_spec");
    let len = || spec["len"].as_u64().expect("len") as usize;
    match spec["kind"].as_str().expect("kind") {
        "zeros" => vec![0; len()],
        "padded_map" => {
            // {"x": <bin32 of zeros>} padded to exactly `len` bytes.
            let body = len() - 8;
            let mut out = vec![0x81, 0xa1, b'x', 0xc6];
            out.extend_from_slice(&(body as u32).to_be_bytes());
            out.resize(len(), 0);
            out
        }
        "repeat" => {
            let part = |name: &str| unhex(spec[name].as_str().expect("hex"));
            let mut out = part("prefix");
            out.extend(part("unit").repeat(spec["count"].as_u64().expect("count") as usize));
            out.extend(part("suffix"));
            out
        }
        other => panic!("unknown frame_spec kind {other}"),
    }
}

fn fnv1a64(data: &[u8]) -> String {
    let hash = data.iter().fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
        (hash ^ *byte as u64).wrapping_mul(0x0000_0100_0000_01b3)
    });
    format!("{hash:016x}")
}

/// The name of the Python type vLLM-Omni holds for a value.
fn python_type(value: &Value<'_>) -> &'static str {
    let scalar = |scalar: &Scalar<'_>| match (scalar.dtype.kind, scalar.dtype.item_size) {
        (DTypeKind::Bool, _) => "bool",
        (DTypeKind::Int, 1) => "int8",
        (DTypeKind::Int, 2) => "int16",
        (DTypeKind::Int, 4) => "int32",
        (DTypeKind::Int, _) => "int64",
        (DTypeKind::UInt, 1) => "uint8",
        (DTypeKind::UInt, 2) => "uint16",
        (DTypeKind::UInt, 4) => "uint32",
        (DTypeKind::UInt, _) => "uint64",
        (DTypeKind::Float, 2) => "float16",
        (DTypeKind::Float, 4) => "float32",
        (DTypeKind::Float, 8) => "float64",
        (DTypeKind::Float, _) => "longdouble",
        (DTypeKind::Bytes, _) => "bytes_",
        (DTypeKind::Str, _) => "str_",
        (DTypeKind::Datetime, _) => "datetime64",
        (DTypeKind::Timedelta, _) => "timedelta64",
    };
    match value {
        Value::Array(_) => "list",
        Value::Map(_) => "dict",
        Value::Ext { code: -1, .. } => "datetime",
        Value::Ext { .. } => "Ext",
        Value::NdArray(_) | Value::ArrayLike(_) => "ndarray",
        Value::Scalar(value) => scalar(value),
        _ => unreachable!("plain values are described by value"),
    }
}

/// `num_inference_steps` in the capture script's `describe_steps` form.
fn describe_steps(value: &Value<'_>) -> Json {
    match value {
        Value::Nil => json!({"type": "nil"}),
        Value::Bool(value) => json!({"type": "bool", "value": value}),
        Value::Int(value) => json!({"type": "int", "value": value.to_string()}),
        Value::UInt(value) => json!({"type": "int", "value": value.to_string()}),
        Value::Float(value) => json!({"type": "float", "bits": hex(&value.to_be_bytes())}),
        Value::Str(value) => json!({"type": "str", "value": value}),
        Value::Bin(value) => json!({"type": "bin", "hex": hex(value)}),
        other => json!({"type": "other", "python": python_type(other)}),
    }
}

fn verdict(error: &Error) -> &'static str {
    match error.rejection() {
        Rejection::Ignored => "ignored",
        Rejection::InvalidPayload => "invalid_payload",
        Rejection::InternalError => "internal_error",
    }
}

/// What the Rust decoder makes of a frame, in the shape of a capture record.
fn observe(result: &Result<RequestEnvelope<'_>, Error>) -> Json {
    let envelope = match result {
        Err(error) => return json!({"verdict": verdict(error)}),
        Ok(envelope) if envelope.endpoint == Endpoint::Reset => return json!({"verdict": "reset"}),
        Ok(envelope) => envelope,
    };
    let sampling = envelope.sampling_params.as_ref();
    let mut seen = json!({
        "verdict": "infer",
        "seed": envelope.seed.as_ref().map(ToString::to_string),
        "n": sampling.and_then(|params| params.n).unwrap_or(1),
        "num_inference_steps": sampling
            .and_then(|params| params.num_inference_steps)
            .map(|encoded| describe_steps(&Value::decode(encoded).expect("steps value"))),
    });
    match (
        envelope.resolve_session_id(None),
        envelope.resolve_session_id(Some(PRIMED_SESSION)),
    ) {
        (Some(fresh), Some(primed)) => {
            seen["session_id"] = json!(fresh);
            seen["session_id_after_prev"] = json!(primed);
        }
        _ => seen["session_id_unrepresentable"] = json!(true),
    }
    seen
}

/// The comparable part of a capture record.
fn expected(record: &Json) -> Json {
    let mut out = record.clone();
    let fields = out.as_object_mut().expect("record object");
    for informational in ["id", "frame_fnv1a64", "live"] {
        fields.remove(informational);
    }
    // `str()` of an object with no repr of its own embeds a memory address, so the
    // reference's session id is not a stable value. Unrepresentable is the agreement.
    // Nor is a session id holding lone surrogates or code units above U+10FFFF text that
    // Rust, or JSON, can carry.
    let address = fields.remove("session_id_is_address").is_some();
    if fields.remove("session_id_is_not_unicode_text").is_some() || address {
        fields.insert("session_id_unrepresentable".to_owned(), json!(true));
    }
    out
}

fn records(text: &'static str) -> impl Iterator<Item = Json> {
    text.lines()
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_str(line).expect("JSON line"))
}

/// Rust stack frames for the deepest value the decoder follows are larger in a debug
/// build than a test thread's default stack is guaranteed to hold.
fn with_large_stack(test: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(256 * 1024 * 1024)
        .spawn(test)
        .expect("spawn")
        .join()
        .expect("replay panicked");
}

#[test]
fn request_frames_decode_as_vllm_omni_does() {
    with_large_stack(|| {
        let inputs: Vec<Input> = INPUTS
            .lines()
            .filter(|line| !line.is_empty())
            .map(|line| serde_json::from_str(line).expect("input line"))
            .collect();
        let mut observed = records(OBSERVED);
        let header = observed.next().expect("capture header");
        let observed: Vec<Json> = observed.collect();
        let known: KnownDifferences = serde_yaml::from_str(KNOWN).expect("known differences");

        assert_eq!(header["producer"]["name"], "vllm-omni");
        assert!(
            header["producer"]["version"].is_string(),
            "capture records no vllm-omni version"
        );
        assert_eq!(header["cases"].as_u64(), Some(inputs.len() as u64));
        assert_eq!(
            inputs.len(),
            observed.len(),
            "capture and inputs differ in length; recapture"
        );

        let mut report = std::env::var_os("OPENPI_REPORT_JSONL").map(|path| {
            let mut writer = BufWriter::new(std::fs::File::create(path).expect("create report"));
            writeln!(writer, "{header}").expect("write report header");
            writer
        });
        let mut failures = Vec::new();
        let mut listed_inputs = BTreeSet::new();
        let mut verdicts: BTreeMap<String, usize> = BTreeMap::new();
        for (input, record) in inputs.iter().zip(&observed) {
            let id = input.id.as_str();
            assert_eq!(record["id"], id, "capture is not in input order; recapture");
            let frame = frame(input);
            assert_eq!(
                record["frame_fnv1a64"],
                fnv1a64(&frame).as_str(),
                "{id}: capture was recorded for a different frame; recapture"
            );
            *verdicts
                .entry(record["verdict"].as_str().unwrap_or("?").to_owned())
                .or_default() += 1;

            let first_failure = failures.len();
            let decoded = RequestEnvelope::decode(&frame);
            let seen = observe(&decoded);
            let want = expected(record);

            // `peek` reproduces the full verdict unless the frame fails only on a NumPy
            // marker or nesting budget in a value that `peek` steps over.
            let peeked = RequestEnvelope::peek(&frame);
            // Compared as text: a NaN `num_inference_steps` is not equal to itself.
            if format!("{peeked:?}") != format!("{decoded:?}") {
                let stepped_over = matches!(
                    decoded,
                    Err(Error::InvalidNdArray(_)
                        | Error::UnsupportedDtype(_)
                        | Error::RecursionBudgetExceeded)
                );
                if !stepped_over {
                    failures.push(format!(
                        "{id}: peek {peeked:?} differs from decode {decoded:?}"
                    ));
                }
            }

            if known.cases.contains_key(id) {
                listed_inputs.insert(id);
            }
            if seen != want {
                let summary = match seen["session_id_unrepresentable"].as_bool() {
                    Some(true) => "infer, session_id unrepresentable".to_owned(),
                    _ => seen["verdict"].as_str().unwrap_or("?").to_owned(),
                };
                match known.cases.get(id) {
                    Some(entry) if entry.rust == summary => {
                        // Everything but the pinned difference must still agree.
                        let rest_agrees = match entry.class.as_str() {
                            "session_id_text" => {
                                let strip = |mut value: Json| {
                                    let fields = value.as_object_mut().expect("object");
                                    for key in [
                                        "session_id",
                                        "session_id_after_prev",
                                        "session_id_unrepresentable",
                                    ] {
                                        fields.remove(key);
                                    }
                                    value
                                };
                                strip(seen.clone()) == strip(want.clone())
                            }
                            // The reference's own limit moves with its call stack; the Rust
                            // limit is the one a live server showed.
                            "interpreter_limit" => record["live"] == seen["verdict"],
                            _ => true,
                        };
                        if !rest_agrees {
                            failures.push(format!(
                                "{id}: differs beyond its listed class {}: rust {seen}, vllm-omni {want}",
                                entry.class
                            ));
                        }
                    }
                    Some(entry) => failures.push(format!(
                        "{id}: listed as `{}` but rust now reports `{summary}`: rust {seen}, vllm-omni {want}",
                        entry.rust
                    )),
                    None => failures.push(format!("{id}: rust {seen}, vllm-omni {want}")),
                }
            } else if known.cases.contains_key(id) {
                failures.push(format!(
                    "{id}: listed in known-differences.yaml but agrees with vllm-omni; remove it"
                ));
            }
            if let Some(writer) = report.as_mut() {
                let entry = known.cases.get(id);
                let (status, reason) = if first_failure != failures.len() {
                    ("unexpected", Some(failures[first_failure..].join("\n")))
                } else if let Some(entry) = entry {
                    ("known", known.classes.get(&entry.class).cloned())
                } else {
                    ("match", None)
                };
                let row = json!({
                    "id": id,
                    "status": status,
                    "reason": reason,
                    "class": entry.map(|entry| &entry.class),
                    "note": input.note,
                    "frame": input.frame,
                    "frame_spec": input.frame_spec,
                    "vllm_omni": want,
                    "rust": seen,
                    "live": record.get("live"),
                });
                writeln!(writer, "{row}").expect("write report case");
            }
        }
        for (id, entry) in &known.cases {
            assert!(
                known.classes.contains_key(&entry.class),
                "{id}: unknown class {}",
                entry.class
            );
            if !listed_inputs.contains(id.as_str()) {
                failures.push(format!(
                    "{id}: listed in known-differences.yaml but missing from inputs.jsonl"
                ));
            }
        }
        if let Some(mut writer) = report {
            writer.flush().expect("flush OpenPI report");
        }
        println!(
            "openpi: {} cases against vllm-omni {} ({verdicts:?}), {} known differences",
            inputs.len(),
            header["producer"]["version"].as_str().unwrap_or("?"),
            known.cases.len()
        );
        assert!(
            failures.is_empty(),
            "{} of {} cases disagree:\n{}",
            failures.len(),
            inputs.len(),
            failures
                .iter()
                .take(400)
                .cloned()
                .collect::<Vec<_>>()
                .join("\n")
        );
    });
}

#[test]
fn report_jsonl_has_one_status_per_request() {
    let path =
        std::env::temp_dir().join(format!("openpi-test-report-{}.jsonl", std::process::id()));
    let result = std::process::Command::new(std::env::current_exe().expect("test executable"))
        .args(["--exact", "request_frames_decode_as_vllm_omni_does"])
        .env("OPENPI_REPORT_JSONL", &path)
        .output()
        .expect("run replay with report");
    let report = std::fs::read_to_string(&path);
    if report.is_ok() {
        std::fs::remove_file(path).expect("remove report");
    }
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stdout)
    );
    let report = report.expect("read report JSONL");
    let mut rows = report
        .lines()
        .map(|line| serde_json::from_str::<Json>(line).expect("report record"));
    let header = rows.next().expect("report header");
    let ids: BTreeSet<_> = rows
        .map(|row| {
            assert!(matches!(
                row["status"].as_str(),
                Some("match" | "known" | "unexpected")
            ));
            row["id"].as_str().expect("case id").to_owned()
        })
        .collect();
    assert_eq!(header["cases"].as_u64(), Some(ids.len() as u64));
    assert_eq!(report.lines().count(), ids.len() + 1);
}

#[test]
fn server_frames_decode_and_reencode() {
    let mut frames = records(SERVER_FRAMES);
    let header = frames.next().expect("server frame header");
    assert_eq!(header["producer"]["name"], "vllm-omni");
    let mut kinds = Vec::new();
    for record in frames {
        let kind = record["kind"].as_str().expect("kind").to_owned();
        let frame = unhex(record["frame"].as_str().expect("frame"));
        match kind.as_str() {
            "handshake" => {
                let config = PolicyServerConfig::decode(&frame).expect("handshake");
                assert!(config.image_resolution().is_some(), "no image_resolution");
            }
            "actions" => {
                let message = ServerMessage::decode(&frame).expect("actions");
                let ServerMessage::Actions(Actions::Array(actions)) = &message else {
                    panic!("actions frame is {message:?}");
                };
                let values = actions.to_f32_vec().expect("float32 actions");
                assert_eq!(values.len(), actions.shape.iter().product::<usize>());
                assert!(values.iter().all(|value| value.is_finite()));
                assert_eq!(message.encode().expect("encode"), frame, "actions bytes");
            }
            "reset" | "error_invalid_payload" | "error_internal" => {
                let message = ServerMessage::decode(&frame).expect("reply");
                let want = match kind.as_str() {
                    "reset" => ServerMessage::Reset(ResetReply::SUCCESSFUL),
                    "error_invalid_payload" => {
                        ServerMessage::Error(ErrorReply::INVALID_REQUEST_PAYLOAD)
                    }
                    _ => ServerMessage::Error(ErrorReply::INTERNAL_INFERENCE_ERROR),
                };
                assert_eq!(message, want, "{kind}");
                assert_eq!(message.encode().expect("encode"), frame, "{kind} bytes");
            }
            other => panic!("unknown server frame kind {other}"),
        }
        kinds.push(kind);
    }
    kinds.sort();
    assert_eq!(
        kinds,
        [
            "actions",
            "error_internal",
            "error_invalid_payload",
            "handshake",
            "reset"
        ]
    );
}
