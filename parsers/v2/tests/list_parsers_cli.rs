// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeSet, process::Command};

use serde_json::{Value, json};

const SNAPSHOT: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/list_parsers.json"
);
#[cfg(feature = "harmony")]
const UPDATE_SNAPSHOT: &str = "UPDATE_LIST_PARSERS_SNAPSHOT";

/// A descriptor diff changes behavior Dynamo can pick up on its next crate bump.
#[test]
fn lists_builtin_descriptors() {
    let output = Command::new(env!("CARGO_BIN_EXE_dynamo-parsers-v2"))
        .arg("--list-parsers")
        .output()
        .unwrap();
    assert!(output.status.success(), "{:?}", output.stderr);
    #[cfg(feature = "harmony")]
    if std::env::var_os(UPDATE_SNAPSHOT).as_deref() == Some(std::ffi::OsStr::new("1")) {
        std::fs::write(SNAPSHOT, &output.stdout).expect("write parser descriptor snapshot");
        return;
    }

    let expected = std::fs::read(SNAPSHOT).expect("read parser descriptor snapshot");
    #[cfg(not(feature = "harmony"))]
    {
        let mut expected: Value = serde_json::from_slice(&expected).expect("snapshot JSON");
        expected["parsers"]
            .as_array_mut()
            .expect("snapshot parsers")
            .retain(|parser| parser["family"] != "gpt_oss");
        let actual: Value = serde_json::from_slice(&output.stdout).expect("CLI JSON");
        assert_eq!(actual, expected);
    }
    #[cfg(feature = "harmony")]
    if output.stdout != expected {
        let expected: Value = serde_json::from_slice(&expected).expect("snapshot JSON");
        let actual: Value = serde_json::from_slice(&output.stdout).expect("CLI JSON");
        let expected_parsers = expected["parsers"].as_array().expect("snapshot parsers");
        let actual_parsers = actual["parsers"].as_array().expect("CLI parsers");
        let difference = expected_parsers
            .iter()
            .chain(actual_parsers)
            .find_map(|parser| {
                let family = parser["family"].as_str().expect("parser family");
                match (
                    find_family(expected_parsers, family),
                    find_family(actual_parsers, family),
                ) {
                    (Some(expected), Some(actual)) => first_changed_field(expected, actual)
                        .map(|field| format!("family {family}, field {field}")),
                    (Some(_), None) => Some(format!("family {family} removed")),
                    (None, Some(_)) => Some(format!("family {family} added")),
                    (None, None) => unreachable!("family comes from one of the two lists"),
                }
            });
        let difference = difference.unwrap_or_else(|| {
            first_changed_field(&expected, &actual)
                .unwrap_or_else(|| "JSON formatting changed".to_owned())
        });
        panic!(
            "--list-parsers snapshot changed: {difference}. If intentional, regenerate with \
             {UPDATE_SNAPSHOT}=1 cargo test --locked -p dynamo-parsers-v2 --test list_parsers_cli lists_builtin_descriptors"
        );
    }
}

#[cfg(feature = "harmony")]
fn find_family<'a>(parsers: &'a [Value], family: &str) -> Option<&'a Value> {
    parsers.iter().find(|entry| entry["family"] == family)
}

#[cfg(feature = "harmony")]
fn first_changed_field(expected: &Value, actual: &Value) -> Option<String> {
    let (Some(expected), Some(actual)) = (expected.as_object(), actual.as_object()) else {
        return None;
    };
    expected.keys().chain(actual.keys()).find_map(|key| {
        match (expected.get(key), actual.get(key)) {
            (Some(before), Some(after)) if before == after => None,
            (Some(before), Some(after)) => Some(
                first_changed_field(before, after)
                    .map_or_else(|| key.clone(), |field| format!("{key}.{field}")),
            ),
            _ => Some(key.clone()),
        }
    })
}

#[test]
fn ergo_tool_only_construction_keeps_the_model_protocol_error() {
    let error = dynamo_parsers_v2::create_unified_parser_for_family("ergo", &[])
        .err()
        .expect("Ergo requires its model protocol");
    assert_eq!(
        error.to_string(),
        "Ergo requires validated model CONTROL ids and token-native input; construct unified::ergo::ErgoParser with its model protocol"
    );
}

#[test]
fn cli_serializes_every_effective_descriptor_field() {
    let output = Command::new(env!("CARGO_BIN_EXE_dynamo-parsers-v2"))
        .arg("--list-parsers")
        .output()
        .unwrap();
    assert!(output.status.success(), "{:?}", output.stderr);
    let registry: Value = serde_json::from_slice(&output.stdout).unwrap();
    let actual = registry["parsers"].as_array().unwrap();

    let expected_fields = [
        "aliases",
        "auto_selection",
        "auto_without_tool_selectors",
        "batch_markers",
        "batch_prefill",
        "compatible_tool_selectors",
        "continuation",
        "deprecated_aliases",
        "deprecation_note",
        "discard_native_flush_calls_on_truncation",
        "errors_are_fatal",
        "family",
        "guidance",
        "legacy_backend_completion",
        "legacy_configuration_selectors",
        "marker_free_batch_response",
        "native_bare_invoke_marker",
        "native_call_owns_following_markers",
        "native_grammar",
        "native_tool_call_marker",
        "notify_model_eos",
        "preserve_message_phases",
        "preserve_special_tokens",
        "prompt_closure",
        "prompt_style",
        "reasoning_mandatory",
        "reasoning_markers",
        "required_tokens",
        "source",
        "text_input",
        "thinking",
        "token_id_input",
    ]
    .into_iter()
    .collect::<BTreeSet<_>>();
    for parser in actual {
        let actual_fields = parser
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect::<BTreeSet<_>>();
        assert_eq!(
            actual_fields, expected_fields,
            "serialized field set for {parser}"
        );
    }

    let mut expected = dynamo_parsers_v2::unified_parser_registrations()
        .into_iter()
        .map(|registration| {
            let mut descriptor = serde_json::to_value(&registration.descriptor).unwrap();
            descriptor["source"] = json!(if registration.is_vendor() {
                "vendor"
            } else {
                "builtin"
            });
            descriptor
        })
        .collect::<Vec<_>>();
    expected.extend(
        dynamo_parsers_v2::token_native_unified_descriptors()
            .into_iter()
            .map(|descriptor| {
                let mut descriptor = serde_json::to_value(descriptor).unwrap();
                descriptor["source"] = json!("builtin");
                descriptor
            }),
    );
    expected.sort_by(|a, b| a["family"].as_str().cmp(&b["family"].as_str()));
    assert_eq!(actual, &expected);
}

#[test]
fn rejects_missing_mistyped_or_extra_arguments() {
    for args in [
        &[][..],
        &["--list-parsr"][..],
        &["--list-parsers", "--extra"][..],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_dynamo-parsers-v2"))
            .args(args)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2), "{args:?}");
        assert!(output.stdout.is_empty(), "{args:?}");
        assert_eq!(
            String::from_utf8_lossy(&output.stderr).trim_end(),
            "Usage: dynamo-parsers-v2 --list-parsers",
            "{args:?}"
        );
    }
}
