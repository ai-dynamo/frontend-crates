// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeSet, process::Command};

use serde_json::{Value, json};

#[test]
fn lists_builtin_descriptors() {
    let output = Command::new(env!("CARGO_BIN_EXE_dynamo-parsers-v2"))
        .arg("--list-parsers")
        .output()
        .unwrap();
    assert!(output.status.success(), "{:?}", output.stderr);
    let registry: Value = serde_json::from_slice(&output.stdout).unwrap();
    let parsers = registry["parsers"].as_array().unwrap();
    let find = |family| {
        parsers
            .iter()
            .find(|entry| entry["family"] == family)
            .unwrap()
    };

    let mistral = find("mistral_4");
    assert_eq!(
        mistral["legacy_configuration_selectors"],
        json!(["mistral"])
    );
    assert_eq!(mistral["required_tokens"][0]["token"], "[ARGS]");

    let gpt_oss = find("gpt_oss");
    assert_eq!(gpt_oss["aliases"], json!(["harmony"]));
    assert_eq!(gpt_oss["token_id_input"], true);
    let ergo = find("ergo");
    assert_eq!(ergo["text_input"], false);
    assert_eq!(ergo["token_id_input"], true);
    assert_eq!(ergo["preserve_special_tokens"], true);
    assert_eq!(
        find("gemma4")["force_response_start_when_reasoning_disabled"],
        true
    );
    assert!(parsers.iter().all(|entry| entry["source"] == "builtin"));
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
        "force_response_start_when_reasoning_disabled",
        "guidance",
        "implicit_stream_reasoning",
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
        "reasoning_control",
        "reasoning_mandatory",
        "reasoning_markers",
        "required_tokens",
        "source",
        "text_input",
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
