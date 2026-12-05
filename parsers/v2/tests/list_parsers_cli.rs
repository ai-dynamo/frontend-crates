// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::process::Command;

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
