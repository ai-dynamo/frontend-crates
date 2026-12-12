// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Capability parity in a process that cannot observe vendor-registry mutation.
//!
//! `vendor_registry.rs` intentionally mutates process-global parser factories.
//! Keeping read-only built-in assertions in that same test binary let them
//! observe a temporary qwen3 override when Rust ran the tests in parallel.

use dynamo_parsers_v2::tool_calling::create_tool_parser_for_family;
use dynamo_parsers_v2::unified::create_unified_parser_for_family;

fn tool_only_value() -> bool {
    create_tool_parser_for_family("qwen3_coder", &[])
        .expect("qwen3_coder tool parser")
        .preserve_special_tokens()
}

#[test]
fn canonical_family_matches_the_tool_only_adapter() {
    let unified = create_unified_parser_for_family("qwen3", &[]).expect("qwen3 unified");
    assert_eq!(
        unified.preserve_special_tokens(),
        tool_only_value(),
        "unified and tool-only must not report different decoding requirements"
    );
}

#[test]
fn alias_matches_the_tool_only_adapter() {
    let unified =
        create_unified_parser_for_family("qwen3_coder", &[]).expect("qwen3_coder unified");
    assert_eq!(
        unified.preserve_special_tokens(),
        tool_only_value(),
        "the alias must agree with the canonical family and the tool-only adapter"
    );
}

#[test]
fn harmony_feature_controls_registry_availability() {
    use dynamo_parsers_v2::{
        REGISTERED_FAMILIES, builtin_unified_families, canonical_unified_family,
        create_tool_parser_for_family, create_unified_parser_for_family, resolve_unified_parser,
        structural_tag_builder_for_family,
    };

    let enabled = cfg!(feature = "harmony");
    for family in ["gpt_oss", "harmony"] {
        assert_eq!(builtin_unified_families().contains(&family), enabled);
        assert_eq!(
            canonical_unified_family(family),
            enabled.then_some("gpt_oss")
        );
        assert_eq!(resolve_unified_parser(family).is_some(), enabled);
        assert_eq!(structural_tag_builder_for_family(family).is_some(), enabled);
        match create_unified_parser_for_family(family, &[]) {
            Ok(_) => assert!(enabled),
            Err(error) => {
                assert!(!enabled);
                assert!(error.to_string().contains("requires the 'harmony' feature"));
            }
        }
    }
    for family in ["harmony", "harmony_text"] {
        assert_eq!(REGISTERED_FAMILIES.contains(&family), enabled);
        assert_eq!(structural_tag_builder_for_family(family).is_some(), enabled);
        match create_tool_parser_for_family(family, &[]) {
            Ok(_) => assert!(enabled),
            Err(error) => {
                assert!(!enabled);
                assert!(error.to_string().contains("requires the 'harmony' feature"));
            }
        }
    }
    for family in ["kimi_k3", "qwen3_coder", "deepseek_v41"] {
        assert!(create_unified_parser_for_family(family, &[]).is_ok());
        assert!(structural_tag_builder_for_family(family).is_some());
    }
}
