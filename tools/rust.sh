#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
mode=${1:-all}
if [[ "$mode" == --help ]]; then
  echo 'usage: tools/rust.sh [all|multimodal|full]'
  exit 0
fi
[[ $# -le 1 && "$mode" =~ ^(all|multimodal|full)$ ]] || exit 2
cd "$(dirname "$0")/.."

runtime=$(mktemp -d "${RUNNER_TEMP:-${TMPDIR:-/tmp}}/rust-ci.XXXXXX")
export CONFORMANCE_CAPTURE_REPORT_DIR="$runtime/capture-verification"
mkdir "$CONFORMANCE_CAPTURE_REPORT_DIR"
tests_started=false

run() {
  local label="$1" started=$SECONDS result=0
  shift
  printf '::group::%s\n' "$label"
  "$@" || result=$?
  printf '::endgroup::\n'
  if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
    printf '| %s | %ss | %s |\n' "$label" "$((SECONDS - started))" "$result" >> "$GITHUB_STEP_SUMMARY"
  fi
  return "$result"
}

finish() {
  local result=$?
  trap - EXIT
  if [[ "$tests_started" == true ]]; then
    local args=(--directory "$CONFORMANCE_CAPTURE_REPORT_DIR")
    if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then args+=(--summary "$GITHUB_STEP_SUMMARY"); fi
    python3 conformance/utils/src/report_capture_verification.py "${args[@]}" || {
      if [[ "$result" == 0 ]]; then result=1; fi
    }
  fi
  exit "$result"
}
trap finish EXIT

if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
  printf '\nRust CI\n\n| Task | Duration | Exit code |\n|---|---:|---:|\n' >> "$GITHUB_STEP_SUMMARY"
fi

native_tls_graph() {
  local graph
  graph=$(cargo tree --locked -p dynamo-multimodal --features fetch-native-tls -e normal --target all --prefix none --format '{p}') || return
  ! grep -E '^(ring|rustls) ' <<< "$graph"
}

parser_minimal_graph() {
  local graph
  graph=$(cargo tree --locked -p dynamo-parsers-v2 --no-default-features -e normal --target all --prefix none --format '{p}') || return
  ! grep -E '^(openai-harmony|tokio|rayon(-core)?|reqwest|image) ' <<< "$graph"
}

tokenizer_minimal_graph() {
  local graph
  graph=$(cargo tree --locked -p dynamo-tokenizers --no-default-features -e normal --target all --prefix none --format '{p}') || return
  ! grep -E '^rayon(-core)? ' <<< "$graph"
}

multimodal_checks() {
  # Video tests use libvpx for CPU decoding on runners without an NVIDIA GPU.
  if [[ "${GITHUB_ACTIONS:-}" == true ]]; then
    run 'Refresh package index' sudo apt-get update
    run 'Install video dependencies' sudo apt-get install -y --no-install-recommends libvpx9
  fi
  run 'Multimodal features' cargo test -p dynamo-multimodal --all-targets --all-features --locked
  # With both fetch features on, reqwest uses native TLS, so each TLS backend also runs alone.
  run 'Multimodal fetch on rustls' cargo nextest run -p dynamo-multimodal --lib --features fetch --locked fetch::
  run 'Multimodal fetch on native TLS' cargo nextest run -p dynamo-multimodal --lib --features fetch-native-tls --locked fetch::
  run 'Native TLS fetch has no rustls or ring' native_tls_graph
  # The ignored video_decode tests need an NVIDIA GPU.
  run 'Multimodal ignored tests' cargo nextest run -p dynamo-multimodal --all-targets --all-features --locked --run-ignored only --no-tests=warn -E 'not test(/^video_decode::/)'
}

# Cargo-only fallback for multimodal. Manifest and policy changes select all.
if [[ "$mode" == multimodal ]]; then
  run 'Unused dependencies' cargo machete multimodal
  run 'Formatting' cargo fmt -p dynamo-multimodal -- --check
  # Build first for workspace features and to avoid racing cold builds for
  # Cargo's target lock. Nextest releases the lock before running tests.
  tests=(cargo nextest run --workspace --all-targets --locked -E 'package(dynamo-multimodal)')
  run 'Multimodal test build' "${tests[@]}" --no-run
  # Both configurations replay the parity fixtures. Overlap them without
  # mixing their GitHub log groups, and collect both exit codes.
  run 'Multimodal tests' "${tests[@]}" >"$runtime/multimodal-tests.log" 2>&1 &
  tests_pid=$!
  (
    run 'Doctests' cargo test --workspace --doc --locked
    multimodal_checks
  ) &
  features_pid=$!
  result=0
  wait "$features_pid" || result=$?
  wait "$tests_pid" || result=$?
  cat "$runtime/multimodal-tests.log"
  (( result == 0 )) || exit "$result"
  # A workspace build gives Clippy the dependency features of the full run.
  run 'Clippy' cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
  run 'Publishability' cargo publish -p dynamo-multimodal --dry-run --locked
  exit 0
fi
# The normal push lane keeps registry policy, Git-backed capture checks and
# the Cargo lint configurations that the Bazel graph does not cover.
if [[ "$mode" == full ]]; then
  run 'Unused dependencies' cargo machete
fi
# Cargo deny resolves the full workspace against the crates.io registry.
run 'Dependency policy' cargo deny --all-features check bans licenses
if [[ "$mode" == full ]]; then
  run 'Formatting' cargo fmt --all -- --check
fi
run 'Dev-dependency versions' python3 tools/check_dev_dependencies.py
export CONFORMANCE_GOLDEN_ROOT="$runtime/unified-golden"
run 'Authored oracle preparation' python3 conformance/utils/src/gen_unified_golden.py --output "$CONFORMANCE_GOLDEN_ROOT"
run 'Tokenizer minimal features' cargo test -p dynamo-tokenizers --all-targets --no-default-features --locked
run 'Tokenizer minimal graph has no rayon' tokenizer_minimal_graph
run 'Tokenizer HF feature' cargo test -p dynamo-tokenizers --all-targets --no-default-features --features hf --locked
if [[ -z "${CONFORMANCE_GRAMMAR_PYTHON:-}" ]]; then
  run 'Grammar environment' python3 -m venv "$runtime/structural-tag-venv"
  run 'Grammar dependencies' "$runtime/structural-tag-venv/bin/pip" install --no-deps -r conformance/utils/structural-tag-requirements.in
  export CONFORMANCE_GRAMMAR_PYTHON="$runtime/structural-tag-venv/bin/python"
fi
# nextest runs each test in its own process, so the OnceLock in
# ensure_unified_fixtures never shares its result: every per-family guard
# materialized the same history again. Materialize it once, with the same
# captures that function selects, and point every test at it.
export CONFORMANCE_FIXTURES_ROOT="$runtime/unified-fixtures"
run 'Unified fixtures' python3 conformance/utils/src/unified_history.py --materialize \
  --store conformance/fixtures-unified-v2 --output "$CONFORMANCE_FIXTURES_ROOT/unified" \
  --capture latest:dynamo_v2 --capture latest:vllm_rust

# The report tests read Git provenance or write capture receipts.
cargo_tests=(-p dynamo-conformance-fixtures-v2
  --test unified_render --test capture_cross_version --test unified_parity)
if [[ "$mode" == full ]]; then
  run 'Structural-tag contracts' cargo test --locked -p dynamo-parsers-v2 --test structural_tag_xgrammar -- --ignored --nocapture
  run 'Workspace test build' cargo test --workspace --all-targets --locked --no-run
else
  run 'Capture test build' cargo test --locked "${cargo_tests[@]}" --no-run
fi

# Publish receipts after test failures, but never when an earlier check skipped the tests.
tests_started=true
if [[ -n "${GITHUB_OUTPUT:-}" ]]; then
  printf 'capture_report_directory=%s\n' "$CONFORMANCE_CAPTURE_REPORT_DIR" >> "$GITHUB_OUTPUT"
fi

if [[ "$mode" == all ]]; then
  run 'Capture tests' cargo nextest run --locked "${cargo_tests[@]}" \
    -E 'not binary(unified_parity) or test(/^unified_parser_matches_the_golden_oracle::/)'
  run 'Clippy' cargo clippy --all-targets --all-features --locked -p dynamo-parsers-v2-py \
    -p dynamo-parsers-v2 -- -D warnings
  # Bazel builds no bench targets.
  run 'Clippy benches' cargo clippy --benches --all-features --locked -p dynamo-tokenizers -- -D warnings
  # Bazel fixes multimodal's feature dependencies in MODULE.bazel, so only
  # Cargo sees what a manifest change does to them.
  run 'Multimodal all features' cargo check --locked -p dynamo-multimodal --all-targets --all-features
  run 'Native TLS fetch has no rustls or ring' native_tls_graph
  run 'Parser minimal features' cargo test -p dynamo-parsers-v2 --no-default-features --all-targets --locked
  run 'Parser minimal doctests' cargo test -p dynamo-parsers-v2 --no-default-features --doc --locked
  run 'Parser minimal dependency graph' parser_minimal_graph
  run 'Publishability' cargo publish --workspace --dry-run --locked
  exit 0
fi

run 'Workspace tests' cargo nextest run --workspace --all-targets --locked
run 'Optimized Python grammar' env PYTHONOPTIMIZE=1 cargo test --workspace --locked --test unified_parity structural_response_case_checks_the_schema_before_parsing
run 'Parser recovery work bounds' cargo test --locked -p dynamo-parsers-v2 --features test-utils --test gemma4_native_recovery
run 'Protocol schema' cargo test -p dynamo-protocols --features protocol-schema --locked
run 'Parser arbitrary precision' cargo test --locked -p dynamo-parsers-v2 --features arbitrary-precision --lib --test harmony_continuation_allocations
# CI runs every ignored test except these. Add a new exception here with its reason.
not_run=(
  # Other steps run these.
  'binary_id(dynamo-parsers-v2::structural_tag_xgrammar)'
  'package(dynamo-multimodal)'
  # The parser still fails these cases.
  'binary_id(dynamo-parsers) & test(=tool_calling::parsers::tests::test_ibm_granite_40_tiny_preview_simple)'
  'binary_id(dynamo-parsers) & test(=tool_calling::parsers::tests::test_salesforce_llama_xlam_2_8b_fc_r_simple)'
  'binary_id(dynamo-parsers::jail) & test(=tests::test_jailed_stream_mistral_false_positive_then_tool_calls_marker)'
  # The GLM 4.7 schema cases fail on XGrammar 0.2.7 and 0.2.8.
  'binary(glm47_schema_conformance) & test(=authored_schemas_accept_valid_and_reject_invalid_wires)'
  'binary_id(dynamo-parsers-v2::glm47) & test(=glm47_schema_conformance::authored_schemas_accept_valid_and_reject_invalid_wires)'
  # These import the full xgrammar package, but CI installs only the lean verifier.
  'binary_id(dynamo-parsers) & test(=tool_calling::structural_tag::tests::empty_xml_tool_compiles_and_terminates)'
  'binary_id(dynamo-parsers) & test(=tool_calling::structural_tag::tests::empty_xml_tool_rejects_argument_whitespace_loop)'
  'binary_id(dynamo-parsers) & test(=tool_calling::structural_tag::tests::native_empty_qwen_call_preserves_nonempty_framing)'
  'binary_id(dynamo-parsers::glm47_structural_tag) & test(=glm47_xgrammar_roundtrip)'
  # Manual drivers that read local inputs.
  'binary_id(dynamo-parsers) & test(=tool_calling::xml::differential_sweep::sweep_schema_corpus)'
  'binary_id(dynamo-parsers-v2) & test(=tool_calling::v1core::xml::differential_sweep::sweep_schema_corpus)'
  'binary_id(dynamo-renderer) & test(=template::oai::tests::adaptive_system_corpus_audit)'
  'binary_id(dynamo-renderer) & test(=template::oai::tests::dump_gptoss_tool_prompt)'
  # These need external oracle files or network access.
  'binary_id(conformance-publisher::frozen_aliases) & test(=all_aliases_match_frozen_python)'
  'binary_id(conformance-publisher::frozen_yaml) & test(=all_frozen_yaml_values_match)'
  'binary_id(dynamo-parsers-v2) & test(=unified::harmony::encoding::tests::concurrent_real_loader_initializes_an_empty_cache)'
  'binary_id(dynamo-renderer::qwen4_reference) & test(=formatter_and_tokenizer_match_the_python_reference)'
)
run 'Ignored tests' cargo nextest run --workspace --all-targets --locked --run-ignored only --no-tests=warn -E "$(IFS='|'; echo "not (${not_run[*]})")"
multimodal_checks
run 'Parser minimal features' cargo test -p dynamo-parsers-v2 --no-default-features --all-targets --locked
run 'Parser minimal doctests' cargo test -p dynamo-parsers-v2 --no-default-features --doc --locked
run 'Parser minimal dependency graph' parser_minimal_graph
# Nextest excludes doctests, so they need their own invocation.
run 'Doctests' cargo test --workspace --doc --locked
run 'Clippy' cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
run 'Publishability' cargo publish --workspace --dry-run --locked
