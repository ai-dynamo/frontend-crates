#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
mode="${1:-}"
if [[ "$mode" == --help ]]; then
  echo 'usage: ci/rust.sh [full]'
  exit 0
fi
[[ $# -le 1 && ( -z "$mode" || "$mode" == full ) ]] || exit 2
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

if [[ "$mode" == full ]]; then
  export CONFORMANCE_GOLDEN_ROOT="$runtime/unified-golden"
  run 'Authored oracle preparation' python3 conformance/utils/src/gen_unified_golden.py --output "$CONFORMANCE_GOLDEN_ROOT"
  tests_started=true
  if [[ -n "${GITHUB_OUTPUT:-}" ]]; then
    printf 'capture_report_directory=%s\n' "$CONFORMANCE_CAPTURE_REPORT_DIR" >> "$GITHUB_OUTPUT"
  fi
  # Keep the old Cargo feature set available for scheduled qualification if the PR lane moves to Bazel.
  run 'Full workspace tests' cargo nextest run --workspace --all-targets --locked
  exit 0
fi

# Bazel (ci/bazel/ci.sh) owns machete, deny, clippy and rustfmt for its crates,
# doctests, the XGrammar contracts, and every test it can run hermetically. This
# script keeps what Bazel can't: native video libs, PyO3, non-default features,
# git provenance, and the capture receipts. Formatting stays here because it
# also covers files outside Bazel targets and takes seconds.
run 'Formatting' cargo fmt --all -- --check
export CONFORMANCE_GOLDEN_ROOT="$runtime/unified-golden"
run 'Authored oracle preparation' python3 conformance/utils/src/gen_unified_golden.py --output "$CONFORMANCE_GOLDEN_ROOT"
if [[ -z "${CONFORMANCE_GRAMMAR_PYTHON:-}" ]]; then
  run 'Grammar environment' python3 -m venv "$runtime/structural-tag-venv"
  run 'Grammar dependencies' "$runtime/structural-tag-venv/bin/pip" install --no-deps -r conformance/utils/structural-tag-requirements.in
  export CONFORMANCE_GRAMMAR_PYTHON="$runtime/structural-tag-venv/bin/python"
fi

# These read git provenance or write the capture receipts the publication checks.
conformance_tests=(-p dynamo-conformance-fixtures-v2 --test unified_render --test capture_cross_version --test unified_parity)
run 'Conformance test build' cargo test --locked "${conformance_tests[@]}" --no-run
# Publish receipts after test failures, but never when an earlier check skipped the tests.
tests_started=true
if [[ -n "${GITHUB_OUTPUT:-}" ]]; then
  printf 'capture_report_directory=%s\n' "$CONFORMANCE_CAPTURE_REPORT_DIR" >> "$GITHUB_OUTPUT"
fi
run 'Conformance tests' cargo nextest run --locked "${conformance_tests[@]}" \
  -E 'not binary(unified_parity) or test(=unified_parser_matches_the_golden_oracle)'
# Video tests use libvpx for CPU decoding on runners without an NVIDIA GPU.
if [[ "${GITHUB_ACTIONS:-}" == true ]]; then
  run 'Refresh package index' sudo apt-get update
  run 'Install video dependencies' sudo apt-get install -y --no-install-recommends libvpx9
fi
run 'Multimodal features' cargo test -p dynamo-multimodal --all-targets --all-features --locked
run 'Doctests' cargo test --doc --locked -p dynamo-multimodal -p dynamo-parsers-v2-py
# Bazel lints default features; these crates have the other features or aren't in Bazel.
run 'Clippy' cargo clippy --all-targets --all-features --locked -p dynamo-multimodal -p dynamo-parsers-v2-py \
  -p dynamo-decisions -p dynamo-parsers-v2 -- -D warnings
run 'Publishability' cargo publish --workspace --dry-run --locked
