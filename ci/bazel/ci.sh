#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Steps of the bazel-rust CI job. The workflow keeps only checkout and
# actions/cache, so tool versions, cache keys, and Bazel flags change here.
#
#   ci/bazel/ci.sh install  install Bazelisk for a release workflow
#   ci/bazel/ci.sh plan   install Bazelisk; emit cache key, restore prefix, and paths
#   ci/bazel/ci.sh scope  select CI scopes for pull-request mirror pushes
#   ci/bazel/ci.sh test   run every Bazel test and summarize action reuse
set -euo pipefail

BAZELISK_VERSION=1.28.1
BAZELISK_SHA256=22e7d3a188699982f661cf4687137ee52d1f24fec1ec893d91a6c4d791a75de8
# Bazelisk checks the Bazel binary named in .bazelversion against this digest.
export BAZELISK_VERIFY_SHA256=2e14c55c298752d71e8a0bbd762665ffce5966c9ad00ec5d1a8b82a58e7bfa06
# Bump to drop every saved entry.
CACHE_VERSION=v2
# The workflow timeout is only a ceiling; this budget ends Bazel cleanly first.
TEST_BUDGET=40m
CACHE_ROOT="$HOME/.cache/frontend-crates-bazel"

install_bazelisk() {
    local bin="$RUNNER_TEMP/bin"
    mkdir -p "$bin"
    curl -fsSL -o "$bin/bazel" \
        "https://github.com/bazelbuild/bazelisk/releases/download/v${BAZELISK_VERSION}/bazelisk-linux-amd64"
    echo "${BAZELISK_SHA256}  $bin/bazel" | sha256sum -c -
    chmod +x "$bin/bazel"
    echo "$bin" >> "$GITHUB_PATH"
    echo "BAZELISK_VERIFY_SHA256=$BAZELISK_VERIFY_SHA256" >> "$GITHUB_ENV"
}

is_main_push() {
    [[ "${GITHUB_EVENT_NAME:-}" == push && "${GITHUB_REF:-}" == refs/heads/main ]]
}

prune_unused_cache_entries() {
    local cutoff_file=$1 cache_area
    # Bazel 9.3.2 refreshes mtime on AC and CAS hits, so keep entries used by this main run.
    for cache_area in "$CACHE_ROOT/actions/ac" "$CACHE_ROOT/actions/cas"; do
        if [[ -d "$cache_area" ]]; then
            find "$cache_area" -type f -not -newer "$cutoff_file" -delete
        fi
    done
    rm -f "$cutoff_file"
}

plan() {
    install_bazelisk

    # Main writes one immutable entry per commit; PRs restore main entries only.
    local inputs legacy_inputs legacy_prefix prefix fallback_prefix scope bazel_version save
    bazel_version=$(cat .bazelversion)
    inputs=$(sha256sum MODULE.bazel.lock | cut -c1-16)
    legacy_inputs=$(cat .bazelversion MODULE.bazel.lock | sha256sum | cut -c1-16)
    prefix="bazel-${CACHE_VERSION}-${RUNNER_OS}-${bazel_version}-${inputs}-"
    legacy_prefix="bazel-${CACHE_VERSION}-${RUNNER_OS}-${legacy_inputs}-"
    fallback_prefix="bazel-${CACHE_VERSION}-${RUNNER_OS}-${bazel_version}-"
    scope=$GITHUB_SHA
    save=false
    if is_main_push; then
        save=true
    fi
    # Unpacked repositories are about 2.3 GB and recreate in under a minute, so
    # only build results and downloaded archives are cached.
    {
        echo "save=$save"
        echo "key=${prefix}${scope}"
        echo "restore-prefix<<PREFIXES"
        printf '%s\n%s\n%s\n' "$prefix" "$legacy_prefix" "$fallback_prefix"
        echo "PREFIXES"
        echo "paths<<PATHS"
        echo "$CACHE_ROOT/actions"
        echo "$CACHE_ROOT/repository/content_addressable"
        echo "PATHS"
    } >> "$GITHUB_OUTPUT"
}

scope() {
    local conformance=true files
    if [[ "${GITHUB_REF_NAME:-}" == pull-request/* ]] &&
        files=$(git diff --no-renames --name-only "$(git merge-base origin/main HEAD)" HEAD) &&
        [[ -n "$files" ]] && ! grep -qv '^multimodal/' <<< "$files"; then
        conformance=false
    fi
    {
        printf 'conformance=%s\n' "$conformance"
        printf 'rust=true\n'
    } >> "$GITHUB_OUTPUT"
}

run_tests() {
    local log="$RUNNER_TEMP/bazel.log" status=0 cache_cutoff=""
    local test_result_cache_args=()
    if [[ "${GITHUB_EVENT_NAME:-}" == schedule || "${GITHUB_EVENT_NAME:-}" == workflow_dispatch ]]; then
        test_result_cache_args+=(--nocache_test_results)
    fi
    if is_main_push; then
        cache_cutoff=$(mktemp "$RUNNER_TEMP/bazel-cache-cutoff.XXXXXX")
    fi
    timeout --signal=INT --kill-after=2m "$TEST_BUDGET" \
        bazel --nohome_rc --nosystem_rc test //... --config=ci \
            --disk_cache="$CACHE_ROOT/actions" \
            --repository_cache="$CACHE_ROOT/repository" \
            --lockfile_mode=update \
            --keep_going "${test_result_cache_args[@]}" 2>&1 | tee "$log" || status=$?
    if [[ -n "$cache_cutoff" ]]; then
        prune_unused_cache_entries "$cache_cutoff"
    fi
    if ! git diff --quiet -- MODULE.bazel.lock; then
        local error="MODULE.bazel.lock changed during Bazel tests. Run 'bazelisk mod deps --lockfile_mode=update' and commit the updated lockfile."
        echo "::error file=MODULE.bazel.lock::$error"
        printf '%s\n' "$error" | tee -a "$log"
        printf '%s\n' "$error" >> "$GITHUB_STEP_SUMMARY"
        status=1
    fi
    {
        echo "### Bazel action reuse"
        echo '```'
        grep -E '^INFO: ([0-9,]+ processes|Elapsed time|Build completed)|Executed [0-9]+ out of' "$log" || true
        echo '```'
    } >> "$GITHUB_STEP_SUMMARY"
    return "$status"
}

case "${1:-}" in
    install) install_bazelisk ;;
    plan) plan ;;
    scope) scope ;;
    test) run_tests ;;
    *) echo "usage: $0 plan|scope|test" >&2; exit 2 ;;
esac
