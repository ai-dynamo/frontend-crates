#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Steps of the bazel-rust CI job. The workflow keeps only checkout and
# actions/cache, so tool versions, cache keys, and Bazel flags change here.
#
#   tools/bazel/ci.sh install  install Bazelisk for a release workflow
#   tools/bazel/ci.sh plan   install Bazelisk; emit cache key, restore prefix, and paths
#   tools/bazel/ci.sh scope  select CI tasks for main and pull-request mirror pushes
#   tools/bazel/ci.sh prune-pr-cache <pr-number> [latest|all] maintain one entry for a PR
#   tools/bazel/ci.sh prune-main-cache maintain three entries for the default branch
#   tools/bazel/ci.sh test   run every Bazel test and summarize action reuse
set -euo pipefail

BAZELISK_VERSION=1.28.1
BAZELISK_SHA256=22e7d3a188699982f661cf4687137ee52d1f24fec1ec893d91a6c4d791a75de8
# Bazelisk checks the Bazel binary named in .bazelversion against this digest.
export BAZELISK_VERIFY_SHA256=2e14c55c298752d71e8a0bbd762665ffce5966c9ad00ec5d1a8b82a58e7bfa06
# Bump to drop every saved entry.
CACHE_VERSION=v3
# The workflow timeout is only a ceiling; this budget ends Bazel cleanly first.
TEST_BUDGET=40m
CACHE_ROOT="$HOME/.cache/frontend-crates-bazel"

install_bazelisk() {
    local bin="$RUNNER_TEMP/bin"
    mkdir -p "$bin" &&
    curl -fsSL --max-time 45 -o "$bin/bazel" \
        "https://github.com/bazelbuild/bazelisk/releases/download/v${BAZELISK_VERSION}/bazelisk-linux-amd64" &&
    echo "${BAZELISK_SHA256}  $bin/bazel" | sha256sum -c - &&
    chmod +x "$bin/bazel" &&
    echo "$bin" >> "$GITHUB_PATH" &&
    echo "BAZELISK_VERIFY_SHA256=$BAZELISK_VERIFY_SHA256" >> "$GITHUB_ENV"
}

is_main_push() {
    [[ "${GITHUB_EVENT_NAME:-}" == push && "${GITHUB_REF:-}" == refs/heads/main ]]
}

pull_request_number() {
    if [[ "${GITHUB_EVENT_NAME:-}" == push && "${GITHUB_REF:-}" =~ ^refs/heads/pull-request/([0-9]+)$ ]]; then
        printf '%s\n' "${BASH_REMATCH[1]}"
    fi
}

is_cache_push() {
    is_main_push || [[ -n "$(pull_request_number)" ]]
}

prune_unused_cache_entries() {
    local cutoff_file=$1 cache_area
    # Bazel 9.3.2 refreshes mtime on AC and CAS hits, so keep entries used by this run.
    for cache_area in "$CACHE_ROOT/actions/ac" "$CACHE_ROOT/actions/cas"; do
        if [[ -d "$cache_area" ]]; then
            find "$cache_area" -type f -not -newer "$cutoff_file" -delete
        fi
    done
    rm -f "$cutoff_file"
}

plan() {
    install_bazelisk

    # Main and each mirrored PR have separate cache-key families. GitHub lets a
    # PR restore its own branch and the default branch, so restore main first.
    local inputs common_prefix main_prefix pr_prefix bazel_version save pr_number pr_key=""
    bazel_version=$(cat .bazelversion)
    inputs=$(sha256sum MODULE.bazel.lock | cut -c1-16)
    common_prefix="bazel-${CACHE_VERSION}-${RUNNER_OS}-${bazel_version}-${inputs}-"
    main_prefix="${common_prefix}main-"
    pr_number=$(pull_request_number)
    pr_prefix=""
    if [[ -n "$pr_number" ]]; then
        pr_prefix="${common_prefix}pr-${pr_number}-"
        pr_key="${pr_prefix}${GITHUB_SHA}"
    fi
    save=false
    if is_cache_push; then
        save=true
    fi
    # Unpacked repositories are about 2.3 GB and recreate in under a minute, so
    # only build results and downloaded archives are cached.
    {
        echo "save=$save"
        echo "main-key=${main_prefix}${GITHUB_SHA}"
        echo "main-restore-prefix<<PREFIXES"
        printf '%s\n' "$main_prefix"
        echo "PREFIXES"
        echo "pr-number=$pr_number"
        echo "pr-key=$pr_key"
        echo "pr-restore-prefix=$pr_prefix"
        echo "paths<<PATHS"
        echo "$CACHE_ROOT/actions"
        echo "$CACHE_ROOT/repository/content_addressable"
        echo "PATHS"
    } >> "$GITHUB_OUTPUT"
}

# Preserve the complete Cargo lane and the existing multimodal shortcut.
# The stacked Bazel migration can consume prior results once it has task targets.
scope() {
    local conformance=true
    if [[ "$("$(dirname "$0")/../scope.sh")" == multimodal ]]; then
        conformance=false
    fi
    printf 'conformance=%s\nrust=true\nstructural_tag_compat=%s\n' "$conformance" "$conformance" >> "$GITHUB_OUTPUT"
}

previous_results() {
    # This branch does not use preceding workflow results for admission.
    printf 'rust=false\nconformance=false\nstructural_tag_compat=false\n' >> "$GITHUB_OUTPUT"
}

run_tests() {
    local log="$RUNNER_TEMP/bazel.log" status=0 cache_cutoff=""
    local test_result_cache_args=()
    if [[ "${GITHUB_EVENT_NAME:-}" == schedule || "${GITHUB_EVENT_NAME:-}" == workflow_dispatch ]]; then
        test_result_cache_args+=(--nocache_test_results)
    fi
    if is_cache_push; then
        cache_cutoff=$(mktemp "$RUNNER_TEMP/bazel-cache-cutoff.XXXXXX")
    fi
    timeout --signal=INT --kill-after=2m "$TEST_BUDGET" \
        bazel --nohome_rc --nosystem_rc test //... \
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

prune_pr_cache() {
    local pr_number=$1 mode=${2:-latest} repo cache_entries cache_ids cache_id
    [[ "$pr_number" =~ ^[0-9]+$ ]] || { echo "invalid PR number: $pr_number" >&2; return 2; }
    [[ "$mode" == latest || "$mode" == all ]] || { echo "invalid PR cache cleanup mode: $mode" >&2; return 2; }
    repo=${GITHUB_REPOSITORY:?GITHUB_REPOSITORY is required}
    cache_entries=$(gh api --paginate "repos/${repo}/actions/caches?ref=refs/heads/pull-request/${pr_number}&per_page=100" \
        --jq ".actions_caches[] | select((.key | startswith(\"bazel-${CACHE_VERSION}-\")) and (.key | contains(\"-pr-${pr_number}-\"))) | [.created_at, .id] | @tsv")
    if [[ "$mode" == all ]]; then
        cache_ids=$(cut -f2 <<< "$cache_entries")
    else
        cache_ids=$(sort -r <<< "$cache_entries" | tail -n +2 | cut -f2)
    fi
    while IFS= read -r cache_id; do
        [[ -n "$cache_id" ]] || continue
        gh api --method DELETE "repos/${repo}/actions/caches/${cache_id}"
    done <<< "$cache_ids"
}

prune_main_cache() {
    local repo cache_entries cache_ids cache_id
    repo=${GITHUB_REPOSITORY:?GITHUB_REPOSITORY is required}
    cache_entries=$(gh api --paginate "repos/${repo}/actions/caches?ref=refs/heads/main&per_page=100" \
        --jq ".actions_caches[] | select((.key | startswith(\"bazel-${CACHE_VERSION}-\")) and (.key | contains(\"-main-\"))) | [.created_at, .id] | @tsv")
    cache_ids=$(sort -r <<< "$cache_entries" | tail -n +4 | cut -f2)
    while IFS= read -r cache_id; do
        [[ -n "$cache_id" ]] || continue
        gh api --method DELETE "repos/${repo}/actions/caches/${cache_id}"
    done <<< "$cache_ids"
}

case "${1:-}" in
    install) install_bazelisk ;;
    plan) plan ;;
    previous-results) previous_results ;;
    prune-pr-cache) prune_pr_cache "${2:?PR number required}" "${3:-latest}" ;;
    prune-main-cache) prune_main_cache ;;
    scope) scope ;;
    test) run_tests ;;
    *) echo "usage: $0 install|plan|previous-results|prune-pr-cache <pr-number> [latest|all]|prune-main-cache|scope|test" >&2; exit 2 ;;
esac
