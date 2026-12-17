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
#   tools/bazel/ci.sh affected [base] print test targets affected by local changes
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

    # Keep lockfile-specific saved keys, but fall back across lockfile hashes:
    # the Bazel disk and repository caches are content-addressed. PR jobs try
    # the default-branch cache before their PR cache.
    local inputs version_prefix common_prefix main_prefix pr_prefix bazel_version save pr_number pr_key=""
    bazel_version=$(cat .bazelversion)
    inputs=$(sha256sum MODULE.bazel.lock | cut -c1-16)
    version_prefix="bazel-${CACHE_VERSION}-${RUNNER_OS}-${bazel_version}-"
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
        printf '%s\n' "$version_prefix"
        echo "PREFIXES"
        echo "pr-number=$pr_number"
        echo "pr-key=$pr_key"
        if [[ -n "$pr_number" ]]; then
            echo "pr-restore-prefix<<PREFIXES"
            printf '%s\n' "$pr_prefix" "$version_prefix"
            echo "PREFIXES"
        else
            echo "pr-restore-prefix="
        fi
        echo "paths<<PATHS"
        echo "$CACHE_ROOT/actions"
        echo "$CACHE_ROOT/repository/content_addressable"
        echo "PATHS"
    } >> "$GITHUB_OUTPUT"
}

# Resolve changes before querying: a modified graph can drop its own inputs.
scope_changed_paths() {
    local revision=$1 status path changes
    changes=$(git -c core.quotePath=true diff --no-renames --name-status "$revision" HEAD) || return 1
    if [[ -z "$changes" ]]; then
        [[ "$(git rev-parse --verify HEAD)" == "$revision" ]]
        return
    fi
    while IFS=$'\t' read -r status path; do
        # Deletions or changes to graph definitions can remove dependencies.
        [[ "$status" == A || "$status" == M ]] || return 1
        [[ "$path" =~ ^[a-zA-Z0-9_./+-]+$ ]] || return 1
        case "$path" in
            tools/bazel/python.bzl|tools/bazel/rust.bzl) ;;  # Bazel actions, not CI task definitions.
            BUILD|*/BUILD|BUILD.bazel|*/BUILD.bazel|*.bzl|.bazel*|MODULE.bazel*|WORKSPACE*|REPO.bazel)
                return 1 ;;
        esac
        printf '%s\n' "$path"
    done <<< "$changes"
}

scope_tasks() {
    local path
    local -a labels=()
    # Only query labels that resolve in the task graph. Unreferenced paths
    # have no task consumer; they need not be exported as Bazel targets.
    while IFS= read -r path; do
        if [[ -n "$path" && -v 'task_source_labels[$path]' ]]; then
            labels+=("${task_source_labels[$path]}")
        fi
    done <<< "$1"
    if (( ${#labels[@]} > 0 )); then
        "${scope_bazel[@]}" "set(${ci_tasks[*]}) intersect rdeps(set(${ci_tasks[*]}), set(${labels[*]}))"
    fi
}

branch_scope_changes() {
    local base
    if is_main_push; then
        local before=${CI_PUSH_BEFORE:-}
        [[ -n "$before" && ! "$before" =~ ^0+$ ]] || return 1
        base=$(git rev-parse --verify "$before^{commit}") || return 1
        git merge-base --is-ancestor "$base" HEAD || return 1
    else
        base=$(git merge-base origin/main HEAD) || return 1
    fi
    scope_changed_paths "$base"
}

push_scope() {
    local before=${CI_PUSH_BEFORE:-} binary=bazel sources label path changes pushed incremental
    local conformance=false rust=false structural_tag_compat=false
    local delta_read=false
    local -A previous_pass=(
        [//tools/bazel:cargo_rust]="${CI_PREVIOUS_RUST_SUCCESS:-false}"
        [//conformance:conformance_ci]="${CI_PREVIOUS_CONFORMANCE_SUCCESS:-false}"
        [//tools/bazel:structural_tag_compat]="${CI_PREVIOUS_COMPAT_SUCCESS:-false}"
    )
    local -a ci_tasks=(//tools/bazel:cargo_rust //tools/bazel:structural_tag_compat //conformance:conformance_ci)
    local -a pending=()
    local -A task_source_labels=()
    local -a scope_bazel

    # Establish the new delta before inspecting the rest of a PR. An older
    # graph edit or deletion cannot invalidate a verified preceding pass.
    if ! is_main_push && [[ " ${previous_pass[*]} " == *" true "* ]] &&
        [[ -n "$before" && ! "$before" =~ ^0+$ ]] &&
        before=$(git rev-parse --verify "$before^{commit}") &&
        pushed=$(scope_changed_paths "$before"); then
        delta_read=true
    else
        changes=$(branch_scope_changes) || return 1
        [[ -n "$changes" ]] || return 1
    fi

    if [[ "${GITHUB_ACTIONS:-}" == true ]]; then
        install_bazelisk >&2 || return 1
        binary="$RUNNER_TEMP/bin/bazel"
    fi
    scope_bazel=(timeout --kill-after=5s 80s "$binary" --host_jvm_args=-XX:ActiveProcessorCount=8
        --nohome_rc --nosystem_rc query --output=label)
    sources=$("${scope_bazel[@]}" "filter('^//', kind('source file', deps(set(${ci_tasks[*]}))))") || return 1
    [[ -n "$sources" ]] || return 1
    while IFS= read -r label; do
        path=${label#//}
        path=${path/:/\/}
        path=${path#/}
        task_source_labels["$path"]=$label
    done <<< "$sources"

    if [[ "$delta_read" == true ]] && incremental=$(scope_tasks "$pushed"); then
        for label in "${ci_tasks[@]}"; do
            if [[ "${previous_pass[$label]}" != true ||
                $'\n'"$incremental"$'\n' == *$'\n'"$label"$'\n'* ]]; then
                pending+=("$label")
            fi
        done
    else
        pending=("${ci_tasks[@]}")
    fi

    if (( ${#pending[@]} > 0 )); then
        if [[ "$delta_read" == true ]]; then
            changes=$(branch_scope_changes) || changes=""
        fi
        local affected
        if [[ -z "$changes" ]] || ! affected=$(scope_tasks "$changes"); then
            # Keep prior passes established by the delta. Widen only jobs
            # whose current eligibility still depends on the whole diff.
            affected=$(printf '%s\n' "${pending[@]}")
        fi
        for label in "${pending[@]}"; do
            [[ $'\n'"$affected"$'\n' == *$'\n'"$label"$'\n'* ]] || continue
            case "$label" in
                //tools/bazel:cargo_rust) rust=true ;;
                //tools/bazel:structural_tag_compat) structural_tag_compat=true ;;
                //conformance:conformance_ci) conformance=true ;;
            esac
        done
    fi
    if is_main_push; then
        # Only the exact main tip may deploy. A newer, otherwise unaffected
        # push must replace a candidate it supersedes before deployment.
        # Main pushes have no preceding-run check, so a job skipped here would
        # report success over a failure that an earlier main commit introduced.
        conformance=true
        rust=true
        structural_tag_compat=true
    fi
    printf 'conformance=%s\nrust=%s\nstructural_tag_compat=%s\n' "$conformance" "$rust" "$structural_tag_compat"
}

scope() {
    local selected
    if { is_main_push || [[ -n "$(pull_request_number)" ]]; } && selected=$(push_scope); then
        printf '%s\n' "$selected"
    else
        printf 'conformance=true\nrust=true\nstructural_tag_compat=true\n'
    fi >> "$GITHUB_OUTPUT"
}

previous_results() {
    local run_ref run_id run_attempt repository
    repository=${GITHUB_REPOSITORY:?GITHUB_REPOSITORY is required}
    local results=$'rust=false\nconformance=false\nstructural_tag_compat=false'
    if [[ -n "${CI_PUSH_BEFORE:-}" ]] &&
        run_ref=$(gh api --paginate \
            "repos/${repository}/actions/workflows/ci.yml/runs?head_sha=${CI_PUSH_BEFORE}&branch=${GITHUB_REF_NAME}&event=push&per_page=100" \
            2>/dev/null | jq -sr '[.[].workflow_runs[] | select(.head_sha == env.CI_PUSH_BEFORE and .head_branch == env.GITHUB_REF_NAME and .event == "push")] | sort_by([.run_number, .run_attempt]) | last | select(.status == "completed" and .conclusion == "success") | [.id, .run_attempt] | @tsv'); then
        IFS=$'\t' read -r run_id run_attempt <<< "$run_ref"
        if [[ "$run_id" =~ ^[0-9]+$ && "$run_attempt" =~ ^[0-9]+$ ]]; then
            local found
            if found=$(gh api --paginate \
                "repos/${repository}/actions/runs/${run_id}/attempts/${run_attempt}/jobs?per_page=100" \
                2>/dev/null | jq -sr '
                    def passed($job; $steps):
                        any(.[]; . as $candidate | .name == $job and .conclusion == "success"
                            and all($steps[]; . as $step | any($candidate.steps[]; .name == $step and .conclusion == "success")));
                    [.[].jobs[]] |
                    "rust=\(passed("rust"; ["Rust checks"]))",
                    "conformance=\(passed("conformance-table"; []))",
                    "structural_tag_compat=\(passed("structural-tag-compat"; ["Execute structural-tag contracts"]))"'); then
                results=$found
            fi
        fi
    fi
    printf '%s\n' "$results" >> "$GITHUB_OUTPUT"
}

affected() {
    local base=${1:-origin/main} changed source_files path label source_path
    local all_tests=false label_set test_targets query
    local -a changed_paths=() source_labels=()
    local -A source_label_by_path=()

    git rev-parse --verify "$base^{commit}" >/dev/null
    changed=$( { git diff --name-only --no-renames "$base" --; git ls-files --others --exclude-standard; } | LC_ALL=C sort -u)
    if [[ -z "$changed" ]]; then
        echo "No changed files relative to $base."
        return 0
    fi

    mapfile -t changed_paths <<< "$changed"
    source_files=$(bazel --nohome_rc --nosystem_rc query --output=label \
        'kind("source file", deps(kind(".*_test rule", //...)))')
    while IFS= read -r label; do
        if [[ "$label" == //:* ]]; then
            source_path=${label#//:}
        elif [[ "$label" == //*:* ]]; then
            source_path=${label#//}
            source_path=${source_path/:/\/}
        else
            continue
        fi
        source_label_by_path["$source_path"]=$label
    done <<< "$source_files"

    for path in "${changed_paths[@]}"; do
        # Build, workspace, and Cargo lock inputs can change target graphs or
        # repository contents without appearing as ordinary test source files.
        if [[ "$path" == BUILD.bazel || "$path" == */BUILD.bazel || "$path" == *.bzl ||
              "$path" == .bazelrc || "$path" == .bazelversion || "$path" == MODULE.bazel* ||
              "$path" == Cargo.toml || "$path" == */Cargo.toml || "$path" == Cargo.lock ]]; then
            all_tests=true
            break
        fi
        if [[ ! -e "$path" || ! "$path" =~ ^[A-Za-z0-9._/-]+$ ]]; then
            all_tests=true
            break
        fi
        label=${source_label_by_path[$path]:-}
        if [[ -n "$label" ]]; then
            source_labels+=("$label")
        fi
    done

    if [[ "$all_tests" == true ]]; then
        bazel --nohome_rc --nosystem_rc query --output=label 'kind(".*_test rule", //...)'
    elif ((${#source_labels[@]} == 0)); then
        echo "No Bazel test targets depend on the changed files."
    else
        label_set=$(printf '%s ' "${source_labels[@]}")
        label_set=${label_set% }
        query="kind(\".*_test rule\", rdeps(//..., set($label_set)))"
        test_targets=$(bazel --nohome_rc --nosystem_rc query --output=label "$query")
        if [[ -n "$test_targets" ]]; then
            printf '%s\n' "$test_targets"
        else
            echo "No Bazel test targets depend on the changed files."
        fi
    fi
}

run_tests() {
    local log="$RUNNER_TEMP/bazel.log" status=0 cache_cutoff="" userns_restriction=""
    local test_result_cache_args=() sandbox_args=() canary_tmp_probe="" canary_checkout_probe="" host_netns=""
    if [[ "${GITHUB_EVENT_NAME:-}" == schedule || "${GITHUB_EVENT_NAME:-}" == workflow_dispatch ]]; then
        test_result_cache_args+=(--nocache_test_results)
    fi
    if [[ "${GITHUB_ACTIONS:-}" == true ]]; then
        userns_restriction=$(sysctl -n kernel.apparmor_restrict_unprivileged_userns)
        [[ "$userns_restriction" == 0 || "$userns_restriction" == 1 ]] || {
            echo "unexpected user namespace sysctl value: $userns_restriction" >&2
            return 1
        }
        trap "sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=$userns_restriction" EXIT
        sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0
        sandbox_args+=(--config=hermetic-linux)
        canary_checkout_probe="${GITHUB_WORKSPACE:?GITHUB_WORKSPACE is required}/README.md"
        if [[ "$canary_checkout_probe" != /* || ! -r "$canary_checkout_probe" ]]; then
            echo "Cannot read the absolute checkout path for the sandbox canary: $canary_checkout_probe" >&2
            return 1
        fi
        host_netns=$(readlink /proc/self/ns/net)
        canary_tmp_probe=$(mktemp /tmp/frontend-crates-bazel-host-tmp.XXXXXX)
        trap "rm -f '$canary_tmp_probe'; sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=$userns_restriction" EXIT
        printf 'host temporary directory sentinel\n' > "$canary_tmp_probe"
    fi
    if is_cache_push; then
        cache_cutoff=$(mktemp "$RUNNER_TEMP/bazel-cache-cutoff.XXXXXX")
    fi
    timeout --signal=INT --kill-after=2m "$TEST_BUDGET" \
        bazel --nohome_rc --nosystem_rc test //... --config=ci \
            --disk_cache="$CACHE_ROOT/actions" \
            --repository_cache="$CACHE_ROOT/repository" \
            --lockfile_mode=update \
            --keep_going "${sandbox_args[@]}" "${test_result_cache_args[@]}" 2>&1 | tee "$log" || status=$?
    if (( status == 0 )); then
        local testlogs
        if ! testlogs=$(bazel --nohome_rc --nosystem_rc info bazel-testlogs); then
            echo "Could not locate Bazel test outputs for conformance ownership verification." >&2
            status=1
        elif ! python3 conformance/utils/tests/verify_bazel_fixture_coverage.py --testlogs "$testlogs"; then
            echo "Bazel conformance fixture ownership verification failed." >&2
            status=1
        fi
    fi
    if [[ "${GITHUB_ACTIONS:-}" == true ]] &&
        grep -qE '^INFO: [0-9,]+ process(es)?:.*processwrapper-sandbox' "$log"; then
        echo "Bazel used processwrapper-sandbox in CI; linux-sandbox is required." >&2
        status=1
    fi
    if [[ "${GITHUB_ACTIONS:-}" == true && "$status" == 0 ]]; then
        local canary_log="$RUNNER_TEMP/bazel-sandbox-canary.log" canary_status=0
        timeout --signal=INT --kill-after=2m "$TEST_BUDGET" \
            bazel --nohome_rc --nosystem_rc test //tools/bazel:linux_sandbox_canary_test --config=ci \
                --nocache_test_results \
                --disk_cache="$CACHE_ROOT/actions" \
                --repository_cache="$CACHE_ROOT/repository" \
                --lockfile_mode=update \
                "${sandbox_args[@]}" --test_output=all \
                "--test_env=BAZEL_HOST_TMP_PROBE=$canary_tmp_probe" \
                "--test_env=BAZEL_HOST_NETNS=$host_netns" \
                "--test_env=BAZEL_CHECKOUT_PROBE=$canary_checkout_probe" 2>&1 | tee "$canary_log" || canary_status=$?
        if ! grep -qE '^INFO: [0-9,]+ process(es)?:.*linux-sandbox' "$canary_log"; then
            echo "isolation canary did not run in linux-sandbox" >&2
            canary_status=1
        fi
        {
            echo "### Linux sandbox isolation canary"
            echo '```'
            grep -E '^INFO: ([0-9,]+ processes|Elapsed time|Build completed)|isolation canary passed' "$canary_log" || true
            echo '```'
        } >> "$GITHUB_STEP_SUMMARY"
        if ((canary_status != 0)); then
            status=$canary_status
        fi
    fi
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
        grep -E '^INFO: ([0-9,]+ processes|Elapsed time|Build completed)|Executed [0-9,]+ out of' "$log" || true
        echo '```'
    } >> "$GITHUB_STEP_SUMMARY"
    local test_counts
    test_counts=$(grep -Eo 'Executed [0-9,]+ out of [0-9,]+ tests?' "$log" | tail -n 1 || true)
    if [[ "$test_counts" =~ ^Executed[[:space:]]+([0-9,]+)[[:space:]]+out[[:space:]]+of[[:space:]]+([0-9,]+)[[:space:]]+tests?$ ]]; then
        local ran=${BASH_REMATCH[1]} total=${BASH_REMATCH[2]}
        local ran_value=$((10#${ran//,/})) total_value=$((10#${total//,/}))
        printf 'Ran %s of %s test targets; the remaining %s were unaffected and reused cached results.\n' \
            "$ran" "$total" "$((total_value - ran_value))" >> "$GITHUB_STEP_SUMMARY"
    else
        echo "Bazel did not report completed test target counts." >> "$GITHUB_STEP_SUMMARY"
    fi
    return "$status"
}

prune_cache_entries() {
    local ref=$1 key_scope=$2 keep=$3 repo cache_entries cache_ids cache_id
    repo=${GITHUB_REPOSITORY:?GITHUB_REPOSITORY is required}
    cache_entries=$(gh api --paginate "repos/${repo}/actions/caches?ref=${ref}&per_page=100" \
        --jq ".actions_caches[] | select((.key | startswith(\"bazel-${CACHE_VERSION}-\")) and (.key | contains(\"${key_scope}\"))) | [.created_at, .id] | @tsv")
    if (( keep > 0 )); then
        cache_entries=$(sort -r <<< "$cache_entries" | tail -n "+$((keep + 1))")
    fi
    cache_ids=$(cut -f2 <<< "$cache_entries")
    while IFS= read -r cache_id; do
        [[ -n "$cache_id" ]] || continue
        gh api --method DELETE "repos/${repo}/actions/caches/${cache_id}"
    done <<< "$cache_ids"
}

prune_pr_cache() {
    local pr_number=$1 mode=${2:-latest} keep=1
    [[ "$pr_number" =~ ^[0-9]+$ ]] || { echo "invalid PR number: $pr_number" >&2; return 2; }
    [[ "$mode" == latest || "$mode" == all ]] || { echo "invalid PR cache cleanup mode: $mode" >&2; return 2; }
    if [[ "$mode" == all ]]; then
        keep=0
    fi
    prune_cache_entries "refs/heads/pull-request/${pr_number}" "-pr-${pr_number}-" "$keep"
}

prune_main_cache() {
    prune_cache_entries refs/heads/main -main- 3
}

case "${1:-}" in
    install) install_bazelisk ;;
    plan) plan ;;
    previous-results) previous_results ;;
    prune-pr-cache) prune_pr_cache "${2:?PR number required}" "${3:-latest}" ;;
    prune-main-cache) prune_main_cache ;;
    scope) scope ;;
    affected) affected "${2:-origin/main}" ;;
    test) run_tests ;;
    *) echo "usage: $0 install|plan|previous-results|prune-pr-cache <pr-number> [latest|all]|prune-main-cache|scope|affected [base]|test" >&2; exit 2 ;;
esac
