#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

binary='./%{binary}'
shards=${TEST_TOTAL_SHARDS:-0}
if [[ "$shards" == 0 ]]; then
  exec "$binary" "$@"
fi
shard=${TEST_SHARD_INDEX:?Missing Bazel shard index}
if [[ "$shards" =~ ^[1-9][0-9]*$ && "$shard" =~ ^(0|[1-9][0-9]*)$ ]] && (( shard < shards )); then
  : > "${TEST_SHARD_STATUS_FILE:?Missing Bazel shard status path}"
else
  printf 'Invalid Bazel shard configuration: index=%s, total=%s\n' "$shard" "$shards" >&2
  exit 2
fi

# Use libtest's own matching to enumerate the eligible tests. Run this shard
# with exact case names so overlapping substring filters cannot add cases.
list_options=()
run_options=()
while (( $# > 0 )); do
  case "$1" in
    --format)
      run_options+=("$1" "$2")
      shift 2 ;;
    --format=*)
      run_options+=("$1")
      shift ;;
    --list)
      run_options+=("$1")
      shift ;;
    --exact)
      list_options+=("$1")
      shift ;;
    --test-threads|--color|--skip|--logfile|--shuffle-seed|-Z)
      list_options+=("$1" "$2")
      run_options+=("$1" "$2")
      shift 2 ;;
    --)
      list_options+=("$@")
      break ;;
    -*)
      list_options+=("$1")
      run_options+=("$1")
      shift ;;
    *)
      list_options+=("$1")
      shift ;;
  esac
done

listing=$("$binary" --list --format terse "${list_options[@]}")
selected=()
index=0
while IFS= read -r line; do
  case "$line" in
    *': test'|*': benchmark') ;;
    *) continue ;;
  esac
  if (( index % shards == shard )); then
    selected+=("${line%: *}")
  fi
  index=$((index + 1))
done <<< "$listing"

if (( ${#selected[@]} > 0 )); then
  exec "$binary" "${run_options[@]}" --exact "${selected[@]}"
fi
printf 'No tests assigned to shard %s of %s\n' "$shard" "$shards"
