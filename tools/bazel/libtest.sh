#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

binary='./%{binary}'
shards=${TEST_TOTAL_SHARDS:-0}
shard=0
if [[ "$shards" != 0 ]]; then
  shard=${TEST_SHARD_INDEX:?Missing Bazel shard index}
  if [[ "$shards" =~ ^[1-9][0-9]*$ && "$shard" =~ ^(0|[1-9][0-9]*)$ ]] && (( shard < shards )); then
    : > "${TEST_SHARD_STATUS_FILE:?Missing Bazel shard status path}"
  else
    printf 'Invalid Bazel shard configuration: index=%s, total=%s\n' "$shard" "$shards" >&2
    exit 2
  fi
fi

# Use libtest's own matching to enumerate the eligible tests. Run this shard
# with exact case names so overlapping substring filters cannot add cases.
original_args=("$@")
list_options=()
run_options=()
filters=()
exact=false
include_ignored=false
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
      exact=true
      list_options+=("$1")
      shift ;;
    --ignored|--include-ignored)
      include_ignored=true
      list_options+=("$1")
      run_options+=("$1")
      shift ;;
    --test-threads|--color|--skip|--logfile|--shuffle-seed|-Z)
      list_options+=("$1" "$2")
      run_options+=("$1" "$2")
      shift 2 ;;
    --)
      list_options+=("$@")
      filters+=("${@:2}")
      break ;;
    -*)
      list_options+=("$1")
      run_options+=("$1")
      shift ;;
    *)
      filters+=("$1")
      list_options+=("$1")
      shift ;;
  esac
done

listing=$("$binary" --list --format terse "${list_options[@]}")
declare -A ignored=() available=()
if [[ "$include_ignored" == false ]]; then
  # The default --list includes ignored tests even though libtest skips them.
  ignored_listing=$("$binary" --list --format terse --ignored "${list_options[@]}")
  while IFS= read -r line; do
    [[ -z "$line" ]] || ignored["$line"]=1
  done <<< "$ignored_listing"
fi

selected=()
index=0
while IFS= read -r line; do
  case "$line" in
    *': test'|*': benchmark') ;;
    *) continue ;;
  esac
  if [[ -v 'ignored[$line]' ]]; then
    continue
  fi
  name=${line%: *}
  available["$name"]=1
  if (( shards > 0 && index % shards == shard )); then
    selected+=("$name")
  fi
  index=$((index + 1))
done <<< "$listing"

if [[ "$exact" == true ]]; then
  for filter in "${filters[@]}"; do
    if [[ -z "$filter" || ! -v 'available[$filter]' ]]; then
      printf 'No runnable Rust test matches exact filter %s\n' "$filter" >&2
      exit 1
    fi
  done
fi
if (( index == 0 )); then
  printf 'No runnable Rust tests match the supplied arguments\n' >&2
  exit 1
fi
if (( shards == 0 )); then
  exec "$binary" "${original_args[@]}"
fi
if (( ${#selected[@]} == 0 )); then
  printf 'No runnable Rust tests assigned to shard %s of %s\n' "$shard" "$shards" >&2
  exit 1
fi
exec "$binary" "${run_options[@]}" --exact "${selected[@]}"
