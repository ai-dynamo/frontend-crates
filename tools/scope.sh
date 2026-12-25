#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
if [[ "${1:-}" == --help ]]; then
  echo 'usage: tools/scope.sh'
  echo 'Prints multimodal for a pull request that changes only dynamo-multimodal, else all.'
  exit 0
fi
[[ $# == 0 ]] || exit 2
cd "$(dirname "$0")/.."

# No conformance input or other workspace crate reads multimodal/.
multimodal_only() {
  local files file mentions
  # Only a mirror push is scoped, so a manual run tests everything.
  # A paths filter sees the mirror push diff, not the pull request diff, so diff from the merge base.
  [[ "${GITHUB_EVENT_NAME:-}" == push && "${GITHUB_REF:-}" =~ ^refs/heads/pull-request/[0-9]+$ ]] &&
    files=$(git diff --no-renames --name-only origin/main...HEAD) || return 1
  while IFS= read -r file; do
    # Cargo unifies the dependency features of multimodal/Cargo.toml into the builds of the other crates.
    [[ "$file" == multimodal/* && "$file" != multimodal/Cargo.toml ]] || return 1
  done <<< "$files"
  # Cargo.lock names dynamo-multimodal once, unless another crate depends on it.
  mentions=$(grep -cE "[\"']dynamo-multimodal[ \"']" Cargo.lock) && [[ $mentions == 1 ]]
}

if multimodal_only; then
  echo multimodal
else
  echo all
fi
