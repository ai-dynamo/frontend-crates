#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
if [[ "${1:-}" == --help ]]; then
  echo 'usage: ci/scope.sh'
  echo 'Prints the CI area of a pull request when it changes one area and no other area depends on it, else all.'
  exit 0
fi
[[ $# == 0 ]] || exit 2
cd "$(dirname "$0")/.."

# No test outside multimodal/ reads its files, and the multimodal tests read only multimodal/.
declare -A listed=([multimodal]=multimodal)
declare -A area_of_dir area_of_crate selected

for dir in $(sed -n '/^members = \[/,/^\]/s/^ *"\([^"]*\)",*$/\1/p' Cargo.toml); do
  dir=${dir#./}; dir=${dir%/}
  area_of_dir[$dir]=${listed[$dir]:-core}
  crate=$(awk -F'"' '/^\[/ { in_package = $0 == "[package]" } in_package && /^name = "/ { print $2; exit }' "$dir/Cargo.toml")
  if [[ -n "$crate" ]]; then area_of_crate[$crate]=${area_of_dir[$dir]}; fi
done

# Prints each local crate, which has no source, and its normal, dev and build dependencies.
local_crates() {
  awk '
    function emit() { if (name != "" && !source) print name dependencies }
    /^\[\[package\]\]$/ { emit(); name = ""; source = 0; dependencies = "" }
    /^name = / { name = $3 }
    /^source = / { source = 1 }
    /^ +"/ { dependencies = dependencies " " $1 }
    END { emit() }
  ' Cargo.lock | tr -d '",'
}
crates=$(local_crates)

changed_areas() {
  local files file dir member
  # Cargo also makes a path dependency inside the workspace a member, and the list above can miss a member.
  # A local crate without an area would hide its dependencies.
  [[ "$(cut -d ' ' -f 1 <<< "$crates" | sort)" == "$(printf '%s\n' "${!area_of_crate[@]}" | sort)" ]] || return 1
  # Only a mirror push is scoped, so a manual run tests everything.
  # A paths filter sees the mirror push diff, not the pull request diff, so diff from the merge base.
  [[ "${GITHUB_EVENT_NAME:-}" == push && "${GITHUB_REF:-}" =~ ^refs/heads/pull-request/[0-9]+$ ]] &&
    files=$(git diff --no-renames --name-only origin/main...HEAD) || return 1
  while IFS= read -r file; do
    # Cargo unifies the dependency features of every manifest into the builds of the other crates.
    [[ "$file" != */Cargo.toml ]] || return 1
    member=
    for dir in "${!area_of_dir[@]}"; do
      if [[ "$file" == "$dir"/* && ${#dir} -gt ${#member} ]]; then member=$dir; fi
    done
    [[ -n "$member" ]] || return 1
    selected[${area_of_dir[$member]}]=1
  done <<< "$files"
}

add_dependent_areas() {
  local crate dependencies dependency added=true
  while [[ $added == true ]]; do
    added=false
    while read -r crate dependencies; do
      [[ -z "${selected[${area_of_crate[$crate]}]:-}" ]] || continue
      for dependency in $dependencies; do
        if [[ -n "${selected[${area_of_crate[$dependency]:-none}]:-}" ]]; then
          selected[${area_of_crate[$crate]}]=1
          added=true
        fi
      done
    done <<< "$crates"
  done
}

scope=all
if changed_areas; then
  add_dependent_areas
  if [[ ${#selected[@]} == 1 ]]; then scope=${!selected[*]}; fi
fi
echo "$scope"
