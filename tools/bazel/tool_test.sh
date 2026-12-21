#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Run a pinned tool over the workspace files declared as test data. Runfiles are
# symlinks, which Cargo tools skip while walking, so the tool sees real copies.
set -euo pipefail
tool=$(realpath "$1")
shift
export CARGO_HOME="$TEST_TMPDIR/cargo-home"
work="$TEST_TMPDIR/workspace"
mkdir -p "$work"
cp -RL . "$work"
cd "$work"
exec "$tool" "$@"
