#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

: "${BAZEL_HOST_TMP_PROBE:?CI must provide the host /tmp sentinel}"
command -v timeout >/dev/null

if [[ -e "$BAZEL_HOST_TMP_PROBE" ]]; then
    echo "linux-sandbox shares the host temporary directory" >&2
    exit 1
fi

private_tmp=$(mktemp /tmp/frontend-crates-private-tmp.XXXXXX)
rm -f "$private_tmp"

if timeout 5 bash -c 'exec 3<>/dev/tcp/github.com/443' 2>/dev/null; then
    echo "linux-sandbox can reach the network" >&2
    exit 1
fi

echo "linux-sandbox isolation canary passed"
