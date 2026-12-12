#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

: "${BAZEL_HOST_TMP_PROBE:?CI must provide the host /tmp sentinel}"
: "${BAZEL_CHECKOUT_PROBE:?CI must provide an undeclared absolute checkout path}"
: "${BAZEL_HOST_NETNS:?CI must provide the host network namespace}"

if [[ -e "$BAZEL_HOST_TMP_PROBE" ]]; then
    echo "linux-sandbox shares the host temporary directory" >&2
    exit 1
fi

if [[ "$BAZEL_CHECKOUT_PROBE" != /* ]]; then
    echo "checkout probe must be an absolute path" >&2
    exit 1
fi
if [[ -r "$BAZEL_CHECKOUT_PROBE" ]]; then
    echo "linux-sandbox can read an undeclared checkout file: $BAZEL_CHECKOUT_PROBE" >&2
    exit 1
fi

network_namespace=$(readlink /proc/self/ns/net)
if [[ "$network_namespace" == "$BAZEL_HOST_NETNS" ]]; then
    echo "linux-sandbox shares the host network namespace" >&2
    exit 1
fi

echo "linux-sandbox isolation canary passed"
