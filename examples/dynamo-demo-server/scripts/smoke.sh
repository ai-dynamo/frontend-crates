#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Smoke tests for dynamo-demo-server. Hits each HTTP endpoint and prints a one-line summary.
# Usage: scripts/smoke.sh [http://127.0.0.1:3000]

set -u
BASE="${1:-http://127.0.0.1:3000}"
PASS=0; FAIL=0

check() {
  local name="$1"; shift
  local body
  body=$(curl -fsS "$@" 2>&1) && {
    echo "  PASS  $name"
    PASS=$((PASS+1))
  } || {
    echo "  FAIL  $name"
    echo "        $body" | head -c 200
    echo
    FAIL=$((FAIL+1))
  }
}

echo "== $BASE =="

check "health" "$BASE/health"
check "ready" "$BASE/ready"
check "metrics" "$BASE/metrics"
check "models" "$BASE/v1/models"

check "chat completions" -H 'Content-Type: application/json' -X POST "$BASE/v1/chat/completions" \
  -d '{"model":"echo","messages":[{"role":"user","content":"hello"}]}'

check "chat completions (stream)" -H 'Content-Type: application/json' -X POST "$BASE/v1/chat/completions" \
  -d '{"model":"echo","messages":[{"role":"user","content":"hello"}],"stream":true}'

check "completions" -H 'Content-Type: application/json' -X POST "$BASE/v1/completions" \
  -d '{"model":"echo","prompt":"hello world"}'

check "anthropic messages" -H 'Content-Type: application/json' -X POST "$BASE/v1/messages" \
  -d '{"model":"echo","messages":[{"role":"user","content":"hello"}],"max_tokens":50}'

check "responses" -H 'Content-Type: application/json' -X POST "$BASE/v1/responses" \
  -d '{"model":"echo","input":"hello"}'

check "tool-parse (hermes)" -H 'Content-Type: application/json' -X POST "$BASE/v1/tool-parse" \
  -d '{"text":"<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"SF\"}}</tool_call>","parser":"hermes"}'

check "reasoning-parse (deepseek_r1)" -H 'Content-Type: application/json' -X POST "$BASE/v1/reasoning-parse" \
  -d '{"text":"<think>let me think</think>the answer is 42","parser":"deepseek_r1"}'

tok_code=$(curl -s -o /dev/null -w '%{http_code}' \
  -H 'Content-Type: application/json' -X POST "$BASE/v1/tokenize" \
  -d '{"text":"hello world"}')
case "$tok_code" in
  200) echo "  PASS  tokenize"; PASS=$((PASS+1)) ;;
  503) echo "  SKIP  tokenize (no tokenizer; start with --model or --tokenizer)" ;;
  *)   echo "  FAIL  tokenize (HTTP $tok_code)"; FAIL=$((FAIL+1)) ;;
esac

render_code=$(curl -s -o /dev/null -w '%{http_code}' \
  -H 'Content-Type: application/json' -X POST "$BASE/v1/render" \
  -d '{"model":"echo","messages":[{"role":"user","content":"hello"}]}')
case "$render_code" in
  200) echo "  PASS  render"; PASS=$((PASS+1)) ;;
  503) echo "  SKIP  render (no chat template; start with --model)" ;;
  *)   echo "  FAIL  render (HTTP $render_code)"; FAIL=$((FAIL+1)) ;;
esac

echo
echo "== $PASS passed, $FAIL failed =="
[ "$FAIL" -eq 0 ]
