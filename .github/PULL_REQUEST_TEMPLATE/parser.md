Use this template for changes that affect parser behavior, including changes outside `parsers/`.

## Overview

<!-- Describe the change, affected components/model families, and why it is needed. -->

## Details

<!-- Explain the implementation and link the related issue when required. -->

## Bug Fix Evidence

Parser bug fixes must complete all five subsections below before requesting review. Follow the [required PR description format](https://github.com/ai-dynamo/frontend-crates/blob/main/CONTRIBUTING.md#required-pr-description-format) and use the [minimal input/output examples](https://github.com/ai-dynamo/frontend-crates/blob/main/CONTRIBUTING.md#minimal-bug-fix-examples).

<!-- REQUIRED for bug fixes. Follow CONTRIBUTING.md#required-pr-description-format. For changes with no bug fix, replace this section's contents with "Not applicable" and the reason. -->

### 1. Minimal Sample Input

<!-- Paste a minimal concrete input, affected crate/version, and a runnable reproduction. For parser bugs, include raw model text, tools/schema, initialization/mode, and relevant chunk boundaries. -->

### 2. Buggy Output (Before)

<!-- Paste the actual incorrect output from the previous version for the input above. -->

### 3. Expected/Fixed Output (After)

<!-- Paste the expected output and actual output from the fixed version for the same input. Explain any remaining difference. -->

### 4. Unified Regression Cases

<!-- List new UNIFIED.* case IDs, meanings, applicable families, and grammar/mode exclusions. Show before/after with identical inputs, tools, initialization, chunks, and GOLDEN. For streaming timing, assert progress at the relevant pause. Follow the capture rules in AGENTS.md. -->

### 5. Visual Conformance Verification

<!-- Include changed native Latest YAML in this PR. Regenerate conformance/CONFORMANCE_v2.html and inspect it over HTTP. Record versions, families, case IDs, before/after results, and zero red or empty current Dynamo cells. Keep generated HTML/JSON out of Git. -->

## Validation

<!-- List commands and results, including conformance capture/status checks when applicable. Do not claim verification that was not performed. -->

## Where should the reviewer start?

<!-- List the main files to review. -->

See the [required PR description format](https://github.com/ai-dynamo/frontend-crates/blob/main/CONTRIBUTING.md#required-pr-description-format).
