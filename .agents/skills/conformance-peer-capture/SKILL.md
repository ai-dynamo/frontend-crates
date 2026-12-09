---
name: conformance-peer-capture
description: Capture a released vLLM or SGLang parser against the Unified conformance corpus, import the measured results, and publish a latest or full-history conformance report.
license: "Apache-2.0"
---

# Capture a peer release

## Measure and import

Follow the [peer capture guide](../../../conformance/README.md#capture-peer-releases-and-update-yaml) and [retained evidence guide](../../../conformance/utils/README.md#capture-and-retained-evidence). For vLLM Rust, run [the Unified adapter](../../../conformance/utils/src/capture_vllm_rust_unified.py) against the exact release source. Keep Python stream, Python batch, and Rust stream as separate capture identities.

Keep producer evidence inside the capture YAML under the [repository capture rules](../../../AGENTS.md#conformance-captures). Run the [affected checks](../../../conformance/utils/README.md#check-changes) and use the [PR proof rules](../../../AGENTS.md#every-pr) when reporting what ran.

## Publish and verify the report

Run the [publisher](../../../conformance/README.md#generate-the-latest-or-history-report) for the final candidate. For full history, install `conformance/CONFORMANCE_v2.html`, `conformance/viewer-data/`, `conformance/viewer-resolved-catalog.json.gz`, and `conformance/viewer-publication.json` from the same run at their generated paths.

Use the publisher’s nested HTML at the `conformance/` URL. The root `index.html` lacks its base URL and requests sidecars from the wrong directory if moved there.

Fetch the served manifest for the exact report URL. Check `generation_mode: history`, the expected `source_commit_sha`, and HTTP 200 for descriptor URLs resolved from the HTML base. Open the report and verify the captured release and an older retained release for each implementation. Report any missing history or unserved descriptors.
