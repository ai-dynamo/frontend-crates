---
name: conformance-peer-capture
description: Capture a released vLLM or SGLang parser against the Unified conformance corpus, import the measured results, and publish a latest or full-history conformance report.
license: "Apache-2.0"
---

# Capture a peer release

## Measure and import

1. Read [the peer release capture and import guide](../../../conformance/README.md#capture-peer-releases-and-update-yaml) and [the utility guide](../../../conformance/utils/README.md#capture-and-retained-evidence). Confirm the release, implementation, modes, and family scope before running the documented entrypoints.
2. Freeze the authored requests and capture against the published package or exact release source. Use the peer runner for Python stream and batch. For vLLM Rust, use the engine-specific Unified adapter with the release's Rust source. Record the measured version, source or package identity, job bindings, and producer receipts. Keep Python stream, Python batch, and Rust stream results under their own identities.
3. Check case coverage and the actual outputs before importing. Keep parser errors, unsupported requests, unavailable sources, and missing records explicit. Preserve authored inputs, independently authored GOLDEN, and retained observations. Use the staged import and transactional publication workflow in the capture guide for versioned YAML and the selected versionless snapshots.
4. Run the relevant adapter, importer, and corpus checks from [the utility guide](../../../conformance/utils/README.md#check-changes). Report what was measured locally and what the stored-capture checks verified.

## Publish and verify the report

Generate the report from the final candidate revision in a separate output directory using [the publisher commands](../../../conformance/README.md#generate-the-latest-or-history-report). Keep generated HTML and sidecars out of commits unless the task explicitly requests them.

- **Default publication.** Copy the self-contained `index.html` to `<worktree>/conformance/CONFORMANCE_v2.html`.
- **Full history (`--include-history`).** Install the generated `conformance/CONFORMANCE_v2.html`, `conformance/viewer-data/`, `conformance/viewer-resolved-catalog.json.gz`, and `conformance/viewer-publication.json` from the same run as one publication, preserving their paths relative to the served root. Use the publisher's nested HTML for the `conformance/` URL. The root `index.html` lacks the nested base URL and resolves sidecar requests to the wrong directory when placed there.

Before sharing a history link, fetch the served manifest and confirm `generation_mode` is `history` and `source_commit_sha` matches the expected revision. Resolve every descriptor path referenced by the HTML against its base URL and verify that each returns HTTP 200. If the generated output leaves any descriptor unserved, report a publisher defect with the affected paths. Do not write embedded payloads out by hand.

Open the exact `<report-url>` in a browser, select the captured release and at least one older retained release per implementation, and verify the result table renders for each selection. Share the verified `CONFORMANCE_v2.html` URL with the relevant selections and state any missing history or failed checks.
