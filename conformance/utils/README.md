# Conformance utilities

Unified v2 is the active conformance workflow. Deprecated toolcalling batch, stream, batch-on-stream, and Reasoning runners, generators, renderers, and tests are retired. The retired corpora and archive shards are removed. Unified capture YAML remains unchanged. Dynamo v1 observations captured against Unified requests remain selectable comparisons; they do not reactivate the deprecated test corpus.

Latest YAML and authored `inputs_and_golden.yaml` live under `conformance/fixtures-unified-v2/families/<family>/`. Follow [Latest captures and retained history](../README.md#latest-captures-and-retained-history) for native v2, sealed peer and v1 formats, and the history policy. Latest generation and parser tests require no historical reads or network access.

## Check changes

Run commands from the repository root:

```bash
cargo test --locked -p dynamo-parsers-v2 --lib
conformance/utils/check.sh dynamo
node --test conformance/viewer/*.test.js
python3 -m pytest conformance/utils/tests
```

The six Node suites cover values, data/transport, resources/request bindings, model/comparison, presentation, and startup/selection. Python owns capture, storage, publication, and real Chromium integration. Its shared Node bridge runs each suite once. Chromium checks selection, comparison, reload, phase display, downloads, and offline behavior; pure model assertions stay in Node.

Structural-tag cases require the pinned CPU verifier from `structural-tag-requirements.in`. Set `CONFORMANCE_GRAMMAR_PYTHON` to its interpreter when it differs from `python3`. The CI shard commands remain in `check.sh ci`; collection receipts reject missing or duplicate assignments.

`tools/rust.sh` owns the workspace Rust CI commands, so adding a check does not require editing workflow YAML. It prepares one job-local authored GOLDEN snapshot for parallel tests, retains comparison reports after test failures, and skips reporting when an earlier check prevented tests from running. Task durations appear in the job summary. The workflow owns runner setup, the compilation cache, and artifact upload.

## Generate and inspect the report

Follow [the report guide](../README.md#generate-the-latest-or-history-report). Install the locked viewer build dependency and build the publisher:

```bash
npm ci --prefix conformance/viewer --ignore-scripts
cargo build --locked --release -p conformance-publisher
target/release/conformance-publish --root . --output ../reports/latest --revision "$(git rev-parse HEAD)"
target/release/conformance-publish --root . --output ../reports/history --revision "$(git rev-parse HEAD)" --include-history
python3 -m http.server 8000 --directory ../reports/latest
```

Default output contains exactly one self-contained `index.html`. It embeds latest selections, styles, scripts, worker code, and original latest downloads. Full history is a user option to add JSON sidecars beside byte-identical HTML. The browser automatically discovers a matching history sidecar over HTTP; a missing sidecar leaves latest usable. Local-file viewing makes zero external reads.

The three capture slots compare selected results with independently authored GOLDEN. None adds no rows; missing measurements remain explicit. Delayed reads cannot repaint a newer selection. Raw views and downloads preserve original bytes, and Retry revalidates failed resources. Selected captures, theme, detailed view, orientation, and popup links persist in the URL.

Refresh the raw-checkout viewer catalog after source changes:

```bash
python3 conformance/utils/src/viewer_catalog.py
python3 conformance/utils/src/viewer_catalog.py --check
conformance/utils/check.sh status --model qwen3 --tab unified
```

Source catalogs and publication JSON are generated inputs and stay outside Git. The checkout viewer uses the development YAML reader; production excludes that reader and its dependency. Status reads the same model without rendering HTML. Empty/red selected results warn by default; pass `--require-green` for an explicit strict diagnostic. Invalid arguments or resource failures exit 2. `node conformance/viewer/qualification.js --help` lists status, snapshot, model, and marker qualification commands.

## Capture and retained evidence

For behavior changes, follow [Parser behavior changes and recorded YAML](../README.md#parser-behavior-changes-and-recorded-yaml). Author inputs and GOLDEN independently, recapture affected native Latest, replay it, and inspect the report. Peer and historical observations retain their original request and producer evidence.

Unified capture entrypoints are `src/capture_dynamo_versions.py`, `src/capture_peer_unified_versions.py`, and the engine-specific Unified adapters. Run their `--help` before use. Batch, stream, and jail-buffer identities remain distinct. Peer exceptions, unsupported APIs, missing source, and missing evidence remain explicit outcomes. The shared capture-stimulus owner validates request membership and normalized results; the peer adapter owns published-package compatibility.

Historical interpretation remains independent of publication. The migration owner retains distinct source-layout and snapshot conversions. Unified history resolution preserves sparse history, provenance, and exact source downloads. The retained Unified split scenarios keep their original IDs and frozen observations; the old archive-import writer is retired.

## OpenPI wire corpus

`src/openpi_cases.py` authors the request frames of `conformance/fixtures-openpi/inputs.jsonl` (standard library only; `--check` fails when the file is stale). `src/capture_openpi_vllm_omni.py` records what a vLLM-Omni release does with each frame into `vllm_omni.jsonl`, and with `--live WS_URL` also replays the safe subset against a running server and rewrites `server-frames.jsonl`. Run the capture with the interpreter of the environment that has that release; it needs no GPU. See [`../fixtures-openpi/README.md`](../fixtures-openpi/README.md).

## Source ownership and caching

Seven runtime owners cover application startup, exact values, data transport/cache, model/comparison, resources/request binding, presentation, and the worker. The DOM controller, detail renderer, and syntax colorizer stay separate in `src/assets/`. Three development-only modules provide checkout startup, YAML parsing, and its worker. `build.mjs` and `qualification.js` own build and Node qualification.

The publisher reuses a complete publication before staging. Otherwise it reuses validated family fragments and rebuilds envelopes and packs. `--cache-dir` selects the cache; the local default is `build/conformance-cache`. Warm conversion reuse, independent family invalidation, historical-only isolation, and corrupt-cache recovery are qualified separately. Renderer changes may rebuild presentation without reconverting captures. Generated sites and cache contents remain outside Git.

The stdlib-only version helper, sparse-checkout CI verifier, typed-value codec, capture transaction owner, and independent publication verifier retain separate boundaries. `report_capture_verification.py` publishes executed Rust comparison receipts as CI warnings/errors and a summary; missing or empty receipts fail. Production validates hashes, sizes, chunks, and reconstructed resources before displaying or downloading them. Historical source files and parser execution environments are never folded into the browser runtime.
