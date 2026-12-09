<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# conformance

Parser conformance fixtures, fixture-based Rust tests, and the browser-loaded Unified viewer for frontend-crates. The checkout root `index.html` reads the compact Unified catalog and selected versioned YAML over HTTP. Publication generates gzip-compressed typed JSON inputs and resolved captures in the site output; YAML remains authoritative, and raw-source links retain original YAML bytes. The full Unified catalog remains available to Node model checks.

## Active corpus and capture policy

All conformance cases, capture jobs, and reports use `UNIFIED.*`. The old batch, stream, batch-on-stream, and Reasoning corpora, archive shards, executors, and exclusive readers are removed. Dynamo v1 results measured against Unified requests remain selectable comparisons. Do not derive Unified GOLDEN expectations from recorded parser output.

Contributors edit parsers and independently authored inputs/GOLDEN, recapture affected latest Dynamo v2 snapshots, run tests, and generate the latest report. Capture changes use normal PR review. CI executes current native Dynamo v2 cases: differences from GOLDEN produce warnings; differences from recorded YAML fail. Generated publication JSON stays outside Git.

## OpenPI wire conformance (a separate corpus)

[`fixtures-openpi/`](fixtures-openpi/README.md) is a second, smaller corpus with its own rules. It checks the experimental OpenPI robot-policy decoder in `dynamo-protocols` against vLLM-Omni: authored binary request frames in `inputs.jsonl`, the recorded vLLM-Omni observation for each in `vllm_omni.jsonl` with the producer's version in its header, and a replay test, `tests/openpi_reference.rs`, that the workspace test suite runs. Its cases are MessagePack frames and its observations are a verdict plus four resolved request fields, so it does not use `UNIFIED.*` IDs, the Unified YAML schema, GOLDEN, or the Unified viewer. See the [optional OpenPI HTML report](fixtures-openpi/README.md#optional-html-report). The Unified rules in the rest of this document do not apply to it. Capture is manual: `utils/src/capture_openpi_vllm_omni.py`, run with the interpreter of an environment that has the vLLM-Omni release to record.

## Parser behavior changes and recorded YAML

Whenever a Rust change alters conformance behavior, update the affected latest conformance YAML in the same PR. Always. Include changed final output, argument values, event ordering, completion flags, per-chunk progress, recovery, errors, and support status. For current Dynamo v2, recapture the affected `fixtures-unified-v2/families/<family>/dynamo_v2.yaml` files from the changed source. Parser code, necessary regression cases, and these captures belong in the same delivered PR; regenerating HTML alone is insufficient. Commit/push approval for the fix covers its required YAML updates too. If that approval is absent, prepare the complete bundle and ask once; do not deliver only the code or present an unpushed bundle as the PR's current contents.

Run the existing strict replay before pre-merge delivery:

```bash
cargo test --locked -p dynamo-conformance-fixtures-v2 --test unified_render committed_dynamo_capture_matches_the_live_parsers
```

These family tests run current inputs through their registered native Dynamo v2 parser and compare live output with recorded latest YAML, including assembled events, per-chunk deltas, errors, and missing captures. The `rust` CI job invokes it through the workspace test suite. GOLDEN differences warn; differences from recorded latest output fail. CI can verify only the pushed head, so a green result on the previous head does not validate local Rust/YAML changes. Peer, v1, and historical captures retain their own producer evidence and are not executed by this native v2 replay.

Keep GOLDEN independently authored and justified; do not copy an incorrect parser result into it. Preserve historical and peer observations when updating latest captures. If a Rust edit does not change observable conformance behavior, establish that with replay rather than changing YAML merely to create a diff.

## Latest captures and retained history

### Legacy family history

History generation includes the registered v1 families that have no latest native v2 capture, including Hermes, Llama 3 JSON, Qwen 2.5, Mistral, Phi-4, Jamba, and Pythonic. Their existing spec-derived Unified scenarios use the published `dynamo-parsers` API in separate direct-batch and jail-buffer histories. Release reconciliation captures the newest stable, non-yanked v1 release from 11.0.0 onward. Only that release remains selectable in the modern v1 range; a newer capture replaces the previous selection. The v1 release picker defaults to Latest and offers one choice per captured historical major: 10.x, 9.x, 5.x, and 3.x. Latest reads only the complete versionless YAML. Each historical choice uses each family’s newest measured stable release for the selected direct or jail mode, so 10.x can show GPT-OSS at 10.0.1 alongside Qwen3 at 10.2.2; result details show the exact source version. When a family's only retained evidence for the major and mode is unavailable, the viewer shows that evidence. Every v1 selection retains all applicable authored inputs and GOLDEN, including families without a capture for that major. Missing captures display “No capture for this major”, separately from recorded unsupported requests and cases that do not apply to a family. Latest native v2 selections retain their existing family scope. Unsupported initialization and missing parser registrations remain explicit unavailable observations. These captures do not convert a family to UnifiedParser or change the deprecated TOOLCALLING corpus.

### Latest v1 replay

Latest v1 uses the same authored Unified requests and independent GOLDEN as native v2. Applicability follows the native grammar and request, including families with no v2 parser. The direct-batch and jail-buffer modes retain separate final fields, raw arguments, parser errors, and unsupported outcomes; batch observations have no synthetic chunk deltas. Missing records and producer build failures fail verification. GOLDEN disagreements remain visible.

`test_latest_v1_replay_matches_committed_yaml` runs on pushes to `main` and pull-request mirrors unless a mirror verifies a completed successful fixture job with identical replay inputs. In that case, the mirror records an intentional skip, so a green fixtures job can rely on the earlier replay result with the same test coverage. Pushes to `main` always run the full replay. To run it directly against the checksum-pinned published release selected by the versionless YAML:

```bash
python3 conformance/utils/src/replay_latest.py --root . --work /path/to/new-replay-directory
```

The runner builds one published producer per mode, freezes every family request, and compares the measured results with that mode's sealed Latest YAML. It validates the complete case set, request binding, producer identity, final output, errors, and support status. Raw arguments stay unchanged in captures; replay compares JSON argument values through the shared exact-number comparator, ignoring object key order and JSON formatting while preserving string whitespace, types, call order, and text. Stream deltas remain exact. It reads no historical capture YAML or archives. The workspace v1 crate is a separate source and does not stand in for the selected published package. Native v2 continues using the strict replay command above.

### Normalized current YAML

Current authored cases and latest captures use `schema_version: 3`. This number identifies the storage format. Parser release versions belong to captured observations. Authored files have one `family` header and no GOLDEN producer/version label.

Each family's `inputs_and_golden.yaml` owns frozen `requests` keyed by their complete request SHA-256, reusable ordered `tools` lists, explicit `request_defaults`, and `cases`. Cases reference their request and contain one GOLDEN event list. Default active lifecycle, empty policy/alias lists, and a scenario equal to the case key may be omitted. Older requests needed by current peer observations remain in the frozen library when an authored case changes. Readers resolve definitions and verify request digests before using them.

A request stores its input once. `chunk_sizes` records Unicode scalar counts in delivery order, including zero-length chunks; `finish_step: true` adds the recorder's terminal row. Readers require the sizes to cover the complete input. Literal finish-marker text inside the input remains part of its counted chunks. Author ordinary input/output cases with one whole-input chunk. Add an explicit multi-chunk schedule only when the case tests an observable streaming boundary, intermediate progress, or terminal ordering; describe why each pause is needed. Keep exhaustive fragmentation in the separate split-point tests, rather than making ordinary report inputs character-by-character streams. Exceptional schedules retain explicit `chunks`, and non-string YAML chunk values retain their complete mappings. Initialization overrides replace the complete default initialization object.

Latest capture files share immutable request definitions with their family file. They store origins, producers and record contexts once, select common references through `record_defaults`, and retain explicit exceptions. Record contexts are complete replacements. Observations retain final output, every chunk delta, completion metadata, errors and unavailable results. Repeated recaptures keep previous evidence in `verified_recaptures`; each archive entry retains its own result, request, producer receipt and resolution. Python selection, history validation and execution-manifest conversion validate this archive even when no active recapture is present. Archived requests and producer versions may differ from the current selection. Selection versions remain separate from the actual producer identity. Native unpublished refreshes preserve prior observations, requests, and producer identities while selecting fresh execution through verified recapture metadata. When replay matches the original observation, the new producer is recorded in the snapshot provenance and the original record is retained as-is. Changed observations carry a supplemental result. Repeated refreshes archive the previous supplemental capture when replacing it. A changed request, missing case, stale producer, concurrent store mutation, or unsupported root execution proof is rejected before publication. This latest-only path does not consult retained history to authorize replacement.

Python, native Rust and browser readers expand the format into the existing validated case/observation model. Historical captures retain their resolved requests, observations, source identities, and execution receipts through the shared delta writer; compatibility readers continue accepting complete snapshots and existing archives. To normalize current files or check that their representation is canonical, run:

```bash
python3 conformance/utils/src/normalize_current.py --root .
python3 conformance/utils/src/normalize_current.py --root . --check
```

### Model-bound token input

Ergo uses the same family files, request hashes, captures and report as the text
families. Its requests declare `init.model_context` with `kind: ergo`,
`input_mode: admitted_pieces`, the seven named framing/EOS token IDs in `protocol`,
and an explicit `parse_tool_calls` boolean. Every data chunk carries aligned,
nonempty `token_ids` and `admitted_pieces` arrays. Each admitted piece is a string
or null; `delta_text` is the concatenation of non-null pieces. A CONTROL ID may
carry bytes released before its boundary. The optional explicit finish row has
only `delta_text: ‹finish›`; an ordinary token spelling that text remains input.

These fixtures exercise the production parser's post-decoder interface. Framing
IDs are explicit protocol identities; ordinary IDs are synthetic opaque values.
For example, the stop-prefix case supplies already-admitted `b` beside retained
ID 35791; it verifies that the parser cannot reconstruct `boxes`, and does not
claim to execute a stop matcher. Tokenizer and frontend stop matching have their
own unit/integration tests. Printable `<ctrlN>` text is never converted to a
CONTROL token by the conformance runner.

Context, exact token IDs, null versus empty pieces, and chunk boundaries are part
of the request identity and capture binding. The existing viewer displays them
beside admitted text and uses the same assembled reasoning/text/tool-call output
contract. Existing text requests retain their defaults and identities. Shared
Ergo scenarios use the existing numeric groups; admitted-protocol cases appear
in the named Ergo section. Peer results remain unavailable until measured.

### Historical back-captures

Routine parser changes do not require rerunning every historical version. Release reconciliation keeps only the newest stable v1 release from 11.0.0 onward, archives the newest captured stable v1 release for each represented major from 3.x through 10.x, captures only the newest stable v2 release, and retains every captured v2 release. Retained v1 requests, observations, and producer receipts remain in their archives; superseded 11.x selections are retired. Capture the current candidate; use a relevant baseline when needed to demonstrate a before/after change. State which versions actually ran and leave uncaptured results explicitly unmeasured. Preserve existing historical inputs, observations, and provenance; never label current output as an older parser result.


The earlier implementation scope and acceptance checks are in [`../docs/CONFORMANCE-LATEST-PLAN.md`](../docs/CONFORMANCE-LATEST-PLAN.md). Versionless latest observations live beside retained captures at `fixtures-unified-v2/families/<family>/<implementation>.yaml`. Batch and jail variants remain separate implementations. Authored cases and their frozen request library stay in each family's `inputs_and_golden.yaml`.

Historical release files remain selectable at their original paths. The initial checkpoint stores complete historical records; subsequent checkpoints store changes in requests, observations, membership, provenance, and source lineage. Separate sealed execution receipts establish which release actually ran even when no observation payload changed. Versionless current snapshots remain complete and load without reading history. Current authored requests and GOLDEN retain their values through migration. The legacy batch, stream, batch-on-stream, and Reasoning fixture archives and their exclusive consumers are removed; no backfill is needed. Historical versioned Unified captures and authored requests/GOLDEN retain their existing bytes and paths. Versioned capture removal, historical moves, and archive expansion remain separate work.

Each latest capture contains complete observation records and resolves sealed request references through its current family file. These files require no historical parent. All selectable conformance versions and capture filenames use plain version numbers, including local candidates and published latest/history reports. Source hashes and Git revisions belong only in provenance metadata; they must never appear as version suffixes or selectable versions. The writer, source readers, native publisher, browser model, and publication qualification reject such selections. `capture_selection` identifies the latest selection separately from the producer provenance in each record. Local parser outputs are re-captured from current code. Peer outputs retain their recorded producer versions; selecting an older observation does not mean it was measured again.

### Capture peer releases and update YAML

Peer captures are produced manually by replaying the authored family inputs through the published vLLM and SGLang parser packages in Docker, in both stream and batch modes. This runs the parsers directly; it does not serve a model or generate model responses. From the repository root, with the conformance Python dependencies, Docker, and dependency images installed, run:

```bash
python3 conformance/utils/src/capture_peer_unified_versions.py \
  --work /path/to/new-output-directory \
  --versions 0.31.0 0.32.0 0.5.22 0.5.23 \
  --mode all
```

The work directory must not already exist. The runner freezes the authored requests for every registered family, executes hash-verified published parser packages, and retains the image IDs, source hashes, producer receipts, and logs. `--vllm-image` and `--sglang-image` can select installed dependency images; the measured parser version comes from the frozen published package. Unsupported combinations remain explicit unavailable results.

`dynamo_sglang_python` measures Dynamo's SGLang chat processor (`--dyn-chat-processor sglang`), which wraps SGLang's detectors in its own post-processing. Its targets live in [`dynamo-sglang-capture-inventory.yaml`](dynamo-sglang-capture-inventory.yaml), which pins each `ai-dynamo` release to its Linux amd64 SGLang runtime image and installed SGLang version. The capture receipt records the resolved image ID and the SGLang version read inside that image. The `dynamo` package comes from the hash-verified `ai-dynamo` wheel. Each authored chunk becomes one synthetic token that the published `process_output` decodes, so stream mode only. Select it with `--inventory conformance/dynamo-sglang-capture-inventory.yaml --mode stream`; `--dynamo-sglang-image` accepts another local reference to the same pinned image. In the viewer it is an opt-in Dynamo column; the Rust parser stays the default.

Results are saved as `captures/<implementation>-<version>/<family>.json` beneath the work directory. Stream implementations are `vllm_python`, `sglang_python`, and `dynamo_sglang_python`. Only vLLM and raw SGLang have `_batch` variants. Each JSON file contains `results` keyed by case ID and a `provenance` receipt. For example:

```bash
jq '.results["UNIFIED.prefilled_reasoning_then_text.minimax_m3"].assembled' \
  /path/to/new-output-directory/captures/vllm_python-0.32.0/minimax_m3.json
jq '.results["UNIFIED.tool_only.minimax_m3"].batch_final' \
  /path/to/new-output-directory/captures/vllm_python_batch-0.32.0/minimax_m3.json
```

The first command shows the ordered reasoning/text/tool events; the second shows the batch parser's final reasoning, text, and tool-call fields. The full stream record also retains per-chunk output. The report's Unsupported cases count covers displayed cases. The raw capture also retains unavailable records for families excluded from that view because the selected capture has no applicable parser for them.

Capture and YAML import are separate steps. These releases were imported using the `import_capture` and `import_capture_groups` APIs in `utils/src/import_peer_unified.py`, against a staging copy of the versioned store. The importer checks the frozen request and producer receipts and retains existing observations when adding verified recaptures. The selected newest snapshots were then written to versionless `<implementation>.yaml`, normalized to schema 3, validated, and published with the changed versioned YAML through the transactional store writer. The capture command alone does not update YAML. MiniMax uses `thinking_mode="enabled"` for prefilled Reasoning and `"adaptive"` for ordinary and Response starts. A full family recapture refreshes every selected record's execution receipt; older observations and receipts remain retained. The importer is a versioned-history API; do not point it directly at the mixed current/history store, and its standalone `--bundle` CLI expects a different manifest format from this runner.

CI replays current native Dynamo v2 cases and validates the stored peer captures, history, and report; peer recapture is manual. Follow [Generate the latest or history report](#generate-the-latest-or-history-report) to inspect imported results in the browser. The [public Unified viewer](https://ai-dynamo.org/frontend-crates/?tab=tab-unified) shows published captures; use a local report or the PR's validated publication artifact for unmerged captures.

### Prepare GOLDEN and refresh latest Dynamo v2 observations

Run from the repository root after installing the conformance Python dependencies. Before implementation, declare the family and markers in `conformance/utils/src/parser_families.yaml`, author scenarios in `conformance/utils/src/gen_unified_golden.py`, and assign stable IDs in `conformance/utils/src/unified_taxonomy.py`. Generate independent review specs without invoking a parser:

```bash
python3 conformance/utils/src/gen_unified_golden.py
```

Review `conformance/unified/golden_spec/<golden_spec>` using the filename declared for the family in the registry. For a completely new family, author its initial schema-3 `conformance/fixtures-unified-v2/families/<family>/inputs_and_golden.yaml` independently as well; use existing family documents and the normalized current YAML schema above as the storage contract. The registry does not create that canonical file. For additional native-profile cases in an existing family, this command appends authored cases without replacing old requests or expected outputs:

```bash
python3 conformance/utils/src/explode_unified_fixtures.py --authored-inputs
```

That append mode is not a new-family bootstrap and does not update an existing case's GOLDEN. Review both generated specs and canonical inputs/GOLDEN, resolve differences with a documented reason, and obtain human approval before implementing the parser. Do not use observed parser output to define the expected result.

After implementation, use the maintained workflow to capture current Dynamo v2 output, package observations, validate the store, and run shared v2 checks:

```bash
bash conformance/utils/regenerate_unified.sh
```

This command writes generated files and may update authored inputs and current capture YAML; inspect the complete diff before staging. It executes current v2 code, not historical versions. Preserve existing observations and their provenance; historical backfills and new v1 captures are outside this workflow. A failed command remains a failed check even if an intermediate capture or report was produced. Then [generate the latest report](#generate-the-latest-or-history-report) and visually compare the affected cases against reviewed GOLDEN.

### Generate the latest or history report

Build the Rust publisher and install the viewer's locked npm build dependency. Generate each report into its own output directory:

```bash
cargo build --locked --release -p conformance-publisher
npm ci --prefix conformance/viewer
target/release/conformance-publish --root . --output ../reports/latest --revision "$(git rev-parse HEAD)"
target/release/conformance-publish --root . --output ../reports/history --revision "$(git rev-parse HEAD)" --include-history
```

Default generation reads authored inputs and versionless latest YAML only. `--include-history` adds historical selections from the unchanged Unified versioned YAML at its current paths. `--history-source <directory>` selects an alternate dataset and requires `--include-history`. Latest and history use the same HTML template and JavaScript; their generated catalogs determine which releases and comparisons are available. Historical captures with recorded results remain selectable even when they used the Combined parser path; the current native family list bounds the displayed rows. Muse Spark message start/end events and commentary/final phases remain visible in both assembled output and per-chunk details. Default publication contains exactly one self-contained `index.html`, with no required JSON, JavaScript, CSS, fonts, or other files. Full history adds optional JSON sidecars beside the same HTML. Copy the default `index.html` to `conformance/CONFORMANCE_v2.html` to refresh the local reader-facing report; it can be moved or opened offline without companion files.

While results or history JSON load, a centered popup names the data being loaded and a gray backdrop blocks page interaction. The loading popup stays hidden when another dialog, capture dropdown, or result popup is open, and returns after it closes only if loading is still pending. The completed table stays in place. The popup closes after loading succeeds or fails; failed selection loads keep the previous results and offer Retry. If the deployed transport has changed, the report reloads once with the current URL and capture selection.

Reuse a valid complete-publication cache before source staging. On a miss, restore compatible converted fragments before assembly. Historical YAML conversion runs only for explicit history generation when matching JSON is missing, incompatible, or corrupt. Cache admission checks source and payload hashes. Conversion identities are independent of commit metadata, renderer changes, and physical relocation; final envelopes and presentation may be rebuilt. Generated JSON, HTML, assets, and caches stay outside Git.

### Current parser tests and qualification

Current native tests discover versionless latest files through the shared resolver and materialize only those complete snapshots plus authored inputs. They do not sort or open historical captures and require no network access. Use `extract_fixtures.py --include-history` for retained historical fixtures, or supply `--history-source` for an alternate dataset.

Local generation remains latest-only by default. Every CI run, including PR mirrors and manual runs, generates and qualifies full history with exhaustive coverage. The same publication mode runs before merge and on `main`; a latest-only artifact cannot pass the publication gate. Publication identification freezes parser source identity, release-tag context, and generation mode in the sealed source-catalog artifact. Generation, cache admission, and qualification use that context while checking current source bytes and catalog freshness. Qualification covers cold and warm cache equivalence, independent family conversion, corrupt-entry recovery, and Chromium release selection, comparison, reload, and downloads. Latest generation must leave capture YAML unchanged and work when historical access and network sockets are denied.

## One case per column

Each active case has one scenario, one request object, and one GOLDEN mapping containing one ordered `assembled` event list. A list may contain zero events, several tool calls, or reasoning and text; these remain one test of the same request. Native input spelling and tool schemas may differ across families, and different producer versions may have separate observations of that request.

A different input, initialization, schema, chunk schedule, or oracle needs a distinct scenario and ID. Nested case/variant lists, multiple request objects, extra GOLDEN alternatives, duplicate active scenarios, and aliases belonging to another scenario are invalid. Python store loading, browser YAML/JSON loading, and native publication enforce this contract; native conversion-cache admission repeats the same source validation. Publication cannot bypass the checks by restoring a sealed but semantically invalid cache entry.

The shared table constructor validates the exact case/column set against a snapshot of validated authored inputs. It rejects hidden, extra, duplicate, or aggregated columns, a mismatched cell ID, changed input/oracle, or a missing family row. Case-schema differences across families remain attached to that single case. Qualification and browser tests exercise these production guards with invalid mutations, including old and current popup URLs.

Group 7 is `7-tool-argument-interpretation`. Its subsections and case IDs use the shared `7-tool-argument-*` prefixes for text preservation, numeric precision, declared types, nullability, constants, unions/intersections, and schema references. For example, `UNIFIED.7-tool-argument-constants-const_array_allof` identifies one case. Previous descriptive and numeric IDs remain aliases; requests, GOLDEN, and historical capture observations are not rewritten by a naming migration.

## Case applicability

A case or rendered column that is applicable to only one parser family must NEVER appear in a generic section. Put it in a named family-specific section, including after variant aggregation. Before classifying a case as family-specific, inspect every registered family and add native inputs and independent expected outputs wherever the behavior applies. Missing captures do not make an applicable family inapplicable; retain them as missing evidence. Preserve published case IDs when changing display placement.

Before adding a conformance case, inspect every registered family. Always evaluate every new or existing single-family case against every registered family when adding, changing, or reviewing it. Determine whether the behavior can be expressed in another family's native grammar and request mode. If it can, author inputs and expected outputs for every applicable family and place the case in a shared section. If it cannot, document the grammar or mode limitation and move the case into a named family-specific test section. Discovering a bug in one family does not justify limiting coverage to that family. Use numeric Unified groups for shared behaviors; preserve published IDs when changing display placement. List every newly added conformance ID, its meaning, applicable families, and intentional exclusions in the PR description.

## Ownership

New conformance cases use the Unified request and GOLDEN schema. Retained v1 major-checkpoint comparisons replay those authored requests through the shared direct-batch and jail-buffer capture adapters. Do not restore cases in the deprecated TOOLCALLING corpus or bring back the retired batch, stream, batch-on-stream, Reasoning, or jail-buffer test suites and renderers. The default report displays only Unified; selecting a retained v1 checkpoint can include registered legacy families that have no native v2 implementation. Existing Dynamo v1 observations measured against Unified requests remain available as historical comparisons in the Unified viewer.

Parser v1/v2 terminology, migration steps, and fixture ownership are documented in [`../docs/PARSERS-V2-MIGRATION-PLAN.md`](../docs/PARSERS-V2-MIGRATION-PLAN.md). New streaming parser authors should also read [`../parsers/v2/README.md`](../parsers/v2/README.md); it explains the vLLM-shaped Rust parser contract, the v2 fixture schema, and the authored Unified inputs and capture files to add. This README covers conformance layout, browser resources, and test commands.

## Parser paths and modes (universal convention)

- **Implementation generation:** `dynamo_v1` means the `dynamo-parsers` batch implementation, used for plain batch and jail+batch. `dynamo_v2` means the `dynamo-parsers-v2` implementation crate, which contains both non-Unified incremental parsers and Unified parsers.
- **Conformance convention:** streaming v1 means the legacy, non-Unified stream and batch-on-stream corpora. Unified v2 means one parser owns the ordered reasoning, visible-text, and tool-call stream. The old corpus has been removed; both implementation generations are compared using Unified YAML.
- **Why the names changed:** the incremental parser was originally called `stream-v2` because it was intended to replace batch+jail. Unified later became a second v2 convention. Renaming the older corpus to streaming v1 removes that collision; it does not rename parser crates or implementation keys.
- **Runtime behavior today:** parser identities are configured on the deployed model. `DYN_ENABLE_EXPERIMENTAL_PARSERS_V2` enables both experimental routes; it does not choose one by itself. Routing checks Unified first: the exact `tool_call_parser=qwen3_coder` plus `reasoning_parser=qwen3` pair uses Qwen3 Unified when the flag is on. If no Unified pair matches, eligible `qwen3_coder` or `deepseek_v4` requests use the older non-Unified incremental parser. All remaining tool-parsing requests use batch+jail. DeepSeek V4.1 and Muse have separate Unified routes that do not depend on this flag. There is no general fallback chain after a selected parser fails.
- **Per-chunk cells show WHEN output reaches the consumer.** Streaming parsers emit whenever something is parseable, so their cells carry deltas at real chunk positions. The v1 jail bursts at end-of-call — its captures record emission order, not per-chunk timing — so its per-chunk cells stay `—` with a "(bursts at end of call; per-chunk timing not recorded)" header note, and its output appears only in the `assembled` row.
- The public report shows only Unified. Its three selected captures are compared against authored GOLDEN. The retired corpora are no longer shipped or read by capture tools or regression tests.

## Layout

```
conformance/
├── fixtures-manifest.json                         # pins the active fixture snapshot (sha256 per shard)
├── fixtures-unified-v2/families/<family>/<implementation>.yaml # complete latest observations
├── fixtures-unified-v2/families/                    # authored inputs and GOLDEN
├── fixtures-unified-v2/families/<family>/<implementation>-<version>.yaml # unchanged retained history
├── fixtures-openpi/                               # OpenPI wire frames, the vLLM-Omni capture, known differences
├── tests/*.rs                                     # Rust fixture tests (fixtures extracted from the store on first run)
└── utils/                                         # catalog, check, and capture helpers
```

`extract_fixtures.py` materializes latest YAML and authored inputs into `~/.cache/dynamo/conformance-fixtures/` for existing consumers. `--include-history` resolves the retained versioned YAML explicitly. Materialized compatibility layout:

```text
unified/inputs/<family>.yaml
unified/golden/<family>.yaml
unified/<implementation>-<version>/<family>.yaml
```

**Latest captures are complete current snapshots.** Each family/implementation/mode YAML contains its current records independently of historical parents. Latest records use `member` to download their supplied complete snapshot. Their record metadata retains the original producer, and the selection header identifies the selected release. Capture selectors display the recorded version number without a publication-status suffix; a newer crate release does not relabel an older capture. Historical records retain their original sparse source members; a newer selection label does not imply a new execution. Authored inputs and GOLDEN are contributor files. Contributors maintain recorded observations through the capture workflow and preserve historical request bindings. Routine latest changes require no historical backfill. `dynamo_v1` and `dynamo_v2` remain separate implementations.

Latest execution metadata and receipt bodies are inline in complete snapshots. Historical conversion follows the unchanged sparse records and caches resolved JSON fragments. Original YAML and evidence are never rewritten by generation or tests. Source catalog and published transport hashes continue to validate the bytes used by a publication.

## End-to-end test cases (a separate surface, kept elsewhere)

Everything under `conformance/` is HERMETIC: a fixed byte string goes into a parser and an exact event list comes out, with no model and no worker. There is a second, complementary surface — the **end-to-end test cases** — which sends real requests to a real Dynamo worker and checks the returned response. It has its own suite/category taxonomy (`reasoning` and `tool_calling` suites; `core` / `complex` / `history` / `tool_boundary` / `arguments_schema` / `parallel_lifecycle` categories), each case run in `stream` and `non-stream` mode, under two thinking-budget variants, at worker `--stream-interval` 20 and 1.

**That suite and its artifacts do not live in this repo.** Its cases arrive as a self-contained HTML report (e.g. `qwen36_pr163_test_cases.html`) whose `const REPORT` embeds every request, expectation and response; the per-case artifacts it names are files of the form `end-to-end case-<num>-<case>-<variant>.json` on whichever machine ran the harness.

The two surfaces answer different questions and neither replaces the other, so where a hermetic case has an e2e counterpart it carries an `End-to-end:` tag naming it. **Those tags and the full artifact index are maintained in ONE place — `utils/lib/parsers/UNIFIED_CASES.md` ("End-to-end test cases" and "Artifact index").** Do not copy the mapping into another doc; a second copy drifts, and `utils/tests/test_unified_taxonomy_covers_corpus.py` only pins the two that already exist.

Per-case tagging currently covers the UNIFIED surface only. The reasoning and tool-calling case docs below have no e2e tags yet — that mapping has not been worked out, and an untagged case means "not yet mapped", not "no e2e coverage".

## Browser Viewer

The independent YAML reader is vendored as one ESM bundle from the exact `yaml@2.8.1` dependency pinned by the viewer lockfile. Run `npm ci --prefix conformance/viewer`, then `npm run vendor:yaml --prefix conformance/viewer` to reproduce it; retain its adjacent license. This reader supports development and independent qualification and is excluded from production HTML.


Capture changes update the selectors and URL immediately. The displayed table, legend, and open popup keep showing the previous captures until the replacement is ready. Loading and failure messages leave those results usable; capture-card totals stay hidden until the requested selection succeeds. Retry repeats the requested selection. A transport failure checks for a newer deployed catalog and reloads once when its transport revision changed, preserving the complete URL. If a stale HTML response or blocked session storage prevents safe automatic recovery, the notice offers Reload report. Failures against the same transport revision retain the integrity error and Retry. A successful replacement preserves filters, Vertical/Detailed state, scrolling, and an open popup when its case still exists.

The report contains one Unified comparison matrix without a tab strip. Three engine cards retain the current capture defaults: latest Dynamo v2 Rust Unified in slot 1, with slots 2 and 3 empty. Select Dynamo, SGLang, or vLLM in any slot; slots 2 and 3 also offer None. Different versions or modes of one engine may occupy separate slots, and a capture cannot occupy two slots. Explicit capture links retain their requested versions, including older patch releases. GOLDEN remains the fixed oracle.

Each selected card shows a segmented status bar and labeled nonzero outcome counts. The report has no parser percentage, aggregate score, ranking, or better-parser label. Matches GOLDEN, documented differences, disagreements, parser errors, markup leaks, missing captures, unsupported cases, blocked sources, expected errors, and unavailable GOLDEN remain separate outcomes. Each applicable underlying case is counted once per family and capture, as an individual case. Orientation does not change totals.

### Outcome colors and focus filters

The status palette is part of the conformance GUI contract. Apply the same meaning to matrix segments, legends, capture-card counts, and status bars in both orientations and both themes. A difference from GOLDEN must remain distinguishable from leaked markup and a parser failure; do not collapse these outcomes into one failure color.

| GUI outcome | Meaning | Light theme | Dark theme |
| --- | --- | --- | --- |
| Matches GOLDEN | Observed output matches the independently authored expected result | Green `#3fa34d` | Green `#3f9e4c` |
| Different than GOLDEN | Parsed output differs from GOLDEN without a more specific error, leak, or documented-difference classification | Yellow `#f0a92a` | Yellow `#d9952a` |
| Markup leaks | Control markup is incorrectly present in reasoning or visible text | Red `#e0484b` | Red `#d9474a` |
| Parser errors | Unexpected parser exception or parsing failure | Purple `#9b4fd6` | Purple `#a465dc` |
| Expected errors | The fixture records an expected error rather than ordinary parsed output | Dark purple `#7353ba` | Dark purple `#8768d0` |
| Documented differences | A mismatch has an explicit matching intentional-difference explanation | Blue `#7fa8e8` | Blue `#5b86c9` |

Missing captures use an outlined empty swatch; unsupported cases use a gray hatch; blocked sources and unavailable GOLDEN use their labeled neutral styles. A dash means the case is not applicable to that family and is excluded from applicable result counts. These outcomes must not be colored as parser errors. The labels, popup details, and accessibility descriptions retain each outcome's meaning so color is not the only indication. Muted passing segments in a focused view still mean Matches GOLDEN.

**All** shows every outcome within the search and selected categories. **Different than GOLDEN** selects ordinary disagreements, not parser errors or markup leaks. **Errors** selects unexpected parser errors and markup leaks, excluding expected errors, documented differences, missing captures, and unsupported cases. **Difference**, when offered for multiple captures, compares the selected parsers with one another; it is independent of agreement with GOLDEN. Focus filtering does not redefine an outcome's color or the capture-card totals.

Argument LEAK detection decodes each tool call's JSON arguments and inspects string values recursively. A registered marker is a leak when its occurrence count exceeds GOLDEN at the same occurrence of a named tool and argument path. Markers already expected at that path remain literal data; ordinary argument differences remain yellow and parser errors remain purple.

The palette owner is `utils/src/assets/conformance.css`; `viewer/model.js` classifies outcomes, `viewer/comparison.js` applies focus filters, and `viewer/viewer.css` maps status classes onto the palette. Coverage-only work preserves these meanings, colors, and filters unless the user explicitly requests a GUI behavior change. Review the complete branch diff against the actual base, including combined merge diffs, to catch presentation changes introduced during integration.

Changes to this contract require updated documentation and independent browser assertions. `test_status_palette_preserves_distinct_outcome_meanings` in [test_browser_viewer.py](utils/tests/test_browser_viewer.py) pins yellow disagreements, red leaks, and purple parser errors in both themes and both global/Unified scopes. The existing `test_selected_capture_family_union_and_box_spacing` checks rendered cell/legend agreement in both orientations. Keep both: agreement between a cell and its legend cannot catch both being recolored incorrectly. A palette regression must fail when disagreements are assigned the leak color; expected colors must not be derived from the CSS under test. Filter semantics are checked separately in [comparison.test.js](viewer/comparison.test.js).

The toolbar starts with Split cells, All focus, all categories enabled, and empty search. Search and category selection update the matrix and card counts together. All, Different than GOLDEN, Difference when available, and Errors are mutually exclusive focus toggle buttons. All is selected by default; selecting a filter removes case and model axes without matching selected-capture results, and selecting the active filter again returns to All. Clicking All shows every result. Empty category headings disappear. Split cells retain all selected capture segments, while stacked layouts also remove capture/model axes without matches. Capture-card totals stay based on search and categories. Filter availability is determined before focus filtering; unavailable filters are disabled, and a selection that invalidates the active filter returns to All. Vertical case names use a wider label column and wrap within two lines, including long underscore-separated names; the label stays sticky on wide screens and wrapped lines use a hanging indent. The layout switch appears only with two or more selected captures: Stacked columns in Vertical mode and Stacked rows horizontally. Stacked columns fit the result marks and their padding, and stacked rows use compact parser/version labels and tighter vertical padding. Full capture descriptions remain in the header hover text and accessibility labels. Thicker boundaries separate model families in both stacked layouts, with font-relative space on both sides of each boundary while parser results within a family remain compact.

Search uses implicit AND between words, explicit AND/OR, quoted whole-word phrases, parenthesized groups, and minus exclusions. Recognized model-family prefixes select those families; other words match case names and category headings across all families. For example, `beam (guided decoding OR TC)` selects Beam and the Guided Decoding or TC cases; `TC Trun` selects the truncation category across all families. Spaces within a recognized family name are joined, so `deep seek` matches DeepSeek. Use `parser:` (or `model:`) to require a family match, `col:` for case/category names, and `description:` for case descriptions. Bare words match word prefixes, while quoted phrases require whole words. Invalid syntax keeps the last valid filter visible and explains the error.

Typing a displayed numeric reference such as `7-17` resolves it to that report's stable descriptive case ID in the shared URL. Enter, blur, or a following separator also expands the search field. Numeric references themselves are not searched as case text: later reports can renumber columns while the descriptive URL keeps selecting the same case. An unknown numeric reference shows a notice and no matching cases. Categories with no matching cases disappear from the matrix; the Categories menu retains every category so a disabled category can be restored. Category headings also toggle their cases directly.

Both orientations keep result columns compact, with more spacing between Vertical model headings. Horizontal case headings use compact `<group>-<number>` references, with the full name on hover. Detailed shows test names and descriptions below the matrix; it adds no text inside the colored result boxes. The legend below the matrix shows only outcomes present in the displayed cells. The page owns scrolling on both axes, with sticky headers retaining context. Click a case or result, or use Enter/Space, to open the shared centered popup; Escape or its close button closes it. Popups fit the visible viewport and retain schemas, source links, capture provenance, stream chunks, GOLDEN, and the single case identity. Shared popup URLs restore the selection after reload.

New links open in Vertical mode. Explicit `vertical=0`, `vertical=false`, `transpose=0`, or `transpose=false` keeps horizontal mode; `vertical` takes precedence over its `transpose` alias. Shared URLs preserve ordered captures, categories, layout, focus, search, and orientation. Reset restores the defaults. The linked 12-character SHA appears once on the second line below the heading and identifies the current publication source; its link and accessible label contain the full SHA. The original generation commit remains available on that line's hover. Startup metadata carries `source_commit_sha` independently of catalog hashes and optional generation records. Cache reuse updates the source identity and retains the original generation identity. Missing generation sidecars do not remove the source SHA or create a generation timestamp.

The matrix retains compact Unified `<group>-<number>` headings. Numbers start at 1 within each group in report order: behavior sections first, then alphabetical descriptions. DeepSeek V4 and V4.1 use `ds4` and `ds41` as compact prefixes. Popups retain full descriptive labels, compact references, and the single canonical case ID. Display labels do not change stored case IDs or historical references.

Case-group headings align left in both orientations. Header and result popups show the full descriptive label followed by the compact reference in parentheses, with its number small and gray. Canonical IDs remain available on the popup heading hover; previous descriptive IDs remain aliases to the same case.

Each column and its heading popup represents exactly one active case ID, with one input/GOLDEN/selected-capture table across families; inapplicable entries remain visible. Related case names use shared descriptive prefixes and sort lexically within their behavior section. Schema, null, numeric, native-marker, and delivery cases have separate columns; single-family cases appear in named family sections.

Generate the browser matrix with the [latest report command](#generate-the-latest-or-history-report), then serve that output directory and open `/index.html?tab=tab-unified`. Refreshing a source catalog alone does not regenerate the published report.

Both publication modes emit byte-identical HTML for the same latest inputs and source-link revision. Default output retains only `index.html`; the publisher validates the embedded dependency graph, then discards duplicate transport files and the second HTML entry point before installation. History output retains its catalog, transport files, and canonical entry point. Cache restamping updates the standalone HTML directly without creating a metadata file. The HTML embeds CSS, JavaScript, worker, latest runtime catalog, current comparison data, and original latest YAML downloads. Opening the file locally needs no external reads. Over HTTP, the same HTML probes an optional publication sidecar after the initial matrix; a matching history publication exposes older selections and original historical downloads through on-demand JSON. Missing or mismatched sidecars leave latest results usable. Catalog upgrades cancel old selection generations and rebuild the current selection without replacing a newer user choice. Embedded and fetched data share hash, size, recipe, and worker validation; corrupt embedded data fails without a network fallback. Invocation paths, generation timestamps, original generation revision, and generation command remain in the sidecar so cache restamping preserves common HTML. `startup=external`, `startup=bootstrap` and `startup=inline` remain aliases for the same loader. `--data-only` is reserved for unsplit development fixtures and is rejected for the split checkout.

### Historical batch pipelines on Unified inputs

Batch captures run reasoning extraction followed by batch tool extraction against the unchanged family-scoped Unified request. Dynamo v1 direct batch, Dynamo v1 batch + jail-buffer, vLLM Python batch, and SGLang Python batch use separate `dynamo_v1`, `dynamo_v1_jail`, `vllm_python_batch`, and `sglang_python_batch` histories. Where the published crate exposes `JailedStream`, the jail-buffer producer feeds each original chunk through the historical Dynamo v1 reasoning parser and that jail, then records the final fields; it does not rewrite or replace direct-batch history. Each complete snapshot retains source, adapter, and job identities; each observation is bound to the original input, initialization, tools, finish reason, and chunk schedule. Unchanged results are copied with the original source member and provenance. The GPT-OSS split-only family adds 159 active input/GOLDEN pairs for each Dynamo v1 batch identity; these are request-bound historical pipelines, not native Unified parser captures. Historical Unified observations remain unchanged; the separate legacy archive corpus is removed.

The frozen inventory in [`all-capture-inventory.yaml`](all-capture-inventory.yaml) accounts for these releases and modes. Each mode keeps its own execution receipts and history.

| Engine and parser mode | Frozen version coverage |
|---|---|
| Dynamo v1 direct batch | All 81 published stable releases. |
| Dynamo v1 batch + jail-buffer | All 81 published stable releases; absent jail APIs are explicit unsupported capabilities. |
| Dynamo v2 stream | All 67 published stable releases and the retained source labels `0.7.9` and `0.7.16`. |
| vLLM Python batch and stream | All 99 published stable releases in each mode. |
| SGLang Python batch and stream | All 150 published stable releases in each mode. |
| vLLM Rust stream | All 99 release identities accounted for; absent Rust APIs are unsupported capabilities, and `0.0.1` has a source blocker. |

The accounting covers 828 version/mode selections and 5,212 active family/case pairs across 27 families: 4,315,536 combinations in total. Successful execution records can still disagree with authored GOLDEN.

| Outcome | Combinations | Meaning |
|---|---:|---|
| Executed | 786,345 | The pipeline returned a recorded output. |
| Parser error | 550 | A parser invocation returned an error or panicked. |
| Unsupported capability | 3,523,429 | The family, request mode, or parser API is unavailable. These rows do not count as executions. |
| Source/build blocker | 5,212 | vLLM Rust `0.0.1` has no matching upstream release tag in the frozen refs; execution evidence is blocked. |
| Missing evidence | 0 | No combination lacks a recorded outcome or explicit blocker. |

Both direct batch and batch + jail-buffer observations project final reasoning text, visible content, and ordered tool calls into final events. Those events are compared to the original ordered GOLDEN. Lost reasoning/content/tool interleaving is a mismatch even when every final field retains its text. The matrix, case popups, and Detailed table use the same selected captures against GOLDEN. Popups show the actual final fields and label batch rows “Order/chunk not applicable for batch”; batch observations contain no synthetic chunk emissions. JSON includes per-capture accounting and mismatch counts. Considered counts active family/case pairs checked against a version; attempted counts pipeline invocations, including parser exceptions. Captured counts successful final observations; unsupported modes/families, source blockers, and missing captures are separate.

For crate builds exposing the ownership-aware APIs, Dynamo adapters pass `ReasoningOutput` segments through context-aware batch parsing or the contextual jail stream. `NormalTextSegment::Literal` preserves visible bytes without interpreting them again as protocol; `Protocol` retains native tool parsing. `capture_dynamo_unified_batch.py` compiler-probes the actual public types and methods before enabling `conformance_reasoning_context`, which is recorded in the producer compatibility flags. Older crates retain their historical flat-text pipeline under the same frozen requests, including its measured disagreements. Current Dynamo v1 batch and jail-buffer adapters retain each `batch_final` call argument as the parser's raw JSON string, preserving number spellings and key order. Historical captures keep their producer-specific typed observations and are never relabeled. Existing raw-text method signatures and response wire formats remain unchanged.

The batch adapters execute native/default initialization with stop or length termination. Dynamo and SGLang also apply native Reasoning initialization through their public historical APIs. vLLM requests requiring an explicit initial reasoning state remain unsupported by this adapter. Verified recaptures retain the original observations and bind supplemental results to their producer receipts. Missing registrations and unsupported request modes remain explicit unavailable observations; parser exceptions retain their own observation code. Published Dynamo v1 `3.0.0` is included in both batch modes. Its 5,212 jail-buffer results report `unsupported_capture_mode` because that crate has no public `JailedStream`; no jail parser execution is claimed. The nonpublished Dynamo v1 `9.2.13` direct-batch and jail-buffer observations remain retained historical source blockers outside the frozen denominator.

`capture_unified_job.build_job(..., mode="batch")` preserves the complete request and GOLDEN. Dynamo v1 direct batch uses `legacy_batch_probe.rs`; batch + jail-buffer uses `legacy_jail_probe.rs` against the version-matched historical crate and records the producer identity in each checkpoint. Its CLI accepts `--mode batch --family <family> --output <job.json>` to write the same bound job. `capture_unified_batch.py --engine vllm|sglang --jobs <family-job-directory> --output <owned-output-directory>` runs inside the matching immutable engine environment. The Rust `legacy_batch_probe.rs` is compiled against a checksum-verified historical `dynamo-parsers` crate and receives the shared registry's reasoning/tool parser names. `import_peer_unified.py` validates the embedded producer receipt and imports all exact-job results through the existing transactional history owner. Package with `package_fixtures.py --unified-only`, then refresh the viewer catalog with `viewer_catalog.py --unified-only` and inspect the maintained browser page.

## Running the tests

Use the pinned Rust toolchain and the Unified targets:

```bash
cargo test --locked -p dynamo-parsers-v2 --lib
conformance/utils/check.sh dynamo
cargo test --locked -p dynamo-conformance-fixtures-v2
node --test conformance/viewer/*.test.js
```

`openpi_reference` replays the OpenPI wire corpus. `unified_parity`, `unified_render`, and `unified_schema_roundtrip` exercise Unified v2. Beam, DSML, and guided-streaming tests retain their v2 contracts. The old batch, stream, batch-on-stream, Reasoning, interleave, and split-sweep targets are retired. The old archive corpus and its generators and capture writers are removed. Dynamo v1 results measured against Unified requests remain comparison data.

## Fixture Workflows

The commands below cover Unified v2. Preserve Unified historical evidence and its readers; do not regenerate the retired corpus.

**Title fixture/table-only PRs `chore(conformance):`, never `feat:`.** The repo is squash-merge only and GitHub is set to `squash_merge_commit_title: PR_TITLE` with a BLANK body, so the PR TITLE becomes the entire commit message on `main` — it is the only Conventional Commit that release-plz ever reads. The branch's own commit types are discarded, so retitling the PR is both necessary and sufficient. `feat:` proposes a MINOR version bump on every crate whose packaged contents changed ([`../RELEASING.md`](../RELEASING.md#bump-policy) has the full bump table); re-capturing fixtures or re-rendering the table is not a library feature and must not move a published version. Use `feat:` only when parser CODE under `parsers/` changed behaviour. Fixture-only work is outside every crate's packaged contents, so it proposes no bump.

### Edit parsers and authored inputs/GOLDEN

Reproduce the behavior in a parser test, edit the shared parser owner, and run the latest tests below. Author expected GOLDEN independently of observed parser output. A GOLDEN mismatch remains visible as a correctness warning. The fresh observation must match recorded latest YAML; historical recapture is not required to submit the parser fix.

```bash
cargo test --locked -p dynamo-parsers-v2
cargo test --locked -p dynamo-conformance-fixtures-v2
```

Use versionless YAML in `fixtures-unified-v2/families/<family>/` for recorded latest expectations. Recapture affected latest observations from the changed parser code without rewriting historical versions. CI verifies those observations; it does not update checked-in YAML automatically. Generate and inspect the latest report after the final edit using [Generate the latest or history report](#generate-the-latest-or-history-report).

### Structural-tag request checks

Unified cases may carry `init.structural_tag` with a response `schema` and complete `rejected` streams. The shared Rust request handler builds the real family structural tag and invokes `utils/src/check_structural_tag.py` before feeding the accepted stream into the parser. The CPU matcher checks the authored chunk schedule, every character split, and each rejection probe. A schema-only fixture with parser checks alone does not cover generation constraints. Parser-only peer adapters report unsupported request mode. The handler also sets `ResponseFraming::ConstrainedJson` on the parser for these requests; builds of releases without that API skip the call (`--cfg conformance_no_response_framing`).

Install the pinned CPU verifier with `python3 -m pip install --no-deps -r conformance/utils/structural-tag-requirements.in`. Set `CONFORMANCE_GRAMMAR_PYTHON` to that interpreter when it differs from `python3`. The verifier loads XGrammar's native TVM-FFI binding and does not import torch or transformers. Rust CI installs this environment before running conformance. `UNIFIED.36-structured_response_after_reasoning` covers the available GPT-OSS, Qwen3, GLM and DeepSeek V4 builders. `UNIFIED.36-structured_response_reasoning_closer_in_string_after_reasoning` and `UNIFIED.36-structured_response_reasoning_closer_in_string` send the same kind of request with an answer that carries the family's reasoning closer inside a string.

### 4. What CI actually checks (the regression gate)

The `rust` CI job materializes the local current YAML and authored inputs, then runs current parser code against those expectations. It does not retrieve history or build the report publisher first:

- `unified_parity`: advisory GOLDEN comparisons plus strict request initialization, chunk/stream invariance, reuse, and family applicability.
- `unified_render`: native rendering and current capture agreement.
- `unified_schema_roundtrip`: authored schema and request round trips.

GOLDEN mismatches are warnings, including reproducible parser errors. Fresh output must match recorded latest YAML in assembled events, per-chunk deltas, and error outcomes; missing cases and request-binding or provenance failures block CI. Ordinary parser unit tests, schema checks, and stream invariants remain strict. The required Rust job retains executed-comparison JSON and publishes warning counts even when successful test output is hidden. Rust and fixture checks start alongside history publication. `pages-build` uploads the candidate site before qualification, and independent qualification jobs compare latest YAML with resolved JSON and exercise the current matrix. Historical receipt bindings and older-release comparisons run on every CI candidate. Authored-only checks load family inputs without expanding history; publication and tests preserve recorded YAML.

The source-owned plan in `utils/src/ci_plan.py` defines test selections and validates the lane names, resource shards, browser groups, worker counts and bundler requirements from `utils/ci-lanes.json`. The workflow runs each emitted entry on its own runner through one fixed `conformance-check` matrix job. Fixtures still start alongside publication and explicitly validate every original YAML store. Qualification readers select their captures before parsing YAML, retain sparse dependencies, and parse each selected source document once per verification operation. `utils/check.sh ci` delegates to the same runner for local execution; `utils/ci-requirements.in` owns the shared Python dependencies. Change these source owners when adding checks or adjusting workloads; changing group counts does not require a workflow edit. Resource sharding repeats each qualification test over distinct capture partitions; browser grouping partitions collected test IDs instead.

The always-present `conformance-table` status requires every validation job, every planned entry exactly once, exhaustive history test accounting, and an artifact whose source revision matches the checked commit. Each receipt binds its plan digest, lane, group or resource coordinate, and commit. Repeated resource shards, stale plans, failed or skipped jobs, missing entries, latest-only artifacts, and reduced coverage reject the gate. The full collection baseline is independent of the lane selectors, so an omitted test cannot disappear from both execution and its expected inventory. Configure this status alongside `rust` as required in the default-branch ruleset, with up-to-date checks enabled.

`utils/src/ci_publication.py` owns publication phase commands and reuses the existing publisher, cache admission and transport verification. Workflow edits remain necessary for GitHub infrastructure changes: triggers and trusted mirrors, runner profiles, permissions, pinned actions, artifact transports, and deployment concurrency. Those controls stay in YAML. Publication policy, test commands and workload changes live in normal source files; composite actions under `.github/` still have the workflow's review ownership. Every CI run qualifies all retained history. Latest-only isolation remains covered by separate fixtures and local generation.

Native pack compression uses the publication worker pool with deterministic pack identities, dependency boundaries, and gzip level 9. The publication cache hashes publication inputs: permanent source bytes, the reader and publisher, authored inputs, publication configuration and policy, release tags, and toolchain identity. Unrelated source, test, and documentation changes can reuse a matching publication. Cache reuse updates the current source-link revision in JSON and embedded HTML; the original generation revision, command, time, catalog identities, and payload bytes remain unchanged. Cached archive and binary hashes are checked before reuse; missing or corrupt cache entries fall back to cold generation. Only the scheduling data in `utils/ci-lanes.json` is excluded from the publication key; execution code, reader code, dependencies, fixtures, and rendering inputs remain included. Cache hits still run qualification and browser acceptance. Permanent capture YAML and authored YAML remain unchanged. Running `check.sh ci` locally without `CONFORMANCE_CI_SHARD` runs the full suite; the workflow owns CI grouping.

### 5. Add or change an authored test case

Author family-native inputs and independent GOLDEN in `utils/src/gen_unified_golden.py`, reusing `schema_cases.native_call_wire` and stable IDs from `unified_taxonomy.py`. Preserve existing identities, describe grammar exclusions in `utils/lib/parsers/UNIFIED_CASES.md`, and update the coverage taxonomy. Generate authored YAML, run latest parser tests, then generate and inspect the latest report. Historical backfills are separate work and are not required for routine latest changes. A changed authored request does not rewrite the frozen request bound to an older observation.

### Classify a Unified parser difference

Authored GOLDEN remains the correctness oracle. Capture differences retain exact observations and provenance; they do not authorize changing GOLDEN to match the parser.

Known v2 defects remain documented in `unified-known-divergences.yaml`; GOLDEN comparisons are advisory regardless of whether a defect is listed. Use a distinct `baseline_defect` note starting with `FIXME (v2 defect):` and `baseline_defect_actual` containing the exact observed result as JSON. The report retains the defect annotation. CI strictly checks fresh output against the pinned capture; it warns when that output differs from GOLDEN. The report keeps the differing outputs and FIXME diagnostic visible without the intended-difference badge. This records a deferred parser fix; it does not change a golden, bless the defective result, or permit a new regression.

### Unified applicability and preservation

`utils/src/unified_taxonomy.py` owns published case IDs and display placement. The generator owns family-native scenarios; `test_unified_taxonomy_covers_corpus.py` checks ownership, applicability, emission, and reload. Unknown scenario names fail explicitly. Family markers stay in `parser_families.yaml` and feed the shared comparison model and colorizer.

Native tests consume immutable latest snapshots. Historical readers preserve source identities independently of publication. Full historical packaging pins archive descriptors; Unified-only packaging preserves those pins. No historical rewrite is required for a contributor parser change.

## Retaining Unified history

Archive the newest captured stable v1 release for each represented major from 3.x through 10.x in `fixtures-unified-v2/versions/dynamo-<version>.tar.gz`. Each archive includes parent captures and their execution and receipt dependencies. Some captures use deltas and execution manifests to retain the original requests, observations, and producer evidence. The viewer selects the newest measured stable release separately for each family and mode within a major. Versionless YAML is the only physical current v1 source; release reconciliation removes duplicate versioned backing snapshots after verifying their complete evidence against the refreshed current capture. Versioned source names in current metadata are logical publication identities reconstructed from the complete versionless snapshot. Direct and jail modes remain separate. V2 and peer retention is unchanged.

Before migrating an existing store, preserve a recovery archive and validate a private candidate with `python3 conformance/utils/src/migrate_v1_retention.py --root . --work /path/to/new-work-directory`. Add `--publish` to install the validated candidate transactionally. Migration checks every retained resolved request, observation, producer receipt, and archived source member; latest raw-source references point to the retained complete snapshot. The recovery archive preserves superseded selections outside the active store. Current and authored YAML remain byte-identical.

`migrate_history_deltas.py` preserves an immutable original store archive and file manifest in its required work directory, converts both generations through the same delta writer, and compares every resolved record, source member, projection flag, checkpoint provenance, and execution receipt before publishing. Before replacing a current v1 snapshot, migration and release reconciliation retain its original selected release, request/result pairs, record documents, source members, and execution receipts. A current selection missing from versioned history becomes a normal older checkpoint without changing later results. When an existing checkpoint differs, its historical evidence stores the current view as a delta against that checkpoint, with original file and semantic hashes; both readers reconstruct and validate the complete view. Migration audits these displaced current snapshots as well as existing versioned checkpoints. Its default is a private candidate; `--publish` installs it transactionally after parity. Keep this work directory outside Git.

```bash
python3 conformance/utils/src/migrate_history_deltas.py --root . --work /path/to/new-migration-directory --publish
python3 conformance/utils/src/reconcile_dynamo_captures.py --root . --work /path/to/new-capture-directory
```

The reconciliation command discovers missing releases, freezes requests and adapter identities, uses bounded build slots, and builds each exact producer once per required mode. It skips only previously qualified executions with matching frozen requests and adapter identities. Changed requests or adapters retain earlier evidence. A source/build failure names the release, family, and mode and prevents publication of the partial run. Explicit unsupported outcomes remain recorded. Successful v1 captures refresh complete versionless current snapshots for every measured family.

The successful release workflow calls the same reconciliation implementation in a separate job, and the `reconcile-captures` workflow supports manual dispatch for missed releases and recovery. It prepares or updates one bot pull request; normal review and CI are required before merge. A capture failure does not undo a published crate. Build artifacts remain outside Git.

Latest publication reuses validated family JSON fragments before assembling final envelopes and transport packs. The local cache is `build/conformance-cache`; `--cache-dir <directory>` selects another location. Source and output hashes detect missing or corrupt entries, which are rebuilt. Viewer-only changes rebuild presentation and reuse converted data. CI restores family caches within each branch namespace and always qualifies history. Only `main` can deploy. The deployment job retains its Pages concurrency lock while an HTTP/browser smoke check compares every delivered file with the qualified artifact and exercises the published matrix and an available comparison.
