# frontend-crates agent instructions

## Every PR

- Sign every commit with `git commit -S -s`, and rebase with `git rebase --gpg-sign`. Don't bypass signing.
- Keep the PR to the change it names. Reuse existing code, remove duplicates, and cut lines and concepts. Don't add folders, file formats or stored data the change doesn't need.
- Rank review findings P0 (critical, broad breakage) through P4 (nit). Fix P0 and P1 in the PR, and list P2 through P4 as follow-ups in the description. State the PR's own priority at the top of the description.
- Don't claim that tests pass, CI is green, or a fix works until you've run the check on the final candidate. Quote the command and its result: exit code and counts.
- CI starts by itself for trusted authors with signed commits. Before posting `/ok to test <full SHA>`, check for a `ci` push run on that exact head SHA. Post it only if none exists, and at most once per SHA. Bot and external PRs need it.

## Parser performance

- Measure a parser change against the other parsers on the same inputs. It must not be more than 3x slower than comparable parsers, and its time must grow linearly, O(n), with input length. Put the measurements in the PR description.

## Conformance captures

- Before conformance work, read [Latest captures and retained history](conformance/README.md#latest-captures-and-retained-history). Latest YAML lives in `conformance/fixtures-unified-v2/families/<family>/<implementation>.yaml`. Latest-only tests and generation must work without reading retained history or archives. Preserve historical files.
- Dynamo v2 keeps only its newest stable release as history. Don't add older v2 releases or patches, and don't back-capture v2. Older v2 history files already on main can stay until someone removes them. Back-capture is optional for v1 only; state which releases actually ran.
- Never commit `conformance/fixtures-unified-v2/executions/` or `conformance/fixtures-unified-v2/receipts/`.
- The post-merge `reconcile-captures` job reapplies the open `automation/dynamo-captures` PR on every run, so stale content carries forward. To start clean, close that PR, delete its branch, and rerun the job on `main`.
- If a PR changes a main-only job, or code or data it reads, run the real changed command locally against current `main` before review. Put the main SHA, targets, pending targets, built releases, and wall time in the PR description, and report capture runs separately from bot publication. For reconciliation, follow the [retention guide](conformance/README.md#retaining-unified-history): test open-PR replay changes in a throwaway checkout, check that the newest release is still selected when request or adapter hashes change, and investigate slow runs.
- The public version of the Unified conformance report is https://ai-dynamo.org/frontend-crates/?tab=tab-unified. After conformance fixture, parser, table-model, renderer, or conformance-documentation changes, follow [Generate the latest or history report](conformance/README.md#generate-the-latest-or-history-report) to regenerate the local report, then inspect `conformance/CONFORMANCE_v2.html` over HTTP before reporting completion. Do not stage or commit the generated HTML unless explicitly requested.
- A request to port, convert, or add a model family to `UnifiedParser` means a full conversion. `UnifiedParser` and its shared scanner must become the only parser state machine for that family. Remove the old bespoke v2 parser state machine; retain a legacy `ToolParser` entry point only when external callers still require it, and make it a thin projection of the same `UnifiedParser` events. Do not report a factory or registry entry as a conversion while a second family-specific buffer, scanner, drain loop, or grammar owner remains.
- Before adding conformance cases, inspect every registered family and author family-native inputs and expected outputs wherever the behavior applies. Explain grammar or mode exclusions; a bug found in one family does not justify family-only coverage. Use numeric Unified groups for shared behavior and named family sections for grammar-specific cases, preserve published IDs, and inventory every new conformance ID with its meaning and applicable families in the PR description.
- A case or rendered column that is applicable to only one parser family must NEVER appear in a generic section. Put it in a named family-specific section, including after variant aggregation. Before classifying a case as family-specific, inspect every registered family and add native inputs and independent expected outputs wherever the behavior applies. Missing captures do not make an applicable family inapplicable; retain them as missing evidence. Preserve published case IDs when changing display placement.
- Whenever a Rust change alters conformance behavior, update the affected latest conformance YAML in the same PR. Always. Parser code and captures are one delivery scope, covered by the same commit/push approval; never leave required YAML local or defer it to another PR after delivering the code. Follow [Parser behavior changes and recorded YAML](conformance/README.md#parser-behavior-changes-and-recorded-yaml). Contributors edit parsers and independently authored inputs/GOLDEN, recapture affected latest Dynamo v2 snapshots, run tests, and inspect the report. CI replays current native Dynamo v2 cases: GOLDEN differences warn; differences from recorded latest YAML fail. Capture changes use normal PR review. Preserve historical evidence and request/provenance bindings; historical and peer captures are not replayed against current parser code.
- For a new family, compare equivalent existing report columns and make a best effort to reuse their incidental function names, parameter names/values, prose, output style, and formatting. Preserve native grammar, argument types, marker literals, malformed-input recovery, request modes, and intentional whitespace and chunk-boundary probes; keep correct GOLDEN when a parser disagrees.
- Every active Unified scenario owns one request and one GOLDEN assembled event list per family, and exactly one report column. Add a distinct case ID for a different input, initialization, schema, delivery schedule, or expected result. Do not add nested variants, multiple requests/oracles, reused IDs, or folded columns. Keep related names under a shared descriptive prefix; group 7 uses `7-tool-argument-*`. Python/browser/native loaders, cache admission, and runtime column validation must reject contract violations; keep their mutation controls passing. Multiple events and producer observations for one request remain valid.

## Multimodal (`multimodal/`)

- Gate a new image path on a parity table. Its baseline is the checkpoint's own processor. The crate must equal `hf`, unless the serving engine serves other values; then say why in `TARGET_REASON`.
- `multimodal/tests/fixtures/mm_parity/README.md` has the table schema and the commands. Add a row for the new table to its provenance table.
- Cover each case class that applies: formats, alpha, EXIF, sizes, two images, request overrides, backends, rejections. Say in the PR why a class does not apply.
- When the family has a second checkpoint, show in a family check that it gives the same spec and cases.
- Stop for human review of the cases and the target before you write Rust.
- Reuse the crate's decode, resize and layout stages. Add a stage only for a behavior that the baseline shows.
- Never edit `expected` or a framework cell by hand.
- Write each sentence in `multimodal/tests/fixtures/mm_parity/notes/` yourself, from the code it rests on.
