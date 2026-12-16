# PR #470: latest captures and Unified-only conformance

## Baseline and preserved evidence

At baseline `4a161dff`, 77 versionless files covered 12 families with sealed request bindings and producer provenance. For current formats and commands, use the [conformance guide](../conformance/README.md#latest-captures-and-retained-history).

Direct Git-blob comparison preserves all 804 baseline evidence paths: 713 versioned capture YAMLs, 12 authored input/GOLDEN documents, 77 legacy corpus archives, and two Beam YAMLs. Existing Unified and Beam evidence stays at its original path. PR #560 extends retained history through the shared delta writer and reconciles stable Dynamo releases. Versionless latest snapshots remain complete and independent of history. For v1 3.x through 10.x, the viewer offers one choice per represented major and selects each family’s newest measured stable release for the selected capture mode; archives include parent capture sources and execution receipts. Latest defaults to the versionless current captures, which are the only physical current v1 sources. Applicable GOLDEN remains visible when a selected major has no capture for a family. This cleanup removes the retired batch, stream, batch-on-stream, and Reasoning archive shards and their exclusive consumers; it preserves the newer major-checkpoint history, all Unified history, and v1 comparisons measured against Unified requests. Backfill, versioned-v2 removal, historical moves, archive expansion, and new compression remain deferred. V2 and peer retention is unchanged.

## Active workflow

Whenever Rust changes observable conformance behavior, the affected latest YAML must be refreshed from that Rust source and delivered in the same PR. Always. Parser code, regression cases, and captures share one delivery approval; HTML regeneration cannot replace a checked-in capture update. The strict current-native replay must pass locally and in pre-merge CI on the pushed head; an older green head does not cover pending changes. See [Parser behavior changes and recorded YAML](../conformance/README.md#parser-behavior-changes-and-recorded-yaml) for the command and the boundary between native v2 replay, advisory GOLDEN comparison, and retained peer/history evidence.

Unified v2 is the only active conformance report and executor. Deprecated batch, stream, batch-on-stream, and Reasoning generators, runners, renderers, and tests are retired. Existing Dynamo v1 observations measured against Unified requests remain selectable comparisons. The retained split scenarios preserve their IDs and observations; the old archive-import writer is retired. Parser-library APIs and unrelated workspace checks are unchanged.

The viewer has seven runtime owners plus the existing DOM/detail/coloring boundaries. Development YAML stays outside production. One Node qualification CLI owns status, model, snapshot, and marker checks; six Node suites replace 25 test files. Shared Python owners cover request normalization, peer compatibility, inventory/coverage, migrations, and evidence verification. Historical readers and independent publication validation remain separate from production publishing.

## Publication contract

Default output is one self-contained `index.html`. Read the [current publication and qualification rules](../conformance/README.md#current-parser-tests-and-qualification) for CI scope, source binding, and the required history build. Only `main` deploys. History adds on-demand sidecars beside the same HTML.

Reuse complete publications before staging, then validated family fragments before conversion. Latest generation and parser tests must pass with history reads and network sockets denied, and generation must preserve capture YAML. Warm conversion reuse, independent family invalidation, historical-only isolation, and corrupt-cache recovery remain required.

## Rebase qualification

The new base includes the single-family generic-case audit from #469. Its generator variants and independent request/schema assertions remain active. Generic displayed columns must span multiple families; the two default-reasoning cases retain their IDs in the named Nemotron v3 section. Both null-reference probes and mixed-null fields apply across all native families. The shared JavaScript model preserves every applicable leaf through folding, and retained manifest pins remain independent of latest-only generation.

Current Dynamo latest snapshots are refreshed against the rebased authored requests. Existing peer producer identities and request bindings remain unchanged; absent peer measurements stay explicit. Final report sizes, timings, test results, exact-tree audit and hosted CI belong to the final rebased delivery receipt. Results from the previous head do not establish current-head validation.
