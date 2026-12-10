// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
import { test } from 'node:test';

await test('model-bound request identity retains protocol and admitted pieces', async () => {
  const { default: assert } = await import('node:assert/strict');
  const { unifiedComparisonFailure } = await import('./presentation.js');
const tokenRequest = {input:'x',init:{model_context:{kind:'ergo',input_mode:'admitted_pieces',protocol:{interaction_open:0n,interaction_close:1n,reasoning_open:2n,reasoning_close:3n,tool_call_open:4n,tool_call_close:5n,eos:6n},parse_tool_calls:true}},finish_reason:'stop',tools:[],chunks:[{delta_text:'x',token_ids:[0n,20n],admitted_pieces:[null,'x']}]};
assert.equal(unifiedComparisonFailure(tokenRequest,{capture_input:structuredClone(tokenRequest)}),null);
for(const mutate of [
  r=>{r.chunks[0].token_ids[1]=21n;},
  r=>{r.chunks[0].admitted_pieces=['','x'];},
  r=>{delete r.chunks[0].admitted_pieces;},
  r=>{r.init.model_context.protocol.eos=7n;},
  r=>{r.init.model_context.parse_tool_calls=false;},
]) {
  const changed=structuredClone(tokenRequest);mutate(changed);
  assert.match(unifiedComparisonFailure(tokenRequest,{capture_input:changed}),/mismatch \((chunks|init)\)/);
}
});

await test('unified_panel contracts', async () => {
const savedGlobals = Object.getOwnPropertyDescriptors(globalThis);
try {
const { default: assert } = await import('node:assert/strict');
const { readFile } = await import('node:fs/promises');
const { unifiedPanel, unifiedComparisonFailure } = await import('./presentation.js');
const { leafCells } = await import('./model.js');
const { validateUnifiedCapture } = await import('./resources.js');
const { resolveUnified } = await import('./model.js');
const { tabCandidates, sourceCapturesFamily } = await import('./model.js');
const { selectedCaptureOutcome } = await import('./model.js');


const toolOnlyCell = (panel, family = panel.rows[0].family) => leafCells(panel.rows.find(row => row.family === family)).get('tool_only');
const catalog = JSON.parse(await readFile(new URL('../viewer-catalog.json', import.meta.url), 'utf8'));
catalog.capture_generation = { mode: 'history' };
catalog.metadata.unified_presentation.authored_scenarios = ['tool_only'];
// Record projection and label checks intentionally use registered Qwen metadata.
// Coverage relationships below use generated families instead of model names.
catalog.sources.unified = catalog.sources.unified.filter((source) => source.family === 'qwen3' && source.kind === 'inputs-and-golden');
catalog.sources.candidates = [{ mode: 'unified', implementation: 'dynamo_v2', version: '1.0.0', source: 'capture.yaml', native_unified_families: ['qwen3'] }];
for (const kind of ['unpublished', 'release']) {
  const versionCatalog = structuredClone(catalog);
  versionCatalog.metadata.dynamo_v2_producer = { kind, crate_version: '1.0.0' };
  const reference = tabCandidates(versionCatalog, { id: 'tab-unified', mode: 'unified' })[0];
  assert.equal(reference.control.version, '1.0.0');
  assert.equal(reference.control.label, 'Dynamo v2 Rust 1.0.0 (stream, UnifiedParser)');
  assert.equal(reference.control.label_html, reference.control.label);
}
const postCatalog = structuredClone(catalog);
for (const [implementation, versions] of [
  ['vllm_python', ['0.8.5', '0.8.5.post1']],
  ['sglang_python', ['0.4.4.post2', '0.4.4', '0.4.4.post3']],
]) postCatalog.sources.candidates.push(...versions.map(version => ({ mode: 'unified', implementation, version })));
const postCandidates = tabCandidates(postCatalog, { id: 'tab-unified', suite: 'toolcalling', mode: 'unified' });
assert.deepEqual(postCandidates.filter(item => item.source.implementation === 'vllm_python').map(item => item.source.version), ['0.8.5.post1', '0.8.5']);
assert.deepEqual(postCandidates.filter(item => item.source.implementation === 'sglang_python').map(item => item.source.version), ['0.4.4.post3', '0.4.4.post2', '0.4.4']);
const latestCatalog = structuredClone(postCatalog);
latestCatalog.capture_generation = { mode: 'latest' };
latestCatalog.sources.candidates.push({ mode: 'unified', implementation: 'dynamo_v2', version: '0.9.0' });
const latestCandidates = tabCandidates(latestCatalog, { id: 'tab-unified', suite: 'toolcalling', mode: 'unified' });
assert.deepEqual(latestCandidates.filter(item => item.source.implementation === 'dynamo_v2').map(item => item.source.version), ['1.0.0']);
assert.deepEqual(latestCandidates.filter(item => item.source.implementation === 'vllm_python').map(item => item.source.version), ['0.8.5.post1']);
assert.deepEqual(latestCandidates.filter(item => item.source.implementation === 'sglang_python').map(item => item.source.version), ['0.4.4.post3']);
const request = { input: 'sample', init: { starting_state: 'None', tool_output_mode: 'Native', named_tool: null }, finish_reason: 'stop', tools: [], chunks: [{ delta_text: 'sample' }] };
const input = { lifecycle: 'active', scenario: 'tool_only', description: 'Shared stimulus. Oracle: Family-specific argument ownership.', policy: [], display_id: 'UNIFIED.1-tool_only', historical_ids: [], request, golden: { assembled: [] } };
catalog.metadata.unified_taxonomy.tool_only.description = 'Explicit shared summary.';
const document = { input_document: { family: 'qwen3' }, golden_document: { family: 'qwen3' }, cases: { id: input } };
const identity = { path: 'capture.yaml', implementation: 'dynamo_v2', version: '1.0.0' };
for (const implementation of ['dynamo_v1', 'dynamo_v1_jail', 'vllm_python_batch', 'sglang_python_batch']) {
  const batchCatalog = structuredClone(catalog);
  batchCatalog.sources.candidates.push({ mode: 'unified', implementation, version: '1.0.0' });
  const descriptor = tabCandidates(batchCatalog, { id: 'tab-unified', mode: 'unified' })
    .find(item => item.source.implementation === implementation);
  assert.equal(descriptor.control.parse_mode, 'batch');
  const batchInput = structuredClone(input);
  const call = { kind: 'tool_call', name: 'lookup', arguments: { city: 'Paris' } };
  const text = { kind: 'text', text: 'Done.' };
  batchInput.golden.assembled = [call, text];
  const batchDocument = { ...document, cases: { id: batchInput } };
  for (const normalText of ['Done.', 'Lost text']) {
    const final = { reasoning_text: '', normal_text: normalText, calls: [{ name: 'lookup', arguments: '{"city":"Paris"}' }] };
    const capture = { provenance: { status: 'captured', origin: { crate_version: '1.0.0', source_sha256: 'a'.repeat(64) } },
      document: { record_metadata: { batch_final: final, producer_origin: { git_commit: 'b'.repeat(40) }, inherited_from: '0.9.0' } },
      changes: { id: { case_key: input.display_id, stimulus: { ref: 'current' }, observation: { value: {
        assembled: [{ kind: 'text', text: normalText }, call],
      } } } }, metadata_changes: {}, document_overrides: {} };
    const reader = { unifiedInputs: async () => ({ value: batchDocument }), unified: async () => ({
      records: resolveUnified([{ ...identity, implementation, document: capture }], '1.0.0'),
    }) };
    const panel = await unifiedPanel(batchCatalog, reader, { selected: [descriptor.control.key], reference: null });
    const candidate = toolOnlyCell(panel).tooltip.candidates.find(item => item.key === descriptor.control.key);
    assert.equal(candidate.parse_mode, 'batch', implementation);
    assert.deepEqual(candidate.block.batch_final, final, 'popup retains actual final fields');
    assert.deepEqual(candidate.block.producer_origin, { git_commit: 'b'.repeat(40) }, 'popup retains the actual observation producer');
    assert.equal(candidate.block.inherited_from, '0.9.0');
    assert.equal(candidate.block.verdict, normalText === 'Done.' ? 'ORDER' : 'LOSS', 'final-field projection must distinguish ordering from text loss');
    assert.deepEqual(batchInput.golden.assembled, [call, text], 'display cannot reorder the authored oracle');
  }
}
for (const [version, recorded, nativeFamilies, boundary, expected] of [
  ['0.7.27', undefined, [], '0.7.28', 'split'],
  ['0.7.28', undefined, [], '0.7.28', 'unified'],
  ['0.7.29', 'split', ['qwen3'], '0.7.28', 'split'],
  ['0.7.27', 'unified', [], '0.7.28', 'unified'],
  ['0.7.27', undefined, [], undefined, null],
  ['0.7.27', undefined, ['qwen3'], undefined, 'unified'],
]) {
  const routeCatalog = structuredClone(catalog);
  routeCatalog.sources.candidates.push({ mode: 'unified', implementation: 'dynamo_v2', version,
    native_unified_families: nativeFamilies });
  routeCatalog.metadata.unified_presentation.parser_generations.qwen3.native_unified_since = boundary;
  const routes = { provenance: { status: 'captured', origin: { crate_version: version, source_sha256: 'a'.repeat(64) } },
    document: recorded === undefined ? {} : { parser_path: recorded },
    changes: { id: { case_key: input.display_id, stimulus: { ref: 'current' }, observation: { value: {
      assembled: [{ kind: 'text', text: 'assembled' }], chunks: [{ expected: [{ kind: 'text', text: 'stream' }] }],
    } } } },
    metadata_changes: {}, document_overrides: { id: { capture_provenance: {
      captured_with: { dynamo_v2: '0.7.24' }, capture_origin: null, inherited_from: '0.7.24',
    } } } };
  const routeReader = { unifiedInputs: async () => ({ value: document }),
    unified: async () => ({ records: resolveUnified([{ ...identity, version, document: routes }], version) }) };
  const key = `dynamo@${version}`;
  const routePanel = await unifiedPanel(routeCatalog, routeReader, { selected: [key], reference: null });
  const candidate = toolOnlyCell(routePanel).tooltip.candidates.find(candidate => candidate.key === key);
  assert.equal(candidate.parse_mode, expected, `${version}: recorded=${recorded}, native=${nativeFamilies}, boundary=${boundary}`);
  assert.ok(candidate.label.includes(expected === 'unified' ? 'UnifiedParser' : expected === 'split' ? 'split' : 'recorded history'));
  assert.deepEqual(candidate.block.events, [{ kind: 'text', text: expected === 'split' ? 'assembled' : 'stream' }]);
  assert.ok(candidate.block.explanation.includes('Inherited from v2 0.7.24'));
  assert.ok(candidate.block.explanation.includes(`selected release route: ${expected === 'unified' ? 'UnifiedParser' : expected || 'unknown'}`));
  if (expected === 'split') assert.ok(candidate.block.explanation.includes('v1 reasoning + v2 tool parsing.'));
}
for (const observation of [{ error: { code: 'panic', detail: 'parser failed' } }, { value: { assembled: [], chunks: [{ expected: [] }] } },
  ...['unsupported_request_mode', 'unsupported_capture_mode', 'unsupported_family', 'source_unavailable'].map(code => ({ unavailable: { code, detail: 'Capability unavailable' } }))]) {
  const capture = { provenance: { status: 'captured', origin: { crate_version: '1.0.0', source_sha256: 'a'.repeat(64) } },
    document: new Map([[1n, 'document metadata']]), changes: { id: { case_key: input.display_id, stimulus: { ref: 'current' }, observation } },
    metadata_changes: { id: new Map([[1n, 'record metadata']]) }, document_overrides: {} };
  await validateUnifiedCapture(capture, document, identity);
  const reader = { unifiedInputs: async () => ({ value: document }), unified: async () => ({ records: resolveUnified([{ ...identity, document: capture }], '1.0.0') }) };
  const panel = await unifiedPanel(catalog, reader);
  assert.equal(panel.rows[0].model_label, 'qwen3');
  const cell = toolOnlyCell(panel);
  assert.equal(cell.tooltip.description, input.description);
  assert.equal(panel.columns.find(column => column.sub === 'tool_only').desc, 'Explicit shared summary.');
  assert.equal(panel.glossary.flatMap(group => group.rows).find(([label]) => label === catalog.metadata.unified_taxonomy.tool_only.canonical_label)[1], 'Explicit shared summary.');
  const fallbackCatalog = structuredClone(catalog);
  delete fallbackCatalog.metadata.unified_taxonomy.tool_only.description;
  const fallback = await unifiedPanel(fallbackCatalog, reader);
  assert.equal(fallback.columns.find(column => column.sub === 'tool_only').desc, input.description);
  const candidate = cell.tooltip.candidates.find((candidate) => candidate.key === 'dynamo');
  if (observation.error) {
    assert.equal(cell.status, 'problem');
    assert.equal(cell.cmp.dynamo.err, 1);
    assert.notEqual(cell.cmp.dynamo.sig, cell.cmp.golden.sig);
    assert.equal(candidate.block.error, 'parser failed');
  } else if (observation.unavailable) {
    assert.equal(cell.cmp.dynamo.na, 1);
    assert.equal(candidate.block.unavailable_code, observation.unavailable.code);
    assert.equal(selectedCaptureOutcome(cell, 'dynamo'), observation.unavailable.code === 'source_unavailable' ? 'blocked' : 'unsupported');
  } else {
    assert.equal(cell.status, 'ok');
    assert.equal(cell.cmp.dynamo.err, 0);
    assert.equal(candidate.block.verdict, 'MATCH');
  }
}
for (const [expected,actual,verdict] of [
  ['9007199254740992.5','9007199254740992.5','MATCH'],
  ['9007199254740992.5','9007199254740992.0','ARG_MISMATCH'],
  ['0.10000000000000000001','0.1','ARG_MISMATCH'],
  ['42.0','4.2e1','MATCH'], ['1e-400','0','ARG_MISMATCH'],
]) {
  const numericDocument=structuredClone(document);
  const golden={kind:'tool_call',name:'f',arguments:`{"value":${expected}}`};
  numericDocument.cases.id.golden.assembled=[golden];
  const delta={kind:'tool_call',name:'f',arguments:`{"value":${actual}}`,complete:true};
  const capture={provenance:{status:'captured',origin:{crate_version:'1.0.0',source_sha256:'a'.repeat(64)}},document:{},
    changes:{id:{case_key:input.display_id,stimulus:{ref:'current'},observation:{value:{assembled:[{kind:delta.kind,name:delta.name,arguments:delta.arguments}],chunks:[{expected:[delta]}]}}}},metadata_changes:{},document_overrides:{}};
  await validateUnifiedCapture(capture,numericDocument,identity);
  const reader={unifiedInputs:async()=>({value:numericDocument}),unified:async()=>({records:resolveUnified([{...identity,document:capture}],'1.0.0')})};
  const numericPanel=await unifiedPanel(catalog,reader), cell=toolOnlyCell(numericPanel);
  const output=cell.tooltip.candidates.find(candidate=>candidate.key==='dynamo').block;
  assert.equal(output.events[0].arguments,delta.arguments);
  assert.equal(output.verdict,verdict);
  assert.equal(cell.cmp.dynamo.sig===cell.cmp.golden.sig,verdict==='MATCH');
}
assert.equal(unifiedComparisonFailure(request, { capture_input: request }), null);
const terminalRequest = { ...request, chunks: [...request.chunks, { delta_text: '‹finish›' }] };
assert.equal(unifiedComparisonFailure(request, { capture_input: terminalRequest }), null);
assert.equal(unifiedComparisonFailure(terminalRequest, { capture_input: request }), null);
for (const terminal of [{ delta_text: '‹finish›', token_ids: [1] }, { delta_text: '‹finish›', finish_reason: 'stop' }]) {
  assert.match(unifiedComparisonFailure(request, { capture_input: { ...request, chunks: [...request.chunks, terminal] } }), /mismatch \(chunks\)/);
}
const literalFinish = { ...request, input: request.input + '‹finish›', chunks: terminalRequest.chunks };
assert.equal(unifiedComparisonFailure(literalFinish, { capture_input: literalFinish }), null);
assert.match(unifiedComparisonFailure(literalFinish, { capture_input: { ...literalFinish, chunks: request.chunks } }), /mismatch \(chunks\)/);
assert.match(unifiedComparisonFailure(request, { capture_input: { ...terminalRequest, chunks: [{ delta_text: 'changed' }, { delta_text: '‹finish›' }] } }), /mismatch \(chunks\)/);
const finishEvents = [{ kind: 'text', text: 'sample' }];
const finishRecord = { value: { case_key: input.display_id, stimulus: { inline: terminalRequest }, document: {},
  observation: { value: { assembled: finishEvents, chunks: [{ expected: [] }, { expected: finishEvents }] } } } };
for (const recordedRequest of [request, terminalRequest]) for (const authoredRequest of [request, terminalRequest]) {
  finishRecord.value.stimulus.inline = recordedRequest;
  const finishDocument = structuredClone(document);
  finishDocument.cases.id.request = authoredRequest;
  finishDocument.cases.id.golden.assembled = finishEvents;
  const finishReader = { unifiedInputs: async () => ({ value: finishDocument }), unified: async () => ({ records: new Map([['id', finishRecord]]) }) };
  const finishCell = toolOnlyCell(await unifiedPanel(catalog, finishReader));
  assert.equal(finishCell.tooltip.candidates.find(candidate => candidate.key === 'dynamo').block.verdict, 'MATCH');
  assert.equal(finishCell.tooltip.input.chunks.length, authoredRequest.chunks.length);
  const terminal = authoredRequest === request ? finishCell.tooltip.input.finish : finishCell.tooltip.input.chunks[1];
  assert.equal(terminal.delta_text, '‹finish›');
  assert.deepEqual(terminal.expected.dynamo, finishEvents);
  if (authoredRequest === terminalRequest) assert.equal(finishCell.tooltip.input.finish, null);
}
assert.match(unifiedComparisonFailure(request, {}), /Original input/);
assert.match(unifiedComparisonFailure(request, { capture_input: { ...request, tools: null } }), /Original tool schema/);
assert.match(unifiedComparisonFailure(request, { capture_input: { ...request, input: 'different' } }), /mismatch \(input\)/);
assert.throws(() => unifiedComparisonFailure(request, { capture_input: { input: 'sample', tools: [] } }), /incomplete/);
const missingCaptureReader = { unifiedInputs: async () => ({ value: document }), unified: async () => ({ records: new Map() }) };
const missingCapturePanel = await unifiedPanel(catalog, missingCaptureReader);
assert.equal(toolOnlyCell(missingCapturePanel).cmp.dynamo.err, 0);
assert.equal(selectedCaptureOutcome(toolOnlyCell(missingCapturePanel), 'dynamo'), 'missing');
assert.deepEqual(toolOnlyCell(missingCapturePanel).tooltip.candidates.find(({ key }) => key === 'dynamo').block, {
  unavailable: 'Output not yet captured', unavailable_code: 'missing_capture',
});
const qwen3Generation = catalog.metadata.unified_presentation.parser_generations.qwen3;
for (const label of ['v1', 'v1/v2 split', 'v2']) {
  catalog.metadata.unified_presentation.parser_generations.qwen3 = { label };
  const labeledPanel = await unifiedPanel(catalog, missingCaptureReader);
  assert.equal(labeledPanel.rows[0].model_label, 'qwen3');
}
catalog.metadata.unified_presentation.parser_generations.qwen3 = qwen3Generation;
catalog.metadata.unified_presentation.v1_split_scenarios = ['tool_only'];
const v1SplitPanel = await unifiedPanel(catalog, missingCaptureReader);
assert.equal(toolOnlyCell(v1SplitPanel).cmp.dynamo.err, 0);
assert.equal(selectedCaptureOutcome(toolOnlyCell(v1SplitPanel), 'dynamo'), 'missing');
assert.equal(toolOnlyCell(v1SplitPanel).tooltip.candidates.find(({ key }) => key === 'dynamo').block.unavailable, 'Output not yet captured');
catalog.metadata.unified_presentation.v1_split_scenarios = [];
const retiredDocument = structuredClone(document);
retiredDocument.cases.retired = { ...structuredClone(input), lifecycle: 'retired', display_id: null, historical_ids: [], request: null, golden: null, description: null };
const good = { provenance: { status: 'captured', origin: { crate_version: '1.0.0', source_sha256: 'a'.repeat(64) } }, document: {},
  changes: { id: { case_key: input.display_id, stimulus: { ref: 'current' }, observation: { value: { assembled: [], chunks: [] } } },
    retired: { case_key: 'UNIFIED.unrelated', stimulus: { inline: request }, observation: { value: { assembled: [{ kind: 'text', text: 'BAD' }], chunks: [{ expected: [{ kind: 'text', text: 'BAD' }] }] } } } }, metadata_changes: {}, document_overrides: {} };
await validateUnifiedCapture(good, retiredDocument, identity);
const retiredReader = { unifiedInputs: async () => ({ value: retiredDocument }), unified: async () => ({ records: resolveUnified([{ ...identity, document: good }], '1.0.0') }) };
let panel = await unifiedPanel(catalog, retiredReader);
assert.equal(toolOnlyCell(panel).tooltip.candidates.find(candidate => candidate.key === 'dynamo').block.verdict, 'MATCH');
delete good.changes.id;
retiredDocument.cases.id.historical_ids = ['UNIFIED.1.a'];
good.changes.retired.case_key = 'UNIFIED.1.a';
good.changes.retired.stimulus.inline = { ...request, input: 'old', chunks: [{ delta_text: 'old' }] };
await validateUnifiedCapture(good, retiredDocument, identity);
panel = await unifiedPanel(catalog, retiredReader);
assert.match(toolOnlyCell(panel).tooltip.candidates.find(candidate => candidate.key === 'dynamo').block.unavailable, /mismatch \(input, chunks\)/);
assert.equal(toolOnlyCell(panel).cmp.dynamo.err, 0);
assert.equal(toolOnlyCell(panel).cmp.dynamo.na, 1);

catalog.sources.candidates.push(
  { mode: 'unified', implementation: 'dynamo_v2', version: '0.9.0', source: 'older.yaml', native_unified_families: ['qwen3'] },
  { mode: 'unified', implementation: 'vllm_python', version: '0.26.0', source: 'peer.yaml' },
);
const controls = tabCandidates(catalog, catalog.metadata.tabs.find((tab) => tab.id === 'tab-unified'));
const peerKey = controls.find(({ source }) => source.implementation === 'vllm_python').control.key;
const olderKey = controls.find(({ source }) => source.implementation === 'dynamo_v2' && source.version === '0.9.0').control.key;
const loaded = [];
const selectionReader = {
  unifiedInputs: async () => ({ value: document }),
  unified: async (family, implementation, version) => {
    loaded.push(`${implementation}@${version}`);
    const observation = implementation === 'vllm_python' || version === '0.9.0'
      ? { error: { code: 'panic', detail: 'selected parser failed' } }
      : { value: { assembled: [], chunks: [] } };
    const capture = { provenance: { status: 'legacy', captured_with: { [implementation]: version } }, document: {},
      changes: { id: { case_key: input.display_id, stimulus: { ref: 'current' }, observation } }, metadata_changes: {}, document_overrides: {} };
    const source = { path: `${implementation}-${version}.yaml`, implementation, version };
    await validateUnifiedCapture(capture, document, source);
    return { records: resolveUnified([{ ...source, document: capture }], version) };
  },
};
const selectedCell = async (selected, reference) => {
  const result = await unifiedPanel(catalog, selectionReader, { selected, reference });
  return { panel: result, cell: toolOnlyCell(result) };
};
let selection = await selectedCell([peerKey], peerKey);
assert.deepEqual(loaded, ['vllm_python@0.26.0']);
assert.equal(selection.cell.status, 'problem');
assert.equal(selection.cell.cmp[peerKey].err, 1);
assert.equal(selection.cell.tooltip.candidates.find(({ key }) => key === peerKey).block.error, 'selected parser failed');
selection = await selectedCell([olderKey, 'dynamo'], olderKey);
assert.equal(selection.cell.status, 'problem');
selection = await selectedCell([olderKey, 'dynamo'], 'dynamo');
assert.equal(selection.cell.status, 'ok');
selection = await selectedCell([peerKey], 'golden');
assert.equal(selection.cell.status, 'ok');
selection = await selectedCell([peerKey], null);
assert.equal(selection.cell.status, 'ok');
assert.equal(selection.panel.stats.fixture_cases, 1);
loaded.length = 0;
const emptyPanel = await unifiedPanel(catalog, selectionReader, { selected: [], reference: null });
assert.deepEqual(loaded, []);
assert.deepEqual(emptyPanel.rows, []);
await assert.rejects(selectedCell([peerKey], 'dynamo'), /reference is not loaded/);
await assert.rejects(selectedCell([peerKey], 'unknown'), /unknown Unified reference/);
console.log('Unified projected mapping values, recorded errors, and stimulus admission passed');

const familyName = index => `fixture_family_${index}`;
// Three families cover the left-only, shared and right-only regions of two sets.
const coverageFamilies = Array.from({ length: 3 }, (_, index) => familyName(index));
const coverageFixture = scopes => {
  const fixtureCatalog = structuredClone(catalog);
  // Keep authored inventory independent of selections so rendering every family fails.
  const families = [...coverageFamilies];
  fixtureCatalog.metadata.unified_presentation.scenario_families.tool_only = families;
  fixtureCatalog.sources.unified = families.map(family => ({ family, kind: 'inputs-and-golden', path: `${family}/inputs.yaml` }));
  // These implementation IDs exercise the real v1/v2 routing contract. The synthetic
  // semver only supplies valid candidate identities; it names no retained release.
  fixtureCatalog.sources.candidates = scopes.map((families, index) => ({
    mode: 'unified', implementation: `dynamo_v${index + 1}`, version: '1.0.0', capture_families: [...families],
    ...(index === 1 ? { native_unified_families: [...families] } : {}),
  }));
  const reads = [];
  const reader = {
    unifiedInputs: async family => ({ value: { ...structuredClone(document), input_document: { family }, golden_document: { family } } }),
    unified: async (family, implementation) => { reads.push(`${family}:${implementation}`); return { records: new Map() }; },
  };
  const descriptors = tabCandidates(fixtureCatalog, { id: 'tab-unified', mode: 'unified' });
  const keys = fixtureCatalog.sources.candidates.map(source => descriptors.find(item => item.source.implementation === source.implementation).control.key);
  return { catalog: fixtureCatalog, reader, reads, keys };
};
const familySubsets = Array.from({ length: 2 ** coverageFamilies.length }, (_, mask) =>
  coverageFamilies.filter((_, index) => mask & (1 << index)));
for (const left of familySubsets) for (const right of familySubsets) {
  const scopes = [left, right];
  for (const reverse of [false, true]) {
    const fixture = coverageFixture(scopes);
    const selected = reverse ? [...fixture.keys].reverse() : fixture.keys;
    const context = JSON.stringify({ scopes, selected });
    const panel = await unifiedPanel(fixture.catalog, fixture.reader, { selected, reference: null });
    const expectedFamilies = [...new Set(scopes.flat())].sort();
    assert.deepEqual(panel.rows.map(row => row.family), expectedFamilies, context);
    for (const family of expectedFamilies) for (const [index, key] of fixture.keys.entries()) {
      assert.equal(selectedCaptureOutcome(toolOnlyCell(panel, family), key),
        scopes[index].includes(family) ? 'missing' : 'unsupported', context);
    }
    const expectedReads = scopes.flatMap((families, index) => families.map(family =>
      `${family}:${fixture.catalog.sources.candidates[index].implementation}`)).sort();
    assert.deepEqual(fixture.reads.sort(), expectedReads, context);
  }
}
console.log(`${familySubsets.length ** 2 * 2} generated coverage combinations preserve family unions, outcomes and reads`);

const [firstFamily, sharedFamily, lastFamily] = coverageFamilies;
const { catalog: unionCatalog, reader: unionReader, reads: unionReads } = coverageFixture([
  [firstFamily, sharedFamily], [sharedFamily, lastFamily],
]);

const scopedCatalog = structuredClone(unionCatalog);
scopedCatalog.metadata.unified_presentation.scenario_families.tool_only = [sharedFamily, lastFamily];
const scopedReader = { ...unionReader, unifiedInputs: async family => {
  const result = await unionReader.unifiedInputs(family);
  if (family === firstFamily) result.value.cases = {};
  return result;
} };
const scopedPanel = await unifiedPanel(scopedCatalog, scopedReader, { selected: ['dynamo', 'dynamo_v1@1.0.0'], reference: null });
const scopedCell = toolOnlyCell(scopedPanel, firstFamily);
assert.equal(selectedCaptureOutcome(scopedCell, 'dynamo_v1@1.0.0'), 'unsupported');
assert.deepEqual(scopedCell.tooltip.candidates.find(({ key }) => key === 'dynamo_v1@1.0.0').block, {
  unavailable: `Not applicable to ${firstFamily}`, unavailable_code: 'scenario_not_applicable',
});

for (const implementation of ['dynamo_v1', 'dynamo_v1_jail']) {
  const fixture = coverageFixture([[firstFamily], [sharedFamily]]);
  fixture.catalog.capture_generation.current = coverageFamilies.map(family => ({ family, implementation, version: '11.0.13' }));
  fixture.catalog.sources.candidates = fixture.catalog.sources.candidates.filter(source => source.implementation === 'dynamo_v2');
  for (const [version, families] of [['11.0.13', coverageFamilies], ['10.2.2', [sharedFamily]], ['10.0.1', [firstFamily]], ['9.2.13', [sharedFamily]]]) {
    fixture.catalog.sources.candidates.push({ mode: 'unified', implementation, version, capture_families: families });
  }
  const choices = tabCandidates(fixture.catalog, { id: 'tab-unified', mode: 'unified' }).filter(item => item.source.implementation === implementation);
  assert.deepEqual(choices.map(item => item.source.release_choice), ['Latest', '10.x', '9.x']);
  assert.deepEqual(choices[1].source.family_versions, { [sharedFamily]: '10.2.2', [firstFamily]: '10.0.1' });
  const reads = [];
  const reader = { ...fixture.reader, unified: async (family, impl, version) => {
    reads.push([family, impl, version]);
    return { records: new Map() };
  } };
  const key = `${implementation}@10.x`;
  const panel = await unifiedPanel(fixture.catalog, reader, { selected: [key], reference: null });
  assert.deepEqual(panel.rows.map(row => row.family), [...coverageFamilies].sort(), 'missing captures must retain applicable GOLDEN');
  assert.deepEqual(reads.sort(), [[firstFamily, implementation, '10.0.1'], [sharedFamily, implementation, '10.2.2']].sort());
  const missing = toolOnlyCell(panel, lastFamily).tooltip.candidates;
  assert.equal(missing.find(item => item.key === key).block.unavailable, 'No capture for this major');
  assert.ok(missing.find(item => item.key === 'golden').block.events);
  assert.equal(toolOnlyCell(panel, firstFamily).tooltip.candidates.find(item => item.key === key).version, '10.0.1');
}

// A family declared `v1_parser: false` has no v1 Latest file. Its cells read as the
// recorded unsupported placeholder would, while an undeclared absence stays missing.
for (const implementation of ['dynamo_v1', 'dynamo_v1_jail']) {
  const fixture = coverageFixture([[firstFamily], [sharedFamily]]);
  const recorded = coverageFamilies.filter(family => family !== lastFamily);
  fixture.catalog.capture_generation.current = recorded.map(family => ({ family, implementation, version: '11.0.13' }));
  fixture.catalog.sources.candidates = fixture.catalog.sources.candidates.filter(source => source.implementation === 'dynamo_v2');
  fixture.catalog.sources.candidates.push({ mode: 'unified', implementation, version: '11.0.13', capture_families: recorded });
  const key = `${implementation}@Latest`;
  const cell = async declared => {
    fixture.catalog.metadata.unified_capture_policy[implementation].no_parser_families = declared;
    return toolOnlyCell(await unifiedPanel(fixture.catalog, fixture.reader, { selected: [key], reference: null }), lastFamily);
  };
  const undeclared = await cell([]);
  assert.equal(undeclared.tooltip.candidates.find(item => item.key === key).block.unavailable, 'No current capture');
  assert.equal(selectedCaptureOutcome(undeclared, key), 'missing');
  const declared = await cell([lastFamily]);
  assert.deepEqual(declared.tooltip.candidates.find(item => item.key === key).block, {
    unavailable: { code: 'unsupported_family', detail: 'No registered reasoning + batch tool parser for this family' },
    unavailable_code: catalog.metadata.unavailable_categories?.unsupported_family || 'unsupported_family',
  });
  assert.equal(selectedCaptureOutcome(declared, key), 'unsupported');
  // The declared cell names the shared Latest release, as the recorded placeholder did.
  assert.equal(declared.tooltip.candidates.find(item => item.key === key).version, '11.0.13');
}

const inventoryCatalog = structuredClone(scopedCatalog);
inventoryCatalog.sources.candidates.find(item => item.implementation === 'dynamo_v2').capture_families.push(firstFamily);
inventoryCatalog.sources.candidates.find(item => item.implementation === 'dynamo_v2').native_unified_families.push(firstFamily);
// Fixed stress size exercises a large inventory without following live release counts.
for (let index = 0; index < 826; index++) {
  inventoryCatalog.sources.candidates.push({ mode: 'unified', implementation: 'dynamo_v1', version: `2.0.${index}`, capture_families: [firstFamily, sharedFamily] });
}
for (const implementation of ['sglang_python', 'vllm_python']) {
  inventoryCatalog.sources.candidates.push({ mode: 'unified', implementation, version: '1.0.0', capture_families: [firstFamily, sharedFamily] });
}
const inventoryDescriptors = tabCandidates(inventoryCatalog, { id: 'tab-unified', suite: 'unified', mode: 'unified' });
for (const options of [
  { selected: ['dynamo'] },
  { selected: ['dynamo_v1@1.0.0'], reference: 'dynamo_v1@1.0.0' },
  { selected: ['dynamo_v1@1.0.0'], reference: null },
  { selected: ['sglang_python@1.0.0'], reference: 'golden' },
  { selected: ['dynamo', 'sglang_python@1.0.0', 'vllm_python@1.0.0'], reference: null },
  {},
]) {
  const panel = await unifiedPanel(inventoryCatalog, scopedReader, options);
  const cell = toolOnlyCell(panel, firstFamily);
  const expected = inventoryDescriptors.filter(item => item.control.key === 'golden'
    || !options.selected || options.selected.includes(item.control.key)).map(item => item.control.key);
  assert.deepEqual(Object.keys(cell.cmp), expected);
  assert.deepEqual(cell.tooltip.candidates.map(item => item.key), expected);
  assert.deepEqual(panel.candidates, inventoryDescriptors.map(item => item.control), 'selectors retain the full registered inventory');
  assert.equal(cell.status, 'na');
  for (const key of expected) {
    assert.equal(selectedCaptureOutcome(cell, key), 'unsupported');
    assert.deepEqual(cell.tooltip.candidates.find(item => item.key === key).block, {
      unavailable: `Not applicable to ${firstFamily}`, unavailable_code: 'scenario_not_applicable',
    });
  }
}
console.log('NA comparisons and popup candidates scale with selection across the full release inventory');

// Historical observations cannot introduce families outside current native support.
const outsideFamily = familyName(coverageFamilies.length);
const nativeOnlyCatalog = structuredClone(unionCatalog);
const v2 = nativeOnlyCatalog.sources.candidates.find(item => item.implementation === 'dynamo_v2');
v2.capture_families.push(firstFamily, outsideFamily);
nativeOnlyCatalog.sources.unified.push({ family: outsideFamily, kind: 'inputs-and-golden', path: `${outsideFamily}/inputs.yaml` });
assert.equal(sourceCapturesFamily(v2, outsideFamily), false);
assert.equal(sourceCapturesFamily(v2, outsideFamily, { nativeOnly: false }), true, 'archive parity retains split historical records');
unionReads.length = 0;
const nativeOnly = await unifiedPanel(nativeOnlyCatalog, unionReader, { selected: ['dynamo'], reference: null });
assert.deepEqual(nativeOnly.rows.map(row => row.family), [sharedFamily, lastFamily]);
assert.deepEqual(unionReads.sort(), [`${sharedFamily}:dynamo_v2`, `${lastFamily}:dynamo_v2`]);
v2.native_unified_families = [];
assert.deepEqual((await unifiedPanel(nativeOnlyCatalog, unionReader, { selected: ['dynamo'], reference: null })).rows, [], 'current native eligibility bounds Dynamo v2 rows');
delete v2.native_unified_families;
await assert.rejects(unifiedPanel(nativeOnlyCatalog, unionReader, { selected: ['dynamo'], reference: null }), /version-specific UnifiedParser eligibility/);
console.log('Dynamo v2 rows and reads exclude split captures and reject missing route eligibility');

// Main retains historical Combined observations beside current native results.
// Missing historical route proof must not replace recorded errors with "No parser".
for (const historicalNative of [[], ['qwen3']]) for (const observedError of [true, false]) {
  const historicalCatalog = structuredClone(catalog);
  const historical = historicalCatalog.sources.candidates.find(item => item.implementation === 'dynamo_v2' && item.version === '0.9.0');
  historical.native_unified_families = historicalNative;
  loaded.length = 0;
  const historicalReader = { ...selectionReader, async unified(...args) {
    const result = await selectionReader.unified(...args);
    if (!observedError) for (const record of result.records.values()) record.value.observation = { value: { assembled: [], chunks: [] } };
    return result;
  } };
  const historicalPanel = await unifiedPanel(historicalCatalog, historicalReader, { selected: [olderKey], reference: null });
  assert.deepEqual(historicalPanel.rows.map(row => row.family), ['qwen3'], 'recorded historical results use current family eligibility without claiming an old native route');
  assert.equal(selectedCaptureOutcome(toolOnlyCell(historicalPanel), olderKey), observedError ? 'error' : 'pass');
  assert.deepEqual(loaded, ['dynamo_v2@0.9.0']);
  assert.deepEqual(historical.native_unified_families, historicalNative, 'display cannot rewrite historical native support');
  assert.match(historicalPanel.candidates.find(item => item.key === olderKey).label, /recorded history/);
}
console.log('historical Dynamo results remain visible independently of native-route proof');

const aliasName = `${input.display_id}.retired`;
const aliasInputs = structuredClone(document);
aliasInputs.cases.id.historical_ids = [aliasName];
aliasInputs.cases.retired = { ...structuredClone(input), lifecycle: 'retired', display_id: null, historical_ids: [], request: null, golden: null };
const aliasReader = (exactError, reverse, mismatch, extraRetired = false, bindings = {}) => ({
  unifiedInputs: async () => ({ value: aliasInputs }),
  unified: async () => {
    const oldRequest = structuredClone(request);
    if (mismatch === 'synthetic_finish') oldRequest.chunks.push({ delta_text: '‹finish›' });
    if (mismatch === 'chunks') oldRequest.chunks.push({ delta_text: 'finish' });
    if (mismatch === 'input') oldRequest.input = 'older input';
    const capture = { provenance: { status: 'legacy', captured_with: { dynamo_v2: '1.0.0' } }, document: {},
      changes: {
        id: { case_key: input.display_id, stimulus: { ref: 'current' }, observation: exactError ? { error: { code: 'panic', detail: 'recorded error' } } : { value: { assembled: [], chunks: [] } } },
        retired: { case_key: aliasName, stimulus: { inline: oldRequest }, observation: { value: { assembled: [{ kind: 'text', text: 'old result' }], chunks: [] } } },
      }, metadata_changes: {}, document_overrides: {} };
    if (bindings.normalizedActive) capture.changes.id.stimulus = { inline: structuredClone(oldRequest) };
    if (bindings.sameObservation) capture.changes.retired.observation = structuredClone(capture.changes.id.observation);
    await validateUnifiedCapture(capture, aliasInputs, identity);
    const entries = [...resolveUnified([{ ...identity, document: capture }], '1.0.0')];
    if (extraRetired) {
      aliasInputs.cases.retired2 = structuredClone(aliasInputs.cases.retired);
      const other = structuredClone(entries.find(([id]) => id === 'retired')[1]);
      other.value.observation = { value: { assembled: [], chunks: [] } };
      entries.push(['retired2', other]);
    }
    return { records: new Map(reverse ? entries.reverse() : entries) };
  },
});
for (const exactError of [false, true]) for (const reverse of [false, true]) for (const mismatch of ['chunks', 'input', 'synthetic_finish']) for (const extraRetired of [false, true]) {
  const result = await unifiedPanel(catalog, aliasReader(exactError, reverse, mismatch, extraRetired), { selected: ['dynamo'], reference: null });
  assert.equal(selectedCaptureOutcome(toolOnlyCell(result), 'dynamo'), exactError ? 'error' : 'pass', 'retired request mismatches cannot replace or conflict with an exact capture binding');
}
for (const reverse of [false, true]) {
  await assert.rejects(unifiedPanel(catalog, aliasReader(false, reverse, null), { selected: ['dynamo'], reference: null }),
    /conflicting historical aliases/, 'contradictory exact request bindings must still fail');
}
for (const exactError of [false, true]) for (const reverse of [false, true]) {
  await assert.rejects(unifiedPanel(catalog, aliasReader(exactError, reverse, 'synthetic_finish', false,
    { normalizedActive: true }), { selected: ['dynamo'], reference: null }),
  /conflicting historical aliases/, 'normalization cannot hide contradictory equally ranked observations');
  const consistent = await unifiedPanel(catalog, aliasReader(exactError, reverse, 'synthetic_finish', false,
    { normalizedActive: true, sameObservation: true }), { selected: ['dynamo'], reference: null });
  assert.equal(selectedCaptureOutcome(toolOnlyCell(consistent), 'dynamo'), exactError ? 'error' : 'pass',
    'equivalent normalized observations remain readable in either alias order');
}
console.log('historical alias resolution preserves exact request bindings and rejects real conflicts');

} finally {
  for (const key of Object.getOwnPropertyNames(globalThis)) {
    if (!Object.hasOwn(savedGlobals, key) && Object.getOwnPropertyDescriptor(globalThis, key).configurable) delete globalThis[key];
  }
  for (const [key, descriptor] of Object.entries(savedGlobals)) {
    if (descriptor.configurable) Object.defineProperty(globalThis, key, descriptor);
  }
}

});

await test('links contracts', async () => {
const savedGlobals = Object.getOwnPropertyDescriptors(globalThis);
try {
const { default: assert } = await import('node:assert/strict');
const { access, readFile } = await import('node:fs/promises');
const { createSourceLink } = await import('./presentation.js');


const root = new URL('../../', import.meta.url);
const local = createSourceLink('http://host.test/nested/');
assert.equal(local('parsers/v1/src/tool_calling/config.rs'), 'http://host.test/nested/parsers/v1/src/tool_calling/config.rs');
const catalog = JSON.parse(await readFile(new URL('conformance/viewer-catalog.json', root)));
for (const target of Object.values(catalog.metadata.documentation)) await access(new URL(target, root));
const publication = { schema: 1, revision: 'a'.repeat(40), catalog_revision: catalog.revision };
const web = createSourceLink('http://host.test/nested/', publication, catalog.revision);
assert.equal(web('parsers/v1/src/tool_calling/config.rs'), `https://github.com/ai-dynamo/frontend-crates/blob/${publication.revision}/parsers/v1/src/tool_calling/config.rs`);
assert.ok(web('parsers/v1/src/tool_calling/').includes(`/tree/${publication.revision}/`));
const cachedPublication = { ...publication, generated_revision: 'b'.repeat(40) };
const cachedWeb = createSourceLink('http://host.test/nested/', cachedPublication, catalog.revision);
assert.ok(cachedWeb('parsers/v1/src/tool_calling/config.rs').includes(`/${cachedPublication.revision}/`));
for (const revision of ['main', 'short', 'a'.repeat(39), null]) assert.throws(() => createSourceLink('http://host.test/', { ...publication, revision }, catalog.revision), /Publication/);
for (const revision of ['main', 'short', 'b'.repeat(39), null]) assert.throws(() => createSourceLink('http://host.test/', { ...publication, generated_revision: revision }, catalog.revision), /Publication/);
assert.throws(() => createSourceLink('http://host.test/', publication, 'other'), /Publication/);
for (const target of ['../outside', '/etc/passwd', 'javascript:invalid', 'a\\b', 'a//b']) assert.throws(() => local(target), /Invalid source/);
console.log('Source targets resolve under root/nested hosting and immutable publication identity');

} finally {
  for (const key of Object.getOwnPropertyNames(globalThis)) {
    if (!Object.hasOwn(savedGlobals, key) && Object.getOwnPropertyDescriptor(globalThis, key).configurable) delete globalThis[key];
  }
  for (const [key, descriptor] of Object.entries(savedGlobals)) {
    if (descriptor.configurable) Object.defineProperty(globalThis, key, descriptor);
  }
}

});
