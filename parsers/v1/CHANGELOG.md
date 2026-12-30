# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [13.1.3](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v13.1.2...dynamo-parsers-v13.1.3) - 2026-12-29

### Performance

- *(kimi-k3)* Avoid an open-ended count for a string minLength ([#770](https://github.com/ai-dynamo/frontend-crates/pull/770))

## [13.1.2](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v13.1.1...dynamo-parsers-v13.1.2) - 2026-12-21

### Bug fixes

- *(kimi-k3)* P2 drop unfinished v1 calls (DIS-3680) ([#797](https://github.com/ai-dynamo/frontend-crates/pull/797))

## [13.1.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v13.1.0...dynamo-parsers-v13.1.1) - 2026-12-12

### Bug fixes

- *(parsers)* Pair MiniMax M3 closing tags both ways and drop malformed calls ([#805](https://github.com/ai-dynamo/frontend-crates/pull/805))

## [13.1.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v13.0.0...dynamo-parsers-v13.1.0) - 2026-12-11

### Features

- *(parsers)* Expose static parser registry capabilities (DIS-3562) ([#663](https://github.com/ai-dynamo/frontend-crates/pull/663))

## [12.0.3](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v12.0.2...dynamo-parsers-v12.0.3) - 2026-12-08

### Bug fixes

- *(kimi-k3)* Recover abandoned tool calls (DIS-3537) ([#647](https://github.com/ai-dynamo/frontend-crates/pull/647))

## [12.0.2](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v12.0.1...dynamo-parsers-v12.0.2) - 2026-12-07

### Bug fixes

- *(ci)* Run every ignored Rust test unless CI lists a reason ([#732](https://github.com/ai-dynamo/frontend-crates/pull/732))

## [12.0.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v12.0.0...dynamo-parsers-v12.0.1) - 2026-12-07

### Bug fixes

- *(renderer)* End Inkling generation prompts after the last message ([#726](https://github.com/ai-dynamo/frontend-crates/pull/726))

## [11.0.18](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v11.0.17...dynamo-parsers-v11.0.18) - 2026-12-04

### Bug fixes

- *(parsers)* Type MiniMax-M3 arguments declared in top-level schema unions (DIS-3433) ([#413](https://github.com/ai-dynamo/frontend-crates/pull/413))

## [11.0.17](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v11.0.16...dynamo-parsers-v11.0.17) - 2026-12-02

### Bug fixes

- *(parsers)* Preserve MiniMax M2 literal tool arguments (DIS-3435) ([#328](https://github.com/ai-dynamo/frontend-crates/pull/328))

### Chore

- *(conformance)* [P3] remove obsolete v1 fixture corpus (DIS-3310) ([#522](https://github.com/ai-dynamo/frontend-crates/pull/522))

## [11.0.16](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v11.0.15...dynamo-parsers-v11.0.16) - 2026-11-30

### Bug fixes

- *(parsers)* Relax JSON format requirements in Inkling parser (DIS-3424) ([#616](https://github.com/ai-dynamo/frontend-crates/pull/616))

## [11.0.15](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v11.0.14...dynamo-parsers-v11.0.15) - 2026-11-24

### Bug fixes

- *(parsers)* Keep negative number arguments in the pythonic tool parser (DIS-3425) ([#610](https://github.com/ai-dynamo/frontend-crates/pull/610))

## [11.0.14](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v11.0.13...dynamo-parsers-v11.0.14) - 2026-11-22

### Bug fixes

- *(gemma4)* Preserve Unicode keys in tool-call arguments (DIS-3405) ([#611](https://github.com/ai-dynamo/frontend-crates/pull/611))

### Chore

- *(parsers)* Remove code that only tests reach (DIS-3421) ([#623](https://github.com/ai-dynamo/frontend-crates/pull/623))

## [11.0.13] - Unreleased

### Bug fixes

- Recover a valid GLM call following malformed header text without corrupting its function name.
- Reject malformed escaped quotation in unquoted MiniMax M3 invocation names.

## [11.0.12](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v11.0.11...dynamo-parsers-v11.0.12) - 2026-11-13

### Bug fixes

- *(parsers)* Hold a lone `<` that may start the reasoning close marker ([#600](https://github.com/ai-dynamo/frontend-crates/pull/600))

## [11.0.11](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v11.0.10...dynamo-parsers-v11.0.11) - 2026-11-09

### Bug fixes

- *(parsers)* Add schema-safe native empty Qwen XML calls ([#570](https://github.com/ai-dynamo/frontend-crates/pull/570))

## [11.0.9](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v11.0.8...dynamo-parsers-v11.0.9) - 2026-11-07

### Bug fixes

- *(parsers)* Preserve GPT-OSS return-ending tool calls ([#556](https://github.com/ai-dynamo/frontend-crates/pull/556))

## [11.0.8](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v11.0.7...dynamo-parsers-v11.0.8) - 2026-11-06

### Bug fixes

- *(parsers)* Preserve ordinary JSON arrays without tool calls ([#559](https://github.com/ai-dynamo/frontend-crates/pull/559))

## [11.0.7](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v11.0.6...dynamo-parsers-v11.0.7) - 2026-11-04

### Bug fixes

- *(parsers-v2)* Let a declared type win over contradicting MiniMax-M3 literals ([#526](https://github.com/ai-dynamo/frontend-crates/pull/526))

## [11.0.6](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v11.0.5...dynamo-parsers-v11.0.6) - 2026-11-04

### Bug fixes

- *(structural-tag)* Canonicalize escaped local $ref targets before grammar compilation ([#516](https://github.com/ai-dynamo/frontend-crates/pull/516))

## [11.0.5](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v11.0.4...dynamo-parsers-v11.0.5) - 2026-11-03

### Bug fixes

- *(gpt-oss)* Recover the final message a malformed harmony header strands ([#236](https://github.com/ai-dynamo/frontend-crates/pull/236))

## [11.0.2](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v11.0.1...dynamo-parsers-v11.0.2) - 2026-11-03

### Bug fixes

- *(parsers)* [P1] coordinate Harmony vocabulary cache loading ([#513](https://github.com/ai-dynamo/frontend-crates/pull/513))

## [11.0.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v11.0.0...dynamo-parsers-v11.0.1) - 2026-11-02

### Bug fixes

- *(parsers)* Resolve XML tool argument types through $ref, allOf, type arrays, not and if/then/else ([#517](https://github.com/ai-dynamo/frontend-crates/pull/517))

## [10.2.4](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v10.2.3...dynamo-parsers-v10.2.4) - 2026-10-31

### Bug fixes

- *(parsers)* Drop whitespace-only content from tool-only jail turns ([#449](https://github.com/ai-dynamo/frontend-crates/pull/449))

### Bug fixes

- *(parsers)* Drop whitespace-only content from Nemotron V3 tool-only turns in the tool-calling jail, for callers that name the reasoning parser (`JailedStreamBuilder::reasoning_parser`, `apply_tool_calling_jail_with_reasoning_parser`). Every other parser pair and the existing entry points are unchanged ([#449](https://github.com/ai-dynamo/frontend-crates/pull/449))

## [10.2.3](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v10.2.2...dynamo-parsers-v10.2.3) - 2026-10-29

### Bug fixes

- *(parsers)* Hold back a partial force-reasoning start tag after a prefix ([#481](https://github.com/ai-dynamo/frontend-crates/pull/481))

### Documentation

- *(parsers)* Refresh library usage and contributor guides ([#492](https://github.com/ai-dynamo/frontend-crates/pull/492))

## [10.2.2](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v10.2.1...dynamo-parsers-v10.2.2) - 2026-10-26

### Bug fixes

- *(parsers)* Strip a force-reasoning <think> that follows text in one chunk ([#477](https://github.com/ai-dynamo/frontend-crates/pull/477))

## [10.2.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v10.2.0...dynamo-parsers-v10.2.1) - 2026-10-24

### Bug fixes

- *(parsers)* Accept whitespace between glm47 arg_key and arg_value ([#472](https://github.com/ai-dynamo/frontend-crates/pull/472))

## [10.2.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v10.1.0...dynamo-parsers-v10.2.0) - 2026-10-23

### Features

- Add Muse Spark Open parsers and Chat/Responses tool support ([#450](https://github.com/ai-dynamo/frontend-crates/pull/450))

## [10.1.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v10.0.7...dynamo-parsers-v10.1.0) - 2026-10-22

### Features

- *(parsers)* Share Kimi grammars and add v2 structural tags ([#349](https://github.com/ai-dynamo/frontend-crates/pull/349))

## [10.0.7](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v10.0.6...dynamo-parsers-v10.0.7) - 2026-10-16

### Bug fixes

- *(parsers)* Consume DSML separators in v1/v2 and preserve streamed metadata ([#405](https://github.com/ai-dynamo/frontend-crates/pull/405))

## [10.0.6](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v10.0.5...dynamo-parsers-v10.0.6) - 2026-10-16

### Bug fixes

- *(parsers)* Keep dotted tool names whole in the harmony parser ([#416](https://github.com/ai-dynamo/frontend-crates/pull/416))

## [10.0.5](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v10.0.4...dynamo-parsers-v10.0.5) - 2026-10-15

### Bug fixes

- *(parsers)* Re-jail a complete start marker in trailing content ([#408](https://github.com/ai-dynamo/frontend-crates/pull/408))

## [10.0.4](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v10.0.3...dynamo-parsers-v10.0.4) - 2026-10-15

### Bug fixes

- *(parsers)* Recover GPT-OSS streams after Harmony parse errors ([#409](https://github.com/ai-dynamo/frontend-crates/pull/409))

## [10.0.3](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v10.0.2...dynamo-parsers-v10.0.3) - 2026-10-13

### Bug fixes

- *(parsers)* Stop jailing gpt-oss answers on short '<' prefixes and keep bare text after failed harmony parse ([#336](https://github.com/ai-dynamo/frontend-crates/pull/336))

## [10.0.0] - 2026-10-08

### Breaking changes

- Use `dynamo-protocols` 8.0 for the protocol types exposed in the public API.
  Consumers sharing those types must upgrade to protocols 8.x.

## [9.2.12](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v9.2.11...dynamo-parsers-v9.2.12) - 2026-10-08

### Bug fixes

- *(jail)* Emit each index once per chunk under guided streaming ([#352](https://github.com/ai-dynamo/frontend-crates/pull/352))

## [9.2.11](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v9.2.10...dynamo-parsers-v9.2.11) - 2026-10-08

### Bug fixes

- *(kimi-k3)* Generate unique tool-call IDs across turns ([#353](https://github.com/ai-dynamo/frontend-crates/pull/353))

## [9.2.9](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v9.2.8...dynamo-parsers-v9.2.9) - 2026-10-07

### Bug fixes

- *(parsers)* Suppress K3 marker leaks and fix empty XML tool calls ([#331](https://github.com/ai-dynamo/frontend-crates/pull/331))

## [9.2.7] - 2026-10-02

### Bug fixes

- Preserve GLM47 calls to unknown tools for request-scoped validation by the executor, and refresh the V1 conformance capture.

## [9.2.3](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v9.2.2...dynamo-parsers-v9.2.3) - 2026-10-01

### Bug fixes

- *(parsers)* Retain GLM scalar types for non-string unions in v1 ([#280](https://github.com/ai-dynamo/frontend-crates/pull/280))

## [9.2.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v9.1.1...dynamo-parsers-v9.2.0) - 2026-09-29

### Features

- Kimi K3 structural tag default ([#196](https://github.com/ai-dynamo/frontend-crates/pull/196))

## [9.1.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v9.1.0...dynamo-parsers-v9.1.1) - 2026-09-25

### Bug fixes

- *(parsers)* Allow EOS after native Kimi K3 tool calls ([#292](https://github.com/ai-dynamo/frontend-crates/pull/292))

### Chore

- Trivial rename legacy stream conventions ([#264](https://github.com/ai-dynamo/frontend-crates/pull/264))

## [9.1.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v9.0.1...dynamo-parsers-v9.1.0) - 2026-09-22

### Features

- Add GLM-5.3 UnifiedParser support (part 1) ([#234](https://github.com/ai-dynamo/frontend-crates/pull/234))

## [9.0.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v9.0.0...dynamo-parsers-v9.0.1) - 2026-09-21

### Bug fixes

- *(parser)* Preserve XML argument order ([#223](https://github.com/ai-dynamo/frontend-crates/pull/223))

## [9.0.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v8.2.2...dynamo-parsers-v9.0.0) - 2026-09-11

### Bug fixes

- *(parsers)* [**breaking**] Require `dynamo-protocols` 6.x.

## [8.2.2](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v8.2.1...dynamo-parsers-v8.2.2) - 2026-09-09

### Bug fixes

- *(parsers)* Serialize GLM tool-call arguments in source order ([#220](https://github.com/ai-dynamo/frontend-crates/pull/220))

## [8.2.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v8.2.0...dynamo-parsers-v8.2.1) - 2026-09-09

### Bug fixes

- *(parsers)* Keep string-typed GLM tool arguments verbatim ([#215](https://github.com/ai-dynamo/frontend-crates/pull/215))

## [8.2.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v8.1.0...dynamo-parsers-v8.2.0) - 2026-08-25

### Features

- *(parsers)* Port kimi_k2 to the v2 parser ([#191](https://github.com/ai-dynamo/frontend-crates/pull/191))

## [8.1.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v8.0.0...dynamo-parsers-v8.1.0) - 2026-08-21

### Features

- *(parsers)* Stream guided tool calls in v1 and v2 ([#194](https://github.com/ai-dynamo/frontend-crates/pull/194))

## [8.0.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v7.1.1...dynamo-parsers-v8.0.0) - 2026-08-14

### Features

- *(parsers)* [**breaking**] Add native Kimi K2 structural-tag generation and make `StructuralTagBuilder` non-exhaustive ([#188](https://github.com/ai-dynamo/frontend-crates/pull/188))

## [7.1.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v7.1.0...dynamo-parsers-v7.1.1) - 2026-08-08

### Miscellaneous

- Update Cargo.lock dependencies

## [7.1.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v7.0.3...dynamo-parsers-v7.1.0) - 2026-08-06

### Features

- *(protocols)* Include token ids in chat logprobs ([#161](https://github.com/ai-dynamo/frontend-crates/pull/161))

## [7.0.3](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v7.0.2...dynamo-parsers-v7.0.3) - 2026-08-03

### Miscellaneous

- Update Cargo.lock dependencies

## [7.0.2](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v7.0.1...dynamo-parsers-v7.0.2) - 2026-08-03

### Miscellaneous

- Update Cargo.lock dependencies

## [7.0.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v7.0.0...dynamo-parsers-v7.0.1) - 2026-07-30

### Bug fixes

- *(parsers)* Tools are leaking in the reasoning content (deepseek) ([#144](https://github.com/ai-dynamo/frontend-crates/pull/144))

## [7.0.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v6.0.4...dynamo-parsers-v7.0.0) - 2026-07-29

### Features

- Add support for Kimi-K3 ([#145](https://github.com/ai-dynamo/frontend-crates/pull/145))

## [6.0.4](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v6.0.3...dynamo-parsers-v6.0.4) - 2026-07-28

### Miscellaneous

- Update Cargo.lock dependencies

## [6.0.3](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v6.0.2...dynamo-parsers-v6.0.3) - 2026-07-28

### Bug fixes

- *(GUI)* Restore tooltip coloring + grammar popup; repair the fixture corpus and restore leak detection ([#142](https://github.com/ai-dynamo/frontend-crates/pull/142))

## [6.0.2](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v6.0.1...dynamo-parsers-v6.0.2) - 2026-07-27

### Miscellaneous

- Update Cargo.lock dependencies

## [6.0.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v6.0.0...dynamo-parsers-v6.0.1) - 2026-07-27

### Bug fixes

- *(parsers)* Harden MiniMax M3 parser ([#133](https://github.com/ai-dynamo/frontend-crates/pull/133))

## [6.0.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v5.1.3...dynamo-parsers-v6.0.0) - 2026-07-27

### Features

- *(parsers)* Add Inkling tool-call and reasoning parsers ([#120](https://github.com/ai-dynamo/frontend-crates/pull/120))

## [5.1.3](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v5.1.2...dynamo-parsers-v5.1.3) - 2026-07-24

### Performance

- *(parsers)* Switch Pythonic parser to Ruff ([#141](https://github.com/ai-dynamo/frontend-crates/pull/141))

## [5.1.2](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v5.1.1...dynamo-parsers-v5.1.2) - 2026-07-22

### Miscellaneous

- Update Cargo.lock dependencies

## [5.1.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v5.1.0...dynamo-parsers-v5.1.1) - 2026-07-21

### Miscellaneous

- Update Cargo.lock dependencies

## [5.1.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v5.0.1...dynamo-parsers-v5.1.0) - 2026-07-17

### Features

- *(parsers-v2)* Streaming tool-call parsers for Gemma 4, GLM, Kimi K2, MiniMax M2/M3 (preserve surrounding text) ([#80](https://github.com/ai-dynamo/frontend-crates/pull/80))

## [5.0.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v5.0.0...dynamo-parsers-v5.0.1) - 2026-07-14

### Miscellaneous

- Update Cargo.lock dependencies

## [5.0.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v4.1.2...dynamo-parsers-v5.0.0) - 2026-07-13

### Bug fixes

- Add minimax m2 reasoning parser ([#108](https://github.com/ai-dynamo/frontend-crates/pull/108))

## [4.1.2](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v4.1.1...dynamo-parsers-v4.1.2) - 2026-07-11

### Miscellaneous

- Update Cargo.toml dependencies

## [4.1.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v4.1.0...dynamo-parsers-v4.1.1) - 2026-07-10

### Bug fixes

- *(jail)* Normalize terminal tool-call emissions ([#101](https://github.com/ai-dynamo/frontend-crates/pull/101))

## [4.1.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v4.0.1...dynamo-parsers-v4.1.0) - 2026-07-08

### Features

- *(conformance)* Version toolcalling fixtures by peer parser version ([#93](https://github.com/ai-dynamo/frontend-crates/pull/93))

## [4.0.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v4.0.0...dynamo-parsers-v4.0.1) - 2026-07-08

### Miscellaneous

- Upgrade Rust toolchain to 1.96.1 to match Dynamo ([#99](https://github.com/ai-dynamo/frontend-crates/pull/99))

## [4.0.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v3.1.1...dynamo-parsers-v4.0.0) - 2026-07-07

### Performance

- Make tool-call jail completion incremental ([#94](https://github.com/ai-dynamo/frontend-crates/pull/94))

## [3.1.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v3.1.0...dynamo-parsers-v3.1.1) - 2026-07-06

### Refactoring

- *(parsers)* Group v1/v2/v2-py under parsers/, stop publishing test-only binding (part 1) ([#95](https://github.com/ai-dynamo/frontend-crates/pull/95))

## [3.1.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v3.0.0...dynamo-parsers-v3.1.0) - 2026-07-02

### Features

- *(parsers)* Move v1 tool-call jail into dynamo-parsers + sync #11045 (DIS-2296)

## [3.0.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2.1.2...dynamo-parsers-v3.0.0) - 2026-06-26

### Documentation

- Migrate parser docs from Dynamo into frontend-crates ([#82](https://github.com/ai-dynamo/frontend-crates/pull/82))

### Features

- Add MiniMax M3 tool-calling, reasoning, and conformance coverage ([#83](https://github.com/ai-dynamo/frontend-crates/pull/83))

## [2.1.2](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2.1.1...dynamo-parsers-v2.1.2) - 2026-06-23

### Bug fixes

- Stop granite reasoning parser leaking markers across spans and split chunks ([#75](https://github.com/ai-dynamo/frontend-crates/pull/75))
- Strip dangling reasoning end marker for non-ASCII delimiter families (Kimi unicode) ([#74](https://github.com/ai-dynamo/frontend-crates/pull/74))

## [2.1.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2.1.0...dynamo-parsers-v2.1.1) - 2026-06-23

### Bug fixes

- *(parsers)* Drop tool calls truncated mid-parameter-value ([#72](https://github.com/ai-dynamo/frontend-crates/pull/72))

## [2.1.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2.0.1...dynamo-parsers-v2.1.0) - 2026-06-23

### Features

- Jamba never-leaks tool-call markup on malformed input ([#69](https://github.com/ai-dynamo/frontend-crates/pull/69))

## [2.0.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2.0.0...dynamo-parsers-v2.0.1) - 2026-06-22

### Bug fixes

- *(parsers)* Align hermes tool-call parser to never leak markup ([#63](https://github.com/ai-dynamo/frontend-crates/pull/63))

## [2.0.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v1.4.2...dynamo-parsers-v2.0.0) - 2026-06-17

### Bug fixes

- *(parsers)* Stop qwen25 tool-call parser from leaking <tool_call> markup ([#61](https://github.com/ai-dynamo/frontend-crates/pull/61))

## [1.4.2](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v1.4.1...dynamo-parsers-v1.4.2) - 2026-06-17

### Bug fixes

- *(parsers)* Stop mistral parser leaking [TOOL_CALLS] into content ([#60](https://github.com/ai-dynamo/frontend-crates/pull/60))

## [1.4.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v1.4.0...dynamo-parsers-v1.4.1) - 2026-06-16

### Miscellaneous

- Update Cargo.toml dependencies

## [1.4.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v1.3.0...dynamo-parsers-v1.4.0) - 2026-06-12

### Features

- Add parser conformance capture workflow ([#42](https://github.com/ai-dynamo/frontend-crates/pull/42))
