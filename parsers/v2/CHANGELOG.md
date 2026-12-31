# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.11.10](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.11.9...dynamo-parsers-v2-v0.11.10) - 2026-12-25

### Performance

- *(parsers-v2)* Reduce streaming tool parser CPU time ([#889](https://github.com/ai-dynamo/frontend-crates/pull/889))

## [0.11.9](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.11.8...dynamo-parsers-v2-v0.11.9) - 2026-12-24

### Bug fixes

- *(parsers-v2)* Honor rejection of incomplete native tool calls ([#804](https://github.com/ai-dynamo/frontend-crates/pull/804))

## [0.11.8](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.11.7...dynamo-parsers-v2-v0.11.8) - 2026-12-24

### Features

- *(parsers-v2)* Share Gemma 4 tool marker resolution and stop matching ([#894](https://github.com/ai-dynamo/frontend-crates/pull/894))

## [0.11.7](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.11.6...dynamo-parsers-v2-v0.11.7) - 2026-12-23

### Bug fixes

- *(parsers)* Tell a literal GLM </think> from the control token ([#883](https://github.com/ai-dynamo/frontend-crates/pull/883))

## [0.11.6](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.11.5...dynamo-parsers-v2-v0.11.6) - 2026-12-21

### Features

- *(parsers)* Align Unified token input for Gemma 4 and Kimi K3 ([#826](https://github.com/ai-dynamo/frontend-crates/pull/826))

## [0.11.5](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.11.4...dynamo-parsers-v2-v0.11.5) - 2026-12-16

### Features

- *(parsers-v2)* Gate harmony parser behind default feature ([#824](https://github.com/ai-dynamo/frontend-crates/pull/824))

## [0.11.4](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.11.3...dynamo-parsers-v2-v0.11.4) - 2026-12-15

### Features

- *(parsers-v2)* Add a JSON answer framing that keeps markers inside its strings ([#780](https://github.com/ai-dynamo/frontend-crates/pull/780))

## [0.11.3](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.11.2...dynamo-parsers-v2-v0.11.3) - 2026-12-14

### Bug fixes

- *(parsers-v2)* Add deepseekv41 alias to unified registry ([#778](https://github.com/ai-dynamo/frontend-crates/pull/778))

## [0.11.2](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.11.1...dynamo-parsers-v2-v0.11.2) - 2026-12-12

### Bug fixes

- *(parsers)* Pair MiniMax M3 closing tags both ways and drop malformed calls ([#805](https://github.com/ai-dynamo/frontend-crates/pull/805))

## [0.11.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.11.0...dynamo-parsers-v2-v0.11.1) - 2026-12-11

### Bug fixes

- *(beam)* Keep bare object parameters open when copying definitions ([#817](https://github.com/ai-dynamo/frontend-crates/pull/817))

## [0.10.23](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.10.22...dynamo-parsers-v2-v0.10.23) - 2026-12-11

### Documentation

- Fix stale agent and conformance instructions, add PR and capture rules ([#768](https://github.com/ai-dynamo/frontend-crates/pull/768))

### Features

- *(parsers-v2)* Add Solar Open2 unified parser ([#754](https://github.com/ai-dynamo/frontend-crates/pull/754))

## [0.10.22] - Unreleased

### Features

- *(parsers-v2)* Type GLM-4.7 and MiniMax-M3 native argument text JSON-first through the shared schema facts: text that is valid JSON and provably fits the parameter schema becomes that value, otherwise text the schema admits as a string stays verbatim. Numeric bounds are evaluated exactly, MiniMax-M3 array items follow the same policy as scalars when every item shares one item schema, and a string-only schema keeps text whose JSON reading it does not type.
- *(parsers-v2)* Resolve a schema `$ref` against the nearest enclosing `$id` resource, or the root when there is none, in every schema walk, with no limit on schema size.

## [0.10.21](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.10.20...dynamo-parsers-v2-v0.10.21) - 2026-12-09

### Features

- Add native Ergo tokenizer, renderer and parser support ([#717](https://github.com/ai-dynamo/frontend-crates/pull/717))

## [0.10.19](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.10.18...dynamo-parsers-v2-v0.10.19) - 2026-12-08

### Bug fixes

- *(parsers)* Cap whitespace in Harmony tool arguments ([#733](https://github.com/ai-dynamo/frontend-crates/pull/733))

## [0.10.18](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.10.17...dynamo-parsers-v2-v0.10.18) - 2026-12-07

### Bug fixes

- *(parsers-v2)* Keep the cause when the Harmony encoding is unavailable ([#745](https://github.com/ai-dynamo/frontend-crates/pull/745))

## [0.10.17](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.10.16...dynamo-parsers-v2-v0.10.17) - 2026-12-07

### Bug fixes

- *(parsers)* Constrain bounded and patterned Muse Spark raw string arguments (DIS-3531) ([#644](https://github.com/ai-dynamo/frontend-crates/pull/644))

## [0.10.16](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.10.15...dynamo-parsers-v2-v0.10.16) - 2026-12-04

### Bug fixes

- *(parsers)* Type MiniMax-M3 arguments declared in top-level schema unions (DIS-3433) ([#413](https://github.com/ai-dynamo/frontend-crates/pull/413))

## [0.10.15](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.10.14...dynamo-parsers-v2-v0.10.15) - 2026-12-04

### Bug fixes

- *(parsers-v2)* Reserve V4.1 raw-string closing prefixes (DIS-3428) ([#552](https://github.com/ai-dynamo/frontend-crates/pull/552))

## [0.10.14](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.10.13...dynamo-parsers-v2-v0.10.14) - 2026-12-02

### Bug fixes

- *(parsers)* Preserve MiniMax M2 literal tool arguments (DIS-3435) ([#328](https://github.com/ai-dynamo/frontend-crates/pull/328))

### Chore

- *(conformance)* [P3] remove obsolete v1 fixture corpus (DIS-3310) ([#522](https://github.com/ai-dynamo/frontend-crates/pull/522))

## [0.10.13](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.10.12...dynamo-parsers-v2-v0.10.13) - 2026-11-30

### Bug fixes

- *(parsers-v2)* Wrap Kimi K3 structured output in native response envelope ([#688](https://github.com/ai-dynamo/frontend-crates/pull/688))

## [0.10.10](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.10.9...dynamo-parsers-v2-v0.10.10) - 2026-11-22

### Bug fixes

- *(gemma4)* Preserve Unicode keys in tool-call arguments (DIS-3405) ([#611](https://github.com/ai-dynamo/frontend-crates/pull/611))

## [0.10.8](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.10.7...dynamo-parsers-v2-v0.10.8) - 2026-11-19

### Bug fixes

- *(parsers-v2)* Stream native GLM string arguments (DIS-3427) ([#598](https://github.com/ai-dynamo/frontend-crates/pull/598))

## [0.10.7] - Unreleased

### Bug fixes

- Treat prose quotes as ordinary text by default, so they cannot hide reasoning or tool-call markers. Set `DYNAMO_PARSERS_DISABLE_QUOTE_AWARE_PARSING=0` to restore the previous quote-aware policy. Tool argument grammar is unchanged.
- Recover malformed Hermes, GLM, MiniMax M3, and Kimi K3 headers without losing following calls, prose, or framing ownership. Complete Kimi K2 calls before EOF when malformed arguments contain escaped prose quotes.
- Preserve definite visible prose at EOF after incomplete native envelopes in guided output, independent of chunk boundaries.

## [0.10.6] - Unreleased

### Bug fixes

- *(dsml)* Recover the following invocation after an unclosed parameter in DeepSeek V4 and V4.1.

## [0.10.5](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.10.4...dynamo-parsers-v2-v0.10.5) - 2026-11-11

### Bug fixes

- *(gpt-oss)* Preserve quoted control text in JSON strings and improve Harmony recovery.

## [0.10.4](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.10.3...dynamo-parsers-v2-v0.10.4) - 2026-11-11

### Bug fixes

- *(parsers-v2)* Bound JSON whitespace in the Harmony final tag ([#583](https://github.com/ai-dynamo/frontend-crates/pull/583))

### Documentation

- Make parser creation workflow v2-first ([#584](https://github.com/ai-dynamo/frontend-crates/pull/584))

## [0.10.3](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.10.2...dynamo-parsers-v2-v0.10.3) - 2026-11-10

### Features

- *(parsers-v2)* Add Mistral tekken tokenizer, native renderer and mistral_4 UnifiedParser

## [0.10.2](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.10.1...dynamo-parsers-v2-v0.10.2) - 2026-11-09

### Bug fixes

- *(kimi-k3)* Generate unique V2 tool-call IDs ([#579](https://github.com/ai-dynamo/frontend-crates/pull/579))

## [0.10.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.10.0...dynamo-parsers-v2-v0.10.1) - 2026-11-09

### Bug fixes

- *(parsers)* Add schema-safe native empty Qwen XML calls ([#570](https://github.com/ai-dynamo/frontend-crates/pull/570))

## [0.9.15](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.9.14...dynamo-parsers-v2-v0.9.15) - 2026-11-09

### Bug fixes

- *(parsers)* Retain GPT-OSS return calls through v1 reasoning ([#574](https://github.com/ai-dynamo/frontend-crates/pull/574))

## [0.9.14](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.9.13...dynamo-parsers-v2-v0.9.14) - 2026-11-07

### Bug fixes

- *(parsers-v2)* Fill omitted required-nullable MiniMax-M3 arguments with null ([#566](https://github.com/ai-dynamo/frontend-crates/pull/566))

## [0.9.12]

### Bug fixes

- Infer conditional and negated argument types while preserving Beam declaration order among compatible types and GLM enum literals.
- Beam scalar arguments with non-overlapping sibling `anyOf`/`oneOf` types now remain strings. For example, `{"type":"integer","anyOf":[{"type":"string"}]}` with input `123` produces `"123"` instead of the previous integer `123`. The frozen Beam reference unions these sibling types and still emits integer `123`.

## [0.9.11](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.9.10...dynamo-parsers-v2-v0.9.11) - 2026-11-05

### Features

- *(parsers-v2)* Add an env var that turns off quote-aware parsing ([#548](https://github.com/ai-dynamo/frontend-crates/pull/548))

## [0.9.10](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.9.9...dynamo-parsers-v2-v0.9.10) - 2026-11-04

### Bug fixes

- *(parsers-v2)* Let a declared type win over contradicting MiniMax-M3 literals ([#526](https://github.com/ai-dynamo/frontend-crates/pull/526))

## [0.9.9](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.9.8...dynamo-parsers-v2-v0.9.9) - 2026-11-04

### Bug fixes

- *(structural-tag)* Canonicalize escaped local $ref targets before grammar compilation ([#516](https://github.com/ai-dynamo/frontend-crates/pull/516))

## [0.9.7](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.9.6...dynamo-parsers-v2-v0.9.7) - 2026-11-03

### Bug fixes

- *(parsers)* [P1] coordinate Harmony vocabulary cache loading ([#513](https://github.com/ai-dynamo/frontend-crates/pull/513))

## [0.9.4](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.9.3...dynamo-parsers-v2-v0.9.4) - 2026-10-31

### Bug fixes

- Preserve sibling arguments for out-of-range numbers ([#515](https://github.com/ai-dynamo/frontend-crates/pull/515))

## [0.9.3](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.9.2...dynamo-parsers-v2-v0.9.3) - 2026-10-31

### Bug fixes

- *(parsers)* Drop whitespace-only content from tool-only jail turns ([#449](https://github.com/ai-dynamo/frontend-crates/pull/449))

### Bug fixes

- *(parsers)* Drop whitespace-only text from Nemotron V3 Unified tool-only turns, so the call framing newlines are no longer content. Other families are unchanged ([#449](https://github.com/ai-dynamo/frontend-crates/pull/449))

## [0.9.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.9.0...dynamo-parsers-v2-v0.9.1) - 2026-10-30

### Features

- *(parsers)* [P2] share GPT-OSS v2 continuation state ([#506](https://github.com/ai-dynamo/frontend-crates/pull/506))

## [0.8.9](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.8.8...dynamo-parsers-v2-v0.8.9) - 2026-10-29

### Bug fixes

- *(parsers)* Stream native Kimi arguments before call closure ([#384](https://github.com/ai-dynamo/frontend-crates/pull/384))

## [0.8.8](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.8.7...dynamo-parsers-v2-v0.8.8) - 2026-10-29

### Bug fixes

- *(parsers)* DeepSeek V4.1 grammar and recovery ([#493](https://github.com/ai-dynamo/frontend-crates/pull/493))

### Documentation

- *(parsers)* Refresh library usage and contributor guides ([#492](https://github.com/ai-dynamo/frontend-crates/pull/492))

## [0.8.7](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.8.6...dynamo-parsers-v2-v0.8.7) - 2026-10-28

### Bug fixes

- *(parsers)* Execute structural tags with pinned XGrammar ([#350](https://github.com/ai-dynamo/frontend-crates/pull/350))

## [0.8.6](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.8.5...dynamo-parsers-v2-v0.8.6) - 2026-10-28

### Performance

- *(parsers-v2)* Stop rescanning an open invoke for the block end ([#490](https://github.com/ai-dynamo/frontend-crates/pull/490))

## [0.8.5](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.8.4...dynamo-parsers-v2-v0.8.5) - 2026-10-28

### Performance

- *(parsers-v2)* Build the Harmony special-token set once ([#489](https://github.com/ai-dynamo/frontend-crates/pull/489))

## [0.8.4](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.8.3...dynamo-parsers-v2-v0.8.4) - 2026-10-28

### Refactoring

- Optimize conformance reports for speed and space ([#470](https://github.com/ai-dynamo/frontend-crates/pull/470))

## [0.7.35](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.7.34...dynamo-parsers-v2-v0.7.35) - 2026-10-23

### Bug fixes

- *(parsers-v2)* Preserve GPT-OSS reasoning and recover Harmony final output ([#468](https://github.com/ai-dynamo/frontend-crates/pull/468))

## [0.7.34](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.7.33...dynamo-parsers-v2-v0.7.34) - 2026-10-23

### Bug fixes

- *(beam)* Preserve inline closers in newline-framed values ([#461](https://github.com/ai-dynamo/frontend-crates/pull/461))

## [0.7.32](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.7.31...dynamo-parsers-v2-v0.7.32) - 2026-10-22

### Features

- *(parsers)* Share Kimi grammars and add v2 structural tags ([#349](https://github.com/ai-dynamo/frontend-crates/pull/349))

## [0.7.31](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.7.30...dynamo-parsers-v2-v0.7.31) - 2026-10-22

### Bug fixes

- *(beam)* Align template tool names and grammar exclusions ([#463](https://github.com/ai-dynamo/frontend-crates/pull/463))

## [0.7.30](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.7.29...dynamo-parsers-v2-v0.7.30) - 2026-10-22

### Bug fixes

- *(beam)* Recognize call closers in guided answers ([#464](https://github.com/ai-dynamo/frontend-crates/pull/464))
- *(beam)* Parse integral decimal arguments without rounding ([#465](https://github.com/ai-dynamo/frontend-crates/pull/465))

## [0.7.29] - 2026-10-20

### Added

- *(parsers-v2)* Beam unified parser family (`beam`): channel-framed reasoning, tool calls
  (`<rfl:parameter>` bodies on the Harmony-shaped wire) and final answers; streamed
  raw-text arguments; schema-typed arguments under `ArgumentFraming::SchemaConstrained`.
- *(parsers-v2)* Beam structural-tag builder: the per-turn grammar the model builder's
  serving layer derives from the Beam response template, asserted byte-for-byte against
  the serving layer's own fixtures; `StructuralTagBuilder::build_turn` /
  `constrains_every_turn` and `PromptChannel` for grammars that frame the whole turn.
- *(parsers-v2)* Beam reads every call its serving grammar admits: a parameter may end
  where the next one opens, tool names follow one builder/parser contract
  (`[A-Za-z0-9_.-]+`), a delimited call completes at EOS, and a bare header completes as
  `{}` when the declared schema requires nothing.
- Beam: the final answer closes at `<|call|>` as the serving grammar admits; `reset` clears the JSON-body string state; a parameter value arriving in many pushes is walked once (`ValueCursor`); a text choice holding the bare `</rfl:parameter>` is not held as a constant.

## [0.7.23](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.7.22...dynamo-parsers-v2-v0.7.23) - 2026-10-15

### Bug fixes

- *(parsers)* Resolve Unified aliases in grammar lookup ([#348](https://github.com/ai-dynamo/frontend-crates/pull/348))

## [0.7.22](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.7.21...dynamo-parsers-v2-v0.7.22) - Unreleased

### Bug fixes

- Keep failed invocation bytes available to reset until a later valid tool call recovers the stream.

## [0.7.21](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.7.20...dynamo-parsers-v2-v0.7.21) - 2026-10-09

### Bug fixes

- Qwen XML xgrammar bug in v2 structural tags ([#379](https://github.com/ai-dynamo/frontend-crates/pull/379))

## [0.7.3](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.7.2...dynamo-parsers-v2-v0.7.3) - 2026-09-23

### Bug fixes

- *(parsers-v2)* Preserve literal entities in GLM arguments ([#249](https://github.com/ai-dynamo/frontend-crates/pull/249))

## [0.7.2](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.7.1...dynamo-parsers-v2-v0.7.2) - 2026-09-23

### Features

- *(parsers)* Support both DSML dialects in DeepSeek tool parser ([#255](https://github.com/ai-dynamo/frontend-crates/pull/255))

## [0.7.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.7.0...dynamo-parsers-v2-v0.7.1) - 2026-09-23

### Bug fixes

- *(parsers)* Accept DeepSeek V4.1 JSON invocation bodies ([#250](https://github.com/ai-dynamo/frontend-crates/pull/250))

## [0.6.3](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.6.2...dynamo-parsers-v2-v0.6.3) - 2026-09-22

### Bug fixes

- *(parsers)* Retain GLM scalar types for non-string unions ([#248](https://github.com/ai-dynamo/frontend-crates/pull/248))
- Preserve reasoning markers in DeepSeek V4 tool projection ([#253](https://github.com/ai-dynamo/frontend-crates/pull/253))

## [0.6.2](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.6.1...dynamo-parsers-v2-v0.6.2) - 2026-09-22

### Bug fixes

- *(parsers)* Preserve DeepSeek V4 string whitespace ([#247](https://github.com/ai-dynamo/frontend-crates/pull/247))

### Chore

- *(conformance)* Simplify Unified YAML history ([#257](https://github.com/ai-dynamo/frontend-crates/pull/257))
- *(conformance)* Reorganize Unified cases ([#242](https://github.com/ai-dynamo/frontend-crates/pull/242))

## [0.6.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.6.0...dynamo-parsers-v2-v0.6.1) - 2026-09-17

### Bug fixes

- Align Unified conformance and guided recovery across models ([#232](https://github.com/ai-dynamo/frontend-crates/pull/232))

## [0.6.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.5.3...dynamo-parsers-v2-v0.6.0) - 2026-09-11

### Features

- Add v2 DeepSeek V4 and Kimi K3 unified parsers ([#213](https://github.com/ai-dynamo/frontend-crates/pull/213))

## [0.5.2](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.5.1...dynamo-parsers-v2-v0.5.2) - 2026-09-09

### Bug fixes

- *(parsers)* Keep string-typed GLM tool arguments verbatim ([#215](https://github.com/ai-dynamo/frontend-crates/pull/215))

## [0.5.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.5.0...dynamo-parsers-v2-v0.5.1) - 2026-09-09

### Features

- *(parsers-v2)* Add structural tag support ([#189](https://github.com/ai-dynamo/frontend-crates/pull/189))
- *(parsers)* Convert DeepSeek V4 DSML and reasoning handling to the UnifiedParser, preserving the legacy tool-only API as an event projection.
- *(parsers)* Add Kimi K3 XTML UnifiedParser support with typed and raw JSON arguments, guided JSON routing, and a legacy tool-only event projection.
## [0.5.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.4.1...dynamo-parsers-v2-v0.5.0) - 2026-09-03

### Bug fixes

- *(parsers)* Stream native Qwen XML arguments ([#201](https://github.com/ai-dynamo/frontend-crates/pull/201))

## [0.4.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.4.0...dynamo-parsers-v2-v0.4.1) - 2026-09-02

### Chore

- Add Unified conformance coverage and explicit reporting for family-scoped scenarios.

## [0.4.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.3.4...dynamo-parsers-v2-v0.4.0) - 2026-09-01

### Features

- *(parsers)* Gemma4 on the v2 UnifiedParser — one ordered stream, with Dynamo request modes ([#166](https://github.com/ai-dynamo/frontend-crates/pull/166))

### Chore

- Retire obsolete Dynamo source sync ([#177](https://github.com/ai-dynamo/frontend-crates/pull/177))

## [0.3.3](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.3.2...dynamo-parsers-v2-v0.3.3) - 2026-08-25

### Features

- *(parsers)* Port kimi_k2 to the v2 parser ([#191](https://github.com/ai-dynamo/frontend-crates/pull/191))

## [0.3.2](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.3.1...dynamo-parsers-v2-v0.3.2) - 2026-08-21

### Features

- *(parsers)* Stream guided tool calls in v1 and v2 ([#194](https://github.com/ai-dynamo/frontend-crates/pull/194))

## [0.3.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.2.1...dynamo-parsers-v2-v0.3.0) - 2026-08-19

### Features

- *(parsers)* Shared scanner params, and guided tool-call fragment streaming ([#190](https://github.com/ai-dynamo/frontend-crates/pull/190))

## [0.2.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.2.0...dynamo-parsers-v2-v0.2.1) - 2026-08-18

### Features

- *(parsers)* Add Qwen3 unified request modes ([#174](https://github.com/ai-dynamo/frontend-crates/pull/174))

## [0.1.27](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.1.26...dynamo-parsers-v2-v0.1.27) - 2026-08-03

### Miscellaneous

- Update Cargo.lock dependencies

## [0.1.26](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.1.25...dynamo-parsers-v2-v0.1.26) - 2026-08-03

### Refactoring

- *(conformance)* One manifest row per unified family, plus popup pin/press — NO PARSER CHANGE ([#169](https://github.com/ai-dynamo/frontend-crates/pull/169))

## [0.1.25](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.1.24...dynamo-parsers-v2-v0.1.25) - 2026-07-30

### Miscellaneous

- *(conformance)* Simplify and remove old unused v1 HTML generator ([#167](https://github.com/ai-dynamo/frontend-crates/pull/167))

## [0.1.24](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.1.23...dynamo-parsers-v2-v0.1.24) - 2026-07-30

### Features

- *(parsers)* UnifiedParser for Qwen3 — one ordered reasoning/text/tool stream ([#151](https://github.com/ai-dynamo/frontend-crates/pull/151))

## [0.1.23](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.1.22...dynamo-parsers-v2-v0.1.23) - 2026-07-21

### Features

- *(conformance)* Parser-authoring docs + process — coverage taxonomy, CI lint, single-source markers (part 1) ([#127](https://github.com/ai-dynamo/frontend-crates/pull/127))

## [0.1.21](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.1.20...dynamo-parsers-v2-v0.1.21) - 2026-07-14

### Bug fixes

- *(GUI)* Conformance popup candidate chart + compare fixes (UI only) ([#109](https://github.com/ai-dynamo/frontend-crates/pull/109))

## [0.1.20](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.1.19...dynamo-parsers-v2-v0.1.20) - 2026-07-14

### Features

- *(parsers)* Add DYNAMO_PARSERS_DEBUG env-gated stderr instrumentation ([#106](https://github.com/ai-dynamo/frontend-crates/pull/106))

## [0.1.19](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.1.18...dynamo-parsers-v2-v0.1.19) - 2026-07-13

### Miscellaneous

- Updated the following local packages: dynamo-parsers

## [0.1.18](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.1.17...dynamo-parsers-v2-v0.1.18) - 2026-07-11

### Bug fixes

- Relax tokio pin =1.48.0 -> 1.48 so consumers can build on tokio 1.52.3+ ([#113](https://github.com/ai-dynamo/frontend-crates/pull/113))

## [0.1.17](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.1.16...dynamo-parsers-v2-v0.1.17) - 2026-07-10

### Miscellaneous

- Updated the following local packages: dynamo-parsers

## [0.1.16](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.1.15...dynamo-parsers-v2-v0.1.16) - 2026-07-08

### Features

- *(conformance)* Version toolcalling fixtures by peer parser version ([#93](https://github.com/ai-dynamo/frontend-crates/pull/93))

## [0.1.15](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.1.14...dynamo-parsers-v2-v0.1.15) - 2026-07-08

### Miscellaneous

- Updated the following local packages: dynamo-parsers

## [0.1.14](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.1.13...dynamo-parsers-v2-v0.1.14) - 2026-07-07

### Miscellaneous

- Updated the following local packages: dynamo-parsers

## [0.1.13](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.1.12...dynamo-parsers-v2-v0.1.13) - 2026-07-06

### Refactoring

- *(parsers)* Group v1/v2/v2-py under parsers/, stop publishing test-only binding (part 1) ([#95](https://github.com/ai-dynamo/frontend-crates/pull/95))

## [0.1.12](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.1.11...dynamo-parsers-v2-v0.1.12) - 2026-07-02

### Miscellaneous

- Updated the following local packages: dynamo-parsers

## [0.1.11](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.1.10...dynamo-parsers-v2-v0.1.11) - 2026-06-26

### Miscellaneous

- Updated the following local packages: dynamo-parsers

## [0.1.10](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.1.9...dynamo-parsers-v2-v0.1.10) - 2026-06-24

### Bug fixes

- *(parsers-v2)* Drop DSv4 tool calls truncated mid-call to match v1 batch ([#79](https://github.com/ai-dynamo/frontend-crates/pull/79))

## [0.1.9](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.1.8...dynamo-parsers-v2-v0.1.9) - 2026-06-23

### Miscellaneous

- Updated the following local packages: dynamo-parsers

## [0.1.8](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.1.7...dynamo-parsers-v2-v0.1.8) - 2026-06-23

### Miscellaneous

- Updated the following local packages: dynamo-parsers

## [0.1.7](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.1.6...dynamo-parsers-v2-v0.1.7) - 2026-06-23

### Features

- *(parsers-v2)* Qwen3-Coder v2 streaming tool-call parser ([#53](https://github.com/ai-dynamo/frontend-crates/pull/53))

## [0.1.6](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.1.5...dynamo-parsers-v2-v0.1.6) - 2026-06-23

### Miscellaneous

- Updated the following local packages: dynamo-parsers

## [0.1.5](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.1.4...dynamo-parsers-v2-v0.1.5) - 2026-06-23

### Features

- *(parsers-v2)* Emit DSv4 DSML tool name eagerly in streaming ([#66](https://github.com/ai-dynamo/frontend-crates/pull/66))

## [0.1.4](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.1.3...dynamo-parsers-v2-v0.1.4) - 2026-06-22

### Miscellaneous

- Updated the following local packages: dynamo-parsers

## [0.1.3](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.1.2...dynamo-parsers-v2-v0.1.3) - 2026-06-17

### Miscellaneous

- Updated the following local packages: dynamo-parsers

## [0.1.2](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.1.1...dynamo-parsers-v2-v0.1.2) - 2026-06-17

### Miscellaneous

- Updated the following local packages: dynamo-parsers

## [0.1.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-parsers-v2-v0.1.0...dynamo-parsers-v2-v0.1.1) - 2026-06-16

### Bug fixes

- Remove parser sync after frontend-crates cutover ([#59](https://github.com/ai-dynamo/frontend-crates/pull/59))

## [0.1.0](https://github.com/ai-dynamo/frontend-crates/releases/tag/dynamo-parsers-v2-v0.1.0) - 2026-06-12

### Features

- Add parser conformance capture workflow ([#42](https://github.com/ai-dynamo/frontend-crates/pull/42))
- *(parsers-v2)* Add v2 streaming tool-call parser (Harmony) ([#32](https://github.com/ai-dynamo/frontend-crates/pull/32))
