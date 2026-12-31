# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [12.0.5](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v12.0.4...dynamo-renderer-v12.0.5) - 2026-12-31

### Bug fixes

- *(renderer)* Let chat_template_args override special tokens safely ([#720](https://github.com/ai-dynamo/frontend-crates/pull/720))

## [12.0.4](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v12.0.3...dynamo-renderer-v12.0.4) - 2026-12-25

### Bug fixes

- *(renderer)* Keep tokenizer batch parallelism optional ([#870](https://github.com/ai-dynamo/frontend-crates/pull/870))

## [12.0.3](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v12.0.2...dynamo-renderer-v12.0.3) - 2026-12-21

### Bug fixes

- *(kimi-k3)* Preserve tool schemas before Jinja backfill ([#832](https://github.com/ai-dynamo/frontend-crates/pull/832))

## [12.0.2](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v12.0.1...dynamo-renderer-v12.0.2) - 2026-12-16

### Bug fixes

- *(renderer)* Preserve direct reasoning effort fallbacks for Kimi and Beam ([#820](https://github.com/ai-dynamo/frontend-crates/pull/820))

## [12.0.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v12.0.0...dynamo-renderer-v12.0.1) - 2026-12-16

### Bug fixes

- *(renderer)* Encode control-token spellings in native DeepSeek and Inkling prompts ([#671](https://github.com/ai-dynamo/frontend-crates/pull/671))

## [12.0.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v11.5.1...dynamo-renderer-v12.0.0) - 2026-12-15

### Breaking changes

- Re-export `dynamo-tokenizers` 5.0.0. The renderer API is unchanged.

## [11.5.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v11.5.0...dynamo-renderer-v11.5.1) - 2026-12-15

### Bug fixes

- *(renderer)* Preserve Kimi K3.1 tokenization across text parts ([#838](https://github.com/ai-dynamo/frontend-crates/pull/838))

## [11.5.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v11.4.0...dynamo-renderer-v11.5.0) - 2026-12-14

### Features

- *(renderer)* Load templates and select formatters ([#808](https://github.com/ai-dynamo/frontend-crates/pull/808))

## [11.4.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v11.3.0...dynamo-renderer-v11.4.0) - 2026-12-11

### Features

- *(renderer)* Share chat prompt rules ([#800](https://github.com/ai-dynamo/frontend-crates/pull/800))

## [11.3.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v11.2.0...dynamo-renderer-v11.3.0) - 2026-12-11

### Features

- *(parsers)* Expose static parser registry capabilities (DIS-3562) ([#663](https://github.com/ai-dynamo/frontend-crates/pull/663))

## [11.2.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v11.1.0...dynamo-renderer-v11.2.0) - 2026-12-09

### Features

- Add Qwen4-35B tokenizer profile and native prompt formatter ([#738](https://github.com/ai-dynamo/frontend-crates/pull/738))

## [11.1.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v11.0.1...dynamo-renderer-v11.1.0) - 2026-12-09

### Features

- Add native Ergo tokenizer, renderer and parser support ([#717](https://github.com/ai-dynamo/frontend-crates/pull/717))

### Chore

- Release dynamo-parsers-v2 v0.10.19
- Release dynamo-multimodal v0.2.37, dynamo-parsers-v2 v0.10.18

## [11.0.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v11.0.0...dynamo-renderer-v11.0.1) - 2026-12-07

### Bug fixes

- *(renderer)* End Inkling generation prompts after the last message ([#726](https://github.com/ai-dynamo/frontend-crates/pull/726))

### Chore

- Release dynamo-parsers-v2 v0.10.17

## [10.7.3](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v10.7.2...dynamo-renderer-v10.7.3) - 2026-12-04

### Bug fixes

- *(renderer)* Print lists and dicts with Python str in HF chat templates (DIS-3553) ([#657](https://github.com/ai-dynamo/frontend-crates/pull/657))

### Chore

- Release dynamo-parsers-v2 v0.10.15

## [10.7.2](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v10.7.1...dynamo-renderer-v10.7.2) - 2026-12-03

### Bug fixes

- *(renderer)* Align tool media with rendered order for Kimi K3 and GLM-5.3-Flash (DIS-3490) ([#283](https://github.com/ai-dynamo/frontend-crates/pull/283))

### Chore

- Release dynamo-parsers v11.0.17, dynamo-parsers-v2 v0.10.14

## [10.7.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v10.7.0...dynamo-renderer-v10.7.1) - 2026-11-30

### Bug fixes

- *(renderer)* Preserve literal controls in structured assistant history ([#674](https://github.com/ai-dynamo/frontend-crates/pull/674))

### Chore

- Release dynamo-parsers-v2 v0.10.13

## [10.7.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v10.6.0...dynamo-renderer-v10.7.0) - 2026-11-28

### Features

- *(frontend)* Expose parser evidence and fix Kimi marker leaks (DIS-3546) ([#648](https://github.com/ai-dynamo/frontend-crates/pull/648))

## [10.6.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v10.5.1...dynamo-renderer-v10.6.0) - 2026-11-25

### Features

- *(renderer)* Make default thinking effort instructions optional ([#668](https://github.com/ai-dynamo/frontend-crates/pull/668))

## [10.5.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v10.5.0...dynamo-renderer-v10.5.1) - 2026-11-24

### Refactoring

- *(renderer)* Break the DeepSeek v4/v41 module cycle ([#664](https://github.com/ai-dynamo/frontend-crates/pull/664))

### Chore

- Release dynamo-parsers v11.0.14, dynamo-parsers-v2 v0.10.10

## [10.5.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v10.4.5...dynamo-renderer-v10.5.0) - 2026-11-20

### Features

- *(renderer)* Expose native generation state (DIS-3434) ([#345](https://github.com/ai-dynamo/frontend-crates/pull/345))

## [10.4.5](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v10.4.4...dynamo-renderer-v10.4.5) - 2026-11-19

### Bug fixes

- *(renderer)* Honour separators, sort_keys and ensure_ascii in tojson ([#390](https://github.com/ai-dynamo/frontend-crates/pull/390))

## [10.4.4](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v10.4.3...dynamo-renderer-v10.4.4) - 2026-11-18

### Bug fixes

- *(renderer)* Render Hugging Face named chat templates ([#609](https://github.com/ai-dynamo/frontend-crates/pull/609))

## [10.4.3](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v10.4.2...dynamo-renderer-v10.4.3) - 2026-11-12

### Bug fixes

- *(renderer)* Fall back for rejected developer roles ([#551](https://github.com/ai-dynamo/frontend-crates/pull/551))

## [10.4.2](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v10.4.1...dynamo-renderer-v10.4.2) - 2026-11-12

### Bug fixes

- *(renderer)* Encode control-token spellings in request text ([#545](https://github.com/ai-dynamo/frontend-crates/pull/545))

## [10.4.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v10.4.0...dynamo-renderer-v10.4.1) - 2026-11-12

### Bug fixes

- *(renderer)* Normalize input_audio to audio placeholders ([#585](https://github.com/ai-dynamo/frontend-crates/pull/585))

## [10.4.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v10.3.2...dynamo-renderer-v10.4.0) - 2026-11-12

### Features

- Add Kimi K3.1 Pro support ([#575](https://github.com/ai-dynamo/frontend-crates/pull/575))

## [10.3.2](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v10.3.1...dynamo-renderer-v10.3.2) - 2026-11-11

### Bug fixes

- *(renderer)* Preserve text arrays for compatible chat templates ([#592](https://github.com/ai-dynamo/frontend-crates/pull/592))

## [10.3.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v10.3.0...dynamo-renderer-v10.3.1) - 2026-11-10

### Bug fixes

- *(renderer)* Render DeepSeek V4/V4.1 reasoning sent as segments ([#581](https://github.com/ai-dynamo/frontend-crates/pull/581))

## [10.3.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v10.2.0...dynamo-renderer-v10.3.0) - 2026-11-10

### Features

- *(parsers-v2)* Add Mistral tekken tokenizer, native renderer and mistral_4 UnifiedParser

## [10.2.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v10.1.0...dynamo-renderer-v10.2.0) - 2026-11-06

### Features

- *(renderer)* Add vLLM chat-template content formats ([#491](https://github.com/ai-dynamo/frontend-crates/pull/491))

## [10.1.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v10.0.1...dynamo-renderer-v10.1.0) - 2026-11-03

### Features

- *(renderer)* Pass response_format to chat templates ([#537](https://github.com/ai-dynamo/frontend-crates/pull/537))

## [10.0.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v10.0.0...dynamo-renderer-v10.0.1) - 2026-11-03

### Bug fixes

- *(renderer)* Keep DeepSeek V4.1 reasoning across tool results ([#535](https://github.com/ai-dynamo/frontend-crates/pull/535))

## [9.0.2](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v9.0.1...dynamo-renderer-v9.0.2) - 2026-10-30

### Bug fixes

- *(renderer)* Match DeepSeek V4.1 medium effort mapping ([#505](https://github.com/ai-dynamo/frontend-crates/pull/505))

## [9.0.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v9.0.0...dynamo-renderer-v9.0.1) - 2026-10-29

### Bug fixes

- *(renderer)* Honor DeepSeek V4.1 generation prompt flag ([#508](https://github.com/ai-dynamo/frontend-crates/pull/508))

## [8.2.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v8.2.0...dynamo-renderer-v8.2.1) - 2026-10-27

### Bug fixes

- Preserve numeric tool arguments across parsers ([#339](https://github.com/ai-dynamo/frontend-crates/pull/339))

## [8.2.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v8.1.0...dynamo-renderer-v8.2.0) - 2026-10-23

### Features

- Add Muse Spark Open parsers and Chat/Responses tool support ([#450](https://github.com/ai-dynamo/frontend-crates/pull/450))

## [8.1.0] - 2026-10-13

### Added

- `beam::builtin_tools_view`: the render-only view of a Beam request's `tools` and
  `chat_template_args` that resolves `builtin_tools` names against the declared tools
  (legacy declaration objects stand for their name and are rendered when undeclared), so
  the 1.0 template declares them in its system block.
## [8.0.3](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v8.0.2...dynamo-renderer-v8.0.3) - 2026-10-15

### Bug fixes

- *(renderer)* Honor MiniMax disabled thinking ([#327](https://github.com/ai-dynamo/frontend-crates/pull/327))

## [8.0.2](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v8.0.1...dynamo-renderer-v8.0.2) - 2026-10-14

### Bug fixes

- *(renderer)* Strip and split with Python's whitespace in HF templates ([#395](https://github.com/ai-dynamo/frontend-crates/pull/395))

## [8.0.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v8.0.0...dynamo-renderer-v8.0.1) - 2026-10-09

### Bug fixes

- *(renderer)* Keep whitespace-only reasoning in Kimi K3 history ([#370](https://github.com/ai-dynamo/frontend-crates/pull/370))

## [8.0.0] - 2026-10-08

### Breaking changes

- Use `dynamo-protocols` 8.0 for the protocol types exposed in the public API.
  Consumers sharing those types must upgrade to protocols 8.x.

## [7.1.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v7.1.0...dynamo-renderer-v7.1.1) - 2026-10-08

### Bug fixes

- *(renderer)* Join reasoning segments for string-only reasoning templates ([#367](https://github.com/ai-dynamo/frontend-crates/pull/367))

## [7.1.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v7.0.4...dynamo-renderer-v7.1.0) - 2026-10-08

### Features

- *(renderer)* Report Kimi K3 generation stub as pending segments ([#341](https://github.com/ai-dynamo/frontend-crates/pull/341))

### Chore

- *(renderer)* Spell floats like vLLM and SGLang in HF chat templates ([#368](https://github.com/ai-dynamo/frontend-crates/pull/368))

## [7.0.4](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v7.0.3...dynamo-renderer-v7.0.4) - 2026-10-08

### Bug fixes

- *(renderer)* Match DeepSeek V4 reference on empty tool lists and merged tasks ([#366](https://github.com/ai-dynamo/frontend-crates/pull/366))

## [7.0.3](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v7.0.2...dynamo-renderer-v7.0.3) - 2026-10-07

### Bug fixes

- *(renderer)* Preserve Hugging Face generation block semantics ([#359](https://github.com/ai-dynamo/frontend-crates/pull/359))

## [7.0.2](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v7.0.1...dynamo-renderer-v7.0.2) - 2026-10-07

### Bug fixes

- *(renderer)* Only pass string tool-call arguments to templates that render them ([#342](https://github.com/ai-dynamo/frontend-crates/pull/342))

## [7.0.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v7.0.0...dynamo-renderer-v7.0.1) - 2026-10-06

### Bug fixes

- *(renderer)* Format floats like Python json.dumps in DeepSeek to_json ([#340](https://github.com/ai-dynamo/frontend-crates/pull/340))

## [7.0.0] - 2026-10-02

### Breaking changes

- Use `dynamo-tokenizers` 3.0 for the public tokenizer re-export and rendered
  prompt segment types. Consumers must use tokenizer 3.x with renderer 7.x and
  call `DecodeStream::finish()` when token input ends.

## [6.0.0] - 2026-09-30

### Breaking changes

- Use `dynamo-tokenizers` 2.0 for the public tokenizer re-export and rendered
  prompt segment types. Consumers must use tokenizer 2.x with renderer 6.x.

## [5.4.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v5.4.0...dynamo-renderer-v5.4.1) - 2026-09-29

### Performance

- *(renderer)* Reduce message copies across chat renderers ([#261](https://github.com/ai-dynamo/frontend-crates/pull/261))

## [5.4.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v5.3.2...dynamo-renderer-v5.4.0) - 2026-09-23

### Features

- *(renderer)* Share DeepSeek V4.1 prompt and media ordering ([#279](https://github.com/ai-dynamo/frontend-crates/pull/279))

## [5.3.2](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v5.3.1...dynamo-renderer-v5.3.2) - 2026-09-22

### Bug fixes

- *(renderer)* Support DeepSeek V4.1 image inputs ([#254](https://github.com/ai-dynamo/frontend-crates/pull/254))

## [5.3.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v5.3.0...dynamo-renderer-v5.3.1) - 2026-09-17

### Bug fixes

- *(renderer)* Reject unsupported extensions in DeepSeek V4.1 ([#240](https://github.com/ai-dynamo/frontend-crates/pull/240))

## [5.3.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v5.2.0...dynamo-renderer-v5.3.0) - 2026-09-11

### Features

- *(protocols)* Support Kimi system tools and Partial Mode ([#205](https://github.com/ai-dynamo/frontend-crates/pull/205))

## [5.2.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v5.1.2...dynamo-renderer-v5.2.0) - 2026-09-11

### Features

- *(frontend)* Add native DeepSeek V4.1 support ([#228](https://github.com/ai-dynamo/frontend-crates/pull/228))

## [5.1.2](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v5.1.1...dynamo-renderer-v5.1.2) - 2026-09-03

### Bug fixes

- *(renderer)* Adaptively normalize non-leading system messages ([#164](https://github.com/ai-dynamo/frontend-crates/pull/164))

### Chore

- Retire obsolete Dynamo source sync ([#177](https://github.com/ai-dynamo/frontend-crates/pull/177))

## [5.1.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v5.1.0...dynamo-renderer-v5.1.1) - 2026-08-26

### Bug fixes

- *(renderer)* Honor DeepSeek V4 effort levels ([#199](https://github.com/ai-dynamo/frontend-crates/pull/199))

## [5.1.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v5.0.2...dynamo-renderer-v5.1.0) - 2026-08-16

### Features

- *(renderer)* Add `fromjson` chat-template filter ([#179](https://github.com/ai-dynamo/frontend-crates/pull/179))

## [5.0.2](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v5.0.1...dynamo-renderer-v5.0.2) - 2026-08-13

### Miscellaneous

- Update Cargo.toml dependencies

## [5.0.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v5.0.0...dynamo-renderer-v5.0.1) - 2026-08-10

### Miscellaneous

- Update Cargo.toml dependencies

## [5.0.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v4.1.0...dynamo-renderer-v5.0.0) - 2026-07-29

### Features

- Add support for Kimi-K3 ([#145](https://github.com/ai-dynamo/frontend-crates/pull/145))

## [4.1.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v4.0.1...dynamo-renderer-v4.1.0) - 2026-07-28

### Features

- *(renderer)* Add native Inkling formatter ([#130](https://github.com/ai-dynamo/frontend-crates/pull/130))

## [4.0.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v4.0.0...dynamo-renderer-v4.0.1) - 2026-07-28

### Bug fixes

- *(renderer)* Honor tool_choice=none and full reasoning_effort range in DeepSeek native formatters ([#148](https://github.com/ai-dynamo/frontend-crates/pull/148))

## [4.0.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v3.0.0...dynamo-renderer-v4.0.0) - 2026-07-27

### Changed

- **Breaking:** Public request types exposed by `OAIChatLikeRequest` now use `dynamo-protocols` 5.x; consumers must upgrade `dynamo-protocols` when moving to `dynamo-renderer` 4.0.0.

### Miscellaneous

- Updated the following local packages: dynamo-protocols

## [3.0.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v2.0.0...dynamo-renderer-v3.0.0) - 2026-07-22

### Changed

- **Breaking:** Public request types exposed by `OAIChatLikeRequest` now use `dynamo-protocols` 4.x; consumers must upgrade `dynamo-protocols` when moving to `dynamo-renderer` 3.0.0.

### Miscellaneous

- Updated the following local packages: dynamo-protocols

## [2.0.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v1.3.12...dynamo-renderer-v2.0.0) - 2026-07-17

### Changed

- **Breaking:** Public request types exposed by `OAIChatLikeRequest` now use `dynamo-protocols` 3.x; consumers must upgrade `dynamo-protocols` when moving to `dynamo-renderer` 2.0.0.

### Miscellaneous

- Updated the following local packages: dynamo-protocols

## [1.3.12](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v1.3.11...dynamo-renderer-v1.3.12) - 2026-07-14

### Miscellaneous

- Updated the following local packages: dynamo-tokenizers

## [1.3.11](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v1.3.10...dynamo-renderer-v1.3.11) - 2026-07-14

### Miscellaneous

- Updated the following local packages: dynamo-tokenizers

## [1.3.10](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v1.3.9...dynamo-renderer-v1.3.10) - 2026-07-13

### Miscellaneous

- Updated the following local packages: dynamo-tokenizers

## [1.3.9](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v1.3.8...dynamo-renderer-v1.3.9) - 2026-07-11

### Miscellaneous

- Updated the following local packages: dynamo-protocols

## [1.3.8](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v1.3.7...dynamo-renderer-v1.3.8) - 2026-07-09

### Miscellaneous

- Updated the following local packages: dynamo-tokenizers

## [1.3.7](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v1.3.6...dynamo-renderer-v1.3.7) - 2026-06-30

### Miscellaneous

- Updated the following local packages: dynamo-tokenizers

## [1.3.6](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v1.3.5...dynamo-renderer-v1.3.6) - 2026-06-27

### Bug fixes

- *(renderer)* Render Gemma4 reasoning segments ([#84](https://github.com/ai-dynamo/frontend-crates/pull/84))

## [1.3.5](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v1.3.4...dynamo-renderer-v1.3.5) - 2026-06-26

### Miscellaneous

- Updated the following local packages: dynamo-protocols

## [1.3.4](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v1.3.3...dynamo-renderer-v1.3.4) - 2026-06-23

### Miscellaneous

- Updated the following local packages: dynamo-tokenizers

## [1.3.3](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v1.3.2...dynamo-renderer-v1.3.3) - 2026-06-23

### Miscellaneous

- Sync renderer from dynamo @ 3e4f66f, bump minijinja to 2.21.0 ([#71](https://github.com/ai-dynamo/frontend-crates/pull/71))

## [1.3.2](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v1.3.1...dynamo-renderer-v1.3.2) - 2026-06-22

### Miscellaneous

- Updated the following local packages: dynamo-protocols

## [1.3.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-renderer-v1.3.0...dynamo-renderer-v1.3.1) - 2026-06-16

### Miscellaneous

- Trivial sync from dynamo @ c614516 ([#55](https://github.com/ai-dynamo/frontend-crates/pull/55))
- Sync from dynamo @ 8e7c8c6 + align Harmony stream recovery ([#47](https://github.com/ai-dynamo/frontend-crates/pull/47))
- Trivial parser sync from dynamo @ 9b978b311 ([#43](https://github.com/ai-dynamo/frontend-crates/pull/43))
- Trivial renderer sync from dynamo ([#36](https://github.com/ai-dynamo/frontend-crates/pull/36))
