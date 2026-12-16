# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [12.0.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-protocols-v11.1.0...dynamo-protocols-v12.0.0) - 2026-12-07

### Features

- *(protocols)* [**breaking**] Add token_ids to chat and completion choices
## [11.2.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-protocols-v11.1.0...dynamo-protocols-v11.2.0) - 2026-12-09

### Features

- Add Qwen4-35B tokenizer profile and native prompt formatter ([#738](https://github.com/ai-dynamo/frontend-crates/pull/738))

## [11.1.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-protocols-v11.0.0...dynamo-protocols-v11.1.0) - 2026-12-05

### Features

- *(conformance)* Add an opt-in OpenPI viewer (DIS-3609) ([#719](https://github.com/ai-dynamo/frontend-crates/pull/719))

## [10.3.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-protocols-v10.2.0...dynamo-protocols-v10.3.0) - 2026-12-04

### Features

- *(protocols)* Add Chat Completions allowed_tools input (DIS-3527) ([#639](https://github.com/ai-dynamo/frontend-crates/pull/639))

### Chore

- Update jsonschema to 0.64 ([#713](https://github.com/ai-dynamo/frontend-crates/pull/713))

## [10.2.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-protocols-v10.1.0...dynamo-protocols-v10.2.0) - 2026-12-03

### Features

- *(protocols)* Accept lowercase boolean strings for chat completion streaming ([#694](https://github.com/ai-dynamo/frontend-crates/pull/694))

## [10.1.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-protocols-v10.0.2...dynamo-protocols-v10.1.0) - 2026-12-02

### Features

- *(protocols)* Add experimental OpenPI robot-policy types and a vLLM-Omni conformance corpus ([#715](https://github.com/ai-dynamo/frontend-crates/pull/715))

## [10.0.2](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-protocols-v10.0.1...dynamo-protocols-v10.0.2) - 2026-11-13

### Bug fixes

- *(protocols)* Reject custom tool names that collide with system.tools functions ([#599](https://github.com/ai-dynamo/frontend-crates/pull/599))

## [10.0.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-protocols-v10.0.0...dynamo-protocols-v10.0.1) - 2026-11-06

### Bug fixes

- *(protocols)* Always serialize Anthropic message_delta stop_sequence ([#568](https://github.com/ai-dynamo/frontend-crates/pull/568))

## [9.1.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-protocols-v9.0.0...dynamo-protocols-v9.1.0) - 2026-10-30

### Features

- *(anthropic)* Preserve thinking display and URL image sources ([#484](https://github.com/ai-dynamo/frontend-crates/pull/484))

## [8.5.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-protocols-v8.4.2...dynamo-protocols-v8.5.0) - 2026-10-29

### Features

- *(protocols)* Add session.chat_completion_options.update realtime event ([#498](https://github.com/ai-dynamo/frontend-crates/pull/498))

## [8.4.2](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-protocols-v8.4.1...dynamo-protocols-v8.4.2) - 2026-10-28

### Bug fixes

- *(protocols)* Accept null reasoning summaries on input ([#497](https://github.com/ai-dynamo/frontend-crates/pull/497))

## [8.4.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-protocols-v8.4.0...dynamo-protocols-v8.4.1) - 2026-10-27

### Bug fixes

- Preserve numeric tool arguments across parsers ([#339](https://github.com/ai-dynamo/frontend-crates/pull/339))

## [8.4.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-protocols-v8.3.0...dynamo-protocols-v8.4.0) - 2026-10-26

### Features

- *(protocols)* Add partial OpenAI and engine validation contracts ([#453](https://github.com/ai-dynamo/frontend-crates/pull/453))

## [8.3.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-protocols-v8.2.0...dynamo-protocols-v8.3.0) - 2026-10-23

### Features

- Add Muse Spark Open parsers and Chat/Responses tool support ([#450](https://github.com/ai-dynamo/frontend-crates/pull/450))

## [8.2.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-protocols-v8.1.0...dynamo-protocols-v8.2.0) - 2026-10-14

### Features

- *(protocols)* Add decision API wire contracts ([#362](https://github.com/ai-dynamo/frontend-crates/pull/362))

## [8.1.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-protocols-v8.0.0...dynamo-protocols-v8.1.0) - 2026-10-09

### Features

- *(protocols)* Add opt-in chat and completion schema exports ([#338](https://github.com/ai-dynamo/frontend-crates/pull/338))

## [8.0.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-protocols-v7.1.0...dynamo-protocols-v8.0.0) - 2026-10-08

### Bug fixes

- *(protocols)* Preserve Anthropic tool strict ([#322](https://github.com/ai-dynamo/frontend-crates/pull/322))

## [7.1.0] - 2026-10-06

### Performance

- Move owned Anthropic content fields during deserialization instead of cloning them.
- Add `AnthropicCreateMessageRequest::estimate_tokens` to share the borrowed count-token estimate without copying the request.

## [7.0.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-protocols-v6.1.0...dynamo-protocols-v7.0.0) - 2026-10-05

### Bug fixes

- *(protocols)* [**breaking**] Bump async-openai to 0.42 ([#258](https://github.com/ai-dynamo/frontend-crates/pull/258))

## [6.1.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-protocols-v6.0.1...dynamo-protocols-v6.1.0) - 2026-09-18

### Features

- *(protocols)* Add experimental realtime text input events ([#212](https://github.com/ai-dynamo/frontend-crates/pull/212))

## [6.0.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-protocols-v6.0.0...dynamo-protocols-v6.0.1) - 2026-09-17

### Bug fixes

- *(protocols)* Accept null stream option flags ([#239](https://github.com/ai-dynamo/frontend-crates/pull/239))

## [6.0.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-protocols-v5.4.3...dynamo-protocols-v6.0.0) - 2026-09-11

### Features

- *(protocols)* Support Kimi system tools and Partial Mode ([#205](https://github.com/ai-dynamo/frontend-crates/pull/205))

## [5.4.3](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-protocols-v5.4.2...dynamo-protocols-v5.4.3) - 2026-09-10

### Bug fixes

- *(protocols)* Accept chat-style max_tokens as an alias for max_output_tokens ([#218](https://github.com/ai-dynamo/frontend-crates/pull/218))

## [5.4.2](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-protocols-v5.4.1...dynamo-protocols-v5.4.2) - 2026-09-10

### Bug fixes

- *(protocols)* Route function_call_output content through the crate's InputContent ([#217](https://github.com/ai-dynamo/frontend-crates/pull/217))

## [5.4.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-protocols-v5.4.0...dynamo-protocols-v5.4.1) - 2026-09-02

### Bug fixes

- *(protocols)* Omit absent optional fields in chat completion responses ([#202](https://github.com/ai-dynamo/frontend-crates/pull/202))

### Chore

- Retire obsolete Dynamo source sync ([#177](https://github.com/ai-dynamo/frontend-crates/pull/177))

## [5.4.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-protocols-v5.3.1...dynamo-protocols-v5.4.0) - 2026-08-25

### Features

- *(protocols)* Add Responses API input-token counting ([#198](https://github.com/ai-dynamo/frontend-crates/pull/198))

## [5.3.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-protocols-v5.3.0...dynamo-protocols-v5.3.1) - 2026-08-08

### Bug fixes

- *(protocols)* Accept Codex encrypted agent content ([#176](https://github.com/ai-dynamo/frontend-crates/pull/176))

## [5.3.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-protocols-v5.2.0...dynamo-protocols-v5.3.0) - 2026-08-07

### Features

- *(protocols)* Preserve Codex agent messages ([#165](https://github.com/ai-dynamo/frontend-crates/pull/165))

## [5.2.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-protocols-v5.1.0...dynamo-protocols-v5.2.0) - 2026-08-06

### Features

- *(protocols)* Include token ids in chat logprobs ([#161](https://github.com/ai-dynamo/frontend-crates/pull/161))

## [5.1.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-protocols-v5.0.1...dynamo-protocols-v5.1.0) - 2026-07-31

### Features

- *(protocols)* Accept reasoning as reasoning_content alias ([#100](https://github.com/ai-dynamo/frontend-crates/pull/100))

## [5.0.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-protocols-v5.0.0...dynamo-protocols-v5.0.1) - 2026-07-28

### Bug fixes

- *(protocols)* Accept empty media URLs as absent ([#150](https://github.com/ai-dynamo/frontend-crates/pull/150))

## [5.0.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-protocols-v4.0.0...dynamo-protocols-v5.0.0) - 2026-07-27

### Features

- *(protocols)* [**breaking**] Support media in tool results ([#143](https://github.com/ai-dynamo/frontend-crates/pull/143))

## [4.0.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-protocols-v3.1.0...dynamo-protocols-v4.0.0) - 2026-07-22

### Bug fixes

- *(protocols)* [**breaking**] Bump async-openai to 0.41 ([#124](https://github.com/ai-dynamo/frontend-crates/pull/124))

## [3.1.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-protocols-v3.0.0...dynamo-protocols-v3.1.0) - 2026-07-21

### Features

- Add batches and file apis from openai to frontend crates ([#128](https://github.com/ai-dynamo/frontend-crates/pull/128))

## [3.0.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-protocols-v2.0.2...dynamo-protocols-v3.0.0) - 2026-07-17

### Features

- *(protocols)* [**breaking**] Support cached multimodal UUID content parts ([#119](https://github.com/ai-dynamo/frontend-crates/pull/119))

## [2.0.2](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-protocols-v2.0.1...dynamo-protocols-v2.0.2) - 2026-07-11

### Miscellaneous

- Update Cargo.toml dependencies

## [2.0.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-protocols-v2.0.0...dynamo-protocols-v2.0.1) - 2026-06-26

### Bug fixes

- *(responses)* Accept tool_choice object and id-less reasoning input ([#85](https://github.com/ai-dynamo/frontend-crates/pull/85))

## [2.0.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-protocols-v1.3.0...dynamo-protocols-v2.0.0) - 2026-06-22

### Miscellaneous

- Sync from dynamo @ 290609f (protocols nvext) ([#64](https://github.com/ai-dynamo/frontend-crates/pull/64))
