# dynamo-protocols

Request/response types for OpenAI- and Anthropic-compatible inference servers. Built on [`async-openai`](https://crates.io/crates/async-openai) v0.42, with selective overrides where inference engines need behaviors upstream doesn't support.

## What's included

- **Chat Completions** — multimodal content, reasoning content (DeepSeek-R1 / QwQ), continuous usage stats, tool-calling.
- **Batch API** — re-exported from upstream.
- **Files API** — re-exported from upstream.
- **Responses API** — input chain owned (relaxed for Codex / Agents SDK); output chain re-exported from upstream.
- **Completions** — locally owned request; locally owned `Choice` and
  `CreateCompletionResponse` (token-id extensions); remaining response types
  re-exported from upstream.
- **Anthropic Messages** — fully owned (no upstream equivalent).
- **Embeddings**, **Images** — re-exported.

## Anthropic image sources and thinking display

`AnthropicImageSource` distinguishes the `Base64 { media_type, data }` and
`Url { url }` source variants. Both ordinary image blocks and image-bearing tool
results preserve their source when serialized. The serving layer owns URL policy,
fetching, and image validation; parsing a URL source does not fetch it.

`ThinkingConfig.display` preserves `ThinkingDisplay::Summarized`,
`ThinkingDisplay::Omitted`, and the beta `ThinkingDisplay::Updates`. Omission remains
unset. The serving layer must gate beta support, validate combinations with the
thinking mode, and apply the display policy. Parsing does not implement progress updates.
File sources are outside this subset. Non-null, non-boolean `tool_result.is_error` values are
rejected during deserialization.

Rust callers migrating from the previous image-source struct must construct an
enum variant and match on it instead of accessing `source_type`, `media_type`, or
`data` directly. Existing `ThinkingConfig` literals need `display: None` to retain
their previous behavior.

## Optional protocol schemas

The `protocol-schema` feature is disabled by default. When enabled, it supplies utoipa 5 `ToSchema`
implementations for locally owned chat/completion requests, chat responses,
chat stream chunks, completion responses, and their locally owned nested
types. It uses the released `async-openai` dependency without requiring an
upstream schema feature or Git override. It does not enable an HTTP client or
change Serde behavior. Wholly re-exported types and other endpoint families
are outside this initial schema surface.

```rust,ignore
#[derive(utoipa::OpenApi)]
#[openapi(components(schemas(
    dynamo_protocols::types::CreateChatCompletionRequest,
    dynamo_protocols::types::CreateCompletionRequest,
    dynamo_protocols::types::CreateChatCompletionResponse,
    dynamo_protocols::types::CreateChatCompletionStreamResponse,
    dynamo_protocols::types::CreateCompletionResponse
)))]
struct Contract;
```

The export describes types defined in this crate. When a field uses a type
from `async-openai` that has no schema support, the export keeps the field but
uses a placeholder for its type. For example, a completion request describes
`model` as a string, but leaves the detailed definition of `prompt` as a
placeholder for async-openai's `Prompt` type.

Before comparing that field with another server, a separate tool must fill in
the missing definition using an upstream specification checked against the
async-openai version in use. This crate does not do that step. Until the
definition is filled in, the field's compatibility is unknown, not confirmed.

In the OpenAPI document, definitions from this crate have names beginning with
`dynamo_protocols.`; upstream placeholders use `async_openai.`. These names do
not change the JSON request or response format. Each placeholder has an
`x-dynamo-schema-import` marker identifying the upstream crate and Rust type,
so a separate tool can find the definition to supply.

The placeholder itself allows any non-null JSON value rather than guessing the
missing type's rules. For an `Option<T>` field, the generated schema also allows
null. This is only a limitation of the exported schema: the server still parses
the field using its real Rust type and can reject values the placeholder allows.

Installing a future upstream release with schema support will not automatically
replace these explicit `value_type` overrides. Native upstream support requires
compatible trait versions, Cargo feature wiring, and switching the annotations
away from import slots. This follow-up is tracked in
[#351](https://github.com/ai-dynamo/frontend-crates/issues/351).

### Current coverage limits

Enabling the feature does not provide a complete schema for every protocol in
this crate. The following are not currently covered:

- **Detailed upstream type definitions.** Imported types such as `Prompt`,
  `FunctionObject`, `ResponseFormat`, and `CompletionUsage` remain marked import
  slots, not detailed schemas. Their nested fields, enum alternatives, and
  constraints require external resolution as described above. A resolved local
  `$ref` can still point to an incomplete import slot.
- **Completion streaming responses.** `CreateCompletionResponse` is locally
  owned and gains `ToSchema`, but there is no separate streaming-response type
  for completions in this surface. Unary coverage must not be interpreted as
  streaming-response coverage.
- **Other protocol families and errors.** Responses, Anthropic Messages, Batch,
  Files, Embeddings, Images, and Realtime do not have schema exports through
  this feature. It also does not define server error-response contracts.
- **The full accepted-input contract.** The schemas describe canonical
  typed/serialized forms, not every custom deserializer path. Input aliases
  (`reasoning`), object-valued function arguments, media shorthand, tools-only
  system messages, and null stream-option booleans can normalize before
  serialization. Role-specific validation can reject other combinations.
  These differences need separate coverage; the generated schema is not a
  drop-in replacement for request deserialization or validation.
- **Contents of arbitrary JSON fields.** Fields such as `mm_processor_kwargs`
  expose their declared container shape, not backend/model-specific keys or
  semantics. Their presence in the schema does not establish backend support.
- **HTTP and runtime behavior.** Component schemas do not define endpoint
  registration, HTTP status/header behavior, SSE framing, chunk ordering or
  termination, conditional field emission, or backend handling. Even where a
  chunk or response type has a schema, actual serving behavior needs separate
  conformance tests. Schema agreement alone is not proof of server parity.

Run `cargo test -p dynamo-protocols --features protocol-schema` to exercise
schema generation and existing protocol tests.

## Locally-defined extensions

A few fields extend the upstream `async-openai` schema:

- `reasoning_content` on assistant messages
- `mm_processor_kwargs` on chat-completion requests (vLLM multimodal)
- `continuous_usage_stats` on chat stream options
- `FunctionCall.arguments` accepts both string and object forms
- Optional `token_id` on selected tokens and `top_logprobs` candidates, preserving
  vocabulary IDs even when different candidates render to the same text. The
  locally owned `TopLogprobs` type keeps the upstream fields and adds
  `token_id: Option<u32>`; Rust callers constructing candidates must set it
  to `None` when the backend does not supply an ID.

## Request compatibility and serving policy

`CreateResponse` accepts `"text":{"verbosity":"low"}` without a `format`.
The upstream `ResponseTextParam` defaults the format to `text`. An explicit
`text`, `json_object`, or `json_schema` format is preserved independently of
verbosity. A serving adapter that cannot honor verbosity should ignore that
hint while retaining the output-format constraint. Map supported fields to
the engine request instead of forwarding the Responses `text` object.

`CreateChatCompletionRequest` and `CreateCompletionRequest` accept and preserve
`stream_options` when `stream` is absent, null, false, or true. These types do
not enforce cross-field streaming policy. A serving adapter that chooses
permissive compatibility should clear `stream_options` when
`request.stream != Some(true)` before backend validation or forwarding. Keep
the options when streaming, and keep normal non-streaming response usage.
This normalization belongs in the serving adapter because protocol types
also serve callers that need to preserve the original request.

Run the wire-level regressions for
[#299](https://github.com/ai-dynamo/frontend-crates/issues/299) with
`cargo test -p dynamo-protocols --test request_compatibility`.

## Experimental Custom Content

User and tool content keep their established typed Text, ImageUrl, VideoUrl and
AudioUrl variants (and user InputAudio). Both enums add `Custom(CustomModalityPart)`:

```json
{
  "role": "user",
  "content": [
    {"type": "text", "text": "Does this structure "},
    {"type": "custom", "kind": "chemistry", "fields": {
      "projected_soft_tokens": {
        "dtype": "float32", "shape": [2, 4096], "data_base64": "..."
      },
      "revision": 1
    }},
    {"type": "text", "text": " match the reaction diagram?"},
    {"type": "image_url", "image_url": {"url": "https://example.org/reaction-diagram.png"}}
  ]
}
```

The custom payload describes projected soft tokens, with application-defined
JSON/base64 inside `fields`. Its encoding, dimensions, and the image URL are
illustrative; the protocol crate does not define a tensor codec or transfer API.

`kind` must be non-empty; `fields` must be an object. Its values may contain any
JSON, including arrays and null. Unknown envelope members are rejected. This crate
preserves all fields but does not interpret payloads or move bytes. The consumer
must document the plugin-facing representation. Dynamo forwards the **entire**
fields map under `multi_modal_data[kind]`; it does not select `fields[kind]`.
Unknown top-level modality tags remain rejected; use the explicit custom envelope.

Adding enum variants still breaks exhaustive Rust matches. This branch prepares
protocols **10.0.0**, renderer **10.0.0**, and parsers **11.0.0**; the latter two
expose protocol types and require coordinated publication. These remain major
bumps relative to current upstream releases. Tokenizers stays at upstream
**4.1.1**. These versions are not release qualification or publication.

When rendering chat templates, Custom parts retain their content-array positions
as `{"type":"custom","kind":"chemistry"}` with `fields` omitted. The consumer's
model-specific template renders its own marker; clients do not duplicate that
marker in text. The renderer preserves Custom arrays even for templates with
string and array branches, and removes payload fields from typed template inputs.
HTTP parsing still requires `fields`; the payload-free view is internal template
input, not an alternate HTTP content schema.

With `protocol-schema`, user and tool Custom variants use a schema-only
`CustomContentPart` containing `type`, `kind`, and `fields`. This keeps the enum's
discriminator valid under the closed schema; runtime parsing still uses
`CustomModalityPart`.

## Experimental OpenPI robot-policy protocol

The `experimental-openpi` feature is disabled by default. It adds `dynamo_protocols::experimental::openpi`: typed decoding of the OpenPI robot-policy WebSocket protocol that vLLM-Omni serves at `WS /v1/realtime/robot/openpi`. It adds no dependencies; default builds are unchanged.

**Everything under `dynamo_protocols::experimental` is exempt from this crate's stability guarantees.** Its API and wire behavior may change or be removed in any release, including patch releases.

Frames are binary MessagePack. NumPy arrays travel as marker maps in the openpi-client dialect (`__ndarray__` / `__npgeneric__`) or the legacy vLLM dialect (`nd` / `type` / `kind` / `shape` / `data`); both decode to the same `NdArray`, whose element bytes borrow from the frame.

The decoder is built to make the same decision as vLLM-Omni 0.34.0 about every request frame: ignore it, answer `Invalid request payload` or `Internal inference error`, reset, or serve it, and in that case with the same endpoint, session id, seed and sampling parameters. `Error::rejection()` says which of those a failure is. That means following the reference where it is lenient: a `seed` may be anything Python's `int()` takes, a `session_id` anything `str()` takes, a dtype anything `numpy.dtype()` takes. `conformance/fixtures-openpi/` holds the frames this is checked against and the short list of known differences.

- `RequestEnvelope::peek(frame)` looks only at `endpoint`, `session_id`, `seed` and `sampling_params`, and steps over every other value. A server can route a multi-megabyte request and forward the original bytes untouched. It requests nothing from the allocator for an ordinary request and at most 8 KiB for any frame at all, however large, nested or malformed: a list or map given as a routing field is walked, not stored. It reproduces the reference's verdict except for a malformed NumPy marker, or nesting past the reference's recursion budget, inside a value it steps over.
- `RequestEnvelope::decode(frame)` gives the full verdict by converting every marker in the frame. Array data is still borrowed and a marker's fields are not decoded: a 3 MB observation decodes with a few kilobytes of allocation, and no frame can make it request more than 192 bytes per byte it supplies.
- `Observation::decode`, `PolicyServerConfig::decode` and `ServerMessage::decode` decode whole request, handshake and reply frames.
- `ServerMessage::encode` writes reply frames. Its output is compared byte for byte with frames captured from a vLLM-Omni server for error replies, the reset reply, and a single action array; named action maps have no captured reference.
- `TextError` is the JSON text frame a server without a robot policy sends before closing.

What the deployed policy does with an accepted request (reject `n > 1`, require a prompt) is not modelled. This crate does not open sockets, track sessions, or run policies.
