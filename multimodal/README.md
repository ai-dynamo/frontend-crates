<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# dynamo-multimodal

Shared multimodal input processing and accounting for LLM inference routers
and engines. The first model-family implementation reproduces the image
pipelines behind HF `AutoProcessor`: decode → resize → normalize → patchify,
prompt placeholder expansion, and position math (M-RoPE), all **bit-exact**
against the mirrored HF processor.

| feature    | default | adds |
| ---------- | ------- | ---- |
| `parallel` | **on**  | links rayon; kernels still run inline until `execution::init_pool` arms the crate-owned pool |
| `fetch`    | off     | `fetch::MediaFetcher`, a protected http(s)/data: fetcher for untrusted URLs (SSRF policy, redirect revalidation, byte caps); links reqwest and tokio. It connects directly or through `FetchPolicy::proxy`, and reads the proxy environment variables (`HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY`, `NO_PROXY`) only when `FetchPolicy::env_proxy` is set. The trusted-source `fetch_bytes*` helpers in the same module are still stubs |
| `fetch-native-tls` | off | `fetch` on the system TLS library (OpenSSL on Linux) and its root store instead of rustls; adds no rustls or ring. By default, building on Linux needs the OpenSSL development files. On macOS and Windows the system certificate check can download missing intermediate certificates itself, outside the fetch policy. It wins when both fetch features are on. `fetch` alone follows reqwest's default: the system library when any crate in the build turns on its native-tls or default features, unless a crate also turns on its http3, which gives rustls precedence |
| `video-decode` | off | `video_decode`: MP4 / WebM / Matroska demuxing and decoding to RGB frames, through NVDEC or (VP8 / VP9) libvpx, both loaded at runtime; links `matroska-demuxer`. 64-bit Linux only |
| `audio` | off | experimental, model-independent PCM validation/import, mono conversion, explicit Rubato FFT resampling, length planning and configurable CPU log-mel features |
| `audio-decode` | off | includes `audio`; bounded encoded audio (native Symphonia plus a serving-image FFmpeg fallback) |

**The boundary.** The crate carries what HF ships, plus what a router and an
engine must compute *identically* or routing keys and token accounting
diverge: spec resolution from HF config files, pixel-free token accounting,
and content-hash identity. The optional `fetch` module has two layers with
different trust levels. `MediaFetcher` is the protected fetcher for untrusted
request URLs: it enforces the SSRF policy, revalidates every redirect hop,
filters DNS answers and caps the bytes read. The trusted-source `fetch_bytes*`
helpers are still stubs; they are not a security boundary and are not for
untrusted input.

## 1. Where the crate sits

An **inference engine** preprocesses each request's multimodal inputs using this crate:

```
engine                              │   dynamo-multimodal (this crate)
────────────────────────────────────│──────────────────────────────────────
boot: locate model configs ────────►│  registry::spec_from_model_dir (or a
                                    │  pre-resolved spec) ─► build_processor
                                    │           ─► Box<dyn MmFamilyProcessor>
per request:                        │
image sources, caps ───────────────►│  fetch::fetch_bytes (stub)  ─► raw bytes
      ├─ supplied mm_hashes ───────►│  use unchanged
      ├─ bytes, no supplied hash ──►│  content_hash_bytes
      └─ bytes ────────────────────►│  family.decode_image
tokenize (if text) ─ ids            │
        └─ ids, decoded media ─────►│  family.process_items     (per request; its default maps
                                    │                            family.process_item per item)
                                    │     │ ProcessedItems
        └─ ids, items ─────────────►│  family.layout ─► token_layout::apply_layout
                                    │     │ expanded input_ids + per-item offsets
                                    │     │ + feature ranges (scatter targets)
        └─ offsets, items ─────────►│  family.positions          (optional, e.g. M-RoPE)
                                    │
```

A **router** uses this crate for multimodal requests' load accounting and cache-aware routing:

```
router                              │   dynamo-multimodal (this crate)
────────────────────────────────────│──────────────────────────────────────
boot: locate model configs ────────►│  registry::spec_from_model_dir
                                    │    ─► build_processor ─► Box<dyn MmFamilyProcessor>
per request                         │
   image_url ──────────────────────►│  fetch::fetch_bytes (stub)  ─► raw bytes
      ├─ decoded image ────────────►│  content_hash_canonical_image
                                    │                           ─► cache-affinity key
      └─ bytes ────────────────────►│  image::decode::dimensions  ─► (h, w), header-only
              └─ (w, h) ───────────►│  family.num_media_tokens    ─► token cost per image
                                    │
route: pick the engine by prefix-   │
cache affinity (hashes) + expanded  │
prompt length (token costs)         │
```

| module | responsibility |
| --- | --- |
| `processor` | the model-family seam: `MmFamilyProcessor` trait + data carriers |
| `registry` | family selection from a typed/JSON spec, or resolved straight from the HF config files (the `AutoProcessor` entry); `entry(modality)`, the support check of each modality (§2.6) |
| `engine_fields` | the processed items of a request, named and laid out as the model reads them (§2.6) |
| `models/` | one module per family — `models::qwen_vl` first |
| `image/` | decode (8-bit samples and 16-bit PNG, PIL-matching, or in the channels of the file), header-only dimension probe, bit-exact resize kernels, transforms |
| `fetch` *(feature)* | `MediaFetcher`: protected fetcher for untrusted http(s)/data: URLs. Also a planned trusted-source helper (`fetch_bytes*`: data:/base64/file/http, `requests`-parity proxy semantics) that is still a stub returning `MmError::Unsupported` and is not for untrusted request URLs |
| `video_decode` *(feature)* | `Video` (open once: `info`, `decode`, `decode_sampled`) and the one-shot `probe`, `decode_frames`, `decode_sampled`: MP4 / WebM / Matroska to the RGB frames a caller names, through NVDEC or libvpx, each frame resized by a `Fit` as it is decoded (§2.4) |
| `video` | per-request video inputs: `VideoOptions` (`fps`, `max_frames`, `num_frames`) → `resolve_num_frames`; `VideoPixelBudget`; `video::sample`: a model's `FrameRule` → `plan_frames` |
| `frames` | `VideoFrames`, what a decoder hands over (RGB + timestamps), and `encode_jpeg_frames` for a backend that takes images but not video |
| `audio/` *(feature)* | transport-independent PCM, bounded waveform/feature planning, configurable CPU kernels |
| `token_layout` | validating placeholder expansion of the *already tokenized* prompt |
| `execution` | the crate's only parallelism seam: inline by default, a runtime-armed crate-owned rayon pool otherwise |

Host applications normally own scheduling and invoke processors synchronously;
they should leave the crate pool unarmed to avoid nested parallelism.
`execution::init_pool` is an explicit opt-in for callers with little
host-side concurrency (for example, a Python binding). Repeating the resolved
thread count is a no-op; requesting a different count returns
`MmError::InvalidInput`.

## 2. The API, by consumer

One trait carries the family contract; consumers differ in which methods
they call and how they obtain the spec:

```rust
pub trait MmFamilyProcessor: Send + Sync {
    fn capabilities(&self) -> Capabilities; // query with supports(Modality) and tensors()
    fn num_media_tokens(&self, media: &MediaMetadata) -> Result<usize>;
    fn process_item(&self, media: &DecodedMedia) -> Result<ProcessedItem>;
    fn process_items(&self, input_ids: &[i32], media: &[DecodedMedia])
        -> Result<Vec<ProcessedItem>>;                            // maps process_item by default
    fn layout(&self, input_ids: &[i32], items: &[ProcessedItem]) -> Result<TokenLayout>;
    fn positions(&self, input_len: usize, offsets: &[(u32, u32)], items: &[ProcessedItem])
        -> Result<PositionOutput>;                                // Rope1D default
}

pub struct ProcessedItem {
    pub modality: Modality,
    pub feature_token_count: usize,
    pub feature: Tensor,
    pub aux: NamedTensors,
    pub geometry: Option<Geometry>,
}
pub enum PositionOutput { Rope1D, MRope { positions: Vec<i64>, delta: i64 } }
```

Specs arrive pre-resolved (e.g. by SGLang's Python gate) or from the HF config files. 
Resolution is conservative either way: an unknown
`model_type` or a knob the pipeline cannot honor bit-exactly is an `Err`,
never a silent approximation.

```rust
#[serde(tag = "family", rename_all = "snake_case")]
pub enum ProcessorSpec { QwenVl(QwenVlSpec) }          // one variant per family

pub fn build_processor(spec: ProcessorSpec) -> Result<Box<dyn MmFamilyProcessor>>;
pub fn processor_from_spec(json: &str)     -> Result<Box<dyn MmFamilyProcessor>>;

// AutoProcessor.from_pretrained parity for Python-free consumers:
pub fn spec_from_hf_configs(config_json: &str, preprocessor_config_json: &str)
    -> Result<ProcessorSpec>;
pub fn spec_from_model_dir(dir: &Path) -> Result<ProcessorSpec>;
pub fn processor_sources(dir: &Path) -> Result<ProcessorSources>;

// The resize kernel of the HF image processor class that a host loaded:
pub fn image_processor_resampler(name: &str) -> Option<Resampler>;

// What a host reads around the processor, and the kernel of the class it loaded:
impl ProcessorSpec {
    pub fn model_facts(&self) -> Result<ModelFacts>;
    pub fn with_resampler(self, resample: Resampler) -> Result<Self>;
}

// The spec of each modality under what an engine runs beyond the checkpoint:
impl MediaSettings {
    pub fn specs(&self, dir: &Path) -> MediaSpecs;
}
```

`spec_from_model_dir` reads each part of the processor from the first file
that holds it, in the order transformers v5 loads them, and so vLLM and
SGLang (`processor_sources`):

- image settings: the `image_processor` entry of `processor_config.json`,
  else `preprocessor_config.json`;
- video settings: the `video_processor` entry, else
  `video_preprocessor_config.json`, else `preprocessor_config.json`;
- the processor's own settings: the top level of `processor_config.json`.

A null entry counts as missing, and keys never merge across files.
`spec_from_hf_configs` takes one file: the nested `processor_config.json`
when it has an `image_processor` or `video_processor` entry, else the flat
`preprocessor_config.json`, which then gives the image settings only. For
GLM-5.3-Flash it gives the metadata-only `ProcessorSpec::Glm5Next`;
`registry::glm5_next_pixel_spec(config_json, processor_config_json)` gives
the image and video pixel spec from the same file (§6), whose planner counts
as `ProcessorSpec::Glm5Next` does. `spec_from_model_dir` gives that pixel
spec, or `ProcessorSpec::Glm5Next` when the files lack the pixel knobs. A
Mistral Large 4 directory resolves from `params.json` and the processor files to the HF
`PixtralProcessor` pipeline; a mistral-common engine such as vLLM counts
differently (§9). Qwen3-Omni (`qwen3_omni_moe`) resolves to the same
`QwenVlSpec`, with the token ids of `thinker_config`. The resolver accepts the
audio knobs of its `preprocessor_config.json` and ignores them.
An Inkling directory needs only `config.json` (§11), and so does a
DeepSeek-V4 or V4.1 directory without a processor file. An Inkling 2
directory also needs `tokenizer.json` for the id of its image token (§11.1).
A MiniMax-M3 directory needs `tokenizer.json` for its image, start and end
ids, so `spec_from_hf_configs` refuses it (§19).

A host that loads another image processor class than a default host, for
example SGLang under `--image-processor-backend pil`, calls
`ProcessorSpec::with_resampler` with the kernel that
`registry::image_processor_resampler` gives for the name of the loaded class.
The class names are those of Transformers 5.4 and later.

An engine reports what it runs beyond the checkpoint for each modality
(`registry::MediaSettings`): an RFC 7396 JSON merge patch per checkpoint
file, the stages that the checkpoint's processor does not run, and an
`inexact` flag when its token count depends on something else.
`MediaSettings::specs` resolves each modality of the directory under its own
patches, then runs its stages. The crate names each stage rule and its params,
for example video `select` `up_to` with `max_frames`. A video `select` stage
gives the frame rule under which the router picks the frames with
`plan_frames`. An `Err` for a modality means that the crate cannot give the
engine's token count, so the router routes that media by text prefix. An
unknown file, stage kind, rule or param gives an `Err`; the crate never
ignores one.

`ProcessorSpec::model_facts` gives what a host reads around the processor:
the position scheme, the token ids of the expanded prompt, and the code that
selects the resize kernel (the HF image processor class or the family). A
host reads these instead of a table per family. The facts come from the spec
alone, so a spec from a directory and the same spec as JSON give the same
facts. `spec_from_model_dir` depends only on the directory, so an engine and
a router that resolve the same directory get the same spec. `capabilities().tensors()` of
the built processor tells whether it makes tensors or only counts tokens.

### 2.1 A router (e.g. dynamo) — accounting and routing, no pixel work

| when | API | in → out |
| --- | --- | --- |
| boot, per model | `registry::spec_from_model_dir` | config dir (hub download is the router's concern) → `ProcessorSpec`; `Err` = model unsupported |
| boot, per model | `registry::build_processor` | `ProcessorSpec` → `Box<dyn MmFamilyProcessor>` |
| per media part | `fetch::MediaFetcher::fetch` *(feature `fetch` or `fetch-native-tls`)*, or the consumer's own protected fetcher | untrusted media source → raw bytes, under the SSRF policy and a byte cap |
| per remote media part, header only | `fetch::MediaFetcher::fetch_prefix` *(same features)* | `http(s)` URL + byte count → at most that many leading bytes, from a `Range` request under the same policy; the server must answer with a 206. Enough for `image::decode::dimensions` |
| per failed fetch | `fetch::FetchFailure::of` *(same features)* | the `MmError` of a `MediaFetcher` call → `PolicyRefused`, `HttpStatus(code)`, or `None` for any other failure; read from the error's source chain, so no message is parsed |
| per media URL that is checked here and fetched elsewhere | `fetch::FetchPolicy::check_url` *(same features)* | URL → `Ok`, or the policy's refusal as `MediaFetcher::check_url` reports it; no DNS lookup, and no fetcher or HTTP client is built |
| per trusted media part | `fetch::fetch_bytes` *(feature `fetch` or `fetch-native-tls`, stub)* | trusted media source → raw bytes once implemented; currently returns `MmError::Unsupported` |
| per decoded image | `content_hash_canonical_image` | shape + dtype + RGB bytes → Dynamo-compatible identity |
| per image part | `image::decode::dimensions` | bytes → `MediaMetadata::Image` dimensions — header probe, no pixel decode |
| per media part | `MmFamilyProcessor::num_media_tokens` | typed lightweight metadata → the item's expanded token count: every id the item puts in the prompt, literal ids included. Kimi-K3, whose expansion prints the image size, returns `Unsupported`: its span comes from `layout_from_metadata_with_text` |

Token counts give the expanded prompt length for routing (a family that
sizes media by the whole request needs `layout_from_metadata` for the exact
length, §8, and Kimi-K3 needs `layout_from_metadata_with_text`, §7); hashes drive
prefix-cache-affinity routing and travel downstream as `mm_hashes`. The engine
uses supplied hashes unchanged, whether Dynamo derived them from canonical
decoded media or a passthrough URL.

A layout finds each item's placeholder by the family's placeholder id. A
host that knows which ids its engine replaces names them instead:
`token_layout::placeholder_positions(ids, placeholders)` takes the id
sequence that marks each item, of one id or of several, and returns the range
of the prompt that each item replaces, in prompt order. Every id outside
these sequences is text, also the placeholder id of a modality that the host
names no item for. A prompt that holds the sequences in another order than
the items, or more or fewer of them, is `InvalidInput`.

`QwenVlProcessor::video_layout_at(input_ids, placeholders, media, text)` is
`video_layout` at such ranges: item `i` replaces the ids at `placeholders[i]`
with the expansion that `video_layout` gives it, and every other id is
copied. With the position of each image id and video id it gives the layout
of `video_layout`. A range of several ids serves an engine that replaces the
template ids next to the placeholder with the item: at
`<|vision_start|><|video_pad|><|vision_end|>`, the video's expansion replaces
the two wrappers too (`tests/qwen3_vl_video_golden.rs` checks both forms on
the HF goldens).

`model_facts().image_marker` says how the unexpanded prompt marks each image,
so a host builds an image's sequence from it and keeps no table of families.
It is `ProcessorSpec::marker(Modality::Image)`. That function has one arm per
family and no default, and the spec's image entry (`ProcessorSpec::entry`,
§2.6) reads its marker there too. So the facts give a router the entry's
marker without an entry, and a spec that has no image entry still names one.
`Marker::Id(id)`: the prompt holds `id` once per image. It is the id at the
feature positions (`token_ids.image`) for every family but Llama 4, whose
prompt holds `<|image|>` where the features sit at `<|patch|>` (§13). For
Inkling the id is the placeholder of SGLang's renderer (-101 when
`config.json` names no `image_token_id`), so this holds for a prompt that
this renderer wrote, and not for one that the checkpoint's chat template
wrote (§11).
`Marker::Ordinal(id)`: the prompt holds `-k` for image `k`, and the model
reads `id` at the feature positions (Phi-3 Vision, §14).
`tests/registry_entry.rs` checks the marker against the prompt of each parity
table, and `tests/model_dir_resolution.rs` checks the specs that have no
image entry.

### 2.2 An inference engine (e.g. SGLang) — the full pixel path

| when | API | in → out |
| --- | --- | --- |
| boot, per model | `registry::spec_from_model_dir`, then `ProcessorSpec::model_facts` | config dir → `ProcessorSpec` and its `ModelFacts`; `Err` = model unsupported |
| boot, per worker pool | `registry::build_processor` | spec pre-resolved by the engine's gate or config dir → `Box<dyn MmFamilyProcessor>` |
| boot | `image::mirrors_pillow` | the engine's `PIL.__version__` → whether the crate gives the same pixels as that Pillow release (`image::PILLOW_VERSIONS`) |
| per image without a supplied hash | `content_hash_bytes` | encoded bytes → a `u64` identity of the image |
| per image | `MmFamilyProcessor::decode_image` | bytes + `DecodeLimits` → `DecodedMedia::Image`, or `DecodedMedia::ImageRgba` for a family that composites alpha after its resize (8-bit samples and 16-bit PNG, header-checked caps, family-specific EXIF and alpha policy) |
| per image | `MmFamilyProcessor::process_item` | `DecodedMedia` → `ProcessedItem` (preserves modality, feature-token count, tensors, and optional geometry) |
| per request, in place of the per-image call | `MmFamilyProcessor::process_items` | unexpanded input_ids + every `DecodedMedia` of the request → `ProcessedItem`s. The same result for most families; a family that sizes media by the whole request needs it and refuses `process_item` (§8) |
| per request | `MmFamilyProcessor::layout` | input_ids + processed items → `TokenLayout` (a description, not yet applied) |
| per request | `token_layout::apply_layout` | ids + `TokenLayout` + per-item feature-token counts → expanded ids, per-item offsets, and feature ranges (where feature embeddings go); validates the layout (source covered exactly once, each item placed once and in prompt order, feature ranges match the produced embeddings) |
| per request, if needed | `MmFamilyProcessor::positions` | expanded length + offsets + processed items → `PositionOutput` (e.g. M-RoPE) |

Example:

```rust
let family = registry::build_processor(ProcessorSpec::QwenVl(QwenVlSpec {
    image_token_id, patch_size: 14, merge_size: 2, temporal_patch_size: 2,
    min_pixels, max_pixels, image_mean, image_std, resample: Resampler::AtenU8,
}))?;
```

**Per request.** The engine's driver (SGLang: its `sglang-mm` adapter crate)
owns fetching, hashing, caps, and the failure contract, and composes the
crate:

```rust
// sketch
let input_ids: Vec<i32> = match request_ids { Some(ids) => ids, None => tokenizer.encode(&text)? };
let mut media: Vec<DecodedMedia> = Vec::with_capacity(images.len());
let mut hashes: Vec<u64> = Vec::with_capacity(images.len());
for (bytes, supplied_hash) in images {                  // fetched + capped by the engine
    let hash = match supplied_hash {
        Some(hash) => hash,
        None => content_hash_bytes(&bytes),
    };
    hashes.push(hash);
    media.push(family.decode_image(&bytes, &limits)?);
}
// The default maps `process_item`; a family that sizes media by the whole request overrides it.
let items: Vec<ProcessedItem> = family.process_items(&input_ids, &media)?;
let layout: TokenLayout = family.layout_with_text(&input_ids, &items, &tokenizer)?;
let feature_token_counts: Vec<usize> =
    items.iter().map(|item| item.feature_token_count).collect();
let expanded: ExpandedPrompt =
    token_layout::apply_layout(&input_ids, &layout, &feature_token_counts, max_tokens)?;
let positions: PositionOutput =
    family.positions(expanded.input_ids.len(), &expanded.offsets, &items)?;
```


### 2.3 A Detailed example of process_item() — one 100×76 image, Qwen2.5-VL

(`patch_size 14, merge_size 2, temporal_patch_size 2`; prompt already
tokenized with one placeholder)

```
index:  0        1                2               3              4
ids:  [ …,  <|vision_start|>, <|image_pad|>, <|vision_end|>,     … ]
```

1. `process_item` — `smart_resize` rounds 100×76 up to 112×84 (multiples of
   `patch·merge = 28`), the bit-exact kernel resizes, then normalize +
   patchify: a 6×8 grid of 14×14 patches, each flattened to
   `3·2·14·14 = 1176` floats (temporal 2 duplicates a still's frame).
   Returns `feature = [48, 1176] f32` (HF's `pixel_values`),
   `modality = Image`, `feature_token_count = 12`,
   `aux = [("image_grid_thw", [1, 6, 8])]`, and
   `geometry = Some(Grid([1, 6, 8]))`.
2. `layout` — the image costs `1·6·8 / 2² = 12` tokens (the ViT merges 2×2
   patches per token): keep text `0..2`, replace the placeholder (span `2..3`)
   with a `Feature` part of 12 `<|image_pad|>` tokens, keep text `3..5`.
   `apply_layout` expands and validates: 16 ids, `offsets = [(2, 13)]`,
   `feature_ranges = [[2..14]]`. (A video expansion like
   `[<vision_start>, timestamp, feature × N, <vision_end>]` would also
   contain `Literal` parts, which the feature ranges skip.)
3. `positions(16, …)` — M-RoPE. Text advances the three (t, h, w) rows
   together; the 12 image tokens span a 3×4 grid (`6/2 × 8/2`) at base 2;
   text after resumes at `2 + max(1, 3, 4) = 6`. Returns flat `[3, 16]`
   positions and `delta = 7 + 1 − 16 = −8` (added to the sequence length at
   decode — the image packed 12 tokens into 4 position steps).

The engine scatters the ViT's 12 output embeddings into positions `2..14`
(from `feature_ranges`) and feeds `positions` to the model's rotary path.

### 2.4 Video (feature `video-decode`)

| when | API | in → out |
| --- | --- | --- |
| boot, per model | `registry::spec_from_model_dir` (Qwen3-VL, Qwen3.5, `qwen4_exp`, `qwen4_moe`), or `serde_json::from_str::<Qwen3VlVideo>` | model dir → `QwenVlSpec.video`, or `None` when the video config cannot be honored (`capabilities()` then reports no video); `video_preprocessor_config.json` → the Qwen3-VL / Cosmos3 sizing rule |
| boot | `VideoDecodeLimits::default()` | operator caps: 8192² frames, 512 MiB output, 512 MiB WebM / Matroska file |
| per video | `video_decode::Video::open` | `&bytes` or any `ByteSource` (a file, a ranged download) + limits → the demuxed video; `info()` gives `VideoInfo` (codec, size, duration, fps, torchcodec's `average_fps`, frame count) without decoding |
| per video | `video::resolve_num_frames` | request `VideoOptions` (`fps` / `max_frames` / `num_frames`) + duration + frame count → frames to keep |
| per video | `Video::decode` (`decode_with` takes an `RgbConversion`) | indices (display order, non-decreasing) + `Option<&dyn Fit>` + limits → `VideoFrames` |
| per video, no rule | `Video::decode_sampled` | `num_frames` + limits → evenly spaced frames at source size (`sample_indices` gives the same indices for `decode`) |
| one-shot | `video_decode::probe`, `decode_frames`, `decode_sampled` (+ `_from`) | the same on bytes or a `ByteSource`, each reading the container itself |
| image-only backends | `frames::encode_jpeg_frames` | `VideoFrames` + JPEG quality → one JPEG per frame with its timestamp |
| per video, Qwen3-VL, Qwen3.5, `qwen4_exp`, `qwen4_moe` | `process_item(DecodedMedia::Video)`, `layout_with_text`, `positions_with_features`; `QwenVlProcessor::video_layout` from metadata | sampled frames, their source indices and fps, and a `TextEncoder` → features, grid, expanded prompt and M-RoPE; needs a `QwenVlSpec.video` |
| per video, a model with a frame rule | `ProcessorSpec::frame_rule`, `FrameRule::limit`, then `video::sample::plan_frames` | the model's rule (Qwen3-VL: `QWEN3_VL_FRAMES`; GLM-5.3-Flash: `FrameRule::GlmWalk`; Gemma 4: `FrameRule::Stride` or `FrameRule::Linspace` (§16); HY4-VL: `FrameRule::Midpoints`, whose options are its loader's; `None` when the checkpoint sets `do_sample_frames` to `false` or `null`, or for a video model whose processor has none), the request's `VideoOptions` under the host's `RequestFps` (`fps` replaces the rule's rate, or only lowers it under `RequestFps::AtMost`, after the host lowers it to any cap that its worker puts on a request rate; `max_frames` can only lower its cap; `num_frames` sets the count, which must stay within that cap after rounding, and the GLM walk ignores it; the stride rule refuses `fps`), and the source frame count, fps and duration from the decoder (`VideoInfo::frame_count`, `VideoInfo::average_fps`, `VideoInfo::duration`) → the source frames to decode |
| per video, GLM-5.3-Flash | `plan_frames` (the row above), then `process_item` under the default `per_video` budget, or `process_items` under `split`, which divides the budget across the request's videos; `layout_with_text`, `positions_with_features` | the decoded frames and a `TextEncoder`, which must decode under `prompt = retokenize` → features, grid, expanded prompt and M-RoPE; needs a `Glm5NextSpec.video` (§6) |
| per video, Gemma 4 | `plan_frames` (the row above), then `process_item` or `process_items`, `layout_with_text` | the decoded frames, their source indices and fps, and a `TextEncoder` → `[frames, max_soft_tokens * 9, 768]` features, `video_position_ids` and the expanded prompt; needs a `Gemma4Spec.video` (§16) |
| per video, HY4-VL | `plan_frames` (the row above), then `process_item`, `layout_with_text`, `positions_with_features` | the decoded frames, their source indices and fps, and a `TextEncoder` → features, grid, timestamps, expanded prompt and M-RoPE; needs a `HyV4VlSpec.video` (§17) |
| per video, a pre-resize that keeps an even frame count | `plan_frames` with `CountRule::FloorToFactor(2)` and `Rounding::TruncF64Unique`, then `models::qwen_vl::VideoPreResize::resize` | the kept frame count and the decoded frame size (after any rotation, not the coded size) → the size that the frames get before the Qwen3-VL processor sizes them again |
| per video, Nemotron 3.5 Super VL and Nemotron 3 Nano Omni | `rewrite_prompt_with_media`, `process_items`, `layout_with_text`; `NemotronVlProcessor::rewrite_video_prompt` and `video_layout` from metadata | sampled frames, their source indices and fps, and a `TextEncoder` that can decode → features and expanded prompt (§8); needs a `NemotronVlSpec.video` |

`fit` is optional: `None` keeps the selected frames at the source size;
`FrameResize` is a fixed size, `models::qwen_vl::Qwen3VlVideoFit` the
Qwen3-VL / Cosmos3 rule under a request `VideoPixelBudget`, and a consumer
implements `Fit` for any other model.

Decoding runs on CUDA device 0: the first device `CUDA_VISIBLE_DEVICES`
leaves, in CUDA's order (fastest first unless `CUDA_DEVICE_ORDER=PCI_BUS_ID`,
so not always `nvidia-smi`'s GPU 0). `cuvidGetDecoderCaps` on that GPU decides
which codecs and frame sizes NVDEC takes. VP8 always decodes on the CPU
through libvpx, and VP9 does when NVDEC reports it unsupported (no driver
library, no GPU, or a codec or size the GPU lacks); other NVDEC errors fail
the decode. NVDEC needs the driver's `libnvcuvid.so.1`: in a container,
`NVIDIA_DRIVER_CAPABILITIES` must include `video` (the NVIDIA Container
Toolkit's default, for an image that does not set it, is `compute,utility`),
e.g. `-e NVIDIA_DRIVER_CAPABILITIES=compute,utility,video`.

A successful decode keeps its NVDEC decoder on that GPU for the next video
with the same codec, size and number of decode surfaces, because destroying a
decoder can take 200 ms. At most 8 decoders stay idle, and the oldest goes
first. Their NV12 decode surfaces stay under 1 GiB; the driver allocates more
than the surfaces (two idle 8192x4320 HEVC decoders hold 1.1 GiB on an RTX
6000 Ada). When the driver cannot create a new decoder, the idle decoders are
destroyed and the creation is tried once more. No timer frees idle decoders:
one holds its GPU 0 memory until a newer one pushes it out of the list, a new
decoder cannot be created, or the process exits.

```rust
use dynamo_multimodal::models::qwen_vl::{QWEN3_VL_FRAMES, Qwen3VlVideo, Qwen3VlVideoFit};
use dynamo_multimodal::video::sample::{FrameRule, RequestFps, plan_frames};
use dynamo_multimodal::video_decode::{Video, VideoDecodeLimits};

let model: Qwen3VlVideo = serde_json::from_str(&video_preprocessor_config_json)?; // boot
let rule = FrameRule::Uniform(QWEN3_VL_FRAMES);                  // or ProcessorSpec::frame_rule()
let limits = VideoDecodeLimits::default();

let video = Video::open(&bytes, &limits)?;                                        // per request
let info = video.info();
let rule = rule.limit(&options, RequestFps::Replace)?;
let indices = plan_frames(&rule, info.frame_count, info.average_fps, Some(info.duration))?;
let fit = Qwen3VlVideoFit { video: &model, budget };        // `budget`: the request's VideoPixelBudget
let frames = video.decode(&indices, Some(&fit), &limits)?;
// frames.frame(i) is Some(RGB) at frames.width() x frames.height(); frames.timestamps()[i] its time
```

### 2.5 Generic audio building blocks (experimental)

The audio primitives run synchronously on the caller's thread. The experimental
Qwen3-ASR family below composes them with model-specific prompt geometry.

1. **Ingress:** `audio::decode::decode(bytes, limits)` (feature `audio-decode`)
   yields owned `DecodedMedia::Audio { samples, sample_rate, channels }`.
   Native mono and stereo are interleaved f32 at the source rate. FFmpeg
   from the serving image decodes additional formats (including Opus) and
   applies MP4 edit lists; this path keeps mono or stereo at the source rate.
   WAV with an unknown length decodes through EOF. General decode may
   recover complete frames from a truncated PCM WAV; `decode_wav_pcm16`
   does not allow this recovery. MP3 honors gapless metadata when present.
   `audio::from_f32le(bytes, rate, channels, frames, max_frames)` validates
   mono/stereo PCM supplied without a decoder. Nonfinite PCM and limit
   violations fail with typed errors; finite PCM is not clipped to [-1, 1].
2. **Waveform policy:** `waveform::plan` and `waveform::prepare` share integer
   length arithmetic. Preparation averages stereo channels in f64, optionally
   resamples, truncates to `max_samples`, then zero-pads to `pad_to_samples`.
   `ResamplePolicy::Reject` refuses rate mismatch; `RubatoFft` explicitly picks
   that CPU backend. Resampling removes filter latency. A clip longer than
   FFmpeg's resampling filter (a few milliseconds) gets as many samples as
   TorchCodec returns; a shorter one keeps at least one sample. Limits apply to
   intermediate lengths as well as the final waveform. Rates above 384 kHz
   are currently unsupported.
3. **Feature geometry:** `LogMelConfig::plan(samples, valid_samples, limits)`
   returns exactly the dimensions used by `LogMelExtractor::extract` and rejects
   the same invalid configurations. For repeated planning, resolve and call
   `LogMelConfig::validate` once. The resulting `ValidatedLogMelConfig` can plan
   without PCM or an FFT, and the engine can build an extractor from it.
   The caller selects rate, FFT/hop/mel counts, Slaney/HTK scale, area normalization,
   periodic/symmetric Hann or rectangular window, centered reflect/zero or
   uncentered framing, FFT output precision, final-frame dropping, log10 floor,
   dynamic range and affine output transform. Input length is never implicitly
   padded or truncated by feature extraction.
4. **Output:** `LogMelFeatures.data` is contiguous f32 `[mel, frame]`, with no
   batch dimension. `FeaturePlan::frame_anchor_mask` marks anchors `i*hop`
   before `valid_samples`. It is not a model convolution/encoder mask. A model
   adapter owns feature-token counts, chunking, special tokens, prompt layout
   and conversion to named model tensors. Mel frames are not LLM tokens.

`WaveformConfig` and `LogMelConfig` reject unknown JSON keys. These are kernel
policies supplied by a consumer or a future family resolver, not a second
checkpoint resolver alongside #607's planned API. There is no universal
feature-extractor default: callers supply the numerical policy explicitly.

**Reference status.** `tests/audio_reference.rs` checks complete tensors and
frame masks against committed NumPy CPU captures from transformers 5.12.1 /
NumPy 1.26.4 for four configurations (8/16/22.05/24 kHz, 32/48/80/128 mel bins).
Those fixtures use exact f32-bit assertions. They qualify only those captures,
not a model family or a PyTorch/librosa/soxr backend. Rubato FFT resampling and
Symphonia lossy decoding have distinct numerical contracts; neither silently
claims parity with the Python loader. The existing bit-exact image-family bar
and conservative registry are unchanged. Model-level reference qualification
and engine end-to-end validation remain separate follow-ups.

For integration without a GPU/model, the example accepts encoded audio or
explicit f32le PCM, applies both stages and writes features plus JSON metadata:

```sh
cargo run -p dynamo-multimodal --features audio-decode --example audio_preprocess \
    -- INPUT CONFIG.json OUTPUT.f32le
```

`CONFIG.json` contains `input` (`{"kind":"encoded"}` or
`{"kind":"f32le","sample_rate":22050,"channels":2,"sample_frames":4096}`),
`waveform` (a `WaveformConfig`) and `features` (a `LogMelConfig`). All file IO
belongs to this example; the library operates on caller-provided buffers.
`tests/fixtures/audio` contains reproducible synthetic inputs and reference
capture scripts. PCM imported from a future SHM snapshot enters at stage 1
and bypasses container decoding; mapping validation and read receipts stay
with the host. No SHM transport changes are part of this crate.

### 2.6 Registry entries and engine fields

`ProcessorSpec::entry(modality)` is the support check. It returns an entry
only when the crate runs the whole pipeline for that modality: decode,
resize, patch, the token count and the named fields below. On
`Err(Unsupported)`, the host uses its own path. The entry holds the facts that
a host reads at load (`marker`, `reads_alpha`, `flattens_alpha`, `sample_rate`, `around`), in place of a
match on the family. `MmFamilyProcessor::engine_fields(item)` names the inputs
of one processed item as the model reads them, each with a layout (`Batched`,
`Flat` or `List`) and a placement. They depend on that item alone, so a host
can bind and cache each item apart. The names and layouts follow vLLM's model
inputs. An engine that reads a name differently maps it; for example,
SGLang's Gemma 4 reads `image_position_ids`. So one host function serves every
family that has an entry:

```rust
let spec = spec_from_model_dir(dir)?;
let Ok(entry) = spec.entry(Modality::Image) else {
    return host_path(); // the crate does not serve it
};
let processor = build_processor(spec)?;
// per request
let items = processor.process_items(&input_ids, &media)?;
for item in items {
    lower(processor.engine_fields(item)?); // name, tensor, layout, keep_on_cpu
}
```

The rustdoc of `ModalityEntry`, `EngineField` and `ProcessorSpec::entry` gives
each field and the specs without an entry. A video entry covers the decoded
frames: a host picks them with `frame_rule()` and `plan_frames` (§2.4), and
when `frame_rule()` gives `Ok(None)`, a host without a rule of its own does
not serve that video through the crate.

### 2.7 A frontend that decodes for its workers: the image that Pillow loads

| when | call | data |
| --- | --- | --- |
| per image | `image::decode::decode_channels` | bytes + `DecodeOptions` → `DecodedImage`: what Pillow's `Image.open` holds after it loads the file, as HWC `u8` pixels in one of four formats (`PixelFormat`: `L8`, `La8`, `Rgb8` or `Rgba8`), and the container (`SourceFormat`) |
| per image part, routing | `image::decode::dimensions_exif_transposed_with` | bytes or a prefix of them + `ExifOptions` → `OrientedDimensions`: the size after the EXIF orientation, and `exif_cut_off` when the prefix ends inside the EXIF block |

`decode_channels` is for a host that sends decoded pixels to a worker whose
engine would otherwise load the file itself. Its reference is the first step
of that loader: `Image.open(f)` and `load()` of Pillow (vLLM 0.35.0,
`ImageMediaIO.load_bytes` in `vllm/multimodal/media/image.py`). The worker
applies the rest of its loader to the pixels: the conversion to RGB and the
paste of alpha on a background color. `decode_channels` composites no alpha,
and does an EXIF transpose only when `DecodeOptions::exif` is set.

The pixel format follows the mode of the loaded image `im`:

| mode of `im` | `PixelFormat` | pixels |
| --- | --- | --- |
| `L`, `LA`, `RGB`, `RGBA` | `L8`, `La8`, `Rgb8`, `Rgba8` | `im.tobytes()` |
| `P` (a palette: PNG, GIF, BMP) | `Rgb8` | `im.convert("RGB").tobytes()` |
| `1`, `I;16`, `I` (1-bit and 16-bit gray) | `L8` | `im.convert("L").tobytes()`: 0 or 255, and 16-bit gray clips at 255 |
| `CMYK` (JPEG) | `Rgb8` | `im.convert("RGB").tobytes()` |
| `L`, `1` or `I;16` with a `transparency` entry | `La8` | `im.convert("LA").tobytes()` |
| `RGB` or `P` with a `transparency` entry | `Rgba8` | `im.convert("RGBA").tobytes()` |

A `transparency` entry is the key of a PNG `tRNS` chunk or the transparent
index of a GIF. The four formats have no place for it but the alpha channel,
so it becomes alpha as Pillow's conversion makes it. A loader that converts
to RGB, or that pastes on a background color as vLLM's `convert_image_mode`
does, then gets from the pixels what it gets from the file;
`decode_channels.py` checks this for each file of the table. The mode, and
whether alpha was a key, are not carried: a loader that treats a keyed RGB
file otherwise than an RGBA file cannot tell them apart.

So a GIF is `Rgb8`, `Rgba8` with a transparent index, and `L8` or `La8` when
its color table is the gray ramp; a 16-bit gray and alpha PNG is `Rgba8`,
because Pillow has no 16-bit mode for it; and a BMP whose palette is black
and white or the gray ramp is `L8`. The rustdoc of `decode_channels` has the
mode that each source opens in.

One GIF form has another mode than Pillow reports: a frame whose own color
table is the gray ramp, in a file with a global table of colors. Pillow
reports mode `L` and paints the frame with the global table as it loads the
pixels, so its loaders get those colors. `decode_channels` gives them:
`Rgb8`, or `Rgba8` with a transparent index.

The gate is `tests/fixtures/mm_parity/decode_channels.json`, which
`decode_channels.py` records from Pillow 12.3.0 and
`src/image/decode_channels_table.rs` replays, without and with
`ExifOptions::default()`. Its rows are the parity corpus, the image files of
`tests/fixtures/decode`, and one file per form that these lack. The forms
where the crate gives something else have a row and a reason
(`tests/fixtures/mm_parity/README.md`, "The decode_channels table"):

- BMP: 16-bit fields, which the `image` crate rounds where Pillow truncates,
  and whose alpha mask Pillow ignores; gaps in RLE data; an 8-bit file with a
  black and white palette, which Pillow reads one bit per pixel.
- TIFF: a file with no Orientation tag whose XMP tag names an orientation,
  which Pillow turns by.
- Refused: a 4-bit BMP whose palette is the gray ramp. Pillow opens it in
  mode `L` with a decoder that takes a byte per pixel, so its `load()` fails,
  or, for a file up to four pixels wide, gives other pixels.
- Refused where Pillow decodes: a GIF frame with no color table; a PNG with
  a text chunk named `interlace` before IDAT; TIFF with float gray, gray and
  alpha, or a palette; DDS, AVIF and TGA.

A palette PNG goes through the table of 256 entries that Pillow builds: the
colors of `PLTE`, black past its end, and the alpha of the last `tRNS` chunk
of the file, before or after IDAT, before or after `PLTE`. A file with such
a chunk is `Rgba8`, also when the chunk is empty. In an animated PNG, Pillow
reads the chunks up to the second frame, so a `tRNS`, `eXIf` or XMP chunk
after the frames does not count.

Two PNG forms that Pillow reads otherwise than the file says:

- Palette alpha of the bytes `FF* 00 FF* 0A`. Pillow reads one transparent
  entry and takes the last entry, whose alpha is 10, as opaque: its pattern
  for a single transparent entry also matches before a final newline byte.
  `decode_channels` gives what Pillow gives. The misreading is one alpha
  value, the image is whole, and both Pillow 12.3.0 and 13.0.0 read it so. A
  refusal would turn away a valid file that the engine's loader accepts.
- A text chunk named `interlace` before IDAT. Pillow keeps a text chunk in
  `info` under its keyword and reads `interlace` back as its switch for
  interlaced rows. For a file whose rows are not interlaced it then fails
  (`load()` raises), or, where the row sizes happen to fit, gives the rows
  in another order. `decode_channels` refuses the file as `Unsupported`: it
  gives neither the rows of the file, which no loader on Pillow sees, nor a
  copy of the misreading, which is a broken image or an error.

`DecodeOptions` holds the caps. A file over a cap is `LimitExceeded`. The
size and byte caps are checked from the header, before any pixel is decoded:

| field | default | caps |
| --- | --- | --- |
| `limits` (`DecodeLimits`) | none | the width, the height and the pixel count of the returned image |
| `max_output_bytes` | 128 MiB | the returned buffer: `height * width * channels` bytes |
| `decode_budget` | 512 MiB | the pixel memory that the decode holds at one time: the `image::ImageReader` budget for PNG, BMP, TIFF, ICO and PNM (two bytes per sample for 16-bit samples); the index rows and the returned buffer for a palette PNG; three RGBA canvases for an animated WebP; four bytes per pixel for a gray GIF; else the returned buffer. A copy counts beside what it is made from: the returned buffer of 16-bit samples, of a CMYK JPEG (beside its four bytes per pixel), and of a quarter turn (twice the returned buffer) |
| `exif` (`ExifOptions`) | off | not a cap: turns the image by its EXIF orientation. The caps of `limits` apply to the turned image |
| `jpeg_scan_limit` | 500 | the scans of a JPEG, read while libjpeg-turbo decodes: a small progressive file with many scans costs one pass over the image per scan. 500 is the limit of libjpeg-turbo's `TJFLAG_LIMITSCANS`. The `decode_rgb*` functions set no limit |

These defaults are this crate's own. A host with one byte limit sets both
byte fields to it. `decode_budget` replaces the fixed 512 MiB that the
`decode_rgb*` functions keep for PNG, BMP and WebP.

A JPEG or WebP pixel buffer that the host cannot allocate gives the same
error in `decode_channels` as in the `decode_rgb*` functions: `LimitExceeded`
for the JPEG buffer and `Internal` for the WebP buffer. In `decode_channels`, the
buffers that the `image`, `png` and `gif` crates allocate for PNG, BMP and GIF
abort.

TIFF, ICO and PNM. `decode_channels` admits them as the `decode_rgb*`
functions do. An ICO gives the entry that Pillow opens (the largest, then the
one of the lowest color depth), and a PNG entry decodes by the PNG rules, but
for its `tRNS` and EXIF chunks: Pillow's ICO reader keeps neither, so a key
or palette alpha gives no alpha channel and the image is not turned. A 32-bit
bitmap entry has alpha in its pixels and in its 1-bit mask: Pillow takes the
pixels when the directory entry says 32 bits and the mask otherwise, and so
does `decode_channels`.
The forms that those functions refuse are `Unsupported` here too: a TIFF with
premultiplied alpha, a reversed fill order, planar layout, JPEG compression,
CMYK or 16-bit `WhiteIsZero`, a PAM, and a PNM whose maxval is not 255. The
pixels come from `image::ImageReader`, in the channel count of its decoder:
16-bit gray clips at 255, as Pillow's modes `I;16` and `I` do, and other
16-bit samples keep the high byte. A TIFF is turned by its Orientation tag
with or without `exif`, because Pillow's TIFF reader turns it as it loads it.

Every other format is `Unsupported`. Pillow opens a QOI, and the
`decode_rgb*` functions do not decode one. Pillow does not open Radiance HDR,
OpenEXR or farbfeld. The `image` crate reports DDS as a format that it does
not read (`ImageFormat::Dds.reading_enabled()`), and its decoder gives other
channels or colors than Pillow's.

`ExifOptions` says how an EXIF orientation is read, for `decode_channels`
and for `dimensions_exif_transposed_with`:

- `sources` names the EXIF data that counts. `ExifSources::Pillow`, the
  default, is what Pillow's `ImageOps.exif_transpose` reads, with the XMP
  packet from which Pillow takes an orientation when the EXIF data holds
  none: the table's `decode_channels_exif` column gates it. The
  `*_exif_transposed` functions read the same, but for XMP, for an `eXIf`
  chunk after the pixel data and for a JPEG whose first EXIF segment is
  empty.
  `ExifSources::VllmRs` is what vllm-rs reads, the Rust frontend that vLLM
  ships: at vLLM 0.35.0 it loads an image with llm-multimodal 1.16.0, which
  takes the orientation that the `image` crate's decoder reports
  (`encoded_image_size` and `decode_frame_bytes` in
  `crates/multimodal/src/media.rs` of smg-project/smg `f23bf087be27`). A unit
  test compares the set with the `image` crate's decoders; llm-multimodal
  itself was not run. The sets differ in six places:

  | | `Pillow` | `VllmRs` |
  | --- | --- | --- |
  | JPEG with several EXIF segments | all, joined: the first that holds data decides | the last that is not empty |
  | PNG `eXIf` chunk after the pixel data | read, and the last `eXIf` chunk wins | not read |
  | PNG legacy `Raw profile type exif` text | read, before or after the pixel data | not read |
  | PNG or WebP block that starts with `Exif\0\0` | read | no orientation |
  | XMP packet with `tiff:Orientation` | read, when the EXIF data holds no Orientation entry | not read |
  | the Orientation entry | the last one of the first directory; its first value, of any number type, when it is a whole number from 1 to 8 | the first one, when it holds one SHORT |

  Both turn a TIFF by its Orientation tag.

  The XMP rule is Pillow's (`Image.getexif` of Pillow 12.3.0, the same in
  13.0.0). The packet counts when the EXIF data is missing or empty, or is
  TIFF data whose first directory holds no Orientation entry. EXIF data
  with an entry decides alone, also when the entry is no valid orientation,
  and so does EXIF data that is not TIFF data, which Pillow fails to read.
  The orientation is the digit after the first `tiff:Orientation="` or
  `tiff:Orientation>` of the packet. The packet is:

  | | packet |
  | --- | --- |
  | JPEG | the last APP1 segment before the scan that starts with `http://ns.adobe.com/xap/1.0/\0` |
  | PNG | the last text chunk with the keyword `XML:com.adobe.xmp` (iTXt or tEXt), before or after the pixel data |
  | WebP | the first `XMP ` chunk of a file whose `VP8X` chunk flags XMP, as libwebp's demuxer gives it |

  A PNG whose packet is a compressed text chunk (zTXt, or iTXt with its
  compression flag) is `Unsupported` when the packet would decide, with or
  without `ignore_unreadable`: Pillow inflates it, and this crate does not.
- `ignore_unreadable` makes EXIF that cannot be read count as no
  orientation, as vLLM's loader and vllm-rs both take it. Without it, such
  EXIF is an error, as in the `*_exif_transposed` functions.

Both functions read a WebP `EXIF` chunk in place, so a chunk that declares
4 GiB costs no allocation. The `*_exif_transposed` functions read it through
image-webp, which allocates the declared size first.

`dimensions_exif_transposed_with` takes a prefix of an image, such as the
first 4 KiB of a ranged fetch. When the prefix ends inside a WebP `EXIF`
chunk, it returns the stored size with `exif_cut_off` set, so a router can
fetch more or settle for the stored size. `dimensions_exif_transposed`
returns an error there that looks like a broken file. A prefix that ends
before the `EXIF` or `XMP ` chunk that the header of a WebP flags is an error
from both, also with `ignore_unreadable`: the `image` crate gives no size for
it. A JPEG or a PNG that ends before its pixel data has no size, which is an
error from both.

## 3. Python-parity map

Each item reproduces a specific Python behavior, most of them **bit-exactly**:

| this crate | on-par Python API | parity |
| --- | --- | --- |
| `registry::spec_from_hf_configs` / `spec_from_model_dir` | `AutoProcessor.from_pretrained` (config parsing + processor selection) | selection semantics; unknown knobs → `Err`, never approximation. Both read the processor files in transformers v5's order (§2). For Qwen3-VL, Qwen3.5, `qwen4_exp` and `qwen4_moe` they also resolve the video processor config. A video config the crate cannot honor leaves `video` off (`capabilities()` reports no video) instead of failing the image spec |
| `registry::processor_from_spec` | building the processor from already-resolved kwargs | selection semantics |
| `MmFamilyProcessor::num_media_tokens` | `_get_num_multimodal_tokens(…)` | exact token counts from typed image/video/audio metadata, no pixel or feature-extraction work; for a family that sizes media by the whole request, the span of the item alone (§8) |
| `image::resize::resize_rgb(Pil(_))` | `PIL.Image.resize` (LANCZOS/BICUBIC, u8) | **bitwise** (PIL's i32 fixed-point kernels, and Pillow 12.3's pass order: images taller than 100× their width shrink vertically first) |
| `image::resize::resize_rgb(AtenU8)` | `torchvision resize(BICUBIC, antialias=True)` on uint8 | **bitwise** (ATen's per-axis i16 weight precision) |
| `image::resize::resize_rgb(AtenF32Bilinear)` | torchvision v1 `transforms.functional.resize(BILINEAR)` on a uint8 tensor (f32 antialias, then round); torchvision v2 runs it only under x86 DEFAULT dispatch, because v2 keeps uint8 on AVX2, AVX-512 and aarch64 | **bitwise** against torch's x86 DEFAULT CPU dispatch (`ATEN_CPU_CAPABILITY=default`, no FMA) for outputs at least 2 pixels wide and downscales below 1,000,000x; builds that fuse multiply-adds (x86 AVX2, and ARM even under DEFAULT) can differ by one; `AtenF32BilinearAvx2` mirrors x86 AVX2 and AVX-512 |
| `image::resize::resize_rgb(AtenF32BilinearAvx2)` | the same torchvision v1 `transforms.functional.resize(BILINEAR)` on a uint8 tensor, under torch's x86 AVX2 or AVX-512 CPU dispatch | **bitwise** against torch 2.14.1's AVX2 and AVX-512 CPU dispatch for outputs at least 2 pixels wide and downscales below 1,000,000x (a 43-size sweep of upscales and integer and non-integer downscales); torch's DEFAULT dispatch can differ by one |
| `QwenVlProcessor::process_item(Video)` | `Qwen3VLVideoProcessor` with `do_sample_frames=False` (resize, or none with `pre_resized` as `do_resize=False`, normalize, last frame repeated to a whole temporal patch, patchify) | **bitwise** (transformers 5.19.0 goldens in `tests/fixtures/qwen3_vl_video`; the Qwen3.5-0.8B, Qwen3.8-Flash-Next and Qwen4-35B-A3B cases take their spec from `spec_from_model_dir`) |
| `QwenVlProcessor::layout_with_text` / `positions_with_features` | `Qwen3VLProcessor.__call__` (`replace_video_token`, `_calculate_timestamps`), Qwen4-35B-A3B's remote `Qwen4VLProcessor` (the same rule on prompt ids), and `get_rope_index` of `Qwen3VLModel`, `Qwen3_5Model` and `Qwen4ExpModel` (one rule) | **bitwise** ids and positions when a special token precedes each video placeholder, as in Qwen's chat template (transformers 5.19.0 goldens with the model's tokenizer) |
| `video_decode::Video::decode_with(.., RgbConversion::Swscale)` | torchcodec 0.17.0 `VideoDecoder` on an x86-64 CPU (FFmpeg 6.1 swscale) | **bitwise** on the BT.601 and BT.709 VP9 fixtures (`swscale_conversion_matches_torchcodec`); frames of odd height are refused |
| `video_decode::VideoInfo::average_fps` | torchcodec's `metadata.average_fps` | WebM / Matroska from the packet scan; MP4 gives `fps` (the gaps are in its rustdoc) |
| normalize LUT (family-internal) | slow path `rescale→normalize` vs fast path `_fuse_mean_std_and_rescale_factor` | **bitwise** — the roundings differ on 128 of 256 u8 inputs; the spec selects which to mirror |
| `image::decode::decode_rgb` | `PIL.Image.open(...).convert("RGB")` | same accepted formats; a 16-bit PNG or TIFF gives Pillow's pixels (gray clips at 255, other color types keep the high byte), and other samples deeper than 8 bits are rejected |
| `image::decode::decode_channels` | `PIL.Image.open(...)` after `load()`, in its own mode: `im.tobytes()` for `L`, `LA`, `RGB` and `RGBA`, and a named conversion for the other modes (§2.7) | **bitwise** on the rows of `tests/fixtures/mm_parity/decode_channels.json` (Pillow 12.3.0) but those it marks `diverges`, `known_gap` or `accepted` |
| `image::decode::dimensions` | lazy `PIL.Image.open(...).size` | header-only probe |
| `image::decode::decode_rgb_exif_transposed` | `PIL.ImageOps.exif_transpose(Image.open(...)).convert("RGB")` | opt-in EXIF orientation; caps checked against transposed dimensions before pixel decoding |
| `image::decode::dimensions_exif_transposed` | EXIF-oriented `PIL.ImageOps.exif_transpose(Image.open(...)).size` | metadata-only oriented geometry for JPEG, PNG and WebP, without pixel decoding |
| `image::decode::dimensions_exif_transposed_with` | `PIL.ImageOps.exif_transpose(Image.open(...)).size` with `ExifOptions::default()`; with `ExifSources::VllmRs`, the orientation that vllm-rs (vLLM 0.35.0) takes from the `image` crate's decoders | header-only, on a prefix too: it reports an EXIF block that the prefix cuts off (§2.7) |
| `fetch::fetch_bytes` *(signatures only so far)* | `transformers.image_utils.load_image` (`requests` proxy + `NO_PROXY` semantics, source precedence) | optional trusted-source compatibility behavior, plus streaming byte caps; the protected untrusted-URL path is `fetch::MediaFetcher` |
| `content_hash_bytes` | SGLang Rust tokenizer fallback | BLAKE3 over encoded bytes |
| `content_hash_canonical_image` | Dynamo decoded-image identity | XXH3-64 over rank, dimensions, dtype, and contiguous RGB bytes |
| `token_layout::apply_layout` + `layout_by_placeholder` | HF `Qwen2VLProcessor`'s own `<|image_pad|>` expansion / SGLang `_expand_input_ids` + `get_mm_items_offset` | exact ids/offsets, plus full-coverage validation |
| `models::qwen_vl::QwenVlProcessor::process_item` | HF `Qwen2VLImageProcessor(Fast)` / `Qwen2VLImageProcessorPil` `__call__` → `pixel_values`, `image_grid_thw` | **bitwise** |
| `models::qwen_vl::smart_resize` | HF/SGLang `smart_resize` (incl. Python banker's rounding) | exact, including thin-image clamping |
| `models::glm5_next::plan_image_grid` | `Glm5NextImageProcessor` `smart_resize` + `_preprocess` grid (transformers v5.19.0) | exact canvas, patch grid, and merged token count from dimensions alone |
| `video::sample::plan_frames` with `QWEN3_VL_FRAMES` | HF `Qwen3VLVideoProcessor.sample_frames` at its class defaults | exact frame indices (transformers 528c2671 goldens in `tests/fixtures/video/qwen3_vl_frames.txt`) |
| `video::sample::plan_frames` with `FloorToFactor(2)` and `TruncF64Unique`, then `models::qwen_vl::VideoPreResize` | a pre-resize before `Qwen3VLVideoProcessor`: `smart_nframes`, `np.unique(np.linspace(..., dtype=np.int64))`, then `smart_resize` under the clip budget | exact kept frames and frame size (SGLang 1.0.0 `preprocess_video_sync` goldens in `tests/fixtures/video/even_frames_pre_resize.txt`) |
| `video::sample::plan_frames` with `FrameRule::GlmWalk` and `SparseClip::Walk`, `models::glm5_next::plan_video_grid`, `Glm5NextImageProcessor` video with `Glm5NextVideoSpec` `split` | SGLang's GLM processor (`glm_sample_frame_indices`, the canvas pre-resize, then `Glm5NextVideoProcessor` and `Glm5NextProcessor`) | **bitwise** sampled frames, grids, `pixel_values_videos`, ids, feature spans and M-RoPE (SGLang 25c1c439 goldens in `tests/fixtures/glm5_next_video`, which also record where HF differs) |
| the same, with `Glm5NextVideoSpec` `keep_all`, `replace`, `pad`, `splice` and the default `per_video` | transformers 5.19.0 `Glm5NextProcessor` on the decoded frames | **bitwise** sampled frames, grids, `pixel_values_videos`, ids and feature spans on the same goldens, and `InvalidInput` where transformers keeps no frame; transformers computes no M-RoPE |
| `image::resize::resize_rgb(AtenF32Bicubic)` | torchvision v1 `transforms.functional.resize(BICUBIC, antialias=True)` on a uint8 tensor (f32, then clamp and round) | **bitwise** against torch 2.14.1's AVX2 and AVX-512 CPU dispatch for outputs at least 2 pixels wide (a 45-size sweep of upscales and integer and non-integer downscales); torch's DEFAULT dispatch can differ by one |
| `models::nemotron_vl::NemotronVlProcessor` with the SGLang profile (§8) | SGLang `NanoNemotronVLImageProcessor.process_mm_data_async` → `[1, 3, H, W]` bfloat16 features, expanded ids, item offsets (`feature_ranges`) | **bitwise** for a prompt given as token ids, including the request budget |
| `models::nemotron_vl::NemotronVlProcessor` with the HF profile (§8) | the checkpoint's `image_processing_nemotron_h_omni.py` `_preprocess` sizes and `num_tokens` | exact tile sizes and token counts; no pixel path |
| `models::nemotron_vl::NemotronVlProcessor` with the vLLM profile (§8) | vLLM 0.34.0 for Nemotron 3 Nano Omni with `mm_device_do_normalize = False`: `MediaConnector` decode, then `DynamicResolutionImageTiler` (`compute_params`, `_bicubic_resize_and_normalize`, `stack`) → `pixel_values_flat` `[(H/16)*(W/16), 768]` bfloat16, `imgs_sizes`, expanded ids | **bitwise** on every case of `nemotron-3-nano-omni.json` that both accept, including the request budget (vLLM on torch's AVX2 CPU dispatch); tile sizes and token counts also from sizes alone |
| `NemotronVlProcessor` video with the SGLang profile | SGLang `NanoNemotronVLImageProcessor.process_mm_data_async` with `video_data`, on the frames it sampled → `[frames, 3, H, W]` bfloat16, expanded ids, item offsets | **bitwise**, including the processor's EVS split of the `<image>` counts, which the engine changes after pruning (§8; SGLang goldens in `tests/fixtures/nemotron_vl_video`: d51c5aa9 with `target_num_patches` 1024, 25c1c439 with 0) |
| `NemotronVlProcessor` video with the HF profile | the checkpoint's `processing_nemotron_h_omni.py` with `videos=` and `video_metadata` | exact frame size, token counts and expanded ids; no pixel path |
| `NemotronVlProcessor` video with the vLLM profile | vLLM 0.35.0 `MultiModalProcessor.apply` for Nano Omni videos with `mm_device_do_normalize=False`, which vLLM's Rust frontend sets, and EVS at `--video-pruning-rate` → bfloat16 `pixel_values_flat_video`, the expanded ids, each placeholder's `is_embed`, and the item's kwargs | **bitwise**: the float32 antialias bicubic resize, the normalize to bfloat16, the frame size, token counts, expanded ids, embedding positions (the whole replacement with EVS) and engine fields (`tests/fixtures/nemotron_vl_video/vllm_nano_omni_video.json`). vLLM 0.34.0 goldens for chat prompts with the checkpoint's tokenizer (`vllm_nano_omni_prompts.json`), and the layouts of Dynamo's copy of the rule (`vllm_nano_omni.json`) |
| `models::qwen_vl::mrope_image_only` | `get_rope_index` (in transformers' Qwen model code; image-only branch, identical across Qwen generations) | exact, optional model-input preparation beyond strict `AutoProcessor` parity |
| `image::resize::resize_rgba` | `PIL.Image.resize` on an RGBA or LA image (BICUBIC, u8) | **bitwise** against Pillow 12.3 (Pillow resizes premultiplied `RGBa` and divides back with truncation) |
| `models::kimi_k3::KimiK3Processor::decode_image` | `PIL.Image.open(...)` and `load()`, then `convert("RGBA")` when the mode has alpha or a `transparency` entry and is not RGB, else `convert("RGB")` | no EXIF transpose unless the spec sets `exif_transpose`. JPEG and WebP: same pixels (libjpeg-turbo and libwebp on both sides). PNG, BMP, GIF: no known difference on the forms the gate accepts; the 6 forms known to differ are an error, and an unknown one would decode with other pixels (§7) |
| `models::kimi_k3::KimiK3Processor::process_item` | the Kimi-K3 checkpoint's `KimiK3VisionProcessor.preprocess` (SGLang's CPU path) → `pixel_values`, `grid_thws` | **bitwise** against Pillow 12.3 from the decoded pixels on (resize, composite, pad, normalize, patchify); the decode has the scope of the row above |
| `models::kimi_k25::KimiK25Processor::decode_image` | `PIL.Image.open(...).convert("RGB")` | the Kimi-K3 decode with its alpha dropped, so it has the scope of that row (§7.1) |
| `models::kimi_k25::KimiK25Processor::process_item` | the Kimi-K2.5 checkpoint's `KimiK25VisionProcessor.preprocess` → `pixel_values`, `grid_thws` | **bitwise** against Pillow 12.3 from the decoded pixels on (resize, pad, normalize, patchify) |
| `models::pixtral::PixtralProcessor::process_item` | HF `PixtralProcessor` with `PixtralImageProcessor` / `PixtralImageProcessorPil` (transformers v5.19.0), on the CPU → `pixel_values`, `image_sizes` | **bitwise**, one item per image at its own size |
| `models::pixtral::PixtralProcessor::grid` / `layout` | HF `get_resize_output_image_size` and `replace_image_token`; SGLang's one offset run per grid row | exact sizes, ids, and per-row feature ranges |
| `models::muse_spark::MuseSparkProcessor` | SGLang `MuseSpark1xOmniMultimodalProcessor.process_mm_data_async` on the CPU (`find_resize_target`, `_video_frames`, Pillow Lanczos, the normalize table) and `preprocess_audio` → `[3, H, W]` image, `[T, 3, H, W]` video and `[n]` audio f32 features, expanded ids, offsets | **bitwise** against Pillow 12.3, including CPython's tie order, and the video frame pick of PyTorch's AVX2 and AVX-512 CPU kernels (`tests/fixtures/muse_spark`) |
| `models::inkling::InklingProcessor::process_item` | SGLang `InklingImageProcessor` (PIL decode, PIL Lanczos rescale, numba patchify) and its default sglang-mm kernel → `vision_patches_bthwc` | **bitwise** bfloat16, one item per image (§11) |
| `models::inkling2::Inkling2Processor::decode_image` / `process_item` / `layout` | the image processor and prompt expansion of vLLM 0.35.0 (`vllm/models/inkling2/processing.py`), the engine that serves Inkling 2 → `vision_pixels`, `vision_grid_thw`, expanded ids. transformers v5.27.0 `Inkling2Processor` is a reference column only: it differs in the EXIF orientation, the alpha decode and a request's `size` | **bitwise** against vLLM in 74 of the 84 cases of the Inkling 2 parity table, one `[rows * cols, 40, 40, 3]` item of raw values per image; the crate refuses the other 10 (§11.1) |
| `models::llava::LlavaProcessor::process_item` / `layout` | HF `LlavaProcessor` with `CLIPImageProcessor` / `CLIPImageProcessorPil` (transformers v5.19.0), on the CPU → `pixel_values`, expanded ids | **bitwise**, one `[1, 3, H, W]` crop per image (§12) |
| `models::llama4::Llama4Processor::process_item` / `layout` | HF `Llama4Processor` with `Llama4ImageProcessor` (transformers v5.19.0, torch 2.14.1) → bfloat16 `pixel_values`, expanded ids | **bitwise**, one `[tiles, 3, 336, 336]` item per image (§12) |
| `models::phi3v::Phi3VProcessor::process_item` / `layout` | the remote-code `Phi3VProcessor` of Phi-3-Vision and Phi-3.5-Vision (transformers v5.19.0, torch 2.14.1) → `pixel_values`, `image_sizes`, expanded ids | **bitwise** against torch's AVX2 and AVX-512 CPU dispatch (§14) |
| `models::llava_next::LlavaNextProcessor::process_item` / `num_media_tokens` | HF `LlavaNextProcessor` with `LlavaNextImageProcessor` / `LlavaNextImageProcessorPil` (transformers v5.19.0), on the CPU → `pixel_values`, `image_sizes`, expanded ids; `_get_num_multimodal_tokens` | **bitwise**, one `[1 + tiles, 3, H, W]` stack per image; counts from width and height alone (§15) |
| `models::gemma4::Gemma4Processor::process_item` / `layout` | HF `Gemma4Processor` with `Gemma4ImageProcessor` / `Gemma4ImageProcessorPil`, and `Gemma4UnifiedProcessor` with `Gemma4UnifiedImageProcessor` (transformers v5.19.0, torch 2.14.1) → `pixel_values`, `image_position_ids`, expanded ids | **bitwise**, one `[1, rows, patch values]` item per image (§16) |
| `image::decode::decode_rgb_on_white` | vLLM 0.35.0 `convert_image_mode(ImageOps.exif_transpose(Image.open(...)), "RGB")`: Pillow's `convert("RGBA")`, then a paste over white | the pixels of `decode_rgb_exif_transposed` with alpha over white; where Pillow keeps another transparency entry than the image crate, the pixels of that entry are white. The forms known to differ from Pillow are `Unsupported` (§17) |
| `models::hy_v4_vl::HyV4VlProcessor::process_item` / `layout` / `positions` | the HY4-VL image processor, prompt expansion and M-RoPE positions of vLLM 0.35.0, the engine that serves Hy4 → `pixel_values`, `image_grid_thw`, expanded ids, M-RoPE. transformers v5.27.0 `HYV4VLProcessor` is a reference column only: it differs in the alpha decode, a request's `size` and the PIL backend | **bitwise** against vLLM in 63 of the 71 cases of the HY4 parity table, one `[patches, 768]` item per image; the other 8 are `Unsupported` (§17) |
| `video::sample::plan_frames` with `FrameRule::Midpoints`, then `models::hy_v4_vl::HyV4VlProcessor` video: `process_item` / `layout_with_text` / `positions_with_features` | vLLM 0.35.0: the `opencv` loader's `compute_frames_index_to_sample`, then `HYV4VLProcessor` (`sample_frames`, `adaptive_resize`, the labels of `get_replacement`) and `get_mrope_input_positions`, with Hy4's served bfloat16 → `pixel_values_videos`, `video_grid_thw`, `video_timestamps`, expanded ids, M-RoPE | **bitwise** sampled frames, grids, pixels, timestamps, ids, feature spans and M-RoPE in 22 of the 26 cases of `tests/fixtures/hy_v4_vl_video`, and `InvalidInput` in the 2 that vLLM refuses; the other 2 set a request key that the crate does not take (§17) |
| `models::step3_vl::Step3VlProcessor::process_item` / `layout` | `hf` sizing: the remote-code `Step3VLProcessor` of Step3-VL, Step3-VL-10B and Step-3.7-Flash (transformers v5.19.0, torch 2.14.1, Pillow 12.3.0); `vllm` sizing: vLLM 4e3463c87's port with Pillow 12.3.0, for Step-3.7-Flash, Step3-VL and Step-5 → `pixel_values`, `patch_pixel_values`, `num_patches`, `patch_newline_mask`, expanded ids | **bitwise** against torch's AVX2 CPU dispatch, one `[1, 3, 728, 728]` global view and its crops per image (§18) |
| `video::sample::plan_frames` with `FrameRule::Stride`, `models::gemma4::Gemma4Processor` video | HF `Gemma4Processor` with `Gemma4VideoProcessor` (transformers v5.19.0, torch 2.14.1) → `pixel_values_videos`, `video_position_ids`, expanded ids | **bitwise** sampled frames, `pixel_values_videos`, `video_position_ids`, ids and feature spans (goldens in `tests/fixtures/gemma4_video`) |
| the same, with `Gemma4VideoSpec` `linspace` and `image_processor` | vLLM 7d68d76fe0's default video loader and Gemma 4 processor, with `mm_device_do_normalize` off | **bitwise** on the same goldens, including a request `num_frames` or `fps` |
| `models::minimax_m3::MiniMaxM3Processor::decode_image` / `num_media_tokens` / `layout_from_metadata` | the remote-code `MiniMaxVLProcessor` of MiniMax-M3 (transformers v5.19.0) after `load_image`: the expanded image placeholders | exact token counts and offsets from the EXIF-oriented image size; no pixel path (§19) |

For workers that transpose EXIF, pair `dimensions_exif_transposed` for token
accounting with `decode_rgb_exif_transposed` for pixels. The specs of
Qwen-VL, DeepSeek-V4.1, Inkling, Kimi-K2.5, Kimi-K3, Muse Spark, Nemotron VL
and Pixtral have an `exif_transpose` field (default false). When it is true, the
family's `decode_image` applies the EXIF orientation first, as a loader that
transposes before the processor. `ProcessorSpec::exif_oriented` tells whether
a spec's decode applies the orientation, so a router can size an image by its
oriented size. Raw APIs remain
unchanged; forwarding and raw-content hashing still use the original bytes.
PNG EXIF includes `eXIf` chunks and legacy `Raw profile type exif` tEXt/zTXt
profiles, including trailing text metadata, with a 1 MiB profile-text cap.
The cap applies to both encodings; for plain tEXt it is stricter than Pillow.
Competing tEXt/zTXt profiles are rejected. XMP-only orientation is outside
these EXIF APIs; Pillow also supports that separate fallback, and
`ExifSources::Pillow` reads it (§2.7).


## 4. Testing

Three layers, all pinned to bitwise-equality:

1. **Crate-local unit tests** — smart_resize against Python-derived reference
   values (including rounding ties), patchify layout, normalize-LUT
   divergence, layout coverage validation, config-resolution gating, plus a
   thread-count guard proving the crate owns no threads while the pool is
   unarmed (the default).
2. **Crate-local golden replay** — this repo's CI has no Python/HF, so
   committed tables drive the §2.2 composition (`build_processor` →
   `decode_image` → `process_items` → `layout` → `apply_layout` → `positions`)
   and compare **every output field bitwise**: `tests/mm_parity.rs` replays
   one table per model from `tests/fixtures/mm_parity/`. For Qwen-VL, the
   table covers both resamplers, both smart_resize branches, multi-image, and
   a tall image that crosses Pillow's pass-order rule, and
   `tests/qwen_vl_golden.rs` checks the resampler stage on its own so a
   failure names the stage. `tests/fixtures/mm_parity/generate.py`
   regenerates each table: the checkpoint's own HF processor writes
   `expected`, SGLang, vLLM and llm-multimodal each get a cell against it,
   and the crate must equal the output of the column that the table's
   `target` key names. `tests/fixtures/mm_parity/PARITY.md` links one page per
   model, which explains each difference in one sentence. To
   add a family, follow the `Multimodal` section of the root `AGENTS.md`.
   The decode stage has its own table: `tests/fixtures/mm_parity/decode.json`
   gives Pillow's output for each image of the shared corpus
   (`tests/fixtures/mm_parity/images/`) through each decode entry point, and
   marks each form where the crate refuses or decodes other pixels. See
   `tests/fixtures/mm_parity/README.md`.
3. **Consumer parity (SGLang CI)** — per-step and end-to-end pytest suites
   compare the Rust path against the live HF/Python processors field-by-field
   with `.tobytes()` equality, plus a GPU e2e test and an MMMU accuracy gate
   (a systematic skew reads as fluent text; only the benchmark catches it
   end-to-end).

## 5. DSV4.1 image planning and preprocessing

`models::deepseek_v41::plan_image_grid(width, height, &spec)` returns resized
dimensions, ViT/LLM grids, and the full `llm_height * (llm_width + 1) + 2`
placeholder span, including row separators and boundary positions. Supply
the same resolved `DeepseekV41GeometrySpec` on the frontend and encoder.

The planner mirrors [pinned SGLang](https://github.com/sgl-project/sglang/blob/ffac53d779c08dcdab2d07e5e2a41dba83f0e65c/python/sglang/srt/multimodal/deepseek_v41_image_processing.py).
Invalid inputs/settings and unrepresentable `u32` output dimensions return
errors. `plan_image_grid` does not check the padded resize.
`DeepseekV41Processor::plan_image` and `num_media_tokens` also refuse an
image whose short side rounds to 0 in that resize, as the pixel path does.

The registry exposes DSV4.1 planning and preprocessing:
`ProcessorSpec::DeepseekV41` / `{"family": "deepseek_v41", ...}` accept
`image_token_id` and the geometry fields above. `spec_from_hf_configs` selects
this family for `deepseek_v4` and `deepseek_v41`; it accepts flat `vision_*`
fields or nested `vision_config` aliases (`patch_size`, `downsample_ratio`,
`min_pixels`, `max_image_tokens`, `max_wh_ratio`). Required geometry fields
and the image id must be present; there are no serving defaults. The
preprocessor config must be an object with no non-null processing overrides
(the inert `processor_class` field is allowed). Preserve the checkpoint's
original `model_type`: a config serialized as `deepseek_v3` is unsupported.

Use `num_media_tokens` and `layout_from_metadata`, then pass the counts and
layout to `token_layout::apply_layout` with the context limit.
See the compiled example on [`DeepseekV41Processor`](src/models/deepseek_v41.rs).


Every expanded position uses the same vocabulary `image_token_id`, including
boundaries and row separators. The model supplies embeddings for the entire
span, so `feature_ranges` includes those positions too.
`DeepseekV41ImagePlan::token_types()` separately iterates the pinned processor's
START/IMAGE/ROW_SEPARATOR/END types (0/1/2/3); these are not vocabulary ids.
Adjacent images retain distinct item offsets even when their repeated ids
form one contiguous run. Consumers must pass those offsets to workers rather
than rediscovering items by scanning token ids.

`process_item` follows the pinned source's `patchify_image`: bfloat16 patches
`[n_vit_h * n_vit_w, 3, patch, patch]`, with `n_vit_h` and `n_vit_w` as scalar
i64 aux tensors (SGLang's model kwargs). `tests/fixtures/mm_parity/deepseek-v4.1-flash.json`
gates it bit for bit against the checkpoint's own `inference/image_processor.py`.

Regenerate/check the Python-derived fixtures with:

```sh
python3 multimodal/tests/fixtures/deepseek_v41/generate.py
python3 multimodal/tests/fixtures/deepseek_v41/generate.py --check
```

The stdlib-only generator executes the pinned source's pure geometry
functions. Fixture settings are mathematical test inputs, not model defaults.

## 6. GLM-5.3-Flash and GLM-5.4 images and video


`Glm5NextImageProcessor` adds the full image pipeline on top of the shared
planner. Select `ProcessorSpec::Glm5NextImage`, or pass a `glm5_next` JSON
spec with `image_mean`, `image_std`, and `resample` (`aten_u8` or `pil`) in
addition to the planning fields below. Supplying pixel fields requires both
normalization arrays; an incomplete pixel spec is an error.
PIL preprocessing requires `patch_expand_factor = 1`; other values return
`Unsupported` because the pinned HF PIL processor ignores this knob during
resize and would disagree with the shared metadata planner.

Call `family.decode_image(bytes, &limits)` before `family.process_item`.
The default trait method preserves Qwen's plain RGB conversion. GLM uses
`image::decode::decode_rgb_smart`: EXIF transpose followed by alpha compositing
onto an edge-contrasting background, matching SGLang's `smart_to_rgb` for PNG,
WebP, GIF, and alpha-bitmask BMP. GLM then resizes the content without
unnecessary upscaling, zero-pads to the planned canvas, normalizes and
patchifies, expands placeholders, and emits M-RoPE positions.
A 16-bit PNG decodes as Pillow converts it. Other samples deeper than 8 bits
remain unsupported.

The metadata-only `Glm5NextSpec` API and `spec_from_hf_configs` keep their
planning contract. Python-free consumers can combine that planning spec
with explicitly resolved normalization and resampling in `Glm5NextImageSpec`.

The `mm_parity` test replays the 26 Python CPU cases captured in
[SGLang PR #46563](https://github.com/sgl-project/sglang/pull/46563), including
both resamplers, multiple images, token overrides, EXIF, and alpha formats.
See `tests/fixtures/mm_parity/README.md` for provenance and regeneration.


`models::glm5_next::plan_image_grid(width, height, &spec)` returns the padded
canvas, the `patch_size` grid (`image_grid_thw = [1, grid_h, grid_w]`), and the
merged token count `grid_h * grid_w / merge_size²`, which is how many
`<|image|>` copies the HF processor writes into the prompt. The canvas comes
from the model's own `smart_resize`: bounds are vision-token counts
(`min_image_tokens` / `max_image_tokens`), converted at
`temporal_patch_size * factor²` pixels per token with
`factor = patch_size * merge_size * patch_expand_factor`; sides align up,
small images upscale to the minimum, and oversize images are cut by the
processor's binary search over the content height. vLLM, SGLang, and
TensorRT-LLM all take `image_grid_thw` from that HF image processor, so
routers and workers share one geometry contract.

The pixel-free planner mirrors the pinned
[transformers v5.19.0 source](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/glm5_next/image_processing_glm5_next.py)
(unchanged since v5.16.1). Python's `int / int` divisions are reproduced with
integer arithmetic, which is exact while the numerator stays below 2⁵³;
larger products return `LimitExceeded` rather than risk a one-patch drift.

The registry exposes **metadata-only** planning: `ProcessorSpec::Glm5Next` /
`{"family": "glm5_next", ...}` take `image_token_id`, the optional
`video_token_id`, `image_start_token_id` and `image_end_token_id`, and the six
geometry knobs above; there are no serving
defaults. `spec_from_hf_configs` selects this family for `glm5_next` and
`glm_loop` (GLM-5.4, which ships the same processor files) and accepts either
the flat image-processor object or the nested
`processor_config.json` (`image_processor` / `video_processor` /
`processor_class`). Knobs that only shape pixel values are ignored; `do_resize`
must stay on, crop/pad must stay off, unknown knobs are refused, and processor
`patch_size` / `merge_size` / `temporal_patch_size` must agree with
`vision_config`, whose `in_channels` must be 3. A `configuration_files` list
that names a versioned config is refused, and so is a processor class other than
`Glm5NextProcessor` that `AutoProcessor` selects. `config.json` gives the class
of an image or video block that names none, as in transformers, and another
family's class is refused there too. Transformers has no default class for
`glm_loop`, so its files must name each class; `spec_from_model_dir` checks the
processor class. A `video_processor` block that the pipeline can honor fills
`Glm5NextSpec.video`; any other block leaves it `None` and never fails the
resolve.

Transformers also takes processor settings from `tokenizer_config.json`, and
tokenizes the whole prompt after it expands a video. `spec_from_model_dir` thus
reads the tokenizer files. It refuses a `tokenizer_config.json` that changes how
an image is resized or normalized, names another `image_token`, or sets
`split_special_tokens`. It also refuses one that loads another tokenizer than
`tokenizer.json`: a list of `fast_tokenizer_files`, a remote `AutoTokenizer`, or
another tokenizer class with an `added_tokens_decoder`, an `added_tokens.json`,
or `added_tokens` that are not in the order of their ids. The rule for image
settings also applies to a `special_tokens_map.json`, which transformers merges
into a `tokenizer_config.json` that has no `added_tokens_decoder`.

The resolver leaves `Glm5NextSpec.video` `None` for a setting that can change
the expanded prompt: another tokenizer class, a `tokenizer.json` that is not
byte for byte the one that both checkpoints ship, a special token that they do
not name, a `special_tokens_map.json` or `added_tokens.json`, or a
`tokenizer_config.json` setting that it does not know. The processor takes the
ids of `<|image|>` and `<|video|>` from the tokenizer, which ignores the `id` of
an added token: a vocabulary entry keeps its id, and each other token takes the
next free id. The resolver computes the same ids. It refuses another
`image_token_id` in `config.json`. For another `video_token_id`,
`image_start_token_id` or `image_end_token_id`, it leaves the video `None` and
still takes images. It cannot check a `tokenizer.json` that the directory lacks.
The other loaders do not see these files, so their caller must check them.

An engine that takes the expanded ids from the host sets `prompt` to `splice` in
the `video` object of its `MediaSettings` spec patch. `tokenizer.json` can then
hold other tokens, and `tokenizer_config.json` can name them. The resolver still
leaves the video `None` for an added token that joins a video token to other
text, such as ` seconds<|end_of_video|> next`, because the layout encodes a
video apart from the prompt. It also does so for the other settings, because
transformers can sample other frames for them, for example for `fps`.

`registry::glm5_next_pixel_spec(config_json, processor_config_json)` gives the
pixel spec (`Glm5NextImageSpec`, images and video) from the same files, for
`ProcessorSpec::Glm5NextImage`. It is stricter than the planner: `image_mean`
and `image_std` are required, `do_rescale` (1/255), `do_normalize` and
`do_convert_rgb` must stay on with bicubic `resample`, and a
`video_processor` block it cannot honor (another processor type, a nonzero
`max_duration`, an unknown knob) is an `Err`.

The chat template renders each image as
`<|begin_of_image|><|image|><|end_of_image|>`; `layout_from_metadata` expands
only `<|image|>` (`layout_by_placeholder`), so the delimiters stay text and
`feature_ranges` covers exactly the repeated image ids. The metadata-only
planner does not lay out video: a video's tokens include its timestamp text,
so video metadata is `Unsupported` and a prompt containing the declared
`video_token_id` is refused. `process_item` and processed-item `layout` also
return `Unsupported`.

**Video.** `Glm5NextImageProcessor` takes video when `Glm5NextSpec.video` holds
the `video_processor` knobs (`fps`, `max_frames`, the six geometry knobs with
a budget for the whole clip, `image_mean`, `image_std`) and the
`<|begin_of_image|>` / `<|end_of_image|>` ids. The video path follows these
rules. The `Glm5NextVideoSpec` fields `fit`, `budget` and `prompt`, and the frame
rule's `SparseClip` and `RequestFps` that the host picks, select the variants:

- `video::sample::plan_frames(&rule, total_frames, fps, duration)`, with the
  `FrameRule::GlmWalk` that `ProcessorSpec::frame_rule` gives, picks the
  source frames to decode: one per `1 / (spec.fps * step_divisor)` seconds
  of source time, refilled by `np.linspace`, deduplicated, and the last
  repeated to an even count. The rule has transformers' values: `step_divisor`
  1 and `SparseClip::KeepAll` for a clip with fewer frames than the count.
  SGLang walks the clip (`SparseClip::Walk`) when its merged `max_frames` is
  not null. It merges the video processor's value, which the class sets to
  2048 for both models, then the deployment's `--mm-process-config`, then
  the request. It runs this rule only when the merged value is null. So a host
  that does the same for GLM-5.3-Flash or GLM-5.4 sets `sparse_clip` to
  `SparseClip::Walk`, unless the deployment sets `max_frames` to null and the
  request sets none. SGLang limits a
  request `fps` as `RequestFps::AtMost` does. SGLang takes `total_frames`
  and `fps` from torchcodec and computes the duration as `total_frames / fps`,
  so with this crate's decoder pass `VideoInfo::frame_count`,
  `VideoInfo::average_fps` (not `VideoInfo::fps`) and their quotient, and
  give `DecodedMedia::Video` the same `fps`. A `None` duration takes
  `round((total_frames - 1) / fps) + 1` seconds, as the walk does when the
  metadata has none.
- `plan_video_grid` gives one canvas for all frames from `smart_resize` with
  the frame count. With `fit = stretch`, each frame is stretched to it with
  torchvision v1's float bicubic (`Resample::AtenF32Bicubic`); with `pad`, it
  keeps its aspect, is never upscaled above the token minimum, is resized with
  torchvision's uint8 bicubic and is zero-padded right and bottom. `pad_float`
  is `pad` with the bicubic of `stretch`, and `glm_loop` resolves to it. A host
  whose engine pads GLM-5.3-Flash frames in this way sets it for `glm5_next`
  too. The frames are normalized and patchified two per temporal
  group into `pixel_values_videos` and `video_grid_thw`. With `stretch` or
  `pad_float`, it refuses a
  clip when HF's video processor, run on the resized frames, plans a different
  canvas from them.
  With `budget = per_video`, the default and the checkpoint processor's rule,
  each video gets the whole `max_image_tokens`, so `process_item` takes a
  video alone. With `split`, SGLang's rule, `process_items` gives each of a
  request's videos `max_image_tokens / count`, and `process_item` refuses a
  video, because its size depends on the request. A cache of processed video
  items under `split` must therefore key on that count too.
  The per-request `max_tokens_per_frame` and `max_image_tokens` are not
  inputs here: the spec values apply, so a host refuses a request that sets
  them. transformers ignores a request `max_frames`, so a host that
  follows it passes none.
- `layout_with_text` replaces `<|video|>` with, per group,
  `<|begin_of_image|>`, `<|image|>` × `grid_h * grid_w / merge²`,
  `<|end_of_image|>` and the host-encoded `"{t:.1f} seconds"`, where `t` is
  the time of the group's first frame. Video frames take the image token.
  The host encodes the text of all groups in one call, between
  `<|begin_of_video|>` and `<|end_of_video|>` and with one `<|image|>` per group.
  The layout is `Unsupported` when the delimiters do not get the ids beside
  `<|video|>` in the prompt, or a group does not start with the spec's three
  image token ids.
  With `prompt = retokenize`, the default, the engine decodes the request's ids
  and tokenizes the expanded text. The layout thus decodes and encodes the prompt
  with the host's `TextEncoder`, and is `Unsupported` when the ids change or the
  host cannot decode. This does not replace the check of `tokenizer.json` in
  `spec_from_model_dir`: the worker's version of `tokenizers` can decode an added
  token to other text than the host's. With `prompt = splice`, the engine takes
  the expanded ids from the host, so the layout decodes nothing.
- `positions_with_features` gives `get_rope_index_glm4v`'s positions. GLM-5.4
  reads them. GLM-5.3-Flash's `config.json` has no `mrope_section`, so that model
  reads 1-D positions for images and video alike.

`tests/glm5_next_video_golden.rs` gates both: `split` and the default fit
under `SparseClip::Walk` on SGLang, and `pad` and the default budget under the
checkpoint's rule on HF's `Glm5NextProcessor`. HF keeps no frame of a clip
shorter than `1 / spec.fps` seconds, so the plan is empty and processing
refuses the clip. Regenerate the fixtures with
`tests/fixtures/glm5_next_video/generate.py <checkpoint dir>`.

Regenerate/check the Python-derived fixtures with:

```sh
python3 multimodal/tests/fixtures/glm5_next/generate.py
python3 multimodal/tests/fixtures/glm5_next/generate.py --check
python3 multimodal/tests/fixtures/glm5_next/generate.py --verify-hf  # needs transformers + torch
```

The stdlib-only generator executes the pinned source's pure `smart_resize`
and repeats the geometry lines of `resize` / `_preprocess`; `--verify-hf`
cross-checks the planned grid against the installed HF processor's
`image_grid_thw`. Fixture settings beyond the first group are mathematical
test inputs, not model defaults.

## 7. Kimi-K3 images

`KimiK3Processor` (`ProcessorSpec::KimiK3`, `{"family": "kimi_k3", ...}`) is
the image pipeline of Kimi-K3 and Kimi-K3.1. It mirrors the checkpoint's own
processor (`kimi_k3_vision_processing.py`, `media_utils.py` of
`moonshotai/Kimi-K3@f831ab66` and `moonshotai/Kimi-K3.1-Pro@d9e99b07`) on
Pillow 12.3, which SGLang runs on its CPU path. From the decoded pixels on,
the output is bit-exact. The decode is bit-exact for JPEG and WebP, and has no
known difference for PNG, BMP and GIF on the forms it accepts; see "What
each claim rests on" below. Pillow before 12.2 gives other pixels for an
image taller than 100 times its width. `spec_from_hf_configs` selects the
family for `model_type` `kimi_k3` and `kimi_k31`, from the shipped
`preprocessor_config.json` or from the files that `save_pretrained` writes
(checked on transformers 5.19.0).

Call `family.decode_image(bytes, &limits)` before `family.process_item`: it
keeps alpha (`DecodedMedia::ImageRgba`), applies no EXIF transpose unless the
spec sets `exif_transpose`, and holds
the input checks below. The output is `[grid_h * grid_w, 3, 14, 14]` patches
with `image_grid_thw`; positions are 1-D.

The expansion prints the source size as text:
`<|media_begin|>image {W}x{H}<|media_content|>`, the pad run, `<|media_end|>`.
The crate has no tokenizer, so `layout_with_text` and
`layout_from_metadata_with_text` encode each whole header and the end marker
with the host's `TextEncoder`. A token of the tokenizer can span the parts of
a header, so the crate never builds a header from its parts. Without the
encoder, pixels and `KimiK3Processor::plan` work, and `layout`,
`layout_from_metadata` and `num_media_tokens` return `Unsupported`.

Three counts for one image (300x200: 96, 88, 88):

- All parts of `layout_from_metadata_with_text`: the whole expansion, header
  and end token included.
- Its `Feature` parts: the pad run, which takes the embeddings. Pass these
  counts to `apply_layout`. With decoded pixels this is
  `ProcessedItem::feature_token_count`.
- `feature_ranges`: the position of the pad run, which SGLang calls the item
  offset. `offsets` also cover the header and the end token.

These return an error, never an approximation:

- Spec: a non-null `fixed_output_tokens`, a `transparent_bg_fill_stage` that
  is absent or not `after_resize`, a background pattern other than
  `chessboard`, a chessboard field left to the checkpoint's default. From the
  HF files the error is `Unsupported`.
- Input, `Unsupported` from the decode gate. The gate reads the format and a
  few header fields. It refuses a palette, 1-bit, L with tRNS, 16-bit gray or
  CMYK source, or a GIF, that needs a resize (Pillow resizes these in the
  native mode), and any format other than JPEG, PNG, GIF, WebP and BMP. It
  also refuses the 6 forms whose decode is known to differ from Pillow:
  1. a BMP that is not uncompressed 24-bit or 32-bit, or has a pixel offset
     of 0;
  2. tRNS on 2-bit or 4-bit grayscale, and a 1-bit tRNS sample above 1;
  3. a palette PNG whose tRNS bytes are `FF* 00 FF* 0A` (Pillow reads them as
     one transparent entry);
  4. a PNG with a text chunk named `interlace` before IDAT (Pillow reads the
     keyword back as its deinterlace switch);
  5. a GIF whose first frame has a gray-ramp local color table beside a global
     table that is not a gray ramp (Pillow paints with the global table);
  6. a GIF with more than one Graphic Control Extension before its first
     image (Pillow keeps a transparent index that a later extension clears).
- Input, `InvalidInput` from a decoder. Every other file goes to the crate's
  shared decoders, which refuse what they cannot read: an OS/2 v2 BMP, a
  32-bit BITFIELDS BMP with all-zero masks, a lossless grayscale JPEG, a JPEG
  that makes libjpeg warn, and a WebP whose VP8X flags announce an EXIF or XMP
  chunk that it lacks. Pillow decodes each of these. One libjpeg warning
  keeps the decode, as in Pillow: stray bytes between the pixel data and the
  end marker of a JPEG. The list is `JPEG_WARNINGS_KEPT` in
  `src/image/decode.rs`.
- Size: `LimitExceeded` for a WebP whose decode needs more than 512 MiB, such
  as an animated canvas over 44.7 M pixels (Pillow decodes up to 179 M).
  More than 2^53 patch cells, where f64 no longer plans exactly, and a
  feature buffer that does not fit `usize`.

What each claim rests on:

- After the decode: the resize, composite, pad, normalize, patchify and
  layout are bit-exact against the checkpoint's processor. The fixtures pin
  this.
- JPEG and WebP decode: bit-exact. The crate and Pillow both decode JPEG
  with libjpeg-turbo, and WebP with libwebp 1.6.0: frame 1 as libwebp's
  demuxer cuts it out, as Pillow's `WebPAnimDecoder` does.
- PNG, BMP and GIF decode: no known difference on the forms the gate
  accepts. The crate decodes these with Rust crates (`png`, `image`,
  `gif`) that are second implementations of the libraries Pillow uses.
  The gate refuses each of the 6 forms known to differ, and a
  fixture pins each refusal. Review sweeps, which are not in this repo,
  found no other: 2,050 generated files in the last round, and 194 + 2,461
  generated files and 3,137 files from a development host before it. A form
  that is not known would decode with other pixels and no error.
- In each difference found so far, the decoded size was right. So the grid,
  the token counts and the prompt span were right, and only pixel values
  differed.

Not covered: a file that breaks its format's rules, or that carries a field
an encoder should not write. It can decode with other pixels than Pillow's
and no error. Known forms: a PNG whose tRNS chunk is after IDAT,
before PLTE, longer than PLTE, repeated, or has a non-zero high byte. The
other direction is open too: the crate decodes some files that Pillow or
the checkpoint rejects, such as a 32-bit BMP with masks outside Pillow's
list or a PNG text chunk with the keyword `transparency`. The reference
gives no pixels for them.

SGLang's GPU path, the default for Kimi-K3 on a CUDA host, is a different
implementation (float bicubic, straight alpha, a one-step f32 normalize) and
is not mirrored here.

`tests/mm_parity.rs` replays `tests/fixtures/mm_parity/kimi-k3.json`, whose
expected values equal the checkpoint's own processor on every case. The decode
forms at the shipped limits are rows of `decode.json`. The `kimi_k3_golden` test checks what the table cannot
hold: the prompt expansion from sizes alone, two drawn images (7300x64 and
9000x4000) at the checkpoint's limits, the configs of both checkpoints, and
a size sweep of the plan and the prompt span. `kimi_k3/generate.py` runs the
table's cases and the two drawn images again on Kimi-K3.1-Pro and stops
unless each value is the same. Regenerate or check with:

```sh
CUDA_VISIBLE_DEVICES="" python multimodal/tests/fixtures/mm_parity/generate.py \
    --family kimi_k3 [--check] --model-dir <moonshotai/Kimi-K3 dir> \
    --vllm-python <python> --llm-mm-harness <binary>
CUDA_VISIBLE_DEVICES="" python multimodal/tests/fixtures/kimi_k3/generate.py \
    [--check] <moonshotai/Kimi-K3 dir> <moonshotai/Kimi-K3.1-Pro dir>
```

### 7.1 Kimi-K2.5 and K2.6

`KimiK25Processor` (`ProcessorSpec::KimiK25`, `{"family": "kimi_k25", ...}`)
is the image pipeline of Kimi-K2.5 and Kimi-K2.6, which ship byte-identical
processor files. It mirrors `kimi_k25_vision_processing.py` and
`media_utils.py` of `moonshotai/Kimi-K2.5@94b44e57` on Pillow 12.3.
`spec_from_hf_configs` selects it for `model_type` `kimi_k25`. It shares
the sizing, pad, normalize and patchify of Kimi-K3 (`models::moonvit`), with
three differences:

- The checkpoint converts to RGB before the resize, so there is no composite
  and every mode resizes in RGB. `decode_image` is the Kimi-K3 decode with
  its alpha dropped: it refuses the same 8 forms. Kimi-K3 also refuses a
  source that Pillow resizes in its native mode; K2.5 accepts it, because
  the checkpoint converts it to RGB first.
  Forms 4, 5 and 8 concern only alpha, which this checkpoint drops, so K2.5
  refuses some images that it could serve.
- The shipped `in_patch_limit` is 16384, not 65536.
- The chat template writes the markers around one `<|media_pad|>`, and the
  model repeats the pad, so the expansion is the pad run alone and needs no
  tokenizer. `num_media_tokens` is the pad count (300x200: 88).

`tests/mm_parity.rs` replays `tests/fixtures/mm_parity/kimi-k2.5.json`
(64 cases, target `hf`). Regenerate or check with:

```sh
CUDA_VISIBLE_DEVICES="" python multimodal/tests/fixtures/mm_parity/generate.py \
    --family kimi_k25 [--check] --model-dir <moonshotai/Kimi-K2.5 dir> --frameworks hf
```

## 8. Nemotron 3.5 Super VL and Nemotron 3 Nano Omni

`models::nemotron_vl` serves `model_type = "nemotron_h_omni"`
(NVIDIA-Nemotron-3.5-Super-VL-120B-A12B, BF16 and NVFP4), images and videos.
It also serves the images and videos of `model_type = "NemotronH_Nano_Omni_Reasoning_V3"`
(Nemotron-3-Nano-Omni-30B-A3B-Reasoning, BF16, FP8 and NVFP4) with the strict
request budget; "Nemotron 3 Nano Omni" below gives the details. Each image becomes
one dynamic-resolution tile. Its `<image>` placeholder expands to `<img>`,
one `<image>` per feature token, and `</img>`.

The spec selects each rule by a field: `tile_rule` sets the tile size and the
resize kernel, `request_budget` sets how the images of a request share the
context, and the video fields `pruned_tokens`, `missing_fps` and `prompt`
set the video rules. The rustdoc of each field type states its rule. The rules
give different tiles: a 1280x720 image gives 920 tokens with
`tile_rule = closest_patch` and 880 with `native_round`.
`NemotronVlProcessor::new` accepts only the profiles that a parity table
covers, and returns `Unsupported` for any other combination. A spec without
video needs only a covered `tile_rule` and `request_budget`. With
`pruning_rate` 0, `pruned_tokens` can take any value. A JSON spec
without the fields is the HF profile. A JSON spec with the key `sizing` is
`InvalidInput`.

| profile (parity reference) | `tile_rule` | `request_budget` | `pruned_tokens` | `missing_fps` | `prompt` | parity |
| --- | --- | --- | --- | --- | --- | --- |
| HF: `image_processing_nemotron_h_omni.py` in the checkpoint | `closest_patch` | `per_image` | any; `pruning_rate` must be 0 | `omit` | `split_spans` | exact tile sizes and token counts. `process_items` returns `Unsupported` |
| SGLang 25c1c439: `NanoNemotronVLImageProcessor` on a prompt of token ids | `native_round` | `text_aware` | `spread` | `zero` | `split_spans` | **bitwise**, full pixel path: the size math and request budget, PIL bicubic on u8, the per-channel normalize table, planar `[1, 3, H, W]` bfloat16 (`TensorData::Bf16`), 1-D positions |
| vLLM 0.34.0: `DynamicResolutionImageTiler` and video sizing, for Nemotron 3 Nano Omni; vLLM 0.35.0 for video pixels | `closest_patch` | `strict` | `first_group` | `refuse` | `inline_replacement` | **bitwise** image pixel path: alpha over white, torch's float32 antialiased bicubic, bfloat16, `[(H/16)*(W/16), 768]` patches. Exact video layouts for the whole request, from sizes alone. For videos, `process_items` gives vLLM's bfloat16 frames **bitwise** |

Three video rules come from the whole profile, not from one field. The HF
profile expands only the first video of a prompt and needs `pruning_rate` 0.
The vLLM profile refuses a video with `target_num_patches = 0`, which vLLM sizes
by the image tile. A new profile states its own video rules.

The strict budget shrinks the images of a request toward the context, which the
per-image budget does not do: for 3 x 1920x1080 at `max_model_len` 4096,
`strict` gives 1323 tokens each and `per_image` 2040.

`spec_from_model_dir` resolves the HF profile: `tile_rule = closest_patch`,
`request_budget = per_image`, and `max_model_len` from the image-processor
knobs. As transformers 5.19.0 does, it takes them from the `image_processor`
object of `processor_config.json` when that file has one, else from
`preprocessor_config.json`. It also reads `tokenizer.json`, because the
`<img>` and `</img>` ids are in no config file. `spec_from_hf_configs`
returns `Unsupported` for this model type. The host sets the fields of its
profile's row before `build_processor`, `max_model_len` to the context length
that it serves, and `video.pruning_rate` to the rate that it serves.
`spec_from_model_dir` gives `pruning_rate` 0, and SGLang reads
`video_pruning_rate` from `config.json`. For SGLang, the context length is
`--context-length`, or 8192 when the flag is not set (0 is refused). A host
can also read the geometry from `config.json`, so resolution refuses a
checkpoint where `config.json` disagrees with the knobs that HF loads.

The tile size depends on the whole request. With `request_budget = text_aware`,
the images share `max_model_len` minus the text tokens; each id that is not
`<image>` is a text token. The images shrink for at most 10 rounds, and the
last sizes serve. A tile can thus end below `min_num_patches`, and the prompt
can stay longer than the context. With `request_budget = per_image`, the patch
budget of each image depends on the number of images in the call. As a result:

- An engine calls `process_items(input_ids, media)` with the ids of the
  request. More items than placeholders is `InvalidInput`. With
  `request_budget = strict`, it sizes the items it gets, as vLLM does with the
  items that its processor cache lacks, and the layout refuses a placeholder
  count that differs from the item count. The other profiles need one item
  per placeholder (`InvalidInput`). `process_item` returns `Unsupported`:
  one image alone has no request to size it by.
- With videos, the host first calls `rewrite_prompt(input_ids, modalities,
  text)` and expands the ids it returns. The chat template writes
  `video_context_token` (`<video>`) as text, not as one token. The family
  replaces the first one per video with `<image>` and encodes the text
  between (`prompt = split_spans`). `text` must implement `decode`.
  With `prompt = inline_replacement`, `rewrite_prompt` returns `Unsupported`
  for a video, and the host calls `rewrite_prompt_with_media(input_ids, media, text)`
  with each item's metadata instead. It puts `VIDEO_SLOT_MARKER`,
  an id that no tokenizer gives, at each video, so a literal `<image>` in the
  text stays text. It first replaces the first run of the ids of `<video>` for
  each video. When the prompt holds fewer runs, it takes the text path. The
  tokenizer merges the newline after `<video>` into its last id, so the text
  path is the usual one. A video's replacement is built from ids: each frame
  label, such as `Frame 1 sampled at 0.00 seconds and frame 2 sampled at 0.03
  seconds: `, encoded alone, then `<img>`, the `<image>` run and `</img>`.
  On the text path, the decoded replacement goes into the prompt, and the
  prompt encodes whole, so it must hold each replacement's ids, in order. The
  crate decodes each replacement, encodes each span of text between the
  replacements on either side of it, and checks both ends. Its replacements
  hold one `<image>` for each frame group that keeps tokens. Parity reference:
  vLLM 0.34.0. So a request fails in both when a token crosses
  into, out of or inside a replacement, as in `Look <video>`, or when a decoded
  label encodes to other ids, as with a token added with `lstrip` and
  `single_word`. This assumes that no added token holds part of `<image>`, and
  that the text holds no copy of a replacement with its whole `<image>` run.
- A router calls `layout_from_metadata`, which is exact for the request. The
  `Feature` part of each segment holds the feature count of that item, and
  `apply_layout` takes those counts. `NemotronVlProcessor::plan_images` gives
  the same counts and the tile sizes, also with no pixel work.
- `num_media_tokens` is `Unsupported` with a shared request budget, because
  the request decides each image's span. With `request_budget = per_image` it
  is the feature tokens plus the two markers (922 for 1280x720).
- `apply_layout` returns `offsets` that span `<img>` to `</img>`. The item
  offsets of SGLang are the `<image>` run, which is `feature_ranges`.

Limits. Audio and the InternVL tile path (`min_num_patches = 0`)
are `Unsupported`, and `downsample_factor` must be 2. The SGLang profile
mirrors SGLang's processor for a prompt of token ids. That processor also takes the
prompt as text, which SGLang's Python chat serving sends for this model, and
it then counts the text tokens on the prompt with `<image>` removed. The two
counts can differ (31 ids and 30 text tokens for one two-image chat prompt),
and when the budget binds the tiles differ too: at `--context-length 2078`
with 2 x 1024x1024, ids give 961 tokens each and text gives 1024 each. With
`tile_rule = closest_patch`, an image too thin for a tile is `InvalidInput`: there the HF processor raises
`ZeroDivisionError` or asks torch for an empty resize. SGLang turns off
Pillow's decompression-bomb limit for this model. The crate applies the
`DecodeLimits` of the driver, but its PNG, WebP and BMP decoder refuses a
decoded buffer above 512 MiB (178,956,970 RGB pixels); JPEG has no such limit.
GIF has no allocation budget of its own: only the `DecodeLimits` of the driver
bound the canvas that a GIF header asks for.

Videos. `NemotronVlSpec.video` turns them on; `spec_from_model_dir` resolves
it from the HF processor files, plus `image_size` from `config.json`. It sets
`pruning_rate` to 0, because the HF processor writes every token. A video
knob that is malformed or out of range (groups of 1 frame), or a `vision_config.video_temporal_patch_size` that
is missing (SGLang then groups 1 frame) or differs from HF's, leaves `video`
unset; images still resolve. The host samples the frames (the
model card: 2 fps, up to 256 frames; SGLang: 2 fps, up to 128) and passes
their source indices and the source fps. For the SGLang profile, pass the fps
that SGLang reads, torchcodec's `average_fps`
(`video_decode::VideoInfo::average_fps`): a small difference can change
`int(1000 / fps)` and so every timestamp. In the prompt ids, a video's
placeholder is `<image>`, one id per video (`VIDEO_SLOT_MARKER` with
`prompt = inline_replacement`), in place of the template's
`<video>` text, for which the tokenizer has no token. A request holds images
or videos, not both. In the HF profile it holds at most one video, as the
HF processor expands only the first `<video>`. With
`prompt = inline_replacement`, the crate plans each video alone. On a cold cache,
vLLM 0.34.0 fails a request whose videos get different frame sizes, because it
concatenates their frames. vLLM 0.35.0 serves that request. With `tile_rule = native_round` and
`target_num_patches` above 0, the videos must resize to one frame size, because
SGLang puts the frames of a request in one tensor. Each group of `temporal_patch_size` frames expands to a
label such as `Frame 1 sampled at 0.00 seconds and frame 2 sampled at 0.63
seconds: `, then `<img>`, the `<image>` run and `</img>`; groups are joined
by a newline, and an odd last group has one frame. A timestamp is
`index * int(1000 / fps) / 1000`. With fps 0, `video.missing_fps` decides:
`omit` writes `Frame 1 and frame 2`, `zero` writes 0.00, and `refuse` returns
`InvalidInput`. The host's `TextEncoder` encodes each label with the
newline before it. The ids equal the references' when newlines surround the
placeholder, as the chat template writes them.

The two references differ for videos too:

| | SGLang d51c5aa9 | HF remote code |
| --- | --- | --- |
| frame size | the HF size, for the target and the aspect policy that SGLang resolves (below) | `video_target_num_patches` 1024 with the aspect ratio kept: 672x384 for 16:9 |
| `<image>` per group | 252 for 16:9, then EVS keeps `max(252, int(252 * groups * (1 - 0.7)))` in all, the remainder in the last group: 126 and 126 for 4 frames | 252 for 16:9, no pruning in the prompt |
| pixels | PIL bicubic, bfloat16, mirrored bitwise | torch antialias bicubic in float32, not mirrored |

For the SGLang profile, set `video.target_num_patches` and
`video.maintain_aspect_ratio` to the values that SGLang resolves. When
`video_target_num_patches` in `config.json`'s `vision_config` is above 0,
SGLang takes both from `vision_config`, where an absent
`video_maintain_aspect_ratio` is true. Otherwise it takes both from the image
processor that transformers loads, as `spec_from_model_dir` does: 1024 and true
for these checkpoints. Before d51c5aa9, set the target to 0, which gives one
square `image_size` (224) tile per frame. `process_items` returns
`[frames, 3, H, W]` bfloat16 per video, with `Geometry::FrameGroups`.
With EVS (`pruning_rate` above 0), the `<image>` count of each group is
SGLang's provisional split of the kept total, and the expanded ids equal
its processor's. Its engine then prunes the features and moves the
`<image>` runs between groups (`redistribute_pruned_frames_placeholders`).
For that step it needs the expanded ids and, for each video, the number of
groups and the frame height and width in feature tokens
(`H / patch_size / 2`, `W / patch_size / 2`). A video that keeps fewer tokens
than it has groups is `InvalidInput`, because SGLang fails to embed it.
`NemotronVlProcessor::video_layout` gives the same layout from the frame
size, indices and fps alone, for every profile, and `plan_video` gives the
frame size and the count of each group. `num_media_tokens` and
`layout_from_metadata` return `Unsupported` for a video, because its labels
need the tokenizer. With `tile_rule = closest_patch`, `process_items` stays
`Unsupported`, except under the vLLM profile (below).

`tests/nemotron_vl_video_golden.rs` replays
`tests/fixtures/nemotron_vl_video`, which `generate.py` there records from
SGLang's processor on the CPU and from the HF remote code, for noise clips
of 5 aspect ratios, an odd frame count, one frame, no fps, SGLang with
`video_target_num_patches` 1024, SGLang without EVS, and two videos in one
SGLang request (two frame sizes; with `video_target_num_patches` 1024, one
size, and two sizes that resize to one).

Nemotron 3 Nano Omni. `spec_from_model_dir` resolves
`model_type = "NemotronH_Nano_Omni_Reasoning_V3"` to `ProcessorSpec::NemotronVl`
with the vLLM 0.34.0 profile, the only profile that the crate implements for
this checkpoint. That profile reads the image geometry from `config.json`
(`patch_size`, `downsample_ratio`, `norm_mean`, `norm_std`, and
`vision_config.args.min_num_patches` and `max_num_patches`), never from
`preprocessor_config.json`. Resolution reads the same keys. It refuses a
processor file that disagrees with them (`InvalidInput`), that names another
`image_processor_type`, or that holds an unknown knob (`Unsupported`). The
BF16 checkpoint ships a dynamic-resolution processor file, and the FP8 and
NVFP4 checkpoints ship InternVL tile knobs (`image_size`, `max_num_tiles`,
`use_thumbnail`). All three resolve to the same spec, and so does a directory
without a processor file. Without
`vision_config.args.min_num_patches`, the checkpoint takes the InternVL tile
path, which is `Unsupported`. `max_model_len` is the checkpoint's context
length, `llm_config.max_position_embeddings` (262144), which is also vLLM's
default `--max-model-len`. A host that serves another length sets the field
to that length.
`spec_from_hf_configs` returns `Unsupported`, as for Super VL.

With `request_budget = strict`, the images of a request share a budget of
`(max_model_len - 4) * 4` patches, and at least `min_num_patches` per image.
Each image first gets a limit of the whole budget, capped at
`max_num_patches`, and HF's size formula. Then, for at most 10 rounds, vLLM
scales the limit of each image by the budget over the total, with
`min_num_patches` as the lowest limit. When no limit gets smaller in a round,
each image gets `min_num_patches`. When no round fits the budget, vLLM raises,
and the crate returns `InvalidInput`. A small image does not grow to its
limit: in a request over the budget, `tiny_10x10.png` gets 1 token. An image
too thin for a tile is `InvalidInput`, as with the HF profile. vLLM 0.34.0
counts no text in the budget, because its processor sees dummy text in place
of the prompt, so the crate ignores the text ids. To mirror a budget that
counts text, as Dynamo's in-tree counter does, lower `max_model_len` by the
text tokens: 3 x 1920x1080 at 4096 gives 1323 tokens each, and at 4086 (4096
less 10 text tokens) 1344 each. `num_media_tokens` returns `Unsupported`; a
router calls `layout_from_metadata` or `plan_images`, and an engine calls
`process_items`.
vLLM's processor cache runs the processor only on the images that miss the
cache (`_cached_apply_hf_processor`), so fewer images share the budget, and the
prompt can pass `max_model_len`: one uncached 1920x1080 image of the three above
gets 2040 tokens. `process_items` sizes the items of the call in the same way,
because it does not know the sizes of the cached images. To keep the budget of
the whole request, a host passes every image when one misses, or keys its cache
by the whole request. `ModalityEntry::count_depends_on_request` names the
families that need this.

Nano Omni pixels. `decode_image` applies the EXIF orientation and puts an
image with transparency over white, as vLLM's `MediaConnector` does.
`process_items` resizes each image to its tile with torch's float32
antialiased bicubic, with no rounding to 8 bits, normalizes it as
`(x / 255 - mean) / std` in float32, and rounds it to bfloat16, the dtype of
`config.json`. Each item is `[(H/16)*(W/16), 768]`, the rearrange
`c (py yy) (px xx) -> (py px) (c yy xx)` of the tile, as vLLM's
`DynamicResolutionImageTiler.stack` gives it to the model. `engine_fields`
binds `pixel_values_flat` (`Flat`), and `imgs_sizes` (`[H, W]`) and
`num_tokens_per_image` as plain ints on the CPU (`List`). These are the
values of vLLM with `mm_device_do_normalize = False`, which
`VLLM_USE_RUST_FRONTEND` sets. By default vLLM sends this model's tiles as
uint8 and normalizes them in the model, which the crate does not mirror.

Nano Omni videos. vLLM reads the video knobs from `vision_config` in
`config.json`: `video_target_num_patches` (1024 in the three checkpoints),
`video_maintain_aspect_ratio` (true) and `video_temporal_patch_size` (2).
Resolution reads the same keys, with vLLM's defaults: no aspect flag, or a null
one, is false, and no temporal size is 1. It leaves `video` unset, and images still resolve,
when `video_target_img_size` is set, when `video_target_num_patches` is
missing or 0, when a group holds one frame, or when a knob is malformed. vLLM
does not read `video_prompt_version`.

Each frame takes HF's size for `video_target_num_patches`. With the aspect
flag, the patch grid keeps the aspect ratio (672x384 for 16:9, 252 tokens).
Without it, the frame is square (512x512, 256 tokens). A group of
`temporal_patch_size` frames (a tubelet) becomes one feature map of
`(H / 32) * (W / 32)` tokens, so a video of `n` frames has
`ceil(n / temporal_patch_size)` groups.

vLLM prunes video tokens by its `--video-pruning-rate` `q` (EVS; off by
default). With `q` above 0, it keeps `max(per_group, int(per_group * groups * (1 - q)))`
tokens and writes all of them in the first group (`pruned_tokens = first_group`). Each other group keeps its label,
`<img>` and `</img>`, with no `<image>`. For 8 frames of 512x512 with
`temporal_patch_size` 2, there are 4 groups of 256 tokens. At `q` 0.75,
vLLM keeps 256 and writes [256, 0, 0, 0], where SGLang's split writes
[64, 64, 64, 64]. vLLM does not read the `video_pruning_rate` of
`config.json` (0.7); SGLang reads it. So resolution sets `pruning_rate` to
0, and a consumer sets `video.pruning_rate` to the flag of the server it
routes to. `plan_video` gives the frame size and the count of each group from
the video size alone, and `video_layout` gives the layout of the prompt ids. A
request that sets vLLM's `use_audio_in_video` can also hold audio tokens after a
video, which the crate does not mirror.

`process_items` gives each video as vLLM 0.35.0 gives it to the model when
vLLM's Rust frontend sets `mm_device_do_normalize=False`. Each u8 frame resizes
to its size with torch's float32 antialias bicubic (`interpolate(mode="bicubic",
antialias=True)`), then normalizes as `(x / 255 - mean) / std` to bfloat16. A
frame already at its size takes the normalize table, which gives the same
values. `engine_fields` binds `pixel_values_flat_video` `[frames, 3, H, W]`,
and on the CPU `video_num_patches` (the frame count), `video_frame_sizes`
`[H, W]`, `frames_indices` and `frame_duration_ms` (`int(1000 / fps)`), all
`Batched`. Without EVS, the model embeds the item at its `<image>` runs. With
EVS, it embeds the whole replacement, labels and markers too: the layout marks
that text `ExpansionPart::Embedded`, and `feature_ranges` holds one range for
the item.

`tests/fixtures/mm_parity/families/nemotron_vl.py` records both references
from the config, processor and tokenizer files of the checkpoint, with the
library versions. It runs SGLang's processor on CPU, and the HF remote-code
processor. It needs no GPU:

```sh
python multimodal/tests/fixtures/mm_parity/generate.py --family nemotron_vl --model-dir <checkpoint dir> \
    --vllm-python <python> --llm-mm-harness <binary> [--check]
```

`mm_parity` replays the cases of `tests/fixtures/mm_parity/nemotron-3.5-super-vl.json`
against SGLang: the image format sweep of §6, an image already on its tile, a
tall image, request budgets, and rejections. `nemotron_vl_planning` covers spec
resolution, SGLang's requests from sizes alone (sizes below the minimum,
identity, rounding ties, thin images, request budgets), the HF requests and
digested random sweeps for both references, from
`tests/fixtures/nemotron_vl/sizes.json`.

`mm_parity` also replays `tests/fixtures/mm_parity/nemotron-3-nano-omni.json`
against vLLM 0.34.0, pixels included: the format sweep, the alpha and EXIF
forms, sizes, request budgets, two images and rejections. For Nano
Omni, `nemotron_vl_planning` covers spec resolution, vLLM's requests, the
counts that Dynamo's in-tree counter pins, and digested random sweeps, from
`tests/fixtures/nemotron_vl/nano_omni_sizes.json`. The table `nano_omni` of
the same module records them from the BF16 checkpoint:

```sh
python multimodal/tests/fixtures/mm_parity/generate.py --family nemotron_vl:nano_omni \
    --model-dir <checkpoint dir> --frameworks vllm --vllm-python <python> [--check]
```

`tests/nemotron_omni_video.rs` replays three fixtures in
`tests/fixtures/nemotron_vl_video`. `vllm_nano_omni_prompts.json` holds vLLM
0.34.0's ids for 11 chat prompts, and its failures for 7 more, with the BF16 checkpoint's tokenizer (revision
`e5e9932441`; the file records the sha256 of the config and tokenizer it read): a video alone,
text after one newline and after a blank line, an odd frame count, two videos,
whitespace before the video, a literal `<image>` in the text, a copy of a replacement in the text, tokens added to the tokenizer (two with `lstrip`), EVS on and off. `generate_vllm.py` records it on the CPU:

```sh
<vLLM 0.34.0 python> multimodal/tests/fixtures/nemotron_vl_video/generate_vllm.py <checkpoint dir>
```

`vllm_nano_omni.json` holds 9 video layouts from Dynamo's router, which copies
vLLM's rule (`mm_routing/nemotron.rs` at ai-dynamo/dynamo f65c3df), with a byte
tokenizer. They cover both aspect flags, EVS on and off, odd frame counts and
`temporal_patch_size` 4.

`vllm_nano_omni_video.json` holds what vLLM 0.35.0 gives the model for 16
requests on noise clips, and its refusals for 3 more (no fps, no frames, no
placeholder). The target `vllm_cpu_normalize` is `MultiModalProcessor.apply`
on the CPU with `mm_device_do_normalize=False`: the expanded ids, the offset,
length and `is_embed` of each placeholder, and each item's kwargs, with the
blake3 of the bfloat16 frames. The cases cover an upscale, a downscale, a frame
already at its size, grids that round down, thin frames, one frame,
odd frame counts, two videos of one size and of two sizes, fps 23.976, 29.97
and 0.5, frame indices from 3, a second `<video>` without a video, and EVS on
and off. The file also records vLLM's uint8 frames with its default device
normalize (`vllm`), the HF remote code (`hf`) and SGLang's frames
(`sglang_profile`). `generate_vllm_video.py` records it on the CPU, and
`--crate` records the crate's column from the test:

```sh
<vLLM 0.35.0 python> multimodal/tests/fixtures/nemotron_vl_video/generate_vllm_video.py <checkpoint dir>
<python> multimodal/tests/fixtures/nemotron_vl_video/generate_vllm_video.py --crate
```

## 9. Mistral Large 4 (Pixtral) images

`models::pixtral::PixtralProcessor` (`ProcessorSpec::Pixtral`, JSON
`"family": "pixtral"`) mirrors transformers' `PixtralProcessor` and
`PixtralImageProcessor` (v5.19.0) on the CPU. An engine runs this pipeline
when it serves the checkpoint with the HF tokenizer (`tokenizer.json` and
`chat_template.jinja`), which is SGLang's default mode.

- **Size.** `ratio = max(height, width) / longest_edge`. Above 1, both sides
  are divided by the ratio and floored. Each side then rounds up to a
  multiple of `patch_size * spatial_merge_size` (28 pixels), so a small image
  stretches. `grid(width, height)` returns `(rows, cols)`. An image whose
  short side floors to 0 pixels (3080x1) is `InvalidInput`: HF raises there.
- **Pixels.** `decode_image` is PIL `convert("RGB")`, with no EXIF
  transpose unless the spec sets `exif_transpose`: transformers'
  `load_image` applies it, and SGLang's Pixtral path does not.
  `process_item` resizes with the spec's resampler (`aten_u8`, the default,
  or `pil`), normalizes with the rounding of that backend, and returns planar
  `[1, 3, H, W]` f32 plus the model kwarg `image_sizes` (`[1, 2]` i64). Each
  item keeps its own size, which equals its crop of HF's padded batch.
- **Prompt.** The chat template writes one `[IMG]` per image. The layout
  replaces it with `rows` rows of `cols` `[IMG]`; `[IMG_BREAK]` closes each
  row and `[IMG_END]` the last. Only the `[IMG]` positions take embeddings:
  `feature_ranges` holds one range per row and `offsets` the whole span.
- **Counts.** `num_media_tokens` is the prompt span, `rows * (cols + 1)`
  (HF's `_get_num_multimodal_tokens`, which misreads an image 1 or 3 pixels
  high; this crate follows the processor call). `apply_layout` takes the
  number of embeddings, `rows * cols`, not the span: in an engine
  `ProcessedItem::feature_token_count`, in a router the sum of the item's
  `Feature` parts from `layout_from_metadata` (doctest on `PixtralProcessor`).

`spec_from_model_dir` takes this path for a directory without `config.json`
(the NVFP4 repo) or with one that says `mistral_large4`. The token ids and
the geometry come from `params.json` (`vision_encoder`); mean, std and the
knobs come from the nested `processor_config.json`. A pinned knob with
another value, or an unknown knob, is refused. The resolved resampler is
`aten_u8`; select `pil` in the spec JSON. `spec_from_hf_configs` refuses
`mistral_large4`: its two files lack the `[IMG_BREAK]` and `[IMG_END]` ids.

Not implemented:

- mistral-common's grid rule (round, not floor) and its pixel pipeline. vLLM
  counts and preprocesses with mistral-common; SGLang counts with its grid
  rule under `--tokenizer-mode mistral`. The two rules give different grids
  for some oversized images (1600x408: 14 rows here, 15 there), so a router
  in front of such an engine must not use this family.
- GPU resize. An engine that resizes on the GPU gets the same sizes and ids
  as the CPU path that this crate mirrors, but not the same pixel values.
- A prompt with fewer `[IMG]` than images is `InvalidInput`.

The `mm_parity` test replays the 41 cases of
`tests/fixtures/mm_parity/mistral-large-4.json` (decode forms, sizes that
upscale or fit into the longest edge on both backends, multi-image prompts
and refusals); its README has the regeneration commands.
`tests/pixtral_planning.rs` checks the resolver, the 140-size sizing sweep
and the refusals against `tests/fixtures/pixtral/geometry.json`, which
`tests/fixtures/mm_parity/generate.py --family pixtral` writes beside the
table from the HF processor.

## 10. Muse Spark Omni images, video and audio

`models::muse_spark::MuseSparkProcessor` (`ProcessorSpec::MuseSpark` for images,
`ProcessorSpec::MuseSparkOmni` with video or audio; JSON `"family": "muse_spark"`,
with `video` and `audio` keys beside the image fields) follows the rules
below. Transformers has no `MuseSparkProcessor`. Its
`MuseGlimmerImageProcessor`, which the checkpoint names, sizes without the
token minimum and with another fallback. Parity reference: SGLang's
`MuseSpark1xOmniMultimodalProcessor` on the CPU (`muse_spark_omni.py` blob
`bef644bb`).

- **Size.** One token per `patch_size * merge_size` (28) pixel cell. The
  ideal grid is the image in cells, scaled at its aspect ratio into
  `[min_image_tokens, max_image_tokens]`. Of its floor and ceiling grids
  that fit the bounds, the least distorted wins; with none, the grid in the
  bounds nearest to the ideal one (`find_resize_target`). Equally distorted
  grids, such as `(n, n)` and `(n + 1, n + 1)` for a near-square image, are
  decided by CPython's iteration order of the `set` that holds them, which
  `grid` reproduces.
- **Pixels.** `decode_image` is PIL `convert("RGB")`, with no EXIF transpose
  unless the spec sets `exif_transpose`. `process_item` resizes with Pillow's
  Lanczos (`image::resize`), normalizes `(v / 255 - mean) / std` in f32, and
  returns planar `[3, H, W]` f32 with no model kwargs. Parity reference:
  SGLang's two image backends, which both resize with Lanczos.
- **Prompt.** The chat template writes one `<|patch|>` per image. The layout
  replaces it with `<|image_start|>`, one `<|patch|>` per cell, and
  `<|image_end|>`; the `<|patch|>` run takes the embeddings. Positions are
  1-D. `num_media_tokens` is the span, `rows * cols + 2`.
- **Video.** `MuseSparkVideoSpec::frame_indices` picks the frames to decode
  as `_video_frames` does for a decoder: `fps` frames per second of the
  source, at most `num_frames`, rounded down to a multiple of
  `max(2, patch_temporal)` and never below it, spread by
  `torch.linspace(...).long()` in f32; a shorter video repeats its last frame.
  The pick matches PyTorch's AVX2 and AVX-512 CPU kernels; with
  `ATEN_CPU_CAPABILITY=default`, PyTorch can pick a neighboring frame. Every frame takes the first frame's
  grid, bounded by
  `max_video_frame_tokens`, and the frames stack to `[T, 3, H, W]` f32. The
  prompt's `<|video|>` becomes `<|vid_start|>`, then per clip of
  `patch_temporal` frames a `<|vid_frame_separator|>` after the first, the
  timestamp text of the clip's first frame and one `<|video|>` per cell, then
  `<|vid_end|>`. The host encodes the timestamp text through
  `layout_with_text`.
- **Audio.** `process_item` takes PCM at 24 kHz (`MuseSparkAudioSpec::SAMPLE_RATE`),
  and averages up to 4 channels to one mono `[n]` f32 waveform as torch's
  `mean(dim=0)` does (a sum in channel order, then a division). Torch sums
  more channels in another order, so more are `InvalidInput`. The item
  takes `ceil(n / samples_per_token)` tokens. The prompt's `<|audio|>` becomes
  `<|soft_audio_start|>`, one `<|audio|>` per token and `<|soft_audio_end|>`.
- **Expanded spans.** A prompt that already holds an `<|image_start|>`,
  `<|vid_start|>` or `<|soft_audio_start|>` span keeps it as sent when its
  feature-token runs equal the item's, one run per image, clip or audio, as
  SGLang's `_find_runs` checks. Any other span is `InvalidInput`.

`spec_from_model_dir` reads the ids from `tokenizer.json`,
the cell and `patch_temporal` from `config.json` `vision_config`, and
`fps`, `num_frames`, `max_video_frame_tokens` and `frame_timestamp_format`
from the `video_processor` entry of `processor_config.json`, with
`PreprocessConfig`'s defaults (2, 96, 144 and `Time: {s:.1f}s`) for a
missing key. The image bounds and normalization are fixed (1 to 4096
tokens, mean and std 0.5). The resolver reads no image processor file. The
spec takes no video when the tokenizer lacks a video id, or when `processor_config.json`, its `video_processor`
entry or a video value is malformed. Images resolve in each case.
`samples_per_token` is the
product of `config.json` `audio_config.patch_sizes` (1920 when omitted), and
the spec takes no audio when the tokenizer lacks one of the three audio ids.
Video or audio is also off when one of its ids is past i32 or repeats the id
of another modality. A checkpoint with neither resolves to
`ProcessorSpec::MuseSpark`, and one with either to `ProcessorSpec::MuseSparkOmni`.
`spec_from_hf_configs` refuses `muse_spark`: the two files lack the
`<|image_start|>` and `<|image_end|>` ids.

The host resamples audio to 24 kHz before `process_item`, which refuses
other rates, and `num_media_tokens` takes the 24 kHz sample count. SGLang's
loaders decode to 24 kHz mono with FFmpeg (torchcodec, or PyAV for a
container), so its `preprocess_audio` gets one channel. `audio::waveform`
resamples with rubato, and FFmpeg's downmix weights each channel by its
layout, so a host that resamples or downmixes another way gives other samples.

`process_item` takes a video's frames as sent, in whole clips: the host
decodes the frames `frame_indices` picks. SGLang samples a frame list that a
host decoded itself a second time; this crate does not.

Not implemented: the text placeholders `<image>`, `<video>` and `<audio>`
in a raw prompt stay text, so their media items are `InvalidInput`. SGLang
expands them; the chat template writes `<|patch|>`, `<|video|>` and
`<|audio|>` instead, and escapes `<image>` in user text. A media token with no
item is `InvalidInput` too, where SGLang leaves its text placeholder in the
prompt.

SGLang's optional GPU resize gives other pixel values. Pillow 12.1 and 13
order the two Lanczos passes differently from Pillow 12.2 and 12.3, which
this crate mirrors, so pixels differ for some sizes. SGLang's default image
backend resizes with its own Rust copy of Lanczos when that extension loads;
like Pillow 12.1, it always runs the width pass first, so an image taller than
100 times its width that shrinks gets other pixels.

`tests/muse_spark_golden.rs` replays `tests/fixtures/muse_spark/cases.json`
(16 requests: corpus images in each format, below the token minimum, above
the cap, extreme aspect ratios, ties and two images; feature bytes, ids,
offsets and counts) and `sizes.json` (2737 sizes, 24 through the
fallback), which `tests/fixtures/muse_spark/generate.py` records from
SGLang's CPU path with Pillow 12.3 (SGLang pins `pillow<13`; Pillow 13
orders the two Lanczos passes differently):

```sh
CUDA_VISIBLE_DEVICES="" python multimodal/tests/fixtures/muse_spark/generate.py [--check] \
    <amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4 dir>
```

It also replays `video.json`, which `generate_video.py` records from SGLang's
`_video_frames` (10 decoder inputs) and `preprocess_video` (3 drawn videos:
features, clip timestamps and their text) with the checkpoint's
`video_processor` values:

```sh
PYTHONPATH=<sglang>/python python multimodal/tests/fixtures/muse_spark/generate_video.py \
    > multimodal/tests/fixtures/muse_spark/video.json
```

It also replays `audio.json`, which `generate_audio.py` records from SGLang's
`preprocess_audio` (8 drawn waveforms, 1 to 4 channels) and its audio
placeholder expansion and feature runs (6 prompts) with the checkpoint's
tokenizer and `audio_config`:

```sh
PYTHONPATH=<sglang>/python python multimodal/tests/fixtures/muse_spark/generate_audio.py \
    <checkpoint dir> > multimodal/tests/fixtures/muse_spark/audio.json
```

## 11. Inkling images

`models::inkling::InklingProcessor` (`ProcessorSpec::Inkling`, JSON
`"family": "inkling"`) serves `inkling_mm_model`: Inkling and Inkling-Small.
Inkling 2 has another processor, which this family does not mirror. Parity
reference: SGLang a8f2d96a8f, `InklingImageProcessor`
(`python/sglang/srt/multimodal/inkling/image_processing.py`) and its default
sglang-mm kernel, which give the same values.

- **Size.** The long edge grows by `rescale_image_frac` (2), to at most
  `rescale_image_max_upscaled_long_edge` (2048) pixels. An image that is
  already longer keeps its size. Each side rounds half up
  (`image::resize::scaled_dims`), and PIL Lanczos resizes.
- **Pixels.** `decode_image` is PIL `convert("RGB")`, with no EXIF transpose
  unless the spec sets `exif_transpose`. The image is cut into `patch_size`
  squares:
  `ceil(h / patch_size)` rows and `w / patch_size + 1` columns, so the last
  column always holds pad. Each value is `(x / 255 - mean) / std` in f32,
  rounded to bfloat16; a pad position takes `x / 255 = -1 / 255`. The
  feature is `[patches, 2, patch_size, patch_size, 3]` bfloat16: each patch
  repeats on a time axis of 2 for the model's hMLP.
- **Prompt.** Each placeholder becomes a run of one placeholder per patch,
  with no literal ids. Positions are 1-D.
- **Spec.** The resolver reads only `config.json`:
  `vision_config.patch_size` (16 when absent, `InklingVisionConfig`'s
  default) and `image_token_id` (-101 when absent: the renderer's
  placeholder, a negative id that no tokenizer gives). A `vision_config`
  without `decoder_dmodel` takes no images, which is `Unsupported`. The rescale knobs, the mean and
  the std are fixed defaults; the checkpoint's `processor_config.json` plays
  no part.

transformers' `InklingImageProcessor` gives other values: its default does
not rescale, the checkpoint's `resample: 3` selects bicubic for a rescale,
`load_image` applies the EXIF orientation, and the output is float32. The
parity target is therefore `sglang`.

The `mm_parity` test replays the 27 cases of
`tests/fixtures/mm_parity/inkling-small.json`: decode forms, sizes below, at
and above the 2048-pixel cap, two images, and two refusals.
`tests/inkling_planning.rs` checks the resolver against
`tests/fixtures/inkling/checkpoint.json`, which
`tests/fixtures/mm_parity/generate.py --family inkling` writes beside the
table.

### 11.1 Inkling 2 images

`models::inkling2::Inkling2Processor` (`ProcessorSpec::Inkling2`, JSON
`"family": "inkling2"`) mirrors the image processor of vLLM 0.35.0, the engine
that serves Inkling 2 (`vllm/models/inkling2/processing.py`), for
`model_type` `inkling2` and `inkling2_loop`: Inkling-2-Mini and
Inkling-2-Small. transformers' `Inkling2Processor` (v5.27.0) differs from it
in the EXIF orientation, the alpha decode and a request's `size`.

- **Decode.** `decode_image` applies no EXIF orientation. An image with
  transparency data (Pillow's `has_transparency_data`: an alpha band, or a
  `transparency` entry in any mode, `RGB` included) goes to Pillow's
  `convert("RGBA")` and then over a checkerboard of 8-pixel squares, 204 where
  `x / 8 + y / 8` is even and 153 where it is odd, as
  `(c * a + bg * (255 - a) + 127) / 255`. Other images go to
  `convert("RGB")`. For a palette tRNS chunk that ends in a newline byte, a
  gray tRNS sample of 8 bits or fewer, an RGB tRNS sample and a GIF whose
  extensions the decoder reads otherwise, the decode takes the key that Pillow
  keeps and makes the pixels of that color transparent. It refuses what
  `decode_rgb_on_white` refuses (§17), and what `decode_native` refuses for an
  image without such a key, for example a format other than JPEG, PNG, GIF,
  BMP and WebP.
- **Patches.** The image is not resized. `process_item` pads it with -1 to a
  grid of `size` cells and cuts one `[size.height, size.width, 3]` patch per
  cell, in row order, of raw values on the 0..255 scale. An image of `h × w`
  pixels gives `ceil(h / size.height) × ceil(w / size.width)` patches, and one
  token per patch. The item is f32. vLLM gives bfloat16, which holds each of
  these values exactly, and its vision encoder normalizes them. The aux tensor
  `image_grid_thw` holds `[1, rows, cols]`. `engine_fields` binds it as
  `vision_grid_thw` (batched, on the CPU) and the patches as `vision_pixels`
  (flat). vLLM reads no image kwargs of a request, so a request's `size` does
  not change the cells.
- **Prompt.** `layout` and `layout_from_metadata` replace each image
  placeholder with a run of one placeholder per patch. The
  `<|content_image|>` token that the chat template puts before the
  placeholder stays in place. vLLM's renderer writes `<|content_image|>`
  alone, and its processor adds the run after it. For a request with images,
  `rewrite_prompt` puts the placeholder after each `<|content_image|>` that
  has none, so a prompt in either form gives vLLM's expanded ids. The host
  calls it before it looks for the image entry's marker. Without
  `content_image_id` in the spec, it changes no prompt. The crate refuses a
  prompt whose placeholders and images differ in count. vLLM then expands the
  first `<|content_image|>` and keeps the others as text.
- **Spec.** `spec_from_model_dir` reads `size` from the image processor
  file (the nested `processor_config.json`, else `preprocessor_config.json`),
  40 × 40 when absent. A `size` or `do_resize` in `tokenizer_config.json`
  wins, as `ProcessorMixin` passes it to the image processor. The size must be the square cell of the vision tower:
  `patch_size × spatial_merge_size` of `vision_config` in `config.json`,
  or their aliases `native_patch_size` and `adapter_merge_size`, 20 × 2 when
  absent. It refuses an image processor class other than
  `Inkling2ImageProcessor` and its `Fast` alias, a missing class too, a
  processor class other than `Inkling2Processor` (the first class that
  `AutoProcessor` reads: `processor_config.json`, the image settings of a
  standalone `preprocessor_config.json`, else those of
  `video_preprocessor_config.json`, then `tokenizer_config.json` and
  `config.json`), an `auto_map` class (an `AutoProcessor` key counts only in the
  settings that `AutoProcessor` reads), a `truncation`, `padding` or
  `max_length` default of the tokenizer or of `tokenizer.json`, a special token
  named like one of these or like `size` or `do_resize` when the tokenizer
  config also sets that key, a `do_resize` other than `false`, a `null` size, a
  size of 0, a `size` with keys other than `height` and `width`, and a
  `vision_config.num_channels` other than 3. As in `Inkling2Processor`, the
  placeholder is the tokenizer's `image_token` (`extra_special_tokens` of
  `special_tokens_map.json`, then of `tokenizer_config.json` or, when empty,
  its `additional_special_tokens`, a top-level
  string key of `tokenizer_config.json`, `model_specific_special_tokens`
  when `from_pretrained` keeps it, then the `image_token` of
  `special_tokens_map.json`, else a top-level AddedToken; transformers reads that file
  only when `tokenizer_config.json` has no `added_tokens_decoder`), else the
  `image_token` of `processor_config.json`, else `<|unused_200054|>`. Its id
  is the id at which the tokenizers library loads it: a vocabulary entry keeps
  its id, and a new added token takes the next free id. The processor repeats
  the marker as text, and the crate refuses these forms whose copies can merge:
  a vocabulary entry alone, a `single_word`, `lstrip` or `rstrip` marker, a
  normalizer in
  `tokenizer.json`, another token that holds the marker (in `tokenizer.json`
  or a token key of either tokenizer config file), and `split_special_tokens`
  in the file that transformers takes. The model finds the image positions by
  the `image_token_id` of `config.json`, 200054 when absent, so the crate
  refuses another id. vLLM's `Inkling2MultiModalProcessor` reads none of these
  files: it fixes 40 × 40 cells, the id 200054 and the `<|content_image|>` id
  200005, as both checkpoints do. `content_image_id` is the id that vLLM's
  renderer reads from the tokenizer vocabulary: the added token
  `<|content_image|>` of `tokenizer.json`, else its vocabulary entry. It is
  absent when `tokenizer.json` has neither.
  `spec_from_hf_configs` has no tokenizer file, so it returns `Unsupported`.
- **Refusal.** A form that neither checkpoint uses can change the tokens in a
  way that the crate does not model, so the crate refuses it. It takes only the
  keys that both checkpoints hold or that it models (the `INKLING2_*_KEYS`
  lists of `registry.rs`) in `tokenizer_config.json`,
  `special_tokens_map.json` when transformers reads it, `processor_config.json`
  and the image settings. It also refuses a `tokenizer_class` other than
  `PreTrainedTokenizerFast` (a class can install its own post-processor), a
  `null` `image_token`, a named
  special token other than `image_token` that is the marker, a
  `post_processor` other than `ByteLevel` in `tokenizer.json`, a declared id
  of an added token (in `tokenizer.json` or the `added_tokens_decoder` of
  `tokenizer_config.json`) that is not the id the tokenizer loads, a
  vocabulary piece or another added token with the marker's id, and an unknown
  token or a byte fallback that can give the marker's id. It also refuses a
  value that transformers 5.27.0 cannot load or apply: a token setting that is
  not a string or an AddedToken with boolean flags, a list or an object as an
  image flag, a `do_convert_rgb` that is off, a `rescale_factor` that the
  active rescale or normalization cannot use, normalization statistics other
  than one number or one per channel, a zero `image_std`, a
  `model_max_length` that is not a number, an `auto_map` that is not an object
  in `tokenizer_config.json`, an `auto_map` elsewhere that is not an object, a
  list or a string or that lists the class key of the loader that reads it, a
  tokenizer file that is not an object, an `added_tokens.json` that
  transformers reads, and a `tokenizer.json` with an absent or non-boolean row
  flag, no vocabulary or merge list, a merge outside the vocabulary, or a model,
  pre-tokenizer, decoder or post-processor other than that of both
  checkpoints. In `config.json` it refuses a `text_config.model_type` other
  than the text model's own type (`inkling2_loop_text` or `inkling2_text`),
  because the type selects how `from_pretrained` converts the weights and the
  crate cannot see the weight format. It also refuses a
  `vision_config.text_hidden_size` other than the text width, and an image id
  that is not below `text_config.vocab_size` (201024 when absent). A refused
  directory is unsupported (§2.1), so a router routes it on the text prefix.

The `mm_parity` test replays the 84 cases of
`tests/fixtures/mm_parity/inkling-2-mini.json` against its `vllm` column:
decode forms, each transparency form, EXIF forms, sizes, a `size` override with
and without an EXIF turn, two images, and refusals. The crate gives vLLM's
values in 74 cases. It refuses TIFF, the 8 BMP, GIF and PNG forms that §17
names, and a prompt with two placeholders and one image.
`tests/inkling2_planning.rs` checks the resolver against
`tests/fixtures/inkling2/checkpoint.json`, which
`tests/fixtures/mm_parity/generate.py --family inkling2` writes beside the
table. `tests/registry_entry.rs` removes the placeholder after each
`<|content_image|>` of the table's prompts, as the `vllm` column does, and
checks that `rewrite_prompt` gives the template form back.

## 12. LLaVA-1.5 images

`models::llava::LlavaProcessor` (`ProcessorSpec::Llava`, JSON
`"family": "llava"`) mirrors transformers' `LlavaProcessor` with
`CLIPImageProcessor` or `CLIPImageProcessorPil` (v5.19.0) on the CPU.
`spec_from_hf_configs` and `spec_from_model_dir` resolve `model_type:
llava` with a `clip_vision_model` tower from `config.json` and the image
processor file (`preprocessor_config.json`, or the nested transformers v5
`processor_config.json`). The placeholder count comes from the model, as
vLLM counts it. A `processor_config.json` count field that disagrees is
refused, because the model rejects that count. A count field that the file
omits takes its Transformers default.

- **Decode.** `decode_image` is `decode_rgb_exif_transposed`: like
  transformers' `load_image`, it applies the EXIF orientation. An engine
  that decodes without it gets other pixels for a rotated photo, with the
  same placeholder count.
- **Pixels.** `models::clip::ClipPipeline` holds the CLIP steps, for any
  family whose processor runs them on an image or on a tile: resize the
  short side to `shortest_edge` (the long side truncates), center crop to
  `crop_size`, then normalize to planar f32 with the rounding of the spec's
  resampler (`aten_u8`, the default, or `pil`). Zeros pad a resized side
  shorter than the crop. The backends put an odd padding pixel on opposite
  ends: torchvision after the image, the NumPy path before it. A resize to
  more than 178,956,970 pixels is `LimitExceeded`: a 3080x1 image resizes
  to 336x1,034,880. The bound equals the largest image that Pillow decodes.
- **Prompt.** Each `<image>` expands to one copy of itself per feature:
  `(crop_h / patch) * (crop_w / patch) + num_additional_image_tokens`, minus
  the one token that the `default` feature strategy drops. That is 576 at
  336x336, for every image size.

The `mm_parity` test replays the 47 cases of
`tests/fixtures/mm_parity/llava-1.5.json` (decode forms, sizes on both
backends, two-image prompts, crop and size overrides, and refusals).

Not implemented: `LlavaImageProcessor` (pad to a square first) and other
vision towers. LLaVA-NeXT's tiles are in §15.

## 13. Llama 4 images

`models::llama4::Llama4Processor` (`ProcessorSpec::Llama4`, JSON
`"family": "llama4"`) mirrors transformers' `Llama4Processor` and its only
image processor, `Llama4ImageProcessor` (torchvision). `spec_from_model_dir`
resolves `model_type: llama4` from `config.json`, `preprocessor_config.json`
and the image token ids in `tokenizer.json`; `spec_from_hf_configs` refuses
it, because its two files lack those ids.

- **Canvas.** The canvas is the grid of at most `max_patches` 336-pixel
  tiles whose limiting scale is the smallest upscale, else the largest
  downscale (the largest upscale with `resize_to_max_canvas`); the smaller
  area breaks a tie. Without `resize_to_max_canvas` the image grows only to
  one tile side. The fit computes in f32 where transformers holds a tensor
  bound and in f64 where it holds a Python int, as transformers does.
- **Pixels.** ATen's uint8 antialias bilinear (`Resample::AtenU8Bilinear`)
  resizes into the canvas, and zeros pad it right and bottom. The rescale
  and the normalize round to bfloat16 at each step. Tiles follow in row
  order; with more than one tile, the whole image resized to 336x336 is the
  last tile.
- **Prompt.** Each `<|image|>` expands to `<|image_start|>`, then per tile
  row the tiles' runs of 144 `<|patch|>` between `<|tile_x_separator|>`,
  closed by `<|tile_y_separator|>`, then `<|image|>`, the global tile's run
  and `<|image_end|>`. Only `<|patch|>` positions take features.

The `mm_parity` test replays the 38 cases of
`tests/fixtures/mm_parity/llama-4-scout.json`.

## 14. Phi-3-Vision and Phi-3.5-Vision images

`models::phi3v::Phi3VProcessor` (`ProcessorSpec::Phi3V`, JSON
`"family": "phi3_v"`) mirrors the checkpoints' remote-code `Phi3VProcessor`.
`spec_from_model_dir` resolves `model_type: phi3_v` from the image processor
(`num_crops`: 4 for Phi-3.5-Vision, 16 for Phi-3-Vision) and from
`tokenizer.json`, which gives `image_token_id`, the id of `<|image|>` (32044
in both checkpoints). As in transformers v5, a non-null `image_processor`
entry of `processor_config.json` wins over `preprocessor_config.json`.

- **HD transform.** A tall image is transposed. The width becomes the most
  whole 336-pixel tiles that keep the tile count within `num_crops`; the
  height keeps the aspect ratio (truncated). PIL's bilinear filter resizes,
  and white rows pad the height to whole tiles. The image is then transposed
  back. A side that resizes to 0 pixels (3080x1) is `InvalidInput`, as in
  the pixel paths of HF and vLLM. `num_media_tokens` also refuses such a size,
  but HF's `calc_num_image_tokens_from_image_size` counts it.
- **Pixels.** The CLIP mean and std normalize the image with `ToTensor`'s
  rounding. The first crop is a 336x336 global view from torch's f32 bicubic
  interpolate (A = -0.75), summed as torch's AVX2 and AVX-512 dispatch sums
  it; the DEFAULT dispatch can move a value by one ulp. The tiles follow in
  row order, and zero crops fill `[num_crops + 1, 3, 336, 336]`.
- **Prompt.** The prompt tags image `k` as the id `-k`, in order. Each tag
  expands to `(tiles + 1) * 144 + 1 + (tile rows + 1) * 12` copies of itself.
  vLLM writes `image_token_id` at these positions instead of `-k`.

The `mm_parity` test replays the 34 cases of
`tests/fixtures/mm_parity/phi-3.5-vision.json`.

Not implemented: a tag that repeats or comes out of order (`<|image_2|>`
before `<|image_1|>`). The remote code accepts it, but a crate layout takes
each item once, in prompt order, so it is `InvalidInput`.

## 15. LLaVA-NeXT images

`models::llava_next::LlavaNextProcessor` (`ProcessorSpec::LlavaNext`, JSON
`"family": "llava_next"`) mirrors transformers' `LlavaNextProcessor` with
`LlavaNextImageProcessor` or `LlavaNextImageProcessorPil` (v5.19.0) on the
CPU. `spec_from_hf_configs` and `spec_from_model_dir` resolve `model_type:
llava_next` as they resolve `llava` (§12), and also read
`image_grid_pinpoints`. The model cuts its features into tiles with the
pinpoints of `config.json` and the tile of `vision_config.image_size`, so
a checkpoint whose processor tiles otherwise is refused.

- **Decode.** As in §12: `decode_rgb_exif_transposed` applies the EXIF
  orientation, like transformers' `load_image`.
- **Pixels.** `select_best_resolution` picks the pinpoint that keeps the
  most pixels of the image, then wastes the fewest. The image resizes into
  it with its aspect ratio kept, is centered in zeros (an odd pixel of
  padding goes after the image), and is cut into row-major tiles. The whole
  image, squashed to one tile, comes first. `models::clip::ClipPipeline`
  normalizes each tile, so `pixel_values` is `[1 + tiles, 3, 336, 336]`
  per image. `image_sizes` is the decoded `[height, width]`. HF pads a
  batch with zero tiles; the model drops them.
- **Prompt.** Each `<image>` expands to one copy of itself per feature:
  the base tile (576 at 336x336 with the `default` strategy), the tile grid
  without the rows or columns that hold only padding, and one newline per
  grid row. The count needs only the width and height, so
  `num_media_tokens` gives it from `MediaMetadata`: 2,340 for an 800x600
  image. On 4,900 sizes from 1 to 32,768 pixels a side, it equals HF's
  `_get_num_multimodal_tokens` (transformers 5.19.0).

The `mm_parity` test replays the 50 cases of
`tests/fixtures/mm_parity/llava-v1.6-mistral-7b.json` (decode forms, sizes
that pick each pinpoint on both backends, two-image prompts, and refusals).
`llava-hf/llava-v1.6-vicuna-7b-hf` resolves to the same spec, and
`llava-hf/llava-v1.6-34b-hf` to the same spec with `image_token_id` 64000.

Not implemented: a request override of the size or the pinpoints, which
changes HF's tiles but not its count, the `full` feature strategy, whose
features `LlavaNextModel` cannot pack into tiles, and vision towers other
than CLIP.

## 16. Gemma 4 images and video

`models::gemma4::Gemma4Processor` (`ProcessorSpec::Gemma4`, JSON
`"family": "gemma4"`) mirrors two transformers processors.
`Gemma4Processor` (`model_type: gemma4`: Gemma 4 31B, 26B-A4B, E2B and E4B) uses
`Gemma4ImageProcessor` (torchvision) or `Gemma4ImageProcessorPil`.
`Gemma4UnifiedProcessor` (`model_type: gemma4_unified`: Gemma 4 12B) uses
`Gemma4UnifiedImageProcessor`, which has only a torchvision backend.
`spec_from_hf_configs` reads the image, start and end token ids from
`config.json`. `spec_from_model_dir` reads them from the tokenizer, as
`Gemma4Processor` does: the token strings from `tokenizer_config.json`, where
a named `extra_special_tokens` entry comes first, and their ids from
`tokenizer.json`. Both read the image processor from `processor_config.json`.
Both refuse a `patch_size` or `pooling_kernel_size` that does not fit the
`vision_config` of `config.json`, because the model cannot take those
patches. The spec field `merge_patches` selects the unified layout.

- **Canvas.** `max_soft_tokens` (70, 140, 280, 560 or 1120; another value is
  `InvalidInput`, as in HF) sets the budget of `max_soft_tokens * 9`
  16-pixel patches. The image keeps its aspect ratio and takes the largest
  size whose sides are whole multiples of 48 pixels (`patch_size *
  pooling_kernel_size`) and whose area fits the budget. A side that rounds
  down to 0 becomes 48 pixels, and the other side takes the aspect ratio,
  capped at `max_soft_tokens` windows. An image that is already at its
  target size is not resized. The spec fixes the budget: a host that serves
  another budget, such as vLLM's `--mm-processor-kwargs
  '{"max_soft_tokens": 560}'`, builds the spec with that `max_soft_tokens`.
- **Pixels.** On the torchvision backend, ATen's uint8 antialias bicubic
  (`Resample::AtenU8`) resizes, and the rescale by 1/255 rounds in f32, as
  torch multiplies a uint8 tensor. On the PIL backend, PIL's bicubic
  resizes, and the rescale rounds in f64 and then casts to f32, as NumPy
  does. Neither backend normalizes. The decode applies the EXIF orientation,
  as `load_image` does.
- **Patches.** The `gemma4` checkpoints give one `[1, max_soft_tokens * 9,
  768]` item per image: 16x16 patches in row order, each patch's pixels in
  HWC order, and zero rows after the last patch. The unified processor gives
  one `[1, max_soft_tokens, 6912]` item: the same layout with 48x48
  patches, which is what its `patches_merge` gives. The aux tensor
  `image_position_ids` holds the `(x, y)` grid position of each patch, and
  `-1` for a zero row. vLLM names it `pixel_position_ids`.
- **Prompt.** Each `<|image|>` expands to `<|image>`, one `<|image|>` per
  48-pixel window of the resized image, and `<image|>`. Only the
  `<|image|>` positions take features. Positions are 1-D.

The `mm_parity` test replays the 59 cases of
`tests/fixtures/mm_parity/gemma-4-31B-it.json` and the 49 cases of
`tests/fixtures/mm_parity/gemma-4-12B.json`.

**Video.** `Gemma4Spec.video` holds the `<|video|>` id and the
`video_processor` knobs of `processor_config.json` (`max_soft_tokens`,
`num_frames`). The resolver leaves video off (`capabilities()` reports none)
for a block that it cannot honor, for `gemma4_unified`, for a checkpoint
without `video_token_id`, and for a `configuration_files` list that can select
another config. In a model directory, the tokenizer's `<|video|>`, start and end
tokens must also have the ids of `config.json`: the model finds video slots by
the first, and vLLM writes the other two around each frame. A non-empty
`fast_tokenizer_files` also leaves video off. So does a `<|video|>` that
`model.vocab`, `added_tokens` or a given `added_tokens_decoder` lacks: vLLM's
tokenizer and the `tokenizers` library can then encode it as different ids.
A `<|video|>` with `single_word` set also leaves video off: next to a word, it
encodes as text.
`Gemma4VideoSpec` selects each behavior by a field.
The defaults follow transformers' `Gemma4VideoProcessor`:

- **Frames.** `frame_pick = stride` gives `FrameRule::Stride`: frame `i` of
  `num_frames` is source frame `floor(i * total / num_frames)`. A clip with
  fewer frames is `InvalidInput`, as in HF. A request `num_frames` sets the
  count, and a request `fps` is `InvalidInput`. `frame_pick = linspace`
  gives vLLM's default loader, `FrameRule::Linspace`:
  `np.linspace(0, total - 1, n)` truncated, with `n` the `num_frames` and at
  most every frame. A request `num_frames` replaces `num_frames`, and `-1`
  keeps every frame. A request `fps` caps `n` at `floor(duration * fps)`, with the decoder's duration, and
  `n` is at least 1.
- **Pixels.** `frame_pixels = video_processor` resizes with ATen's uint8
  bicubic and divides by 255 in f32. `image_processor` sends each frame
  through the image path of `Gemma4Spec.resample`, which multiplies by 1/255,
  as vLLM does.
- **Patches.** A video is one `[frames, max_soft_tokens * 9, 768]` item in
  the image layout, with the aux tensor `video_position_ids`.
  `max_soft_tokens` is 70. A host that serves another budget builds the spec
  with it; vLLM gives every frame 70. Each frame pads to that size whatever
  its pixels. `max_preprocessing_bytes` takes vLLM's
  `VLLM_MAX_MEDIA_PREPROCESSING_BYTES` (715,827,880 by default): a request
  whose video patches, counted twice, need more bytes is `LimitExceeded`
  before any frame is patched. At vLLM's 70 tokens, 184 frames pass. Unset,
  as in HF, it sets no limit.
- **Prompt.** `layout_with_text` replaces each `<|video|>` with, per frame,
  the host-encoded `"MM:SS "` (`" MM:SS "` after the first frame),
  `<|image>`, one `<|video|>` per window, and `<image|>`. The time is the
  source index over the fps. HF tokenizes the timestamps with the prompt
  text; the crate encodes each alone, as vLLM does. Video metadata is
  `Unsupported`.

The `gemma4_video_golden` test checks that the 31B-it, 26B-A4B NVFP4 and 31B
NVFP4 checkpoints resolve one spec, and replays the 15 cases of
`tests/fixtures/gemma4_video` against HF and vLLM.

Not implemented: audio. The resolver accepts the `feature_extractor` entry
of `processor_config.json`, but the crate does not read it.

## 17. HY4-VL images and video

`models::hy_v4_vl::HyV4VlProcessor` (`ProcessorSpec::HyV4Vl`, JSON
`"family": "hy_v4_vl"`) mirrors the image processor of vLLM 0.35.0, the engine
that serves Hy4, for the images of `model_type: hy_v4_vl`. Hy4-Flash
and Hy4.1-Flash (`hy_v4_flash_vl`, or `hy_v4_flash` with a `vision_config`) take the
same spec: vLLM loads `HYV4VLProcessor` for them, whatever processor class their
files name. transformers'
`HYV4VLProcessor` differs from it in the alpha decode, a request's `size` and
the PIL backend. The resolver reads the image, start and end
token ids from `config.json`, and the image processor from
`processor_config.json`. A missing token id takes the `HYV4VLConfig`
default: 120118 for the start, 120119 for the end and 120120 for the image. It refuses a `patch_size` or `merge_size` that does not fit
the `vision_config` of `config.json`, where a missing key is 16 or 2 as in
`HYV4VLVisionConfig`, a `num_channels` other than 3, and a temporal or spatial
patch size other than 1, a `use_image_newline_token` other than true, and a
token id at or above the text vocabulary size,
which `HYV4VLConfig` takes from `text_config`, then from the top level. It refuses an `AutoConfig` reference and a non-null `configuration_files`
entry, because transformers can then load another config in place of
`config.json`. It also refuses a processor class
other than `HYV4VLProcessor`, and a remote `AutoProcessor` reference, in the
files that `AutoProcessor` reads, and an image processor class other than
`HYV4VLImageProcessor` (`Pil` or `Fast` included), which `AutoImageProcessor`
takes from `config.json` when the image processor does not name one. A model
directory also needs `tokenizer.json`, because `HYV4VLProcessor` checks seven
token ids: the image start, end, pad and newline, and the video start, end and
pad. For each id, it takes the token that the tokenizer names, else the token
of the id. That token must have the id of `config.json`, or the
`HYV4VLConfig` default. The resolver reads that id from one source only:
exactly one added token in `tokenizer.json`, with an id of its own. That id
must be the one that `tokenizers` gives the token on load (its `model.vocab`
id, or the next id from the vocabulary size up), and `added_tokens_decoder`
must not contradict it. It refuses the other cases as `Unsupported`, because
vLLM can take some of them: an id that is not an integer, an id or a named
token without such an added token, a loaded or `added_tokens_decoder` id that differs, a null
`added_tokens_decoder`, a map of `additional_special_tokens`, and an
`extra_special_tokens` entry that is not a string. `tokenizer_config.json`
must not name versioned tokenizer files. The resolver also reads the video
knobs from the image processor, because vLLM builds its video processor from
that section. It does not read the `video_processor` section.

- **Image size.** Qwen2-VL's `smart_resize` with 32-pixel cells
  (`patch_size * merge_size`), between `min_pixels` and `max_pixels`. The image
  processor's `min_pixels` and `max_pixels` replace its `size`. vLLM also
  replaces a request's `size` with them, and honors a request's `min_pixels`
  and `max_pixels`. An aspect ratio over 200 is `InvalidInput`, and so is a
  size whose area patch rounding takes past `max_pixels`, as in vLLM.
- **Image pixels.** vLLM resizes with ATen's uint8 antialias bicubic
  (`Resample::AtenU8`) and has no PIL backend. A `resample` of 1 (LANCZOS)
  gives 3 (BICUBIC); the resolver refuses any other value. The
  decode is `decode_rgb_on_white`, vLLM's `convert_image_mode`: Pillow's
  `convert("RGBA")`, then a paste over white. For a palette tRNS chunk that
  ends in a newline byte, a gray tRNS sample of 8 bits or fewer, and a GIF
  whose extensions the decoder reads otherwise, Pillow keeps another
  transparency entry than the image crate, so the decode paints that entry's
  pixels white. It refuses a key color that another palette entry shares, a
  black key when an index can pass the palette, and a tRNS chunk after IDAT,
  because Pillow reads them otherwise. It also refuses the forms that
  `decode_native` refuses: palette, RLE and 16-bit BMP, a gray-ramp GIF
  local color table beside a global one, and a PNG text chunk named
  `interlace`.
- **Patches.** One f32 item per image, `[(H / 16) * (W / 16), 768]`: 16x16
  patches in row order, each patch in CHW order. The aux tensor
  `image_grid_thw` holds `[1, H / 16, W / 16]`.
- **Prompt.** Each image placeholder expands to `rows * (cols + 1)` copies of
  itself. The chat template puts the start and end tokens around each
  placeholder.
- **Positions.** M-RoPE as `HYV4VLModel.get_rope_index` gives it: text
  advances the three axes by one, and an image lays its tokens from `base` on
  every axis, plus the row on the height axis and the column on the width
  axis. The next text starts at `base + max(rows, cols + 1)`.

The `mm_parity` test replays the 71 cases of
`tests/fixtures/mm_parity/hy4.json`.

Video (`HyV4VlSpec.video`) follows vLLM 0.35.0 with its default `opencv`
video loader. The resolver reads it from the image processor section, as vLLM
does. It leaves video off, and images on, when that section sets
`num_frames`, lacks `image_mean` or `image_std` (the video processor
defaults each to 0.5), or holds a video value that the crate refuses. It
also leaves video off when the image id is the video start or end id,
because the image layout would count that wrapper as an image.

- **Frames.** `frame_rule()` gives `FrameRule::Midpoints`. The loader keeps
  32 frames on a truncated linspace, or every frame for a request
  `num_frames` of `-1`. When that keeps every frame, the
  processor keeps the midpoints of `trunc(duration * fps)` equal segments,
  within `min_frames..=max_frames`, so a clip slower than `fps` repeats a
  frame. A request's `VideoOptions` are the loader's `media_io_kwargs`
  less `max_frames`: vLLM's loader ignores that key, so a host that follows
  vLLM leaves it out and sets `max_frames` only as its own frame cap. A
  request's `fps` and `max_pixels` for the processor replace the spec's
  values. A clip of more than `max_frames` frames is `InvalidInput`, from
  `plan_frames` when the loader's frames are the final ones.
- **Frame size.** `adaptive_resize`: the clip's budget is `max_pixels / 1024`
  tokens, less `timestamp_token_reserve` and `timestamp_token_per_frame` per
  frame, and a frame also counts `max(h, w) / 32` newline tokens. Over the
  budget, every frame scales by `sqrt(budget / tokens)`. Within it, a frame
  larger than `video_max_image_size` squared scales down to that area. Each
  side then floors to a 32-pixel cell, at least one. A clip whose frames then
  hold more than `max_pixels` pixels is `InvalidInput`. vLLM has no
  aspect-ratio limit for video.
- **Pixels.** Each frame resizes with `Resample::AtenU8` and patchifies as an
  image, into one `[frames * (H / 16) * (W / 16), 768]` item. The aux tensors
  are `video_grid_thw`, `[frames, H / 16, W / 16]`, and `video_timestamps`,
  one per frame.
- **Timestamps.** A frame's time is its source index over the source fps.
  vLLM casts it to the model dtype, bfloat16 for Hy4, before it writes the
  label, so the crate keeps the bfloat16 value. Past 256 s, a label moves in
  steps of 2 s, and past 512 s in steps of 4 s. A model served in another
  dtype can get other labels, and the crate has no setting for that.
- **Prompt.** A video placeholder expands, per frame, to the label
  `<{t:.1f} seconds>`, which the crate encodes alone as vLLM does, the image
  start token, `rows * (cols + 1)` video tokens and the image end token. The
  chat template puts the video start and end tokens around the placeholder.
  When a start or end id equals the image or video placeholder id, `entry()`
  has no entry for that modality: the layout counts the id as a second item.
- **Positions.** Each frame takes an image's block of M-RoPE positions. The
  end token, label and start token between two frames advance as text.
- **Engine fields.** As vLLM's own binder sends them: `pixel_values_videos`
  (flat), `video_grid_thw`, `video_patch_counts` and
  `video_timestamp_counts` (batched, on the CPU), and `video_timestamps`
  (flat, on the CPU).

`tests/hy_v4_vl_video_golden.rs` replays the 26 cases of
`tests/fixtures/hy_v4_vl_video`, which `generate.py` there records from
vLLM 0.35.0 and transformers 5.27.0 on the checkpoint's files. In 22 cases the
crate gives vLLM's sampled frames, grids, pixels, timestamps, ids at
bfloat16, feature spans and M-RoPE, bit for bit. It refuses the 2 clips that
vLLM refuses. The other 2 cases set a request key that the crate does not
take: the processor's `num_frames` and `second_per_grid_ts`. transformers'
`HYV4VLProcessor` keeps every frame, sizes each frame with `smart_resize` and
writes no labels, so it is a reference column only.
## 18. Step3-VL images

`models::step3_vl::Step3VlProcessor` (`ProcessorSpec::Step3Vl`, JSON
`"family": "step3_vl"`) mirrors the remote-code `Step3VLProcessor`
(`processing_step3.py`) of `stepfun-ai/step3`. `spec_from_model_dir`
resolves the model types `step3_vl` (Step3-VL), `step3p7` (Step-3.7-Flash),
`step5_vl` (Step-5) and `step_robotics` (Step3-VL-10B). The processor
hard-codes its sizes and token counts, so the spec holds six token ids from
`tokenizer.json`: `<im_patch>`, `<im_start>`, `<im_end>`,
`<patch_start>`, `<patch_end>` and `<patch_newline>`. The checkpoints take
images only.

The spec's `sizing` selects the window rule. `hf` (the default) is the
remote code's, and SGLang's own port tests the same `long <= 728`. `vllm` is
vLLM's port: it differs only for a long side of exactly 728 (below), and it
reads `enable_patch`, where `false` cuts no crops. The resolver gives a
checkpoint with a processor reference `hf` sizing. Step-5-Preview names no
processor, and vLLM runs it with its own port, so it gets `vllm` sizing and
`vision_config.enable_patch`. So does a checkpoint that names only the class
`Step3VLProcessor`, which transformers does not have. vLLM serves every
Step3 checkpoint with its own port, so a host that serves on vLLM sets
`vllm` sizing on the resolved spec:

```rust
let mut spec = registry::spec_from_model_dir(dir)?;
if let ProcessorSpec::Step3Vl(step3) = &mut spec {
    step3.sizing = Step3VlSizing::Vllm;
}
```

The family drops alpha, as the checkpoint's `load_image` does. vLLM's
media loader composites a transparent image onto white before its Step3
port sees it, so a vLLM host composites RGBA input onto white before it
calls the family.

The resolver refuses a processor reference other than
`processing_step3.Step3VLProcessor`, a processor class that is not a
string, or that is not `Step3VLProcessor` when no reference is given, a
`step3p7` checkpoint without the reference (transformers serves it with
its own `Step3p7Processor`), a `vision_config.enable_patch` that is not
a boolean, a `vision_config.patch_size` other than 14 (its default) or a
`step3_vl` `understand_projector_stride` other than 2 (the model sizes
its features from them, while the processor hard-codes 169 and 81), and
a `config.json` `image_token_id` that is missing or is not the
`<im_patch>` id, an added token that holds one of the six image markers
(the worker tokenizes the expanded markers, so such a token merges
them), a second id for a marker, and a marker in the base vocabulary of
`tokenizer.json` (transformers 5.19 then encodes it as plain text). It
reads the added tokens of `tokenizer.json` and the
`added_tokens_decoder` of `tokenizer_config.json`, and it refuses a
`fast_tokenizer_files` list, because the worker's transformers version
can load one of those files in place of `tokenizer.json`. It refuses a
`config.json` `AutoConfig` other than the class of the published
checkpoint, because `AutoConfig` runs that remote code, which can pick
any processor or rewrite any setting that the resolver reads. A
processor file that `AutoProcessor` reads and that is not a JSON object
is `InvalidInput`. `build_processor` refuses `enable_patch = false` with
`hf` sizing, because the remote code ignores the flag.

- **Decode.** `decode_rgb_exif_transposed` applies the EXIF orientation,
  like transformers' `load_image`.
- **Sizes.** An image whose short side is less than 32 pixels and whose
  aspect ratio is more than 4 gets black padding at the right or the bottom
  to a square. An image longer than 3024 pixels then shrinks with PIL's
  bilinear filter to a long side of 3024, or 3023 when the scaled side
  truncates. A long side of at most 728 gets no crops up to an aspect ratio
  of 1.5, and crops of the short side above it.
  With `vllm` sizing, this rule covers a long side below 728 only.
  A longer image gets 504-pixel crops, or crops of the short side when that
  is smaller and the aspect ratio is more than 4. PIL's bilinear filter
  stretches each side longer than a crop to whole crops, with one more crop
  when the remainder is more than a fifth of a crop as f64 computes it (220
  pixels over 100-pixel crops gives 3); a shorter side stays.
  The part of a crop past the edge is black.
- **Pixels.** Each crop, and the whole image as the global view, is divided
  by 255 and normalized with the CLIP mean and std in f32. Torch's antialias
  bilinear interpolate then resizes the floats: each crop to 504x504, the
  global view to 728x728. `pixel_values` is `[1, 3, 728, 728]`. The aux
  tensors `patch_pixel_values` (`[crops, 3, 504, 504]`), `num_patches`
  and `patch_newline_mask` (1 for each crop that a `<patch_newline>`
  follows) hold the crops.
- **Prompt.** Each `<im_patch>` expands to `<patch_start>`, 81
  `<im_patch>` and `<patch_end>` for each crop in row order, with
  `<patch_newline>` after each row but the last, then `<im_start>`, 169
  `<im_patch>` and `<im_end>`. Only the `<im_patch>` positions take
  features. Positions are 1-D. The count needs only the width and height, so
  `num_media_tokens` gives it from `MediaMetadata`: 337 for an 800x600
  image.

The `mm_parity` test replays the 37 cases of
`tests/fixtures/mm_parity/step3.json` with `hf` sizing, and the 20 cases of
`tests/fixtures/mm_parity/step-3.7-flash.json` with `vllm` sizing. vLLM
tests `long < 728` where the remote code tests `long <= 728`, so with `vllm`
sizing an image whose long side is exactly 728 takes the rule of the longer
sides: 728x728 gives 504 tokens with `vllm` sizing and 171 with `hf`. Above
4:1 both rules take the short side as the window: 728x100 gives 835 tokens
with both.

Not implemented: a request override of `enable_patch`, which vLLM takes
from `mm_processor_kwargs`; the spec holds one value per model. An image
narrower than 32 pixels and longer than 13,377 pixels pads to a square of
more than 178,956,970 pixels, and an image whose crops hold more than
178,956,970 pixels (a 50000x32 image shrinks to 3024x1 and takes 3024 crops)
is `LimitExceeded`; HF processes both.

The PIL bilinear stretch follows Pillow 12.2 and 12.3
(`image::PILLOW_VERSIONS`). Pillow 13.0 runs the vertical pass first when
`in_h - out_h > 0` and `in_h - out_h > 2 * (in_w - out_w)`, so on a host
with Pillow 13 (vLLM requires it) a stretch such as 800x600 to 1008x504
changes some crop bytes by one level: 2% of them for the corpus photo, and a
quarter for random noise.

## 19. MiniMax-M3 images

`models::minimax_m3::MiniMaxM3Processor` (`ProcessorSpec::MiniMaxM3`, JSON
`"family": "minimax_m3"`) gives the image token counts of
`MiniMaxVLProcessor`, the remote code of `MiniMaxAI/MiniMax-M3`
(`model_type: minimax_m3_vl`). It has no pixel path: `process_item` and
`layout` return `Unsupported`.

- **Count.** The image processor's `smart_resize` with 28-pixel cells
  (`patch_size * merge_size`). Each side rounds to the nearest multiple of
  28, half to even, and is at least 28. Above `max_pixels` (451,584, which
  is 672x672, by default), both sides scale down by the square root of the
  area ratio and round down to 28. Below 3,136 pixels, they scale up and
  round up. The image takes one feature token per cell. An aspect ratio over
  200 is `InvalidInput`, as in the processor, and so is a size that the
  `max_pixels` bound takes to a side of 0, where the processor fails.
- **Prompt.** Each `]<]image[>[` expands to `]<]start of image[>[`, one
  `]<]image[>[` per cell, and `]<]end of image[>[`. `num_media_tokens`
  counts the start and end tokens. The counts and offsets are exact when the
  prompt encodes each `]<]image[>[` as its own token, and the prompt that the
  reference processor expands encodes each start and end marker as its own
  token. A token from the text before a marker can cross into it. The stock
  `]~b]` does so after text that ends in `]~b`: the prompt then holds no
  image id, and `layout_from_metadata` refuses it. An added token such as
  `Understood]<]start` crosses only into the expanded start marker, so the
  reference offsets differ from the planner's, with no error. When a token
  can cross either boundary, use the reference processor, because it expands
  the markers before it encodes the prompt. The reference processor also
  turns each `]<]placeholder[>[` in the rendered text into an image token.
  The planner reads only the ids and does not look for that text, so the
  caller checks the rendered text and sends such a prompt to the reference
  processor.
- **Decode.** `decode_rgb_exif_transposed`, as `load_image` does. The rule
  is symmetric in height and width, so the orientation does not change the
  count.
- **Resolver.** It reads the three token ids that the tokenizers library loads
  from `tokenizer.json`: a marker's `model.vocab` id, else the next id from the
  vocabulary size up in `added_tokens` order, whatever id `added_tokens`
  declares. It reads `patch_size`, `merge_size` and `max_pixels` from the
  image processor, with the class defaults 14, 2 and 451,584. It refuses as
  `Unsupported` a remote-code reference other than the four classes of the
  checkpoint, a
  processor that `AutoProcessor` selects other than the remote `MiniMaxVLProcessor`
  (it reads the processor, image or video, tokenizer and model settings in that
  order), an image processor that `AutoImageProcessor` selects other than the remote
  `MiniMaxM3VLImageProcessor` (an entry in `config.json`, even a null one, replaces that of
  the image settings when they name no `image_processor_type`), a processor class
  other than `MiniMaxVLProcessor`, an image processor class
  other than `MiniMaxM3VLImageProcessor`, a `do_resize` other than true, a
  null `patch_size`, `merge_size` or `max_pixels`, a
  `vision_config.num_channels` other than 3, a marker with `single_word`,
  `lstrip` or `rstrip` set or inside another token, a `split_special_tokens` other than false, an
  unknown image processor key, an image key,
  `fast_tokenizer_files`, `tokenizer_file`, `truncation`, `padding`,
  `max_length` or a set `tokenizer_truncation`, `tokenizer_padding`,
  `_json_truncation` or `_json_padding` in `tokenizer_config.json`, a `tokenizer_class` other than
  `PreTrainedTokenizerFast` or `TokenizersBackend` or an `AutoTokenizer` class in
  the `auto_map` of `tokenizer_config.json` (a class can install its own
  post-processor), a key other than a named special token in
  `special_tokens_map.json` when transformers reads it, truncation, padding or
  a post-processor other than `ByteLevel` in `tokenizer.json`, a `config.json`
  `configuration_files`, and a
  patch, merge or temporal size in `config.json` that does not fit the image
  processor. It reads a merge or temporal size that `config.json` leaves out
  as 2, as vLLM and SGLang do. It reads a `vision_config.patch_size` that
  `config.json` leaves out as 14 when `config.json` names no `AutoConfig`, and
  refuses it otherwise: the checkpoint's config class gives it no default. A
  `config.json` `image_token_index` (200025 when absent) or `image_token_id` other than
  the tokenizer's image id, or
  text other than a marker at the marker's id, is `InvalidInput`.

vLLM and SGLang size images with rules of their own, so their counts differ
from these on most sizes. SGLang follows `smart_resize` when the server sets an
image `max_pixels` and the image item sets no `max_long_side_pixel`. `tests/fixtures/mm_parity/parity/minimax-m3.md` gives each
difference. The `mm_parity` test replays the 36 cases of
`tests/fixtures/mm_parity/minimax-m3.json` from image sizes, and
`tests/model_dir_resolution.rs` resolves
`tests/fixtures/minimax_m3/checkpoint.json`.

## 20. Roadmap

The crate implements and golden-tests the image pipeline end to end
for `models::qwen_vl`, `models::glm5_next` and `models::pixtral`. For video
it decodes to frames and has the request arithmetic; no family turns the
frames into tensors yet:

- `video_decode` (feature `video-decode`, §2.4): MP4 / WebM / Matroska
  demuxing; H.264, HEVC, VP9 and AV1 through NVDEC, VP8 and VP9 on the CPU
  through libvpx when NVDEC cannot (both loaded at runtime; 64-bit Linux).
  `decode_frames` keeps the frames the caller names and resizes each to the
  size a `video_decode::Fit` gives. The decoder itself knows no model.
- `video`: per-request options. `VideoOptions` (the request keys `fps`,
  `max_frames` and `num_frames`) and `resolve_num_frames`
  give the frame count, and `video::sample::plan_frames` gives the frames of a
  model's `FrameRule`; `VideoPixelBudget` (`total_pixels`,
  `max_pixels_per_frame`, specific to this crate) carries pixel budgets.
- `models::qwen_vl::Qwen3VlVideo`: Qwen3-VL video sizing, read from the
  model's `video_preprocessor_config.json` (`Qwen3VLVideoProcessor`, or
  Cosmos3-Edge's `Cosmos3EdgeVideoProcessor`), and `smart_video_resize`,
  golden-tested against HF's own function.

What remains:

1. **`fetch`** — the trusted-source compatibility helper (`fetch_bytes*`) is
   still a stub: it has signatures only, and every call returns
   `MmError::Unsupported`. The protected `MediaFetcher` in the same module is
   implemented.
2. **Video families** — temporal patchify, timestamp layouts and video
   M-RoPE on decoded frames (`models::qwen_vl` first).
3. **Family coverage** — GLM-5.3-Flash has image and video preprocessing and
   metadata-only image planning (§6), DeepSeek-V4.1 has image preprocessing
   (§5), Kimi-K3 and Kimi-K2.5 have image preprocessing (§7),
   Mistral Large 4 has image preprocessing (§9), Inkling and Inkling 2 have
   image preprocessing (§11), Qwen3-Omni has image preprocessing through
   `models::qwen_vl` (§2), LLaVA-1.5 has image preprocessing (§12), Llama 4
   has image preprocessing (§13), Phi-3-Vision and Phi-3.5-Vision have image
   preprocessing (§14), LLaVA-NeXT has image preprocessing and
   metadata-only image counts (§15), Gemma 4 has image and video
   preprocessing (§16), HY4-VL has image and video preprocessing (§17),
   Step3-VL has image preprocessing and metadata-only image counts (§18), and
   MiniMax-M3 has metadata-only image counts (§19).

### Video and audio: planned layout

#### Experimental Qwen3-ASR profile

With the `audio` feature, select `qwen3_asr` using a typed `Qwen3AsrSpec`
or the existing JSON spec with `audio_token_id`, `audio_start_id` and
`audio_end_id` taken from the checkpoint. The profile downmixes stereo and
resamples to 16 kHz before computing Whisper features and
`feature_attention_mask`. Consumers that require strict PCM16 WAV can use
`audio::decode::decode_wav_pcm16` with `audio-decode` before processing.

Short clips are padded to 30 seconds; longer clips retain their frames
within the waveform and feature caps. For token accounting the profile
matches Hugging Face's complete 10 ms frames, with one frame kept for a
nonempty sub-hop clip. For example, 160,096 samples count as 130 tokens,
rather than 131 under the prior SGLang ceil convention.

As in [#607](https://github.com/ai-dynamo/frontend-crates/issues/607), metadata
planning and decoded media processing share the token count and prompt layout.
`num_media_tokens` and `layout_from_metadata` need the sample count, rate and
prompt IDs. The engine supplies decoded PCM to compute features and positions.
The family is experimental and requires explicit selection. Automatic checkpoint
resolution remains reserved for profiles that meet the bit-exact reference bar.

```
src/
  image/                 as today
  video.rs               as today: request options, frame count, pixel budgets
  video/
    sample.rs            sampling policies (GLM fps windows today, Qwen
                         smart_nframes next) — pure index math, no decoders
  audio/                 (feature `audio`)
    decode.rs            implemented: bounded source-rate PCM decode (symphonia)
    waveform.rs          implemented: mono/rate/length policy and planning
    features.rs          implemented: configurable STFT + log-mel (realfft)
  models/
    qwen_vl/             grows into a directory when its video path lands
      mod.rs             image path + spec + registry glue
      video.rs           temporal patchify, timestamp layouts, video M-RoPE
```
