<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# dynamo-multimodal

Shared multimodal preprocessing for LLM inference routers and engines. Each
kernel and model family mirrors a named Python implementation, most of them
bit for bit. [`tests/fixtures/mm_parity/PARITY.md`](tests/fixtures/mm_parity/PARITY.md)
lists the image families that have a parity table, and their known gaps. Each
model page in `parity/` names the reference that the family matches.
`tests/muse_spark_golden.rs` checks Muse Spark, which has no parity table.

## Boundary

The crate holds what Hugging Face ships, plus what a router and an engine
must compute identically: the spec from the HF config files, the token counts
without pixels, and the content hashes. If the two sides compute these
differently, the routing keys and the token accounting diverge.
`registry::spec_from_model_dir` reads only the model directory, so a router
and an engine that resolve the same directory get the same spec. The engine's
driver (for SGLang, its `sglang-mm` adapter) owns fetching, hashing, caps and
the failure contract.

One trait, `MmFamilyProcessor`, carries the family contract. A router and an
engine call different methods and get the spec from different sources:

```
              config dir or resolved spec
                          |
                registry::build_processor
                          |
               Box<dyn MmFamilyProcessor>
          +---------------+----------------+
          |                                |
  router: token counts,            engine: decode, pixels,
  layout from sizes, hashes        prompt layout, positions
```

## Cargo features

| feature | default | adds |
| --- | --- | --- |
| `parallel` | on | rayon; kernels run inline until `execution::init_pool` arms the crate pool |
| `fetch` | off | `fetch::MediaFetcher`, a protected fetcher for untrusted http(s) and data: URLs. The trusted-source `fetch_bytes*` helpers are stubs that return `Unsupported` |
| `video-decode` | off | `video_decode`: MP4, WebM and Matroska to RGB frames through NVDEC or libvpx, both loaded at runtime. 64-bit Linux only |
| `audio` | off | experimental PCM, waveform and log-mel building blocks |
| `audio-decode` | off | `audio`, plus WAV, FLAC, MP3 and Ogg Vorbis decoding |

## API by consumer

The rustdoc examples on `DeepseekV41Processor`, `Glm5NextProcessor`,
`PixtralProcessor`, `NemotronVlProcessor`, `LlavaProcessor`,
`LlavaNextProcessor`, `Gemma4Processor`, `MuseSparkProcessor` and
`InklingProcessor` are doctests. Each one goes from image sizes to expanded
prompt ids.

### Router: token accounting and hashing

1. At boot: `registry::spec_from_model_dir`, then `registry::build_processor`.
2. For each media part: fetch untrusted media with `fetch::MediaFetcher::fetch`
   or with your own protected fetcher.
3. For each image: `content_hash_canonical_image` on the decoded image gives
   the cache key, and `image::decode::dimensions` reads the size from the
   header.
4. For each request: `num_media_tokens` for each item, or
   `layout_from_metadata` for the prompt.

The router picks an engine by prefix-cache affinity (the hashes) and by the
expanded prompt length (the token counts). The hashes go to the engine as
`mm_hashes`, and the engine uses them unchanged.

### Engine: the pixel path

At boot, the engine reads `ProcessorSpec::model_facts` of its spec: the
position scheme, the token ids of the expanded prompt, and the code that
selects the resize kernel. Use these facts in place of a table per family.
`capabilities().tensors()` of the built processor is false when it only
counts tokens; `process_items` then returns `Unsupported`.
`image::mirrors_pillow` with the engine's `PIL.__version__` tells whether the
crate gives the pixels of that Pillow release.

For each request, the driver calls `rewrite_prompt`, then `decode_image`,
`process_items`, `layout_with_text`, `token_layout::apply_layout` and
`positions_with_features`. For images, the `replay` function of
`tests/mm_parity.rs` runs the same calls from `decode_image` on, with `layout`
and `positions`. The engine scatters the
embeddings of each item into its `feature_ranges` and feeds `positions` to
the rotary path of the model.

A host that loads a non-default image processor class (for example SGLang
with `--image-processor-backend pil`) calls `ProcessorSpec::with_resampler`
with the kernel that `registry::image_processor_resampler` gives for the name
of that class.

A worker that applies EXIF orientation pairs
`image::decode::dimensions_exif_transposed` for token counts with
`decode_rgb_exif_transposed` for pixels. Hashing and forwarding use the
original bytes. The 1 MiB cap on PNG EXIF text profiles applies to tEXt and
zTXt. For plain tEXt, it is stricter than Pillow.

`Resample::AtenF32BilinearAvx2` and `Resample::AtenF32Bicubic` match the AVX2
and AVX-512 CPU dispatch of torch 2.14.1 on offline sweeps of 43 and 45 sizes
(upscales, and integer and non-integer downscales), for outputs at least 2
pixels wide. The bilinear kernel also needs a downscale below 1,000,000x. The
tests in this repo pin only a few of these sizes.

### Video (feature `video-decode`)

For each video: `Video::open`, `video::resolve_num_frames` with the request
options, the frame indices (`video_decode::sample_indices` or the model's
rule), then `Video::decode` with an optional `Fit`. `video::sample` has
GLM's fps sampling.

NVDEC decodes on CUDA device 0: the first device that `CUDA_VISIBLE_DEVICES`
leaves, in CUDA's order. That order puts the fastest device first unless
`CUDA_DEVICE_ORDER=PCI_BUS_ID`, so device 0 is not always GPU 0 of
`nvidia-smi`. VP8 always decodes on the CPU through libvpx. VP9 also decodes
there when NVDEC returns `Unsupported` (no driver library, no GPU, or a codec
or size that the GPU does not have). Other NVDEC errors stop the decode.

NVDEC needs the driver's `libnvcuvid.so.1`. In a container,
`NVIDIA_DRIVER_CAPABILITIES` must include `video`. The NVIDIA Container
Toolkit default is `compute,utility`, so set
`-e NVIDIA_DRIVER_CAPABILITIES=compute,utility,video`.

Idle NVDEC decoders hold more GPU memory than their surfaces. Two idle
8192x4320 HEVC decoders hold 1.1 GiB on an RTX 6000 Ada.

### Audio (feature `audio`, experimental)

A model adapter owns the feature-token counts, chunking, special tokens,
prompt layout and model tensors. Mel frames are not LLM tokens.
`WaveformConfig` and `LogMelConfig` are kernel policies. They are not a
second checkpoint resolver beside the planned family resolver
([#607](https://github.com/ai-dynamo/frontend-crates/issues/607)). No
feature-extractor default fits all models, so the caller supplies the
numerical policy. Model-level reference checks and engine end-to-end checks
are not done yet.

Select the experimental `qwen3_asr` family explicitly. The registry does not
resolve it from a checkpoint: automatic resolution is only for profiles that
meet the bit-exact reference bar.

## Families

This section gives only what a host must do and what the crate does not
mirror. `PARITY.md` gives the parity of each family that has a table.

### Qwen-VL

- Video ids and positions are bit-exact only when a special token comes before
  each video placeholder, as Qwen's chat template writes it.
- A router lays out a video prompt without pixels with
  `QwenVlProcessor::video_layout`. It takes each video's decoded size, the
  source indices of its sampled frames, the source fps, and the host's
  `TextEncoder` for the timestamp text.

### DeepSeek-V4.1

Adjacent images keep separate item offsets, also when their repeated ids form
one run. Pass these offsets to the workers. Do not find the items again by a
scan of the token ids.

### GLM-5.3-Flash

- vLLM, SGLang and TensorRT-LLM take `image_grid_thw` from the HF image
  processor, so a router and a worker that use this planner agree.
- Video mirrors SGLang's GLM processor, because SGLang is the engine that
  consumes it. HF's `Glm5NextProcessor` letterboxes each frame with another
  resize kernel, so its pixels differ from SGLang's.
- SGLang reads the frame count and fps from torchcodec. Give
  `video::sample::glm_frame_indices` the `VideoInfo::frame_count` and
  `VideoInfo::average_fps` (not `fps`), and give the same fps to
  `DecodedMedia::Video`.
- A cache of processed video items must also key on the number of videos in
  the request.
- SGLang's request fields `fps`, `max_frames`, `max_tokens_per_frame` and
  `max_image_tokens` are not inputs: the spec values apply. Refuse a request
  that sets them.
- The checkpoint's `config.json` has no `mrope_section`, so the model reads
  1-D positions for images and video.

### Kimi-K3 and K3.1

- Build `size_tokens` with the model's tokenizer. The consumer owns the rule
  of that table. The crate checks only its shape.
- Give `apply_layout` the `Feature` counts (the pad run). With pixels, that
  is `feature_token_count`. `feature_ranges` is the pad run, which SGLang
  calls the item offset. `offsets` also cover the size header and the end
  token.
- Pillow before 12.2 gives other pixels for an image taller than 100 times its
  width.
- SGLang's GPU path, the default on a CUDA host, is not mirrored. It uses
  float bicubic, straight alpha and a one-step f32 normalize.

What the decode claims rest on:

- JPEG and WebP are bit-exact. Both sides decode JPEG with libjpeg-turbo, and
  WebP with libwebp 1.6.0 (frame 1 as the demuxer cuts it out).
- PNG, BMP and GIF: the gate refuses each form known to differ from Pillow.
  Review sweeps outside this repo found no other form (2,050 generated files
  in the last round; 194 + 2,461 generated files and 3,137 host files before
  it). A form that is not known decodes with other pixels and no error.
- In each difference found so far, the decoded size was right, so the grid,
  the token counts and the prompt span were right.
- The shared decoders return `InvalidInput` for five forms that Pillow
  decodes (review sweeps found them; no fixture holds them): an OS/2 v2 BMP, a
  32-bit BITFIELDS BMP with all-zero masks, a lossless
  grayscale JPEG, a JPEG that makes libjpeg warn, and a WebP whose VP8X flags
  announce an EXIF or XMP chunk that it does not have.
- Not covered: a file that breaks its format's rules can decode with other
  pixels and no error, for example a PNG tRNS chunk after IDAT, before PLTE,
  longer than PLTE, repeated, or with a non-zero high byte. The crate also
  decodes some files that Pillow rejects, such as a 32-bit BMP with masks
  outside Pillow's list or a PNG text chunk with the keyword `transparency`.
  The reference gives no pixels for them.

### Kimi-K2.5 and K2.6

Three refusals of the Kimi-K3 gate concern only alpha: tRNS on low-bit gray,
the palette tRNS form, and a GIF with more than one Graphic Control Extension.
K2.5 drops alpha but keeps these refusals, so it refuses some images that it
could serve.

### Nemotron 3.5 Super VL

- SGLang's processor and the checkpoint's HF remote code do not agree for this
  model, so the spec field `sizing` names the reference.
- A consumer that routes to SGLang sets `sizing = NemotronVlSizing::Sglang`
  and `max_model_len` to SGLang's `--context-length` before
  `build_processor`.
- `hf` sizing sizes each image alone. vLLM uses the same formula, then
  shrinks the images of a request toward its budget. For 3 images of
  1920x1080 at `max_model_len` 4096, vLLM 0.34.0 gives 1323 tokens each, and
  `hf` sizing gives 2040.
- `offsets` from `apply_layout` span `<img>` to `</img>`. The item offsets
  of SGLang are the `<image>` run, which is `feature_ranges`.
- `sglang` sizing mirrors SGLang for a prompt of token ids. SGLang's Python
  chat serving sends text, and SGLang then counts the text tokens with
  `<image>` removed. The counts can differ (31 ids and 30 text tokens). When
  the budget binds, the tiles differ too. In a measurement outside the tests,
  `--context-length 2078` with 2 images of 1024x1024 gave 961 tokens each
  from ids and 1024 from text.
- SGLang turns off Pillow's decompression-bomb limit for this model. The crate
  applies the `DecodeLimits` of the driver. GIF has no allocation budget of
  its own: only the `DecodeLimits` bound its canvas.

Video:

- The host samples the frames (model card: 2 fps, up to 256 frames; SGLang:
  2 fps, up to 128) and passes their source indices and the source fps.
- For `sglang` sizing, pass torchcodec's `average_fps`
  (`VideoInfo::average_fps`). A small fps difference changes
  `int(1000 / fps)` and so every timestamp.
- The host's `TextEncoder` encodes each frame label with the newline before
  it. The ids equal the references' when newlines surround the placeholder,
  as the chat template writes them.
- For `sglang` sizing, set `video.target_num_patches` to the value that
  SGLang resolves (0 for these checkpoints).
- With EVS, the SGLang engine then prunes the features and moves the
  `<image>` runs between groups. For that step it needs the expanded ids and,
  for each video, the group count and the frame height and width in feature
  tokens.

### Nemotron 3 Nano Omni

- `models::nemotron_vl` serves the images of
  `NemotronH_Nano_Omni_Reasoning_V3` (BF16, FP8 and NVFP4) as vLLM 0.34.0
  sizes them (`sizing = vllm`): the images of a request shrink together
  toward `max_model_len - 4` tokens.
- `spec_from_model_dir` sets `max_model_len` to vLLM's default
  `--max-model-len`, `llm_config.max_position_embeddings`. A consumer that
  starts vLLM with `--max-model-len` sets the field to the same value.
- vLLM 0.34.0 counts no text in the budget. To mirror a budget that counts
  text, as Dynamo's in-tree counter does, lower `max_model_len` by the text
  tokens.
- `num_media_tokens` and `process_items` return `Unsupported`. A router
  calls `layout_from_metadata` or `NemotronVlProcessor::plan_images`.
- vLLM's processor cache runs the processor only on the images that miss the
  cache, so fewer images can share the budget. The crate mirrors a request
  where every image misses the cache.
- Not mirrored: video, audio, and vLLM's InternVL tile path, which a
  checkpoint without `vision_config.args.min_num_patches` takes.

### Mistral Large 4 (Pixtral)

- An engine runs this pipeline when it serves the checkpoint with the HF
  tokenizer, which is SGLang's default mode.
- Each item keeps its own size, which equals its crop of HF's padded batch.
- HF's `_get_num_multimodal_tokens` misreads an image 1 or 3 pixels high.
  This crate follows the processor call.
- Not mirrored: the grid rule and pixels of mistral-common, which vLLM uses,
  and which SGLang uses under `--tokenizer-mode mistral`. The two rules give
  different grids for some oversized images (1600x408: 14 rows here, 15
  there). A router in front of such an engine must not use this family.
- A GPU resize gives the same sizes and ids, but other pixel values.
- No EXIF orientation: transformers' `load_image` applies it, and SGLang's
  Pixtral path does not.

### Muse Spark Omni

- Transformers has no `MuseSparkProcessor`, and the
  `MuseGlimmerImageProcessor` that the checkpoint names sizes differently, so
  SGLang is the reference. Both SGLang image backends resize with Lanczos.
- SGLang's text placeholders `<image>`, `<video>` and `<audio>` in a raw
  prompt are `InvalidInput`, though SGLang expands them. The chat template
  writes `<|patch|>`, `<|video|>` and `<|audio|>` instead. A media token with
  no item is `InvalidInput` too, where SGLang leaves the placeholder as text.
- SGLang's optional GPU resize gives other pixel values. Pillow 12.1 and 13
  order the two Lanczos passes differently from the mirrored Pillow 12.2 and
  12.3, so pixels differ for some sizes. SGLang's default backend loads its
  own Rust Lanczos when it can. Like Pillow 12.1, that copy always runs the
  width pass first, so a shrinking image taller than 100 times its width
  gets other pixels.

Video:

- The host decodes the frames that `MuseSparkVideoSpec::frame_indices` picks
  from the source frame count and average fps, and passes them in whole
  clips. When the host sends decoded frames, SGLang samples them a second
  time; this crate does not.
- The pick matches PyTorch's AVX2 and AVX-512 CPU kernels. With
  `ATEN_CPU_CAPABILITY=default`, PyTorch can pick a neighboring frame.
- The host's `TextEncoder` encodes the timestamp text of each clip in
  `layout_with_text`.

Audio:

- The host resamples audio to 24 kHz (`MuseSparkAudioSpec::SAMPLE_RATE`).
  `process_item` and `num_media_tokens` refuse other rates.
- `process_item` averages at most 4 channels, as torch's `mean(dim=0)` does.
  Downmix more channels before the call.
- SGLang's loaders decode to 24 kHz mono with FFmpeg. `audio::waveform`
  resamples with rubato, and FFmpeg's downmix weights each channel by its
  layout, so a host that resamples or downmixes another way gives other
  samples.

### Inkling

- The family serves `inkling_mm_model` (Inkling, Inkling-Small). Inkling 2
  has another processor, which this family does not mirror.
- transformers' `InklingImageProcessor` gives other values: no rescale by
  default, bicubic, EXIF orientation and float32 output. The reference is
  SGLang.

### LLaVA-1.5

- `decode_image` applies the EXIF orientation, as transformers'
  `load_image` does. An engine that decodes without it gets other pixels for
  a rotated photo, with the same token count.
- Not mirrored: `LlavaImageProcessor` (pad to a square) and other vision
  towers.

### LLaVA-NeXT

- `decode_image` applies the EXIF orientation, as for LLaVA-1.5.
- `num_media_tokens` needs only the width and height. On an offline sweep of
  4,900 sizes from 1 to 32,768 pixels a side, it equals HF's
  `_get_num_multimodal_tokens` (transformers 5.19.0).
- Each image is one `[1 + tiles, 3, 336, 336]` item. HF pads a batch with
  zero tiles, and the model drops them.
- Not mirrored: a request override of the size or the pinpoints, which
  changes HF's tiles but not its count; the `full` feature strategy, whose
  features `LlavaNextModel` cannot pack into tiles; and vision towers other
  than CLIP.

### Phi-3-Vision and Phi-3.5-Vision

- In `input_ids`, tag image `k` as the id `-k`, as the remote code writes it.
  The layout repeats each tag once per feature. vLLM writes `image_token_id`
  at these positions instead.
- The tags must run `-1`, `-2`, ... once each, in order. A tag that repeats
  or comes out of order is `InvalidInput`, though the remote code accepts it.
- `decode_image` applies the EXIF orientation, as transformers' `load_image`
  does.
- The global view sums its taps as torch's AVX2 and AVX-512 CPU dispatch does.
  The DEFAULT dispatch can move a value by one ulp.
- An image that resizes to a side of 0 pixels (3080x1) is `InvalidInput`, as
  in the pixel paths of HF and vLLM. HF's
  `calc_num_image_tokens_from_image_size` counts it; `num_media_tokens`
  refuses it.

### Gemma 4

- The family serves `gemma4` (Gemma 4 31B, 26B-A4B, E2B and E4B) and
  `gemma4_unified` (Gemma 4 12B). `gemma4_unified` has no PIL backend, in HF
  or in the crate.
- The spec fixes the image budget `max_soft_tokens` (70, 140, 280, 560 or
  1120). A host that serves another budget, such as vLLM with
  `--mm-processor-kwargs '{"max_soft_tokens": 560}'`, builds the spec with
  that value.
- `process_item` gives the aux tensor `image_position_ids` beside the
  patches. vLLM names it `pixel_position_ids`.
- `decode_image` applies the EXIF orientation, as transformers' `load_image`
  does.
- Not mirrored: video and audio. The resolver accepts the `video_processor`
  and `feature_extractor` entries of `processor_config.json`, but reads only
  the image processor.

## Testing

CI has no HF processors or checkpoints, so committed tables drive the tests.
For the image families with a table, `tests/mm_parity.rs` compares every output field bit
for bit with the target of each table, apart from the known gaps. Each page in
`tests/fixtures/mm_parity/parity/` gives the provenance of its table, and
`generate.py --help` there gives the regeneration commands. To add a family,
follow the `Multimodal` section of the root `AGENTS.md`.

`tests/fixtures/deepseek_v41/generate.py --check` and
`tests/fixtures/glm5_next/generate.py --check` check the geometry fixtures.
CI does not run them. Most of their settings are test inputs, not model
defaults.

A systematic pixel skew reads as fluent model output. Only an accuracy
benchmark catches it end to end.
