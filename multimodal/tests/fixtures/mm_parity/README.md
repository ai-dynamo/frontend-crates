# Multimodal parity tables

Each `<model>.json` records, for a set of cases, what the checkpoint's own
Hugging Face processor returns (the baseline) and how each other framework
compares with it. `tests/mm_parity.rs` replays every table through the
public API (`processor_from_spec`, `decode_image`, `process_items`, `layout`,
`apply_layout`, `positions`) and compares the crate, bit for bit, with the
output of the column that the table's `target` key names. `generate.py` is the
one driver that writes the tables; it reads images only by name from
`images/`. `report.py` writes `PARITY.md`, an index with one row per model,
and one page per model in `parity/`, which gives one sentence from `notes/`
for each difference (see "The report").

| Table | Baseline | `target` | Provenance |
|---|---|---|---|
| `glm-5.3-flash.json` | `Glm5NextProcessor` of `zai-org/GLM-5.3-Flash` | `sglang` | SGLang's values of every case are byte-identical to `rust/sglang-processor/tests/fixtures/mm_parity/glm-5.3-flash.json` of SGLang PR #46563 at `916577f5`. `generate.py` reproduces them at SGLang `a2ffd21469`. `zai-org/GLM-5.4@e123c583` (`model_type: glm_loop`) ships the same `processor_config.json` and `tokenizer.json` (equal SHA-256) and resolves to the same image spec. The framework version that `../glm5_next_video/glm_loop_pad/case.json` records, with Pillow 13.0.0, gives the same values on it in all 26 cases, M-RoPE included. The GLM-5.4 model reads these M-RoPE positions. |
| `inkling-small.json` | `InklingProcessor` of `thinkingmachines/Inkling-Small` | `sglang` | Recorded at SGLang `a8f2d96a8f` (main). The `sglang` column runs the default sglang-mm kernel; its PIL and numba path (`SGLANG_INKLING_RS_MM_PREPROCESS=0`) gives the same table. The `vllm` and `llm-multimodal` columns are not run. `families/inkling.py` also writes `tests/fixtures/inkling/checkpoint.json` for `tests/inkling_planning.rs`. The `config.json` of `thinkingmachines/Inkling` differs only in `vision_config.decoder_dmodel`, which the resolver reads only as set or unset, so it resolves to the same spec. |
| `inkling-2-mini.json` | `Inkling2Processor` of `thinkingmachines/Inkling-2-Mini`, torchvision (its only backend), with rescale and normalize off and each case's `size` override | `vllm` | Generated on corpus images (transformers 5.27.0, Pillow 12.3.0). The `vllm` column runs vLLM 0.35.0 on the CPU with Pillow 12.3.0. Its `vllm/models/inkling2/processing.py` decodes bytes as the one at `ff8efcd57bd2` does; vLLM `4e3463c87` has no Inkling 2 processor. vLLM ignores a request's `size`, so the override cases give the crate the checkpoint's 40 x 40 cells. `thinkingmachines/Inkling-2-Small@885d78bf` (`model_type: inkling2`) resolves to the same spec and gives the same `hf` and `vllm` values on all 84 cases. The `sglang` and `llm-multimodal` columns are not run. `families/inkling2.py` also writes `tests/fixtures/inkling2/checkpoint.json` for `tests/inkling2_planning.rs` and `tests/model_dir_resolution.rs`. |
| `kimi-k3.json` | `KimiK3Processor` (remote code) of `moonshotai/Kimi-K3`, with each case's `media_proc_cfg` overrides | `sglang` | Each value is byte-identical to the former `tests/fixtures/kimi_k3/cases.json`, but for the cases of `transparent_56x56.gif`, `rgba_bitfields_56x56.bmp` and `truncated_96x80.png`, which are other files than the former ones, and for the case `gray16_40x30.png one patch`, which is new. Kimi-K3.1-Pro gives the same cases; `../kimi_k3/generate.py` checks it. |
| `kimi-k2.5.json` | `KimiK25Processor` (remote code) of `moonshotai/Kimi-K2.5`, with each case's `media_proc_cfg` overrides | `hf` | Recorded on corpus images (transformers 5.19.0, Pillow 12.3.0, the checkpoint's PIL code). `moonshotai/Kimi-K2.6` ships byte-identical processor files and `tiktoken.model`, and its tokenizer gives the same ids for the table's prompts. |
| `deepseek-v4.1-flash.json` | `prepare_vl_inputs` of `inference/image_processor.py` in `deepseek-ai/DeepSeek-V4.1-Flash`, the checkpoint's own code (transformers has no class for it), with each case's `vision_*` overrides | `hf` | Regenerated on corpus images. SGLang's `DeepseekV41ImageProcessor` (PIL backend) gives the same values on every case that both accept. |
| `nemotron-3.5-super-vl.json` | `NemotronH_Omni_Reasoning_V3Processor`, the remote code of `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16` (`trust_remote_code`), with the image processor's `max_model_len` set to the case's `context_length` | `sglang` | SGLang's values of the 26 cases on the former inputs of `tests/fixtures/nemotron_vl/` (SGLang `a2ffd21469`) are byte-identical to that fixture. The other 7 cases use corpus images in place of generated ones, so their values are regenerated. `families/nemotron_vl.py` also writes `tests/fixtures/nemotron_vl/sizes.json`, the sizes-only SGLang requests and sweeps of `tests/nemotron_vl_planning.rs`. |
| `nemotron-3-nano-omni.json` | `NemotronH_Nano_Omni_Reasoning_V3Processor`, the remote code of `nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16` (`trust_remote_code`), with the image processor's `max_model_len` set to the case's `context_length` | `vllm` | Recorded with vLLM 0.34.0, the release that Dynamo serves this model on, where the other tables use `4e3463c87`, and with the driver's Pillow 12.3.0 in place of the 13.0.0 that vLLM 0.34.0 requires; with 13.0.0 it gave the same values on all 36 cases. A feature is one image's `pixel_values_flat` as vLLM's model reads it, `[(H/16)*(W/16), 768]`, and the `hf` column rearranges HF's tile the same way. vLLM rounds the pixels to the bfloat16 of the checkpoint's `config.dtype`, which the worker's `ModelConfig(dtype="float32")` does not change. The FP8 and NVFP4 checkpoints have the same `config.json` geometry and tokenizer, so they resolve to the same spec; their HF processor is an InternVL tile path that vLLM does not run. The `sglang` and `llm-multimodal` columns are not run. The table `nano_omni` of `families/nemotron_vl.py` also writes `tests/fixtures/nemotron_vl/nano_omni_sizes.json`, vLLM's tiler on sizes alone, for `tests/nemotron_vl_planning.rs`. |
| `../nemotron_vl_video/vllm_nano_omni_video.json` | the same remote code, videos, one per prompt (`hf`) | `vllm_cpu_normalize` | Recorded by `generate_vllm_video.py` there with vLLM 0.35.0 on the CPU (torch 2.14.0, AVX2). The target is vLLM's `MultiModalProcessor.apply` with `mm_device_do_normalize=False`, which vLLM's Rust frontend sets, so the frames are bfloat16. The `vllm` column keeps vLLM's default, uint8 frames that the model normalizes on the device. It is not an `mm_parity` table: `tests/nemotron_omni_video.rs` replays it, and `generate_vllm_video.py --crate` records its `dynamo-multimodal` column. |
| `qwen2-vl.json` | `Qwen2VLProcessor` of `Qwen/Qwen2-VL-2B-Instruct`, with each case's pixel bounds and its ids mapped (`ID_MAP`) | `hf` | Each digest is the SHA-256 of the former `tests/fixtures/qwen_vl/` golden file (transformers 5.12.1). `aten_upscale` uses `rgb_40x40.png` from `aten_multi`, so its pixel values are regenerated. |
| `qwen3-omni.json` | `Qwen3OmniMoeProcessor` of `Qwen/Qwen3-Omni-30B-A3B-Instruct`, images only, with each case's pixel bounds | `hf` | Regenerated on corpus images at revision `26291f79` (transformers 5.19.0, Pillow 12.3.0, `torchvision` backend). The M-RoPE values come from the thinker's `get_rope_index` on the meta device. The table has only the `hf` column. |
| `phi-3.5-vision.json` | The remote-code `Phi3VProcessor` of `microsoft/Phi-3.5-vision-instruct`, through `ADAPTERS["hf"]` | `hf` | Generated on corpus images (transformers 5.19.0, torch 2.14.1 on its AVX2 CPU dispatch). `microsoft/Phi-3-vision-128k-instruct` ships the same image processor code with 16 crops; the table's 16-crop cases cover that setting. |
| `llava-1.5.json` | `LlavaProcessor` of `llava-hf/llava-1.5-7b-hf`, both image backends | `hf` | Generated on corpus images (transformers 5.19.0). `llava-hf/llava-1.5-13b-hf@5dda2880` ships the same `preprocessor_config.json`, `processor_config.json` and tokenizer files (equal SHA-256), so the table holds for it. |
| `llama-4-scout.json` | `Llama4Processor` of `meta-llama/Llama-4-Scout-17B-16E-Instruct`, torchvision (its only backend), through `ADAPTERS["hf"]` | `hf` | Generated on corpus images (transformers 5.19.0, torch 2.14.1). The features are bfloat16. |
| `llava-v1.6-mistral-7b.json` | `LlavaNextProcessor` of `llava-hf/llava-v1.6-mistral-7b-hf`, both image backends | `hf` | Generated on corpus images (transformers 5.19.0). `llava-hf/llava-v1.6-vicuna-7b-hf@c916e6cd` ships the same `preprocessor_config.json` and `processor_config.json` (equal SHA-256) and the same `config.json` knobs, so it resolves to the same spec; its tokenizer is another one, so the ids do not hold for it. `llava-hf/llava-v1.6-34b-hf@84e4488f` resolves to the same spec with `image_token_id` 64000. |
| `mistral-large-4.json` | `PixtralProcessor` of `mistralai/Mistral-Large-4-1T-A52B`, both image backends | `hf` | Regenerated on corpus images from the former `tests/fixtures/pixtral/` cases (transformers 5.19.0). The HF adapter gives that fixture's values on its own inputs, except the EXIF image: `load_image` applies the orientation, which the former loader did not. The `vllm` column runs vLLM's HF `PixtralProcessor` path; vLLM's mistral-common mode, which gives other grids for some sizes, is not in the table. |
| `gemma-4-31B-it.json` | `Gemma4Processor` of `google/gemma-4-31B-it`, both image backends, through `ADAPTERS["hf"]`, with each case's `max_soft_tokens` | `hf` | Generated on corpus images (transformers 5.19.0, torch 2.14.1). `google/gemma-4-31B`, `google/gemma-4-26B-A4B`, `google/gemma-4-26B-A4B-it`, `google/gemma-4-E2B`, `google/gemma-4-E4B` and their `-it` checkpoints ship the same `processor_config.json` (equal SHA-256) and the same image, start and end token ids in `config.json`, resolve to the same spec, and give the same HF values on all 59 cases. |
| `gemma-4-12B.json` | `Gemma4UnifiedProcessor` of `google/gemma-4-12B`, torchvision (its only backend), through `ADAPTERS["hf"]`, with each case's `max_soft_tokens` | `hf` | Generated on corpus images (transformers 5.19.0, torch 2.14.1). The cases are those of `gemma-4-31B-it.json` without the PIL cases. `google/gemma-4-12B-it` ships the same `processor_config.json` (equal SHA-256) and token ids in `config.json`, resolves to the same spec, and gives the same HF values on all 49 cases. |
| `hy4.json` | `HYV4VLProcessor` of `tencent/Hy4`, both image backends, through `ADAPTERS["hf"]`, with each case's `size` or pixel keys | `vllm` | Generated on corpus images at revision `d5189e50` (transformers 5.27.0, torch 2.14.1, Pillow 12.3.0). The M-RoPE values come from `HYV4VLModel.get_rope_index` on the meta device. The `vllm` column runs vLLM 0.35.0 on the CPU with the checkpoint's model classes, and with Pillow 12.3.0 in place of the 13.0.0 that vLLM 0.35.0 requires; with 13.0.0 it gives the same values on the 62 cases that both ran. vLLM ignores a request's `size` and the PIL backend, so those cases give the crate the checkpoint's bounds and the torchvision resize. The `TRANSPARENCY` cases cover each PNG color type and a GIF, and the `GATED` cases the forms that the crate refuses as `decode_native` does. `../hy_v4_vl/` holds the checkpoint's `processor_config.json` and its `config.json` cut to the token ids and the `vision_config` keys that the resolver reads. The video path has no table: `../hy_v4_vl_video/generate.py` records vLLM 0.35.0 and transformers 5.27.0 on 26 clips of the same checkpoint for `tests/hy_v4_vl_video_golden.rs`. |
| `step3.json` | The remote-code `Step3VLProcessor` of `stepfun-ai/step3`, through `ADAPTERS["hf"]` | `hf` | Generated on corpus images (transformers 5.19.0, torch 2.14.1 on its AVX2 CPU dispatch, Pillow 12.3.0). `stepfun-ai/Step-3.7-Flash@5f624407` and `stepfun-ai/Step3-VL-10B@5026053b` run their own copies of the processor. With their own chat templates and token ids, each gives the same pixel values, crop counts and newline flags on all 37 cases, and the crate gives the same ids and pixel values. The `vllm` column differs on the 7 transparent images, which vLLM's loader composites onto white, on the two 728-pixel images (see `step-3.7-flash.json`), and on one of the corpus stretches, because it runs Pillow 13.0.0, whose bilinear filter gives other bytes. |
| `decode_channels.json` | `channels(Image.open(f))` of `decode_channels.py`: the image that Pillow loads, in one of the four pixel formats of `image::decode::decode_channels` | Pillow (the table has no framework column) | Recorded with Pillow 12.3.0 (its wheel's libjpeg-turbo 3.1.4.1, libwebp 1.6.0 and libtiff 4.7.1) and NumPy 2.3.5, on the files of `images/`, the image files of `../decode/` and the files of `decode_channels/`. See "The decode_channels table". |
| `step-3.7-flash.json` | The remote-code `Step3VLProcessor` of `stepfun-ai/Step-3.7-Flash`, through `ADAPTERS["hf"]` | `vllm` | The table `vllm` of `families/step3_vl.py`, whose crate spec sets `sizing = vllm`. The `vllm` column runs vLLM `4e3463c87` with Pillow 12.3.0 in place of 13.0.0, because the crate mirrors Pillow 12.2 and 12.3 (`image::PILLOW_VERSIONS`): its environment puts Pillow 12.3.0 ahead of the packages of the environment above. vLLM on `stepfun-ai/step3@e2d67fc9` and on `stepfun-ai/Step-5-Preview@364b3b03` gives the same pixel values, crop counts and newline flags on all 20 cases, and the crate gives the same with each checkpoint's ids. Step-5 ships no processor, so its `hf` column ran the one of `stepfun-ai/step3` with its own tokenizer. |
| `minimax-m3.json` | `MiniMaxVLProcessor`, the remote code of `MiniMaxAI/MiniMax-M3` (`trust_remote_code`), with each case's `max_pixels` | `hf` | Generated on corpus images (transformers 5.19.0). The crate has no pixel path for MiniMax-M3, so the table records offsets, and the replay plans from image sizes (`replay: metadata`). The `sglang` column ran SGLang `daba845f5e`, which loads transformers' own `MiniMaxM3VLProcessor`, so transformers 5.11 cannot run it. `MiniMaxAI/MiniMax-M3.1-Flash@ce7f4df8` gives the same HF values on all 36 cases. It and `MiniMaxAI/MiniMax-M3-MXFP8@d2be410f`, whose processor and tokenizer files are the same, resolve to the same spec. The `llm-multimodal` column is not run. `families/minimax_m3.py` also writes `tests/fixtures/minimax_m3/checkpoint.json` for `tests/model_dir_resolution.rs`. |

| `../file_types/hf.json` | Qwen3-VL and Qwen3-ASR `AutoProcessor` in upstream vLLM v0.35.0 | `hf` | `../file_types/generate.py` records decoded dimensions, patch grids and expanded Qwen3-VL token IDs (not pixel digests), plus Qwen3-ASR token counts, from both media corpora. `tests/media_file_types.rs` checks these values; upstream container runs require FFmpeg. |

## The image corpus

`images/` is the one image corpus of the crate's parity tests. Each file
tests one idea: a format, a mode, a transparency form, an EXIF form, or a
form whose decode is known to differ from Pillow. A file that SGLang's corpus
(`rust/sglang-processor/tests/fixtures/mm_parity/images/`) also has keeps
SGLang's name and bytes. Other names are `<idea>_<w>x<h>.<ext>`.

`corpus.py` builds every image except the files in its `COMMITTED` table.
The five inputs of the former Qwen-VL goldens (`rgb_300x200.png`,
`rgb_40x40.png`, `rgb_56x56.png`, `rgb_100x76.png`, `tall_10x1100.png`) have
no recorded recipe. The three `libvpx_filter_*_96x80.webp` files are bytes
that no Pillow option writes. These are VP8 key frames from libvpx
1.14.0 (`vpx_codec_encode` at quantizer 60 on a 96x80 picture, with a
region-of-interest map of 4 segments), in the simple RIFF container. The name
gives the filter levels of the segments before the loop-filter deltas: the
frame level plus the map's deltas (55 + [0, 12, -12, -63] for `below0`,
44 + [0, 5, 20, 63] for `above63`, 63 + [0, -10, -30, -63] for `in_range`).
`corpus.py` checks their SHA-256.

## The decode table

`decode.json` has one row per corpus image and one column per decode entry
point of the crate. `corpus.py` records each column from Pillow 12.3.0:

| column | Pillow's output |
| --- | --- |
| `decode_rgb` | `Image.open(f).convert("RGB")` |
| `decode_rgb_exif_transposed` | `ImageOps.exif_transpose(Image.open(f)).convert("RGB")` |
| `decode_rgb_smart` | SGLang's `smart_to_rgb(Image.open(f))` (GLM) |
| `decode_native` | `Image.open(f).convert("RGBA")` when the mode is not RGB and has an alpha band or a `transparency` entry, else `convert("RGB")`; no EXIF transpose (Kimi-K3) |

A cell is one of:

- `{"rgb_sha256" | "rgba_sha256", "width", "height"}`: Pillow's output. The
  crate must give the same pixels, channels and size. A `decode_native` cell
  also holds `mode`, the mode of `Image.open`. The crate's `exact_resize` must
  be false for `P`, `1`, `I;16`, `CMYK` and an `L` with a `transparency` entry, else true.
- `{"rejected": "<MmError kind>", "pillow_error"}`: both sides refuse. The
  crate must refuse with this kind.
- `{"rejected": "<MmError kind>", "known_gap"}`: Pillow decodes and the crate
  refuses with this kind, for the reason in `known_gap`.
- `{"rejected": "<MmError kind>", "known_gap", "rgb_sha256", "width", "height"}`:
  the crate decodes this format only when the build has the `image` crate's
  decoder for it. A workspace build has every `image` decoder, because another
  crate turns on the `image` default features. Without the decoder, the crate
  must refuse with this kind. With the decoder, the crate must give Pillow's
  pixels. `corpus.py` lists these cells in `DECODER_GAPS`.
- `{"diverges", "rgb_sha256", "width", "height"}`: the crate decodes other
  pixels than Pillow at Pillow's size, with no error, for the reason in
  `diverges`. The test fails when the crate starts to match Pillow: then remove
  the entry from `DIVERGES`. `decode_crate.json` holds the crate's own pixels
  for each such cell, and the test also fails when they change.
  `MM_DECODE_RECORD_CRATE=1 cargo test -p dynamo-multimodal --lib image::decode_table`
  records them.

`resize_rgba` rows hold Pillow's `resize(size, BICUBIC).convert("RGBA")` of an
RGBA or LA corpus image. Pillow resizes RGBA and LA premultiplied. The crate's
`image::resize::resize_rgba` must give the same bytes from the
`decode_native` pixels.

`corpus.py` never runs the crate. The crate's error kinds and the reasons are
in its `REJECTED`, `KNOWN_GAPS` and `DIVERGES` tables. The test
`image::decode_table` in `src/image/decode_table.rs` replays the table, and
fails when an image in `images/` has no row.

## The decode_channels table

`decode_channels.json` gates `image::decode::decode_channels`, the decode for
a host that hands the pixels to a worker. It has one row per file and two
columns, which `decode_channels.py` records from Pillow 12.3.0:

| column | Pillow's output | the crate's call |
| --- | --- | --- |
| `decode_channels` | `channels(Image.open(f))` | `DecodeOptions::default()` with `other_formats` set |
| `decode_channels_exif` | `channels(ImageOps.exif_transpose(Image.open(f)))` | the same with `exif: Some(ExifOptions::default())` |

`channels` is the rule of `decode_channels`, and the script is its one
definition. The loaded image keeps its bytes when its mode is one of the four
pixel formats, and takes a named Pillow conversion otherwise. The table's
`rules` key holds the rule of each mode, and a row holds its `mode` and its
`rule`:

| mode | format | Pillow expression |
| --- | --- | --- |
| `L`, `LA`, `RGB`, `RGBA` | `L8`, `La8`, `Rgb8`, `Rgba8` | `im.tobytes()` |
| `P`, `CMYK` | `Rgb8` | `im.convert("RGB").tobytes()` |
| `1`, `I;16`, `I`, `F` | `L8` | `im.convert("L").tobytes()` |
| `L`, `1`, `I;16` with a `transparency` entry (`keyed`) | `La8` | `im.convert("LA").tobytes()` |
| `RGB`, `P` with a `transparency` entry (`keyed`) | `Rgba8` | `im.convert("RGBA").tobytes()` |

A file of another mode stops the script: add its rule, and the crate's.

For each file the script also rebuilds an image from the cell and checks
that a loader gets from it what it gets from the file: `convert("RGB")`, and
the paste on a background color of vLLM 0.35.0's `convert_image_mode`
(`on_background`). A row where it does not holds `loaders_disagree` with the
reason. No row does today.

Pillow reports one form otherwise than it holds it: a GIF frame whose own
color table is the gray ramp, in a file with a global table of colors
(`local_ramp_table_40x30.gif`). Pillow reports mode `L`, and paints the frame
with the global table as it loads the pixels, so `tobytes()` gives the
indices and every conversion gives the colors. The row has what the loaders
get, which is `held` of the script: mode `P`, and the colors of the global
table.

The rows are the files of `images/`, the `.jpg`, `.png` and `.gif` files of
`../decode/`, and the files of `decode_channels/`, which `FILES` of the
script builds: one file per form that the other two lack (interlaced PNG and
GIF, the low PNG depths, keys at the edges of Pillow's rule, the gray ramp in
a GIF and a BMP, EXIF in each container and position, XMP, and the formats
behind `DecodeOptions::other_formats`).

A cell is one of:

- `{"format", "sha256", "width", "height"}`: Pillow's output. The crate must
  give the same pixel format, pixels and size.
- `{"rejected": "<MmError kind>", "pillow_error"}`: both sides refuse. The
  crate must refuse with this kind.
- `{"rejected": "<MmError kind>", "known_gap"}`: Pillow decodes and the crate
  refuses with this kind, for the reason in `known_gap`.
- `{"rejected": "Unsupported", "known_gap", "format", "sha256", "width", "height"}`:
  a format behind the crate feature `image-extra-formats`. Without the `image`
  crate's decoder for it, the crate must refuse the file as `Unsupported`.
  With the decoder, the crate must give Pillow's output.
- `{"diverges", "format", "sha256", "width", "height"}`: the crate decodes
  something else than Pillow (other pixels, other channels or another size),
  with no error, for the reason in `diverges`. The test fails when the crate
  starts to match Pillow: then remove the entry from `DIVERGES`.
- `{"accepted", "pillow_error"}`: Pillow refuses and the crate decodes, for
  the reason in `accepted`. The test fails when the crate starts to refuse.

`decode_channels_crate.json` holds the crate's own output for each `diverges`
and `accepted` cell, and the test fails when it changes.
`MM_DECODE_CHANNELS_RECORD_CRATE=1 cargo test -p dynamo-multimodal --features image-extra-formats --lib image::decode_channels_table`
records it.

`decode_channels.py` never runs the crate. The crate's error kinds and the
reasons are in its `REJECTED`, `ACCEPTED`, `KNOWN_GAPS`, `DECODER_GAPS` and
`DIVERGES` tables. The test `image::decode_channels_table` in
`src/image/decode_channels_table.rs` replays the table, and fails when a file
of the three directories has no row.

## Schema

The SGLang mm_parity schema: `{model, revision, pillow, versions, spec_shared?,
cases}`. A case has `name`, `images`, `spec`, `input_ids` (the prompt before
expansion), and `expected` or `error`. `expected` holds the core fields
`num_input_ids`, `input_ids_sha256`, `offsets` (each item's one inclusive
feature span) or `item_offsets` (all of its spans), `feature_shapes` and
`feature_sha256`, and the family's named extras: model kwargs such as
`image_grid_thw` or `image_sizes`, or `<kwarg>_sha256`, the digest of a
kwarg too large to record, such as `image_position_ids_sha256`;
`feature_dtypes`, `mrope_sha256` and `mrope_delta`. Digests use the reference's byte order: `<i4` ids, `<f4`
features, `<i8` positions, bfloat16 bits as `<u2`. The replay compares only
the fields that `expected` holds. `spec_shared` holds the spec fields of every
case; the replay merges it into each case's `spec`. `text_table`, a key that
this crate adds, holds the tokenizer's ids of the text an expansion prints; the
replay's text encoder reads it.

Unlike SGLang's tables, `expected` holds the HF baseline, not the gate: the
crate must equal the column that `target` names. These keys add the framework
comparison:

- `baseline` (table): the HF processor class, its default backend and the
  decode. `expected` and `error` are the baseline's. `pillow` and `versions`
  are the libraries of the driver's environment, where `hf` runs.
- `target` (table): the column whose output the crate must equal, `hf` or a
  framework. `target_reason` says why, when it is not `hf`.
- `replay` (table): `metadata` when the crate sizes the target's way only
  from image sizes. The replay decodes each image for its size, then
  expands the prompt with `layout_from_metadata`; it gives no features.
- `frameworks` (table): per column, `version`, `source` (the code path run),
  `omits` (fields the framework does not compute) and `versions` (the
  libraries of the environment the column ran in).
- `versions.pillow` of the target column: the Pillow release whose output the
  crate must equal. The crate follows only the releases in
  `image::PILLOW_VERSIONS`, and `tests/mm_parity.rs` fails on a table whose
  target ran another release. A `replay: metadata` table gives no pixels, so
  the test skips it. For `decode.json`, the test reads its `pillow`.
- `frameworks` (case): one cell per column but `hf`:
  - `{"=": true}`: equal to the baseline on every recorded field;
  - `{"differs": [fields], <field>: <value>, ...}`: the framework's values of
    the fields that differ;
  - `{"omits": [fields]}`: recorded fields that the framework does not give;
    alone or with `differs`, never with `=`;
  - `{"rejects": "<exception or MmError kind>"}`: the framework refuses the
    input;
  - `{"n/a": "<reason>"}`: the framework cannot run the case.

`stages` holds values that `ProcessedItem` does not carry. The family's own
test checks them (`tests/qwen_vl_golden.rs`: the content hash and the resized
buffer of each image). A case may also hold an engine setting that the
family's `request(case)` passes on, such as the context length of a family
that sizes images against the whole request.

## The cell contract

- The crate's reference is the output of the `target` column: `expected` with
  that cell's `differs` values, or its `rejects` as the `error`. When the
  baseline refuses and that column accepts, its cell holds every field. For a
  field that the column omits, the crate must give the baseline's value.
- A case that the `target` column refuses: the crate must refuse it with the
  `MmError` kind in `rust_error`.
- A case with `known_gap`: the crate and the `target` column differ, for the
  reason given. The case must keep failing, and the test fails when it starts to
  match. With `rust_error`, the gap is a refusal of that kind, and the crate
  must keep that refusal.
- The `dynamo-multimodal` cell must be what the crate gives against the
  baseline. The test fails when the crate changes; `generate.py --crate`
  records the column again.

`generate.py` takes `expected`, `error` and the framework cells from the
frameworks only, and the `dynamo-multimodal` cells from the crate only. The
family's `CRATE` table supplies `known_gap` and `rust_error` by case or image
name. The driver stops when the `target` column refuses a case that has no
`rust_error`, and when a case that the `target` column accepts has a
`rust_error` without a `known_gap`.

## The framework columns

Every column runs the case's images from their bytes, with the framework's
own decode. A framework module in `frameworks/` takes the request and returns
the response of one protocol, so a worker in another environment runs the same
way. A family whose processor a module cannot run (remote code, or an engine
class of its own) gives its own `run` for that column in `ADAPTERS`. A module
records a refusal only from the framework's own call (its decode and its
processor). An error anywhere else, for example in an import, in the
environment or in the module's own conversion, stops the run.

| Column | What runs |
|---|---|
| `hf` | `frameworks/hf.py`: `AutoProcessor` on the token ids decoded to text (or on the request's `text`, with no special tokens added), images from `load_image`, M-RoPE from Qwen2-VL's `get_rope_index` when `config.json` has an `mrope_section`, else `null` (1-D positions). The module stops on an M-RoPE checkpoint that is not Qwen2-VL. A batch padded to `[N, 3, H, W]` gives each image its crop of `image_sizes`, and the image end token closes its rows. A batch `[N, 3, H, W]` without sizes or grids gives each image its `[1, 3, H, W]` slice. A family adapter passes its own `record` to `run`. |
| `sglang` | `frameworks/sglang.py`: SGLang's `process_mm_data_async` on the CPU with PIL decode, the case's backend and `--mm-process-config` image overrides. `n/a` when SGLang's config loader (`get_config`) refuses the checkpoint. A family adapter passes its subclass of `SglangPath` to `run`. |
| `vllm` | `frameworks/vllm.py` runs itself as a worker under `--vllm-python`: `MediaConnector.fetch_image` on the bytes, then `MULTIMODAL_REGISTRY.create_processor(...).apply` on the token prompt with per-request `mm_processor_kwargs` (`use_fast=False` selects `pil`), then the model class's `get_mrope_input_positions`, or `null` when `ModelConfig.uses_mrope` is false. By default vLLM sends `uint8` patches and normalizes in the ViT (`x * w + b`), which gives other `float32` values; the worker sets `mm_device_do_normalize=False` and `dtype="float32"` to compare the processor's values. It trusts remote code, makes one processor per `max_model_len`, gives an item of a batched field its batch axis, records the digest of an item's patch positions (Gemma 4's `pixel_position_ids`), and turns each placeholder id into the ids of `image_placeholder` when the config names one (Kimi-K3). |
| `llm-multimodal` | `frameworks/llm_multimodal.py` runs the harness binary of `llm-mm-harness/` (see below) on the published crate `llm-multimodal = "=1.15.0"`: its model registry picks the spec from the checkpoint, `MediaConnector` decodes the bytes, the spec's vision processor gives the pixel values and grid, or one batch row and its `pixel_position_ids` per image (Gemma 4), and the spec's prompt replacements expand the ids. The crate has no position code, so the column omits `mrope`. |
| `dynamo-multimodal` | `tests/mm_parity.rs` with `MM_PARITY_RECORD_CRATE=<dir>`: the crate's cell for each case, which `generate.py --crate` copies into the table. |

Request (on stdin for a worker): `{family, model_dir, images_dir, cases:
[{name, images, input_ids, backend, image_kwargs, max_model_len?, text?}]}`.
The ids
are in the checkpoint's id space (the family's `ID_MAP`); `backend` is
`torchvision` or `pil`, and a framework that cannot select it runs the backend
it serves, which its `source` names; `image_kwargs` are the case's
image-processor overrides, and a framework without a way to apply them gives
`n/a`; `max_model_len` is the engine's context length (`--max-model-len`,
`--context-length`) when the case sets one; `text` is the prompt that the ids
encode, special tokens included, for a tokenizer whose decode does not give
back the ids (Llama's sentencepiece adds spaces around special tokens). Response (on stdout): `{version,
source, omits, versions?, cases: {name: {"output": {...}} | {"rejects": ...} |
{"n/a": ...}}}`. A worker must give `versions`, the libraries of its own
environment; the driver records its own for a column that runs in its
process. `output` holds `input_ids` (expanded, not hashed), `offsets` or
`item_offsets`, `image_grid_thw` or `image_sizes`, `feature_shapes`,
`feature_dtypes`, `feature_sha256`, `mrope_sha256` and `mrope_delta`, and can
hold a `<kwarg>_sha256` digest. The
driver maps the ids back and hashes them, and keeps the fields in the family's
`FIELDS` (by default `offsets`, `image_grid_thw`, the features and M-RoPE). A
reason names the checkpoint `<model_dir>` and holds no object address
(`frameworks.reason`), so that the table does not depend on the host.

## The report

`report.py` writes `PARITY.md` and one page per table in `parity/`. It runs
no framework, and it needs Python 3.11 or later (`tomllib`). The index has one
row per model: the number of known gaps of the crate, and the fields where each
column, the crate included, differs from HF. A model page gives the counts, one
row per difference with its sentence, the crate's known gaps, and the
case-by-case table.

The sentences are in `notes/<model>.toml`, one file per table. People write
them; no script does. A file has one section per column, the crate included,
with one key per difference and one plain sentence as its value. A key is the
label that the page shows: a field (`ids`, `offsets`, `grid`, `shapes`,
`features`, `positions`, `mrope`), `omits <field>`, `rejects`, `accepts` or
`n/a`. One key
can name several labels that have one cause, for example
`"shapes, ids, offsets"`. A known gap of the crate takes the `known_gap`
sentence of the family's `CRATE` table.

```toml
["dynamo-multimodal"]
mrope = "The crate gives ..."

[vllm]
features = "On an image with transparency, vLLM ..."

["llm-multimodal"]
"omits mrope" = "llm-multimodal has no position code."
```

In both modes, `report.py` stops when a difference has no sentence, when a
sentence is empty or names no difference, when two keys name one difference,
and when a table has no notes file. Each message names the file, the framework
and the label. A difference that occurs in every case where it can occur shows
once, in a note under the case-by-case table, not in each cell.

To add a model, write its table with `generate.py`, write
`notes/<model>.toml`, and run `report.py`. Each message names a sentence to
write. Then run `report.py --check`.

## Regenerate

Use an environment with SGLang `a2ffd21469` installed editable, transformers
5.19.0, torch 2.14.1, torchvision 0.29.2, Pillow 12.3.0, NumPy 2.3.5 and
blake3. The table's `pillow` and `versions` record it. The `sglang` column
runs SGLang's processor on the CPU, but it needs a visible CUDA device:
`frameworks/sglang.py` leaves the server argument `device` unset, and SGLang
then picks an accelerator or stops. Also, `sglang.test.test_utils` fails at
import when `CUDA_VISIBLE_DEVICES` is the empty string. The other columns need
no GPU.

```bash
python multimodal/tests/fixtures/mm_parity/corpus.py --check
cargo test -p dynamo-multimodal --lib image::decode_table
# Needs Pillow 12.3.0 and NumPy only.
python multimodal/tests/fixtures/mm_parity/decode_channels.py --check
cargo test -p dynamo-multimodal --features image-extra-formats --lib image::decode_channels_table
# Each table: <family> is its module in families/, or <module>:<table> for a
# second table of a module (nemotron_vl:nano_omni); <checkpoint> the config,
# processor and tokenizer files of the table's `model` at its `revision`.
python multimodal/tests/fixtures/mm_parity/generate.py --family <family> --check \
    --model-dir <checkpoint> --vllm-python <python> --llm-mm-harness <binary>
python multimodal/tests/fixtures/mm_parity/generate.py --family <family> --crate --check
cargo test -p dynamo-multimodal --test mm_parity
python multimodal/tests/fixtures/mm_parity/report.py --check
```

A family module states what else its run needs next to `TARGET` (for
example `CUDA_VISIBLE_DEVICES=""`).

`--vllm-python` is the interpreter of an environment with vLLM `4e3463c87`
(the per-commit wheel `vllm-0.34.0rc1.dev156+g4e3463c87`), transformers
5.22.2, torch 2.14.0, torchvision 0.29.0, Pillow 13.0.0 and NumPy 2.3.5; no
GPU is necessary. The `vllm` column's `versions` records them. The `vllm`
column of `nemotron-3-nano-omni.json` uses vLLM 0.34.0 (the release wheel)
with the same libraries, but its worker loads the driver's Pillow.

`llm-mm-harness/` is the llm-multimodal worker, a binary crate with the
dependency `llm-multimodal = { version = "=1.15.0", default-features = false }`.
It is a workspace of its own with its own `Cargo.lock`, so the repository's
crates do not depend on it. Its `main` reads the request on stdin, runs each
case through the API above, and prints the response. Build it with
`cargo build --release --locked` in that directory and pass the binary as
`--llm-mm-harness`. The binary reports the SHA-256 of its `Cargo.toml`,
`Cargo.lock` and `src/main.rs`; the driver stops when it differs from the
committed files. At run time the crate loads `libturbojpeg.so.0` and
`libwebp` when the loader finds them, and decodes JPEG with the `image` crate
otherwise; the column's `source` names the decoders that ran.

Without `--check`, each script writes its files. `--frameworks sglang,vllm`
runs only the named columns (and `hf`); the others keep their committed cells.
The driver stops when the baseline's result for a case changed or the case is
new, because a kept cell is then not valid: run that column again. The driver
does not see a change of the checkpoint or of a case's request that leaves the
baseline's result the same, so after such a change run every column again.
`corpus.py` needs SGLang only for `smart_to_rgb`.

## Add an image preprocessor

Follow the `Multimodal` section of the root `AGENTS.md`.

## Credit

`generate.py` and `tests/mm_parity.rs` adapt SGLang's
`rust/sglang-processor/tests/scripts/generate_mm_parity.py` and
`rust/sglang-processor/tests/mm_parity.rs`. The original generator and
image-pipeline authors are Kan Wu and Zhihan Guo. SGLang is licensed under
Apache-2.0.
